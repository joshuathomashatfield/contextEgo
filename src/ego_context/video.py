"""Presentation timestamps, in-memory RGB decoding, and frame selection."""

import math
import random
from bisect import bisect_left
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np


@dataclass(frozen=True)
class SampledFrames:
    frames: list[np.ndarray]
    timestamps: list[float]
    candidate_count: int
    sampling_ms: float
    decoding_ms: float
    scores: list[float] | None


class ClipCoverageError(ValueError):
    """An annotated interval cannot be represented by the source video."""


def verify_clip_coverage(timestamps, windows):
    if not timestamps:
        raise ClipCoverageError("Source video has no presentation timestamps")
    # The last PTS marks the start of the last frame. Allow one observed frame period
    # at each edge to accommodate half-open windows and annotation rounding.
    def edge_period(points):
        return median(b - a for a, b in pairwise(points)) if len(points) > 1 else 0.0

    first = timestamps[0] - edge_period(timestamps[:9])
    last = timestamps[-1] + edge_period(timestamps[-9:])
    for start, end in windows:
        index = bisect_left(timestamps, start)
        if (
            start < first - 1e-6
            or end > last + 1e-6
            or index == len(timestamps)
            or timestamps[index] >= end
        ):
            raise ClipCoverageError(
                f"Requested clip [{start:.3f}, {end:.3f})s has insufficient video coverage "
                f"(source PTS {timestamps[0]:.3f}–{timestamps[-1]:.3f}s, end {last:.3f}s)"
            )


class SyntheticVideo:
    """Deterministic moving color blocks for software checks."""

    def __init__(self, duration: float):
        self.timestamps = [i / 10 for i in range(math.ceil(duration * 10))]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def read(self, timestamp: float, thumbnail=False):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        tick = round(timestamp * 10)
        x = tick * 3 % 48
        frame[12:32, x : x + 16, tick // 20 % 3] = 220
        return frame


class CompositeVideo:
    """Expose consecutive source segments on a gap-free clip timeline."""

    def __init__(self, source, segments):
        self.source = source
        self.recording_times = {}
        offset = 0.0
        for start, end in segments:
            first = bisect_left(source.timestamps, start)
            last = bisect_left(source.timestamps, end)
            for timestamp in source.timestamps[first:last]:
                self.recording_times[offset + (timestamp - start)] = timestamp
            offset += end - start
        self.timestamps = list(self.recording_times)

    def read(self, timestamp, thumbnail=False):
        return self.source.read(self.recording_times[timestamp], thumbnail=thumbnail)


class PyAVVideo:
    """Index MP4 presentation times once and decode only the frames needed in RAM."""

    def __init__(self, path: Path):
        self.path = path

    def __enter__(self):
        import av

        self.container = av.open(str(self.path))
        try:
            self.stream = self.container.streams.video[0]
            self.time_base = self.stream.time_base
            self.stream.thread_type = "AUTO"
            points = sorted(
                {
                    packet.pts
                    for packet in self.container.demux(self.stream)
                    if packet.pts is not None and packet.size
                }
            )
            if not points:
                raise ValueError(f"No video timestamps in {self.path}")
            self.origin = (
                self.stream.start_time if self.stream.start_time is not None else points[0]
            )
            self.points = {
                float((point - self.origin) * self.time_base): point
                for point in points
                if point >= self.origin
            }
            self.timestamps = sorted(self.points)
        except Exception:
            self.container.close()
            raise
        return self

    def __exit__(self, *_):
        self.container.close()

    def read(self, timestamp: float, thumbnail=False):
        point = self.points[timestamp]
        self.container.seek(point, stream=self.stream, any_frame=False, backward=True)
        for frame in self.container.decode(self.stream):
            if frame.pts is None:
                continue
            actual = float(frame.pts * frame.time_base / self.time_base)
            if actual == point:
                if thumbnail:
                    return frame.reformat(width=64, height=36, format="gray").to_ndarray()
                return frame.to_ndarray(format="rgb24")
            if actual > point:
                break
        raise ValueError(f"No decoded frame at indexed presentation time {timestamp:.6f}s")


def nearest_indices(timestamps, targets):
    """Greedy nearest timestamps, reserving enough distinct frames for later targets."""
    result = []
    minimum = 0
    for i, target in enumerate(targets):
        maximum = len(timestamps) - (len(targets) - i)
        index = bisect_left(timestamps, target, minimum, maximum)
        if index > minimum and target - timestamps[index - 1] <= timestamps[index] - target:
            index -= 1
        result.append(index)
        minimum = index + 1
    return result


def select_uniform(timestamps, count, start, end, causal, exponent=1):
    if count == 1:
        targets = [end if causal or exponent > 1 else (start + end) / 2]
    else:
        targets = [
            start + (end - start) * (1 - (1 - i / (count - 1)) ** exponent) for i in range(count)
        ]
    return nearest_indices(timestamps, targets), None


def select_random(timestamps, count, seed):
    return sorted(random.Random(seed).sample(range(len(timestamps)), count)), None


def select_motion(timestamps, count, start, end, candidate_fps, read):
    grid_count = min(len(timestamps), max(count, math.floor((end - start) * candidate_fps) + 1))
    candidates, _ = select_uniform(timestamps, grid_count, start, end, False)
    scores = []
    previous = None
    for index in candidates:
        frame = read(timestamps[index], thumbnail=True)
        if frame.ndim == 3:
            frame = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), (64, 36))
        scores.append(float(cv2.absdiff(previous, frame).mean()) if previous is not None else 0.0)
        previous = frame
    winners = sorted(sorted(range(grid_count), key=lambda i: (-scores[i], i))[:count])
    return [candidates[i] for i in winners], [scores[i] for i in winners], grid_count


SAMPLERS = {
    "uniform": select_uniform,
    "recency": select_uniform,
    "random": select_random,
    "motion": select_motion,
}


def sample_frames(video, window, condition, settings, seed) -> SampledFrames:
    began = perf_counter()
    decoding = 0.0

    def read(timestamp, thumbnail=False):
        nonlocal decoding
        start = perf_counter()
        frame = video.read(timestamp, thumbnail=thumbnail)
        decoding += perf_counter() - start
        return frame

    start, end = window
    causal = condition["task"] == "continuous_annotation"
    first = bisect_left(video.timestamps, start)
    # Recognition clips and grounding use half-open intervals. Online includes t itself.
    last = bisect_left(video.timestamps, end)
    if causal and last < len(video.timestamps) and video.timestamps[last] == end:
        last += 1
    timestamps = video.timestamps[first:last]
    count = min(condition["frames"], len(timestamps))
    if not count:
        raise ValueError(f"No frames in {window}")
    method = condition["method"]
    sampler = SAMPLERS[method]
    candidate_count = count
    if method == "random":
        indices, scores = sampler(timestamps, count, seed)
    elif method == "motion":
        indices, scores, candidate_count = sampler(
            timestamps, count, start, end, settings["candidate_fps"], read
        )
    else:
        exponent = settings["recency_bias"] if method == "recency" else 1
        indices, scores = sampler(timestamps, count, start, end, causal, exponent)
    selected = [timestamps[index] for index in indices]
    frames = [read(timestamp) for timestamp in selected]
    return SampledFrames(
        frames,
        selected,
        candidate_count,
        max(0.0, (perf_counter() - began - decoding) * 1000),
        decoding * 1000,
        scores,
    )
