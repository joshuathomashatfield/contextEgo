"""Recording-first experiment execution and exact resumption of completed pairs."""

import logging
import platform
import subprocess
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import yaml
from filelock import FileLock
from tqdm import tqdm

from .cache import CacheLimitError, VideoCache
from .checkpoint import (
    append,
    atomic_json,
    atomic_text,
    key,
    load_locked_inputs,
    read_predictions,
    rebuild_failures,
    save_checkpoint,
)
from .config import digest, validate
from .dataset import read_json
from .model_cache import (
    cached_snapshots,
    evict_snapshot,
    model_cache_lock,
    model_cache_path,
    pinned_snapshot,
)
from .models import MODELS, Request
from .scoring import clip_relative, score
from .video import (
    ClipCoverageError,
    CompositeVideo,
    PyAVVideo,
    SyntheticVideo,
    sample_frames,
    verify_clip_coverage,
)

LOGGER = logging.getLogger(__name__)


def git_metadata():
    try:
        directory = Path.cwd().as_posix()
        command = ["git", "-c", f"safe.directory={directory}"]
        commit = subprocess.check_output(
            [*command, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                [*command, "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
        return {"git_commit": commit, "git_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}


def create_run(config, manifest, conditions, prompts):
    timestamp = datetime.now(timezone.utc)
    name = "synthetic_" if manifest["synthetic"] else ""
    run_dir = (
        Path(config["outputs"]["root"])
        / config["experiment"]["name"]
        / f"{name}run_{timestamp:%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    )
    run_dir.mkdir(parents=True)
    metadata = {
        **git_metadata(),
        "timestamp_utc": timestamp.isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "synthetic": manifest["synthetic"],
        "models": {},
    }
    dependencies = {}
    for package in (
        "ego-context-vlm",
        "numpy",
        "av",
        "torch",
        "transformers",
        "accelerate",
        "bitsandbytes",
        "huggingface-hub",
        "Pillow",
        "opencv-python",
        "opencv-python-headless",
        "PyYAML",
        "pandas",
        "matplotlib",
        "filelock",
        "tqdm",
    ):
        try:
            dependencies[package] = version(package)
        except PackageNotFoundError:
            continue
    metadata["dependencies"] = dependencies
    atomic_text(run_dir / "config.yaml", yaml.safe_dump(config, sort_keys=True))
    atomic_json(run_dir / "dataset_manifest.json", manifest)
    atomic_json(run_dir / "conditions.json", conditions)
    atomic_json(run_dir / "prompts.json", prompts)
    # Hash the inputs as execute() will read them back. JSON turns integer keys (recipe step
    # IDs) into strings, which changes their sorted order (99 < 100 but "100" < "99").
    metadata["inputs_sha256"] = digest(
        [
            yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")),
            read_json(run_dir / "dataset_manifest.json"),
            read_json(run_dir / "conditions.json"),
        ]
    )
    atomic_json(run_dir / "run_metadata.json", metadata)
    save_checkpoint(run_dir, "created", 0)
    return run_dir


def plan_pairs(manifest, conditions):
    by_task = defaultdict(list)
    for condition in conditions:
        by_task[condition["task"]].append(condition)
    plan = defaultdict(list)
    for sample in manifest["samples"]:
        for condition in by_task[sample["task"]]:
            plan[sample["recording_id"]].append((sample, condition))
    return plan


def request_for(video, sample, condition, config):
    if condition["task"] == "continuous_annotation":
        end = sample["prediction_time"]
        window = [max(0.0, end - condition["context_seconds"]), end]
    else:
        window = sample["window"]
        if config["evaluation"].get("require_clip_coverage", False):
            verify_clip_coverage(video.timestamps, sample.get("segments", [window]))
    seed = digest([sample["id"], condition["seed"]])
    if "segments" in sample:
        composite = CompositeVideo(video, sample["segments"])
        sampled = sample_frames(
            composite, [0.0, sample["clip_duration"]], condition, config["sampling"], seed
        )
        relative = sampled.timestamps
        recording_times = [composite.recording_times[time] for time in relative]
    else:
        sampled = sample_frames(video, window, condition, config["sampling"], seed)
        relative = clip_relative(sampled.timestamps, window[0])
        recording_times = sampled.timestamps
    request = Request(
        sample["task"], sampled.frames, relative, sample["question"],
        include_frame_timestamps=config["evaluation"].get("grounding_frame_timestamps", True),
    )
    details = {
        "window_recording_seconds": window,
        "prediction_time": sample.get("prediction_time"),
        "actual_frame_count": len(sampled.frames),
        "candidate_frames_examined": sampled.candidate_count,
        "sampled_timestamps": recording_times,
        "sampled_clip_timestamps": relative,
        "sampling_scores": sampled.scores,
        "sampling_ms": sampled.sampling_ms,
        "decoding_ms": sampled.decoding_ms,
    }
    if "segments" in sample:
        details["segments_recording_seconds"] = sample["segments"]
    return request, details


class Experiment:
    def __init__(self, directory, config, manifest, conditions, metadata):
        self.directory, self.config, self.manifest = directory, config, manifest
        self.conditions, self.metadata = conditions, metadata
        self.path = directory / "predictions.jsonl"
        self.failures = directory / "failures.jsonl"
        self.rows = read_predictions(self.path, repair=True)
        rebuild_failures(self.failures, self.rows.values())
        self.current_name = self.model = None
        self.cache = None if manifest["synthetic"] else VideoCache(config["dataset"])

    def unload_model(self):
        if self.model is not None:
            self.model = None
            self.current_name = None
            if not self.manifest["synthetic"]:
                import gc
                import torch

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def load_model(self, condition):
        alias = condition["model"]
        if alias == self.current_name:
            return
        self.unload_model()
        settings = dict(condition["model_config"])
        previous = self.metadata["models"].get(alias)
        if previous and settings["name"] != "mock":
            settings["revision"] = previous["revision"]
        self.model = MODELS[settings["name"]](settings, self.config["evaluation"])
        observed = self.model.metadata
        if previous and {k: v for k, v in previous.items() if k != "load_ms"} != {
            k: v for k, v in observed.items() if k != "load_ms"
        }:
            raise ValueError(f"Model runtime settings changed for {alias}")
        self.current_name = alias
        if not previous:
            self.metadata["models"][alias] = observed
            atomic_json(self.directory / "run_metadata.json", self.metadata)
        LOGGER.info("Loaded %s (%s)", alias, observed["revision"])

    def persist(self, recording, sample, condition, status, details=None, text=None, error=None):
        row = {
            "experiment_id": self.config["experiment"]["name"],
            "condition_id": condition["id"],
            "sample_id": sample["id"],
            "recording_id": recording["recording_id"],
            "participant_id": recording["participant_id"],
            "recipe": recording["recipe"],
            "recording_type": recording["recording_type"],
            "split": recording["split"],
            "camera": recording["camera"],
            "synthetic": self.manifest["synthetic"],
            "task": sample["task"],
            "mode": sample.get("mode"),
            "model": condition["model"],
            "sampling_method": condition["method"],
            "requested_frame_count": condition["frames"],
            "context_seconds": condition["context_seconds"],
            "seed": condition["seed"],
            "prediction_time": sample.get("prediction_time"),
            "status": status,
            "error": error,
            **(details or {}),
            **score(sample, text),
        }
        if self.config["evaluation"]["save_raw_responses"]:
            row["raw_response"] = text
        if status == "success" and not row["valid"]:
            row["status"] = "invalid_response"
        if row["status"] != "success":
            LOGGER.info(
                "%s %s %s %s", row["status"], recording["recording_id"], sample["id"], error or ""
            )
        append(self.path, row)
        if row["status"] != "success":
            append(self.failures, row)
        self.rows[key(row)] = row
        self.progress.update()

    def evaluate_condition(self, video, recording, condition, samples):
        batch_size = self.config["evaluation"]["batch_size"]
        for offset in range(0, len(samples), batch_size):
            batch = []
            requests = []
            for sample in samples[offset : offset + batch_size]:
                started = perf_counter()
                try:
                    request, details = request_for(video, sample, condition, self.config)
                except ClipCoverageError as error:
                    self.persist(recording, sample, condition, "clip_coverage_failed", error=str(error))
                except (OSError, ValueError, RuntimeError) as error:
                    self.persist(recording, sample, condition, "decode_failed", error=str(error))
                else:
                    batch.append((sample, details, started))
                    requests.append(request)
            if not requests:
                continue
            try:
                responses = self.model.generate(requests)
                if len(responses) != len(requests):
                    raise ValueError("Model returned a different batch size")
            except (OSError, ValueError, RuntimeError) as error:
                for sample, details, _ in batch:
                    self.persist(
                        recording, sample, condition, "inference_failed", details, error=str(error)
                    )
                continue
            ended = perf_counter()
            for (sample, details, started), response in zip(batch, responses, strict=True):
                values = asdict(response)
                text = values.pop("text")
                details.update(
                    values, end_to_end_ms=(ended - started) * 1000, inference_batch_size=len(batch)
                )
                self.persist(recording, sample, condition, "success", details, text)

    def process_recording(self, recording, pairs, pending):
        if pending:
            grouped = {}
            for sample, condition in sorted(pending, key=lambda pair: pair[1]["model"]):
                _, samples = grouped.setdefault(condition["id"], (condition, []))
                samples.append(sample)
            self.load_model(next(iter(grouped.values()))[0])
            try:
                if self.cache:
                    path = self.cache.obtain(recording)
                    provider = PyAVVideo(path)
                else:
                    provider = SyntheticVideo(recording["duration"])
            except CacheLimitError:
                # An operator can free disk or adjust storage externally and resume the same run.
                raise
            except (OSError, ValueError) as error:
                for sample, condition in pending:
                    self.persist(recording, sample, condition, "download_failed", error=str(error))
                return
            started = perf_counter()
            try:
                video = provider.__enter__()
            except (OSError, ValueError, IndexError) as error:
                for sample, condition in pending:
                    self.persist(recording, sample, condition, "decode_failed", error=str(error))
                return
            LOGGER.info(
                "Indexed %s at %d presentation times in %.1f ms",
                recording["recording_id"],
                len(video.timestamps),
                (perf_counter() - started) * 1000,
            )
            try:
                for condition, samples in grouped.values():
                    self.load_model(condition)
                    self.evaluate_condition(video, recording, condition, samples)
            finally:
                provider.__exit__(None, None, None)
        if self.cache and pairs and self.config["dataset"]["delete_after_processing"]:
            releasable = all(
                self.rows[(sample["id"], condition["id"])]["status"]
                in {"success", "invalid_response", "clip_coverage_failed"}
                for sample, condition in pairs
            )
            self.cache.release(recording, results_persisted=releasable)

    def run(self, only_model=None):
        plan = plan_pairs(self.manifest, self.conditions)
        expected = {
            (sample["id"], condition["id"])
            for pairs in plan.values()
            for sample, condition in pairs
        }
        if not expected:
            raise ValueError("The selection produced no eligible evaluation samples")
        if not self.rows.keys() <= expected:
            raise ValueError("Prediction log contains rows outside the saved experiment plan")
        if only_model is not None:
            model_conditions = {
                condition["id"] for condition in self.conditions if condition["model"] == only_model
            }
            if not model_conditions:
                raise ValueError(f"Model {only_model!r} has no conditions in the saved run")
            plan = plan_pairs(
                self.manifest,
                [condition for condition in self.conditions if condition["id"] in model_conditions],
            )
            selected = {pair for pair in expected if pair[1] in model_conditions}
        else:
            selected = expected
        if not selected:
            raise ValueError(f"No planned predictions for {only_model!r}")
        self.path.touch(exist_ok=True)
        save_checkpoint(self.directory, "running", len(self.rows))
        phase = "interrupted"
        try:
            with tqdm(
                total=len(selected),
                initial=len(self.rows.keys() & selected),
                unit="prediction",
                desc=f"Evaluating {only_model}" if only_model else "Evaluating",
            ) as bar:
                self.progress = bar
                for recording in self.manifest["recordings"]:
                    pairs = plan.get(recording["recording_id"], [])
                    pending = [
                        (sample, condition)
                        for sample, condition in pairs
                        if (sample["id"], condition["id"]) not in self.rows
                    ]
                    if self.cache:
                        with self.cache.lock:
                            self.process_recording(recording, pairs, pending)
                    else:
                        self.process_recording(recording, pairs, pending)
                    save_checkpoint(self.directory, "running", len(self.rows))
            phase = "complete" if self.rows.keys() == expected else "partial"
        finally:
            save_checkpoint(self.directory, phase, len(self.rows))
        return len(self.rows), len(expected)

    def run_with_cache_rotation(self, cache):
        pairs_by_model = defaultdict(set)
        for pairs in plan_pairs(self.manifest, self.conditions).values():
            for sample, condition in pairs:
                pairs_by_model[condition["model"]].add((sample["id"], condition["id"]))
        snapshots = {
            item["model"]: pinned_snapshot(item["model_config"])
            for item in self.conditions
            if item["model"] in pairs_by_model
        }
        if len(set(snapshots.values())) != len(snapshots):
            raise ValueError("Cache rotation requires one condition alias per pinned snapshot")
        unfinished = {
            alias for alias, keys in pairs_by_model.items() if not keys <= self.rows.keys()
        }
        if not unfinished:
            return self.run()
        cached = cached_snapshots(cache)
        # Clear completed passes first, then use a cached model before downloading another one.
        order = sorted(
            pairs_by_model, key=lambda alias: (alias in unfinished, snapshots[alias] not in cached)
        )
        for index, alias in enumerate(order):
            snapshot = snapshots[alias]
            observed = self.metadata["models"].get(alias)
            if observed and observed["revision"] != snapshot[1]:
                raise ValueError(f"Saved model revision differs from the pinned snapshot for {alias}")
            if alias in unfinished:
                print(f"Running model pass: {alias}", flush=True)
                result = self.run(only_model=alias)
            if index == len(order) - 1:
                continue
            if not any(
                self.rows[key]["status"] in {"success", "invalid_response"}
                for key in pairs_by_model[alias]
            ):
                raise RuntimeError(f"{alias} produced no usable responses; its cache was retained")
            self.unload_model()
            freed = evict_snapshot(cache, snapshot)
            if freed:
                print(f"Freed {freed / 1e9:.2f} GB from the {alias} checkpoint cache", flush=True)
        return result


def execute(run_dir, *, only_model=None, rotate_model_cache=False):
    if only_model is not None and rotate_model_cache:
        raise ValueError("Choose either --only-model or --rotate-model-cache")
    with FileLock(run_dir / ".run.lock", timeout=0), ExitStack() as locks:
        config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        validate(config)
        manifest, conditions, metadata = load_locked_inputs(run_dir, config)
        caches = {
            model_cache_path(item["model_config"])
            for item in conditions
            if not manifest["synthetic"] and (only_model is None or item["model"] == only_model)
        }
        if rotate_model_cache and len(caches) != 1:
            raise ValueError("Cache rotation requires a real-model run with one model cache directory")
        for cache in sorted(caches):
            locks.enter_context(model_cache_lock(cache, exclusive=rotate_model_cache))
        handler = logging.FileHandler(run_dir / "experiment.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        LOGGER.addHandler(handler)
        LOGGER.setLevel(logging.INFO)
        try:
            experiment = Experiment(run_dir, config, manifest, conditions, metadata)
            try:
                if rotate_model_cache:
                    return experiment.run_with_cache_rotation(next(iter(caches)))
                return experiment.run(only_model)
            finally:
                experiment.unload_model()
        finally:
            LOGGER.removeHandler(handler)
            handler.close()
