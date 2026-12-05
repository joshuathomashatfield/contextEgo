"""CPU-only tests with fabricated metadata, synthetic RGB, and mocked transfers."""

import io
import json
from copy import deepcopy
from email.message import Message
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import yaml

from ego_context import cache as cache_module
from ego_context import runner
from ego_context.cache import CacheLimitError, VideoCache
from ego_context.checkpoint import append, read_predictions
from ego_context.config import TASKS, load_config, validate
from ego_context.dataset import (
    build_manifest,
    composite_grounding_samples,
    read_captaincook,
    read_json,
)
from ego_context.models import Mock
from ego_context.reporting import analyze, cluster_stats
from ego_context.runner import Experiment, create_run, execute, request_for
from ego_context.scoring import clip_relative, parse_choice, parse_interval, score, temporal_iou
from ego_context.video import ClipCoverageError, PyAVVideo, SyntheticVideo, sample_frames

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = {
    task: (ROOT / f"src/ego_context/prompts/{task}.txt").read_text(encoding="utf-8").strip()
    for task in TASKS
}


@pytest.fixture
def matrix(tmp_path):
    config = load_config(ROOT / "configs/smoke_matrix.yaml")
    config["outputs"] = {"root": str(tmp_path), "generate_plots": False}
    return config


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_composite_grounding_coordinates(matrix):
    matrix["evaluation"].update(
        grounding_protocol="composite", grounding_frame_timestamps=False
    )
    conditions = validate(matrix)
    prompts = {
        **PROMPTS,
        "step_grounding": (
            ROOT / "src/ego_context/prompts/step_grounding_composite.txt"
        ).read_text(encoding="utf-8"),
    }
    manifest = build_manifest(matrix, prompts)
    assert manifest == build_manifest(matrix, prompts)
    sample = next(item for item in manifest["samples"] if item["task"] == "step_grounding")
    condition = next(
        item for item in conditions
        if item["task"] == "step_grounding" and item["method"] == "uniform" and item["frames"] == 4
    )
    request, details = request_for(SyntheticVideo(12), sample, condition, matrix)
    assert not request.include_frame_timestamps
    assert f'When does step {sample["target_number"]}' in request.prompt
    assert details["sampled_clip_timestamps"][0] == 0
    assert details["sampled_clip_timestamps"][-1] == pytest.approx(sample["clip_duration"] - 0.1)
    assert details["sampled_timestamps"][-1] == pytest.approx(sample["segments"][-1][1] - 0.1)
    start, end = sample["truth_clip_interval"]
    assert score(sample, f"{start}, {end}")["tiou"] == pytest.approx(1)
    assert not score(sample, "0, 999")["valid"]


def test_composite_target_selection_includes_boundaries():
    steps = [
        {
            "index": i, "step_id": i, "description": f"Step {i}",
            "start_time": i * 3, "end_time": i * 3 + 2, "has_errors": False,
        }
        for i in range(3)
    ]
    targets = {
        tuple(next(composite_grounding_samples(steps, seed, "fixture"))["truth_clip_interval"])
        for seed in range(30)
    }
    assert targets == {(0, 2), (2, 4), (4, 6)}


def test_official_schema_manifest(matrix, tmp_path):
    root = tmp_path / "annotations"
    links = tmp_path / "download_links.json"
    recording_id = "99_001"
    steps = [
        {
            "step_id": i,
            "description": label,
            "start_time": i,
            "end_time": i + 0.5,
            "has_errors": False,
        }
        for i, label in enumerate(("Slice", "Mix", "Cook", "Serve"), 1)
    ]
    skipped = {
        "step_id": 5,
        "description": "Season",
        "start_time": -1,
        "end_time": -1,
        "has_errors": True,
    }
    write(
        root / "annotation_json/complete_step_annotations.json",
        {
            recording_id: {
                "recording_id": recording_id,
                "person_id": 1,
                "activity_id": 99,
                "activity_name": "Fixture meal",
                "environment": 2,
                "steps": steps + [skipped],
            }
        },
    )
    write(
        root / "annotation_json/error_annotations.json",
        [
            {
                "recording_id": recording_id,
                "activity_id": 99,
                "is_error": True,
                "step_annotations": [{**skipped, "errors": [{"tag": "Missing Step"}]}],
            }
        ],
    )
    write(root / "annotation_json/activity_idx_step_idx.json", {"99": [1, 2, 3, 4, 5]})
    write(
        root / "annotation_json/step_idx_description.json",
        {str(step["step_id"]): step["description"] for step in [*steps, skipped]},
    )
    split = matrix["dataset"]["split_file"]
    write(root / "data_splits" / split, {"train": [], "val": [recording_id], "test": []})
    meta = root / "metadata/video_information.csv"
    meta.parent.mkdir()
    meta.write_text(
        "recording_id,environment_id,person_id,duration(min),duration(sec)\n"
        f"{recording_id},2,1,0.1,6\n",
        encoding="utf-8",
    )
    write(links, {recording_id: {"gopro_360p": "https://example.invalid/video"}})
    matrix["dataset"].update(
        name="captaincook4d", annotations=str(root), links=str(links), recording_ids=[recording_id]
    )
    recordings, sources = read_captaincook(matrix["dataset"])
    assert recordings[0]["recording_type"] == "erroneous"
    assert recordings[0]["error_annotation"]["step_annotations"][0]["errors"]
    assert len(sources["links"]["sha256"]) == 64
    manifest = build_manifest(matrix, PROMPTS)
    assert manifest == build_manifest(matrix, PROMPTS)
    assert manifest["excluded"]["invalid_or_missing_step_interval"] == 1
    for sample in manifest["samples"]:
        if sample["task"] == "step_recognition":
            assert len(set(sample["choices"].values())) == 4
            assert sample["label"] == sample["choices"][sample["answer"]]
            assert str(sample["window"]) not in sample["question"]
        elif sample["task"] == "step_grounding":
            left, right = sample["window"]
            assert left < sample["truth_interval"][0] < sample["truth_interval"][1] < right


@pytest.mark.parametrize("method", ["uniform", "random", "recency", "motion"])
def test_sampling_is_deterministic_and_causal(method, matrix):
    video = SyntheticVideo(1)
    condition = {"method": method, "frames": 8, "task": "continuous_annotation"}
    args = (video, [0.2, 0.45], condition, matrix["sampling"], 17)
    observed = sample_frames(*args)
    assert observed.timestamps == sample_frames(*args).timestamps
    assert observed.timestamps == [0.2, 0.3, 0.4]
    assert len(observed.frames) == 3
    assert observed.candidate_count >= 3


def test_uniform_single_frame(matrix):
    video = SyntheticVideo(2)
    condition = {"method": "uniform", "frames": 1, "task": "step_recognition"}
    assert sample_frames(video, [0, 1], condition, matrix["sampling"], 0).timestamps == [0.5]
    condition["task"] = "continuous_annotation"
    assert sample_frames(video, [0, 1], condition, matrix["sampling"], 0).timestamps == [1.0]


@pytest.mark.parametrize("method", ["uniform", "random", "recency", "motion"])
def test_clip_coverage_checks_original_intervals(matrix, method):
    video = SyntheticVideo(2)
    condition = {"method": method, "frames": 8, "task": "step_recognition", "seed": 17}
    sample = {"id": "fixture", "task": "step_recognition", "window": [0.5, 2], "question": "Step?"}
    assert len(request_for(video, sample, condition, matrix)[0].frames) == 8
    sample["window"] = [0.5, 3]
    with pytest.raises(ClipCoverageError, match="insufficient video coverage"):
        request_for(video, sample, condition, matrix)
    sample.update(task="step_grounding", segments=[[0.1, 0.5], [1.7, 2.5]], clip_duration=1.2)
    condition["task"] = "step_grounding"
    with pytest.raises(ClipCoverageError, match=r"\[1.700, 2.500\)"):
        request_for(video, sample, condition, matrix)


def test_uncovered_question_is_saved_without_inference(matrix, monkeypatch):
    matrix["experiment"]["tasks"] = ["step_recognition"]
    matrix["models"] = [{"name": "mock", "device": "cpu"}]
    matrix["sampling"]["methods"] = ["uniform"]
    matrix["sampling"]["frame_counts"] = [8]
    conditions = validate(matrix)
    manifest = build_manifest(matrix, PROMPTS)
    monkeypatch.setattr(runner, "SyntheticVideo", lambda _: SyntheticVideo(2))
    directory = create_run(matrix, manifest, conditions, PROMPTS)
    execute(directory)
    rows = list(read_predictions(directory / "predictions.jsonl").values())
    assert len(rows) == len(manifest["samples"])
    assert all(row["status"] == "clip_coverage_failed" and not row["correct"] for row in rows)
    assert analyze(directory)[0]["clip_coverage_failed"] == len(rows)


def test_mp4_uses_actual_presentation_timestamps(tmp_path, matrix):
    import av

    path = tmp_path / "fixture.mp4"
    with av.open(str(path), mode="w") as handle:
        stream = handle.add_stream("mpeg4", rate=10)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for i in (0, 2, 5, 8):
            rgb = np.full((32, 32, 3), i * 20, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, 10)
            for packet in stream.encode(frame):
                handle.mux(packet)
        for packet in stream.encode():
            handle.mux(packet)
    condition = {"method": "uniform", "frames": 8, "task": "continuous_annotation"}
    with PyAVVideo(path) as video:
        assert video.timestamps == [0.0, 0.2, 0.5, 0.8]
        selected = sample_frames(video, [0.0, 0.49], condition, matrix["sampling"], 0)
    assert selected.timestamps == [0.0, 0.2]
    assert selected.frames[1].mean() == pytest.approx(40, abs=3)


def test_metrics_and_parsers():
    assert temporal_iou([0, 2], [1, 3]) == pytest.approx(1 / 3)
    assert temporal_iou([0, 2], [2, 3]) == 0
    assert temporal_iou([1, 2], [0, 3]) == pytest.approx(1 / 3)
    assert temporal_iou(None, [0, 1]) == 0
    assert clip_relative([11, 14], 10) == [1, 4]
    assert parse_choice("I pick (B).", {"B": "Slice"}) == "B"
    assert parse_choice("BAD", {"B": "Slice"}) is None
    assert parse_interval('{"start_time": 0, "end_time": 3}', 3) == [0, 3]
    for bad in (
        '{"start_time": NaN, "end_time": 3}',
        '{"start_time": 3, "end_time": 2}',
        '{"start_time": false, "end_time": 3}',
        '{"start_time": 0, "end_time": 4}',
        "Time 1 to 2",
    ):
        assert parse_interval(bad, 3) is None


def test_config_matrix_validation(matrix):
    conditions = validate(matrix)
    assert len(conditions) == 40
    assert validate(deepcopy(matrix)) == conditions
    matrix["experiment"]["exclude"] = [{"method": "random", "seed": 73}]
    assert len(validate(matrix)) == 32
    matrix["experiment"]["conditions"] = [
        {"task": "step_grounding", "model": "mock", "method": "uniform", "frames": 3}
    ]
    assert len(validate(matrix)) == 1
    matrix["experiment"]["conditions"][0]["frames"] = True
    with pytest.raises(ValueError, match="frames"):
        validate(matrix)


def test_cache_transfer_limit_and_safe_release(monkeypatch, matrix, tmp_path):
    class Media(io.BytesIO):
        status = 200
        headers = Message()

    Media.headers["Content-Type"] = "video/mp4"
    Media.headers["Content-Length"] = "8"
    monkeypatch.setattr(cache_module, "urlopen", lambda *a, **k: Media(b"abcdefgh"))
    settings = {
        **matrix["dataset"],
        "cache": str(tmp_path / "cache"),
        "min_free_disk_gb": 0,
        "cache_max_gb": 0.000000007,
    }
    recording = {
        "recording_id": "fixture",
        "camera": "gopro",
        "resolution": "360p",
        "local_path": None,
        "video_url": "https://example.invalid/file",
    }
    cache = VideoCache(settings)
    with cache.lock:
        with pytest.raises(CacheLimitError):
            cache.obtain(recording)
        assert not list(cache.root.glob("*.part"))
        cache.capacity = 8
        video = cache.obtain(recording)
        assert video.read_bytes() == b"abcdefgh"
        cache.release(recording, results_persisted=False)
        assert video.is_file()
        cache.release(recording, results_persisted=True)
        assert not video.exists()
        external = tmp_path / "external.mp4"
        external.write_bytes(b"keep")
        cache.release({**recording, "local_path": str(external)}, results_persisted=True)
        assert external.is_file()
        with pytest.raises(ValueError, match="Unsafe"):
            cache._path("../external.mp4")


def test_checkpoint_recovers_only_torn_tail(tmp_path):
    path = tmp_path / "predictions.jsonl"
    row = {"sample_id": "s", "condition_id": "c"}
    append(path, row)
    with path.open("ab") as file:
        file.write(b'{"sample')
    assert read_predictions(path, repair=True) == {("s", "c"): row}
    assert path.read_bytes().endswith(b"\n")
    with path.open("ab") as file:
        file.write(b"{broken}\n")
    with pytest.raises(ValueError):
        read_predictions(path, repair=True)


def test_pipeline_interrupt_resume_analysis_and_config_guard(matrix, monkeypatch):
    matrix["experiment"]["conditions"] = [
        {"task": task, "model": "mock", "method": "uniform", "frames": 4} for task in TASKS
    ]
    matrix["evaluation"]["batch_size"] = 1
    conditions = validate(matrix)
    manifest = build_manifest(matrix, PROMPTS)
    directory = create_run(matrix, manifest, conditions, PROMPTS)
    generate = Mock.generate
    attempts = []

    def interrupt_after_first(self, requests):
        attempts.append(requests[0].prompt)
        if len(attempts) == 2:
            raise KeyboardInterrupt
        return generate(self, requests)

    monkeypatch.setattr(Mock, "generate", interrupt_after_first)
    with pytest.raises(KeyboardInterrupt):
        execute(directory)
    path = directory / "predictions.jsonl"
    before = path.read_bytes()
    assert len(before.splitlines()) == 1
    partial = analyze(directory)
    assert any(row["missing"] for row in partial)
    execute(directory)
    assert path.read_bytes().startswith(before)
    assert len(attempts) == len(read_predictions(path)) + 1
    summary = analyze(directory)
    assert {row["task"] for row in summary} == set(TASKS)
    assert not any(row["missing"] for row in summary)
    assert "Synthetic software fixture" in (directory / "report.md").read_text(encoding="utf-8")
    original = path.read_bytes()
    execute(directory)
    assert path.read_bytes() == original
    config_file = directory / "config.yaml"
    edited = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    edited["sampling"]["frame_counts"] = [2]
    config_file.write_text(yaml.safe_dump(edited), encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        execute(directory)


def test_model_passes_preserve_the_full_run_plan(matrix):
    matrix["models"] = [
        {"name": "mock", "alias": alias, "device": "cpu"} for alias in ("first", "second")
    ]
    matrix["experiment"]["conditions"] = [
        {"task": "step_recognition", "model": alias, "method": "uniform", "frames": 4}
        for alias in ("first", "second")
    ]
    conditions = validate(matrix)
    manifest = build_manifest(matrix, PROMPTS)
    directory = create_run(matrix, manifest, conditions, PROMPTS)
    path = directory / "predictions.jsonl"

    completed, planned = execute(directory, only_model="first")
    assert 0 < completed * 2 == planned
    assert {row["model"] for row in read_predictions(path).values()} == {"first"}
    assert read_json(directory / "checkpoint.json")["phase"] == "partial"
    first = path.read_bytes()
    assert execute(directory, only_model="first") == (completed, planned)
    assert path.read_bytes() == first
    with pytest.raises(ValueError, match="no conditions"):
        execute(directory, only_model="missing")

    assert execute(directory, only_model="second") == (planned, planned)
    assert path.read_bytes().startswith(first)
    assert read_json(directory / "conditions.json") == conditions
    assert read_json(directory / "checkpoint.json")["phase"] == "complete"


def test_cache_rotation_evicts_only_completed_models(matrix, monkeypatch, tmp_path):
    aliases = ("first", "second", "third")
    matrix["models"] = [{"name": "mock", "alias": alias, "device": "cpu"} for alias in aliases]
    matrix["experiment"]["conditions"] = [
        {"task": "step_recognition", "model": alias, "method": "uniform", "frames": 4}
        for alias in aliases
    ]
    conditions = validate(matrix)
    manifest = build_manifest(matrix, PROMPTS)
    directory = create_run(matrix, manifest, conditions, PROMPTS)
    completed, planned = execute(directory, only_model="third")
    assert completed * 3 == planned
    config = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
    manifest, conditions, metadata = runner.load_locked_inputs(directory, config)
    monkeypatch.setattr(runner, "pinned_snapshot", lambda model: (model["alias"], "fixture-v1"))
    monkeypatch.setattr(
        runner, "cached_snapshots", lambda _: {("second", "fixture-v1"), ("third", "fixture-v1")}
    )
    evicted = []
    instance = Experiment(directory, config, manifest, conditions, metadata)

    def evict(_, snapshot):
        alias, _ = snapshot
        rows = read_predictions(directory / "predictions.jsonl").values()
        assert sum(row["model"] == alias for row in rows) == completed
        assert instance.model is None
        evicted.append(alias)
        return 0

    monkeypatch.setattr(runner, "evict_snapshot", evict)
    assert instance.run_with_cache_rotation(tmp_path) == (planned, planned)
    assert evicted == ["third", "second"]
    assert read_json(directory / "checkpoint.json")["phase"] == "complete"


def test_bootstrap_counts_clusters_not_windows(matrix):
    evaluation = matrix["evaluation"]
    rows = [{"participant_id": participant} for participant in [1, 1, 1, 2, 3]]
    interval = cluster_stats(rows, [0, 1, 0, 1, 1], evaluation)
    assert interval["cluster_count"] == 3
    assert 0 <= interval["ci_low"] <= interval["ci_high"] <= 1
