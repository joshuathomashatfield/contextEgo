"""Splitting a run across GPUs and merging it must equal one run on one GPU."""

import importlib.util
import tarfile
from argparse import Namespace
from pathlib import Path

import pandas as pd
import pytest
import yaml

from ego_context import dataset
from ego_context.cli import main as cli
from ego_context.cli import prepare
from ego_context.runner import create_run

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = dataset.synthetic_recordings


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def five_participants(monkeypatch, tmp_path):
    """Five synthetic recordings by five participants, so bootstrap intervals exist."""

    def recordings():
        rows = []
        for index in range(5):
            row = ORIGINAL()[index % 2]
            rows.append(
                {
                    **row,
                    "recording_id": f"synthetic_{index}",
                    "participant_id": f"fixture_{index}",
                    "duration": 12.0 + index,
                    "recording_type": "correct" if index % 2 == 0 else "erroneous",
                }
            )
        return rows

    monkeypatch.setattr(dataset, "synthetic_recordings", recordings)
    config = {
        "extends": str(ROOT / "configs/smoke_matrix.yaml"),
        "dataset": {"max_recordings": 5},
        "outputs": {"root": str(tmp_path / "outputs"), "generate_plots": False},
    }
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def run(tmp_path, *argv):
    """Run the CLI and return the run directory it created."""
    root = tmp_path / "outputs/smoke_matrix"
    before = set(root.glob("synthetic_run_*"))
    assert cli(["run", *argv]) == 0
    (created,) = set(root.glob("synthetic_run_*")) - before
    return created


def strip_timing(frame):
    timing = [c for c in frame.columns if "_ms" in c or "peak_gpu" in c]
    return frame.drop(columns=timing).sort_index(axis=1)


def test_transferred_model_pass_shards_equal_single_run(five_participants, tmp_path):
    config = yaml.safe_load(five_participants.read_text(encoding="utf-8"))
    config["models"] = [
        {"name": "mock", "alias": alias, "device": "cpu"}
        for alias in ("mock", "mock_second")
    ]
    config["evaluation"] = {"grounding_protocol": "composite"}
    five_participants.write_text(yaml.safe_dump(config), encoding="utf-8")
    single = run(tmp_path, "--config", str(five_participants))

    shards_dir = tmp_path / "shards"
    split = script("split_shards")
    assert split.main(["--config", str(five_participants), "--out-dir", str(shards_dir)]) == 0
    plan = shards_dir / "smoke_matrix_plan.json"
    configs = sorted(shards_dir.glob("smoke_matrix_shard*.yaml"))
    assert len(configs) == 2
    # The second shard overrides the device, which changes its condition IDs.
    shards = [
        run(tmp_path, "--config", str(configs[0]), "--only-model", "mock"),
        run(tmp_path, "--config", str(configs[1]), "--device", "cuda:3", "--only-model", "mock_second"),
    ]

    merged_dir = tmp_path / "outputs/smoke_matrix/merged"
    merge = script("merge_shards")
    assert merge.main([*map(str, shards), "--plan", str(plan), "--out", str(merged_dir)]) == 1
    assert not merged_dir.exists()
    assert cli(["run", "--resume", str(shards[0]), "--only-model", "mock_second"]) == 0
    assert cli(["run", "--resume", str(shards[1]), "--only-model", "mock"]) == 0

    transferred = []
    for role, shard in zip(("josh", "praveen"), shards, strict=True):
        bundle = tmp_path / f"{role}.tar.gz"
        received = tmp_path / role
        received.mkdir()
        with tarfile.open(bundle, "w:gz") as archive:
            for name in (
                "config.yaml",
                "conditions.json",
                "dataset_manifest.json",
                "prompts.json",
                "run_metadata.json",
                "predictions.jsonl",
                "checkpoint.json",
            ):
                archive.add(shard / name, arcname=name)
        with tarfile.open(bundle) as archive:
            for member in archive.getmembers():
                (received / member.name).write_bytes(archive.extractfile(member).read())
        transferred.append(received)
    assert (
        merge.main(
            [*map(str, transferred), "--plan", str(plan), "--out", str(merged_dir), "--quiet"]
        )
        == 0
    )

    for name in ("summary.csv", "by_recording_type.csv", "paired_comparisons.csv"):
        expected = strip_timing(pd.read_csv(single / name))
        actual = strip_timing(pd.read_csv(merged_dir / name))
        pd.testing.assert_frame_equal(actual, expected)
    summary = pd.read_csv(merged_dir / "summary.csv")
    assert summary["ci_low"].notna().any()
    assert summary["cluster_count"].max() == 5


def test_merge_rejects_overlap_and_unfinished_shards(five_participants, tmp_path):
    shards_dir = tmp_path / "shards"
    split = script("split_shards")
    assert split.main(["--config", str(five_participants), "--out-dir", str(shards_dir)]) == 0
    first, second = sorted(shards_dir.glob("*.yaml"))
    shard_run = run(tmp_path, "--config", str(first))
    full_run = run(tmp_path, "--config", str(five_participants))
    merge = script("merge_shards")
    assert merge.main([str(shard_run), str(full_run), "--out", str(tmp_path / "m1")]) == 1

    # A shard that was created but never executed must not merge silently.
    args = Namespace(
        command="run",
        config=second,
        manifest=None,
        device=None,
        allow_model_download=False,
        max_recordings=None,
        recording_ids=None,
        recipes=None,
        split=None,
        recording_type=None,
    )
    config, conditions, prompts, manifest = prepare(args)
    unfinished = create_run(config, manifest, conditions, prompts)
    out = tmp_path / "m2"
    assert merge.main([str(shard_run), str(unfinished), "--out", str(out)]) == 1
    assert not out.exists()
    assert (
        merge.main([str(shard_run), str(unfinished), "--out", str(out), "--allow-incomplete"]) == 0
    )
    assert pd.read_csv(out / "summary.csv")["missing"].sum() > 0


def test_run_starts_when_step_ids_cross_a_digit_boundary(tmp_path):
    """Real recipes have step IDs like 99 and 100; JSON turns them into "99" and "100"."""
    from ego_context.checkpoint import load_locked_inputs
    from ego_context.config import load_config, validate
    from ego_context.dataset import build_manifest

    config = load_config(ROOT / "configs/smoke_test.yaml")
    config["outputs"] = {"root": str(tmp_path), "generate_plots": False}
    prompts = {
        "step_recognition": (ROOT / "src/ego_context/prompts/step_recognition.txt")
        .read_text(encoding="utf-8")
        .strip()
    }
    conditions = validate(config)
    manifest = build_manifest(config, prompts)
    manifest["recordings"][0]["taxonomy"] = {9: "Heat pan", 99: "Mix", 100: "Plate"}
    run_dir = create_run(config, manifest, conditions, prompts)
    saved = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    load_locked_inputs(run_dir, saved)  # raised "Saved config ... changed" before the fix
