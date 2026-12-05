"""Split one experiment's recordings into balanced shards for separate GPUs.

Each shard config extends the source preset, pins an explicit recording list and gets
its own video cache. Questions depend only on the recording, so the shards together
ask exactly the questions one run would. Combine finished shards with merge_shards.py.

    python scripts/split_shards.py --config configs/sampling_methods.yaml \
        --camera hololens --split val --max-recordings all --names me,friend
"""

import argparse
import copy
import json
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ego_context.config import TASKS, load_config, resolve_paths, validate
from ego_context.dataset import build_manifest
from ego_context.runner import plan_pairs


def load_prompts(config):
    prompt_dir = config["evaluation"].get("prompt_dir")
    root = (
        Path(prompt_dir)
        if prompt_dir
        else Path(__file__).resolve().parents[1] / ("src/ego_context/prompts")
    )
    return {
        task: (root / f"{task}.txt").read_text(encoding="utf-8").strip()
        for task in TASKS
        if task in config["experiment"]["tasks"]
    }


def manifest_for(config):
    """Build the question manifest exactly as `run` would for this config."""
    config = copy.deepcopy(config)
    resolve_paths(config)
    conditions = validate(config)
    manifest = build_manifest(config, load_prompts(config))
    return manifest, conditions


def assign(costs, weights):
    """Longest-job-first: give each recording to the shard that would finish earliest."""
    shards = [[] for _ in weights]
    totals = [0] * len(weights)
    for recording_id, cost in sorted(costs.items(), key=lambda item: (-item[1], item[0])):
        best = min(range(len(weights)), key=lambda i: ((totals[i] + cost) / weights[i], i))
        shards[best].append(recording_id)
        totals[best] += cost
    return [sorted(ids) for ids in shards], totals


def parse_max(value):
    if value is None:
        return "keep"
    if value.lower() in {"all", "none", "null"}:
        return None
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("--max-recordings must be positive or 'all'")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True, help="Preset to split")
    parser.add_argument("--shards", type=int, default=2)
    parser.add_argument("--names", help="Comma-separated shard names, e.g. me,friend")
    parser.add_argument(
        "--weights", help="Relative GPU speeds, e.g. 1,1.8 for a slower and a faster card"
    )
    parser.add_argument("--camera", choices=("gopro", "hololens"))
    parser.add_argument("--split", choices=("all", "train", "val", "test"))
    parser.add_argument(
        "--max-recordings", help="Override the preset's cap: an integer or 'all' (no cap)"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("configs/shards"))
    args = parser.parse_args(argv)

    if args.names:
        names = [name.strip() for name in args.names.split(",")]
        args.shards = len(names)
    else:
        names = [f"shard{i + 1}" for i in range(args.shards)]
    weights = [float(w) for w in args.weights.split(",")] if args.weights else [1.0] * args.shards
    if len(weights) != args.shards or any(w <= 0 for w in weights):
        parser.error("--weights needs one positive number per shard")
    if args.shards < 2:
        parser.error("Use at least two shards")
    if len(set(names)) != len(names) or not all(
        name.replace("_", "").replace("-", "").isalnum() for name in names
    ):
        parser.error("Shard names must be unique and use letters, numbers, - or _")

    source = args.config.resolve()
    config = load_config(source)
    dataset = config["dataset"]
    overrides = {}
    if args.camera:
        overrides["camera"] = args.camera
        if args.camera == "hololens":
            overrides["resolution"] = "360p"
    if args.split:
        overrides["split"] = args.split
    max_recordings = parse_max(args.max_recordings)
    if max_recordings != "keep":
        overrides["max_recordings"] = max_recordings
    dataset.update(overrides)

    manifest, conditions = manifest_for(config)
    plan = plan_pairs(manifest, conditions)
    costs = {
        row["recording_id"]: len(plan.get(row["recording_id"], []))
        for row in manifest["recordings"]
    }
    if len(costs) < args.shards:
        parser.error(f"Only {len(costs)} recordings selected; cannot make {args.shards} shards")
    shards, totals = assign(costs, weights)

    # Self-check: each shard config must rebuild exactly its slice of the full manifest.
    full_samples = {sample["id"]: sample for sample in manifest["samples"]}
    rebuilt = set()
    for ids in shards:
        shard_config = copy.deepcopy(config)
        shard_config["dataset"].update(recording_ids=ids, max_recordings=None)
        shard_manifest, _ = manifest_for(shard_config)
        got = [row["recording_id"] for row in shard_manifest["recordings"]]
        if sorted(got) != ids:
            raise SystemExit(f"Shard selection mismatch: expected {ids}, rebuilt {sorted(got)}")
        for sample in shard_manifest["samples"]:
            if full_samples.get(sample["id"]) != sample:
                raise SystemExit(
                    f"Shard question {sample['id']} differs from the single-run question"
                )
            rebuilt.add(sample["id"])
    if rebuilt != set(full_samples):
        raise SystemExit("Shards do not reproduce the full question set")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    experiment = config["experiment"]["name"]
    extends = Path(os.path.relpath(source, args.out_dir.resolve())).as_posix()
    base_cache = load_config(source)["dataset"]["cache"]
    by_id = {row["recording_id"]: row for row in manifest["recordings"]}
    summary = []
    for name, ids, total, weight in zip(names, shards, totals, weights, strict=True):
        shard = {
            "extends": extends,
            "dataset": {
                **{key: value for key, value in overrides.items() if key != "max_recordings"},
                "recording_ids": ids,
                "max_recordings": None,
                # A separate cache per shard: runs sharing one cache serialize on its lock.
                "cache": f"{base_cache.rstrip('/')}_{name}",
            },
        }
        path = args.out_dir / f"{experiment}_{name}.yaml"
        header = (
            f"# Shard '{name}' of {experiment} ({len(ids)} recordings, {total} predictions).\n"
            "# Generated by scripts/split_shards.py. Run it with --config only: no --device,\n"
            "# --split, --max-recordings or --recording-ids overrides.\n"
        )
        path.write_text(header + yaml.safe_dump(shard, sort_keys=False), encoding="utf-8")
        hours = sum(by_id[i]["duration"] for i in ids) / 3600
        summary.append(
            {
                "name": name,
                "config": path.as_posix(),
                "weight": weight,
                "recordings": ids,
                "planned_predictions": total,
                "video_hours": round(hours, 2),
                "recording_types": {
                    kind: sum(by_id[i]["recording_type"] == kind for i in ids)
                    for kind in ("correct", "erroneous")
                },
            }
        )

    plan_path = args.out_dir / f"{experiment}_plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "source_config": source.as_posix(),
                "experiment": experiment,
                "dataset_overrides": overrides,
                "recording_ids": sorted(costs),
                # The single-run order; merging restores it so bootstrap draws match exactly.
                "recording_order": [row["recording_id"] for row in manifest["recordings"]],
                "sample_count": len(full_samples),
                "planned_predictions": sum(totals),
                "conditions": len(conditions),
                "missing_requested_stream": manifest["missing_requested_stream"],
                "shards": summary,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        f"{experiment}: {len(costs)} recordings, {len(full_samples)} questions, "
        f"{len(conditions)} conditions, {sum(totals)} predictions"
    )
    if manifest["missing_requested_stream"]:
        print(
            f"  {len(manifest['missing_requested_stream'])} recordings in this selection lack the "
            f"{dataset['camera']} stream and were skipped"
        )
    for row in summary:
        print(
            f"  {row['name']:>10}: {len(row['recordings']):3d} recordings, "
            f"{row['planned_predictions']:6d} predictions, {row['video_hours']:5.1f} h video "
            f"-> {row['config']}"
        )
    print(f"Plan written to {plan_path}")
    print("Each person runs (pick the GPU with CUDA_VISIBLE_DEVICES, never --device):")
    for row in summary:
        command = f"python scripts/run_experiment.py --config {row['config']}"
        print(f"  [{row['name']}] CUDA_VISIBLE_DEVICES=<gpu> {command}")
    print(
        "Then: python scripts/merge_shards.py RUN_DIR_1 RUN_DIR_2 "
        f"--plan {plan_path.as_posix()} --out outputs/{experiment}/merged"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
