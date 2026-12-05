"""Combine shard run directories into one run and analyze it once.

Shards must split the same experiment by recording (see split_shards.py). The merge
checks that prompts, settings, annotations and model revisions agree, maps condition IDs
that differ only by device or download flags, joins the predictions, and then runs the
repository's own analysis, so bootstrap intervals and paired comparisons use every
recording together.

    python scripts/merge_shards.py outputs/EXP/run_A outputs/EXP/run_B \
        --plan configs/shards/EXP_plan.json --out outputs/EXP/merged
"""

import argparse
import copy
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ego_context.checkpoint import (
    atomic_json,
    atomic_text,
    json_line,
    load_locked_inputs,
    read_predictions,
    rebuild_failures,
    save_checkpoint,
)
from ego_context.config import digest
from ego_context.dataset import manifest_protocol, read_json
from ego_context.reporting import analyze
from ego_context.runner import plan_pairs

# Model settings that change where or whether weights load, never what the model outputs.
RUNTIME_MODEL_KEYS = {"device", "allow_download", "min_free_disk_gb", "cache_dir"}
# Recorded runtime facts that may differ between machines.
RUNTIME_METADATA_KEYS = {"device", "gpu", "cuda", "load_ms"}
# Dataset settings that only choose recordings or storage for a shard.
SHARD_DATASET_KEYS = {
    "recording_ids",
    "max_recordings",
    "cache",
    "cache_max_gb",
    "min_free_disk_gb",
    "estimate_mbps",
    "delete_after_processing",
    "download_attempts",
    "local_video_root",
    "annotations",
    "links",
}


class MergeError(ValueError):
    pass


def without(mapping, keys):
    return {key: value for key, value in mapping.items() if key not in keys}


def condition_key(condition):
    stripped = without(condition, {"id"})
    stripped["model_config"] = without(condition["model_config"], RUNTIME_MODEL_KEYS)
    return digest(stripped)


def comparable_config(config):
    return {
        "experiment": without(config["experiment"], {"name"}),
        "dataset": without(config["dataset"], SHARD_DATASET_KEYS),
        "models": [without(model, RUNTIME_MODEL_KEYS) for model in config["models"]],
        "sampling": config["sampling"],
        # prompt_dir is an absolute path that differs per machine; prompts.json is compared.
        "evaluation": without(config["evaluation"], {"prompt_dir"}),
    }


def load_run(path):
    path = path.resolve()
    if not (path / "config.yaml").is_file():
        raise MergeError(f"{path} is not a run directory (no config.yaml)")
    config = yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8"))
    manifest, conditions, metadata = load_locked_inputs(path, config)
    rows = read_predictions(path / "predictions.jsonl")
    planned = {
        (sample["id"], condition["id"])
        for pairs in plan_pairs(manifest, conditions).values()
        for sample, condition in pairs
    }
    if not rows.keys() <= planned:
        raise MergeError(f"{path}: prediction log contains rows outside its saved plan")
    checkpoint = path / "checkpoint.json"
    return {
        "path": path,
        "config": config,
        "manifest": manifest,
        "conditions": conditions,
        "metadata": metadata,
        "prompts": read_json(path / "prompts.json"),
        "rows": rows,
        "planned": planned,
        "phase": read_json(checkpoint)["phase"] if checkpoint.is_file() else "unknown",
    }


def check_compatible(runs):
    """Return per-run maps from each shard's condition IDs to the first shard's IDs."""
    first = runs[0]
    reference = {condition_key(c): c["id"] for c in first["conditions"]}
    id_maps, warnings = [], []
    for run in runs:
        name = run["path"].name
        if run["manifest"]["synthetic"] != first["manifest"]["synthetic"]:
            raise MergeError(f"{name}: mixes synthetic and real data")
        if run["prompts"] != first["prompts"]:
            raise MergeError(f"{name}: prompts differ from {first['path'].name}")
        mine, theirs = comparable_config(run["config"]), comparable_config(first["config"])
        for section in mine:
            if mine[section] != theirs[section]:
                raise MergeError(
                    f"{name}: '{section}' settings differ from {first['path'].name}. "
                    "Shards must come from the same preset and split_shards.py output."
                )
        if run["manifest"]["sources"] != first["manifest"]["sources"]:
            raise MergeError(f"{name}: annotation or download-index files differ (SHA-256)")
        mapping = {}
        for condition in run["conditions"]:
            target = reference.get(condition_key(condition))
            if target is None:
                raise MergeError(f"{name}: condition {condition['id']} has no counterpart")
            mapping[condition["id"]] = target
        if len(mapping) != len(reference):
            raise MergeError(f"{name}: runs a different set of conditions")
        if any(source != target for source, target in mapping.items()):
            warnings.append(
                f"{name}: condition IDs differ only by device/download settings; remapped"
            )
        id_maps.append(mapping)
        for alias, model in run["metadata"]["models"].items():
            ref = first["metadata"]["models"].get(alias)
            if ref is None:
                continue
            if without(model, RUNTIME_METADATA_KEYS) != without(ref, RUNTIME_METADATA_KEYS):
                raise MergeError(
                    f"{name}: model {alias} differs ({model.get('revision')} vs "
                    f"{ref.get('revision')}). Pin models[].revision to one commit hash."
                )
            if (model.get("gpu"), model.get("cuda")) != (ref.get("gpu"), ref.get("cuda")):
                warnings.append(
                    f"{name}: ran {alias} on {model.get('gpu')} (CUDA {model.get('cuda')}) vs "
                    f"{ref.get('gpu')} (CUDA {ref.get('cuda')}). Accuracy merges fine; latency "
                    "and GPU-memory columns now mix hardware."
                )
        if run["metadata"].get("git_commit") != first["metadata"].get("git_commit"):
            warnings.append(f"{name}: produced by a different git commit of the code")
        if run["metadata"].get("git_dirty"):
            warnings.append(f"{name}: produced from a checkout with uncommitted changes")
    seen = {}
    for run in runs:
        for row in run["manifest"]["recordings"]:
            other = seen.setdefault(row["recording_id"], run["path"])
            if other != run["path"]:
                raise MergeError(
                    f"Recording {row['recording_id']} is in both {other} and {run['path']}. "
                    "Merge shards that split recordings, not conditions."
                )
    return id_maps, warnings


def merge(run_dirs, out, plan=None, allow_incomplete=False):
    runs = [load_run(Path(path)) for path in run_dirs]
    if len(runs) < 2:
        raise MergeError("Give at least two shard run directories")
    if len({run["path"] for run in runs}) != len(runs):
        raise MergeError("The same run directory was given twice")
    id_maps, warnings = check_compatible(runs)

    problems = []
    for run in runs:
        done, planned = len(run["rows"]), len(run["planned"])
        if done < planned or run["phase"] != "complete":
            problems.append(
                f"{run['path'].name}: {done}/{planned} predictions, phase {run['phase']}. "
                f"Finish it with: python scripts/run_experiment.py --resume {run['path']}"
            )
    recording_ids = sorted(r["recording_id"] for run in runs for r in run["manifest"]["recordings"])
    order = None
    if plan is not None:
        plan_data = read_json(Path(plan))
        expected = sorted(plan_data["recording_ids"])
        if recording_ids == expected:
            order = {rid: i for i, rid in enumerate(plan_data.get("recording_order", expected))}
        if recording_ids != expected:
            missing = sorted(set(expected) - set(recording_ids))
            extra = sorted(set(recording_ids) - set(expected))
            problems.append(f"Recordings differ from the plan: missing {missing}, extra {extra}")
        for field, actual in (
            ("conditions", len(runs[0]["conditions"])),
            ("sample_count", sum(len(run["manifest"]["samples"]) for run in runs)),
            ("planned_predictions", sum(len(run["planned"]) for run in runs)),
        ):
            if field in plan_data and actual != plan_data[field]:
                problems.append(f"Plan {field}: expected {plan_data[field]}, found {actual}")
    if problems and not allow_incomplete:
        raise MergeError(
            "\n".join(problems) + "\nUse --allow-incomplete to merge anyway; missing "
            "predictions then count as wrong (accuracy) or zero (tIoU)."
        )
    warnings += problems

    first = runs[0]
    config = copy.deepcopy(first["config"])
    config["dataset"].update(recording_ids=recording_ids, max_recordings=None)
    excluded = Counter()
    for run in runs:
        excluded.update(run["manifest"]["excluded"])
    recordings = [row for run in runs for row in run["manifest"]["recordings"]]
    samples = [sample for run in runs for sample in run["manifest"]["samples"]]
    if order is not None:
        # Restore the single-run recording order (sorted() is stable within a recording).
        recordings.sort(key=lambda row: order[row["recording_id"]])
        samples.sort(key=lambda sample: order[sample["recording_id"]])
    manifest = {
        **first["manifest"],
        "recordings": recordings,
        "samples": samples,
        "excluded": dict(excluded),
        "missing_requested_stream": sorted(
            {rid for run in runs for rid in run["manifest"]["missing_requested_stream"]}
        ),
    }
    manifest["protocol_sha256"] = manifest_protocol(config, first["prompts"])
    conditions = first["conditions"]
    rows = []
    for run, mapping in zip(runs, id_maps, strict=True):
        for row in run["rows"].values():
            rows.append({**row, "condition_id": mapping[row["condition_id"]]})
    keys = Counter((row["sample_id"], row["condition_id"]) for row in rows)
    if any(count > 1 for count in keys.values()):
        raise MergeError("Duplicate predictions after merging")

    metadata = copy.deepcopy(first["metadata"])
    metadata["inputs_sha256"] = digest([config, manifest, conditions])
    metadata["merged_from"] = [
        {
            "run_dir": str(run["path"]),
            "recordings": len(run["manifest"]["recordings"]),
            "predictions": len(run["rows"]),
            "planned": len(run["planned"]),
            "git_commit": run["metadata"].get("git_commit"),
            "models": run["metadata"]["models"],
        }
        for run in runs
    ]

    out = Path(out).resolve()
    if out.exists():
        raise MergeError(f"{out} already exists; choose a new --out")
    out.mkdir(parents=True)
    atomic_text(out / "config.yaml", yaml.safe_dump(config, sort_keys=True))
    atomic_json(out / "dataset_manifest.json", manifest)
    atomic_json(out / "conditions.json", conditions)
    atomic_json(out / "prompts.json", first["prompts"])
    atomic_json(out / "run_metadata.json", metadata)
    atomic_text(out / "predictions.jsonl", "".join(json_line(row) for row in rows))
    rebuild_failures(out / "failures.jsonl", rows)
    save_checkpoint(out, "complete" if not problems else "merged_incomplete", len(rows))
    summary = analyze(out)
    return out, summary, warnings, len(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dirs", nargs="+", type=Path, help="Finished shard run directories")
    parser.add_argument("--out", type=Path, required=True, help="New merged run directory")
    parser.add_argument("--plan", type=Path, help="*_plan.json written by split_shards.py")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--quiet", action="store_true", help="Skip per-condition output")
    args = parser.parse_args(argv)
    try:
        out, summary, warnings, count = merge(
            args.run_dirs, args.out, args.plan, args.allow_incomplete
        )
    except (ValueError, OSError, KeyError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    for warning in warnings:
        print(f"Warning: {warning}")
    print(f"Merged {count} predictions from {len(args.run_dirs)} shards into {out}")
    if not args.quiet:
        for row in summary:
            metric = row.get("accuracy_mean", row.get("tiou_mean"))
            label = "acc" if "accuracy_mean" in row else "tIoU"
            value = "n/a" if metric is None else f"{metric:.3f}"
            print(f"  {row['id']:<48} {row['task']:<22} n={row['samples']:<6} {label}={value}")
    print(f"See {out / 'report.md'} and {out / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
