"""Command-line workflow for local and Jetstream evaluation."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from filelock import Timeout

from .checkpoint import atomic_json
from .config import load_config, resolve_paths, validate
from .dataset import build_manifest, inspection, load_prompts, manifest_protocol, read_json
from .reporting import analyze
from .runner import create_run, execute, plan_pairs


def environment():
    data = {"python": sys.version.split()[0], "cwd": str(Path.cwd()), "roots": {}}
    for path in (Path.cwd(), Path(os.getenv("HF_HOME", "~/.cache/huggingface")).expanduser()):
        existing = next((part for part in (path, *path.parents) if part.is_dir()), Path.cwd())
        data["roots"][str(path)] = {
            "checked_path": str(existing),
            "free_bytes": shutil.disk_usage(existing).free,
        }
    try:
        import torch

        data.update(
            torch=torch.__version__,
            torch_cuda=torch.version.cuda,
            gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        )
    except ImportError:
        data["torch"] = None
    if shutil.which("nvidia-smi"):
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        data["nvidia_smi"] = result.stdout.strip() or result.stderr.strip()
    return data


def print_json(data):
    print(json.dumps(data, ensure_ascii=True, indent=2))


def prepare(args):
    config = load_config(args.config)
    selection = config["dataset"]
    for argument in ("max_recordings", "recording_ids", "recipes", "split", "recording_type"):
        value = getattr(args, argument)
        if value is not None:
            selection[argument] = value
    for model in config["models"]:
        if args.device:
            model["device"] = args.device
        if args.allow_model_download:
            model["allow_download"] = True
    resolve_paths(config)
    conditions = validate(config)
    try:
        prompts = load_prompts(config)
        if args.command == "run" and args.manifest:
            manifest = read_json(args.manifest)
            if manifest.get("protocol_sha256") != manifest_protocol(config, prompts):
                raise ValueError(
                    "Manifest and configured dataset, prompts or question settings differ"
                )
        else:
            manifest = build_manifest(config, prompts)
    except FileNotFoundError as error:
        raise ValueError(f"Input file missing at {error.filename}. See docs/dataset.md.") from error
    return config, conditions, prompts, manifest


def add_config_arguments(parser, *, required):
    parser.add_argument("--config", type=Path, required=required)
    parser.add_argument("--max-recordings", type=int)
    parser.add_argument("--recording-ids", nargs="+")
    parser.add_argument("--recipes", nargs="+")
    parser.add_argument("--split", choices=("all", "train", "val", "test"))
    parser.add_argument("--recording-type", choices=("all", "correct", "erroneous"))
    parser.add_argument("--device", help="Override model device, e.g. cuda:0")
    parser.add_argument("--allow-model-download", action="store_true")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ego-context")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("environment", help="Inspect GPU, Python and free disk space")
    inspect = commands.add_parser("inspect", help="Summarize metadata and recording selection")
    add_config_arguments(inspect, required=True)
    prepare_parser = commands.add_parser("prepare", help="Save a reproducible question manifest")
    add_config_arguments(prepare_parser, required=True)
    prepare_parser.add_argument("--manifest", type=Path, default=None)
    run = commands.add_parser("run", help="Run, preview or resume an experiment")
    add_config_arguments(run, required=False)
    run.add_argument("--resume", type=Path)
    run.add_argument("--manifest", type=Path, help="Reuse questions from a prepared manifest")
    run.add_argument("--dry-run", action="store_true")
    execution_mode = run.add_mutually_exclusive_group()
    execution_mode.add_argument(
        "--only-model", help="Evaluate one model alias while preserving the full saved run plan"
    )
    execution_mode.add_argument(
        "--rotate-model-cache", action="store_true",
        help="Run one pinned model at a time and delete its cached weights between passes",
    )
    analysis = commands.add_parser("analyze", help="Regenerate reports from persisted predictions")
    analysis.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "environment":
            print_json(environment())
            return 0
        if args.command == "analyze":
            rows = analyze(args.run_dir)
            print(f"Analyzed {len(rows)} conditions in {args.run_dir}")
            return 0
        if args.command == "run" and args.resume:
            if any(
                getattr(args, argument)
                for argument in (
                    "config",
                    "device",
                    "max_recordings",
                    "recording_ids",
                    "recipes",
                    "split",
                    "recording_type",
                    "dry_run",
                    "allow_model_download",
                    "manifest",
                )
            ):
                parser.error("--resume uses the saved config and rejects overrides")
            run_dir = args.resume.resolve()
        else:
            if not args.config:
                parser.error("supply --config or --resume")
            config, conditions, prompts, manifest = prepare(args)
            if args.command == "inspect":
                print_json(inspection(manifest))
                return 0
            if args.command == "prepare":
                path = args.manifest or (
                    Path(config["outputs"]["root"])
                    / f"{config['experiment']['name']}_manifest.json"
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    raise FileExistsError(f"Manifest already exists: {path}")
                atomic_json(path, manifest)
                print(f"Wrote {len(manifest['samples'])} samples to {path}")
                return 0
            selected_conditions = (
                [item for item in conditions if item["model"] == args.only_model]
                if args.only_model is not None
                else conditions
            )
            if not selected_conditions:
                raise ValueError(f"Model {args.only_model!r} has no conditions in the configured run")
            pairs = plan_pairs(manifest, selected_conditions)
            if args.dry_run:
                counts = {condition["id"]: 0 for condition in selected_conditions}
                for group in pairs.values():
                    for _, condition in group:
                        counts[condition["id"]] += 1
                batch_size = config["evaluation"]["batch_size"]
                batches = 0
                for group in pairs.values():
                    per_recording = {}
                    for _, condition in group:
                        per_recording[condition["id"]] = per_recording.get(condition["id"], 0) + 1
                    batches += sum(
                        (count + batch_size - 1) // batch_size for count in per_recording.values()
                    )
                print_json(
                    {
                        **inspection(manifest),
                        "estimated_inference_batches": batches,
                        "planned_predictions": sum(counts.values()),
                        "conditions": [
                            {**condition, "samples": counts[condition["id"]]}
                            for condition in selected_conditions
                        ],
                    }
                )
                return 0
            if not any(pairs.values()):
                raise ValueError("The selection produced no eligible evaluation samples")
            run_dir = create_run(config, manifest, conditions, prompts)
        print(f"Run directory {run_dir}", flush=True)
        completed, planned = execute(
            run_dir, only_model=args.only_model, rotate_model_cache=args.rotate_model_cache
        )
        if completed < planned:
            print(
                f"Model pass complete for {args.only_model}. "
                f"Saved {completed:,}/{planned:,} predictions in the full run. "
                "Use --resume with the next model alias."
            )
            return 0
        rows = analyze(run_dir)
        failures = sum(row["samples"] - row["valid"] for row in rows)
        print(
            f"Saved {sum(row['samples'] for row in rows)} predictions across {len(rows)} conditions "
            f"with {failures} invalid or failed responses. See {run_dir / 'report.md'}"
        )
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Use --resume with the saved run directory.", file=sys.stderr)
        return 130
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, ImportError, Timeout) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
