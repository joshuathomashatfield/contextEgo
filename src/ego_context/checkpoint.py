"""Durable append-only predictions and atomic run metadata."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .dataset import read_json


def atomic_text(path: Path, content: str):
    temp = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, newline="\n", delete=False
        ) as handle:
            temp = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        temp.replace(path)
        if os.name == "posix":
            descriptor = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def atomic_json(path: Path, value):
    atomic_text(
        path,
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )


def json_line(row):
    return json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"


def append(path: Path, row):
    with path.open("ab") as handle:
        handle.write(json_line(row).encode())
        handle.flush()
        os.fsync(handle.fileno())


def key(row):
    return row["sample_id"], row["condition_id"]


def read_predictions(path: Path, *, repair=False):
    if not path.is_file():
        return {}
    rows = {}
    with path.open("r+b" if repair else "rb") as handle:
        offset = 0
        for line in handle:
            # The newline is the record commit marker. A torn record is only legal at EOF.
            if not line.endswith(b"\n"):
                if repair:
                    handle.truncate(offset)
                    handle.flush()
                    os.fsync(handle.fileno())
                break
            row = json.loads(line)
            row_key = key(row)
            if row_key in rows:
                raise ValueError(f"Duplicate prediction key {row_key} in {path}")
            rows[row_key] = row
            offset += len(line)
    return rows


def rebuild_failures(path, rows):
    atomic_text(path, "".join(json_line(row) for row in rows if row["status"] != "success"))


def save_checkpoint(run_dir, phase, completed):
    atomic_json(run_dir / "checkpoint.json", {"phase": phase, "completed_pairs": completed})


def load_locked_inputs(run_dir, config):
    from .config import digest

    manifest = read_json(run_dir / "dataset_manifest.json")
    model_conditions = read_json(run_dir / "conditions.json")
    metadata = read_json(run_dir / "run_metadata.json")
    actual = digest([config, manifest, model_conditions])
    if actual != metadata["inputs_sha256"]:
        raise ValueError("Saved config, manifest or conditions changed. Start a new run.")
    return manifest, model_conditions, metadata
