"""Prepare VLM manifests; keep the legacy PCW arguments working."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if __name__ == "__main__":
    if "--input" in sys.argv or any(value.startswith("--input=") for value in sys.argv[1:]):
        from pcw.cli import main
    else:
        from ego_context.cli import main

    raise SystemExit(main(["prepare", *sys.argv[1:]]))
