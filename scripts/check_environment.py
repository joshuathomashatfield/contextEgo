"""Run the environment command from a source checkout."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if __name__ == "__main__":
    from ego_context.cli import main

    raise SystemExit(main(["environment", *sys.argv[1:]]))
