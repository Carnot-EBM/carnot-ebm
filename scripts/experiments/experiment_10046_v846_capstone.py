"""REQ-REPORT-10046-PROFILE: reconcile V846 without loading model weights."""

import time

RUNNER_ENTRY_MONOTONIC = time.monotonic()
RUNNER_ENTRY_WALL = time.time()
print("[exp10046] phase=runner_entry", flush=True)

from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "python")]
from carnot.reporting.v846_capstone import main

MODEL_SPECS: list[dict[str, str]] = []

if __name__ == "__main__":
    raise SystemExit(main(runner_start=RUNNER_ENTRY_MONOTONIC, runner_wall_start=RUNNER_ENTRY_WALL))
