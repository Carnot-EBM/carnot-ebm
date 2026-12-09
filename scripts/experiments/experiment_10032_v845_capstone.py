"""REQ-REPORT-10032-PROFILE: reconcile V845 without loading model weights."""

import time

RUNNER_ENTRY_MONOTONIC = time.monotonic()
RUNNER_ENTRY_WALL = time.time()
print("[exp10032] phase=runner_entry", flush=True)

from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "python")]
from carnot.reporting.v845_capstone import main

MODEL_SPECS: list[dict[str, str]] = []

if __name__ == "__main__":
    raise SystemExit(main(runner_start=RUNNER_ENTRY_MONOTONIC, runner_wall_start=RUNNER_ENTRY_WALL))
