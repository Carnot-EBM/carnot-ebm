"""REQ-V847-CAPSTONE-6: reconcile V847 without loading model weights."""

import time
from datetime import UTC, datetime

RUNNER_ENTRY_MONOTONIC = time.monotonic()
RUNNER_ENTRY_WALL = time.time()
PHASE_TIMINGS_S = dict.fromkeys(
    (
        "launch",
        "input_load",
        "compute",
        "owned_gates",
        "cold_replay",
        "artifact_gates",
        "health_run",
        "publication",
    ),
    0.0,
)
print(f"{datetime.now(UTC).isoformat()} [exp10060] phase=runner_entry", flush=True)

from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "python")]
from carnot.reporting.v847_capstone import main

MODEL_SPECS: list[dict[str, str]] = []

if __name__ == "__main__":
    raise SystemExit(
        main(
            runner_start=RUNNER_ENTRY_MONOTONIC,
            runner_wall_start=RUNNER_ENTRY_WALL,
            runner_timings=PHASE_TIMINGS_S,
        )
    )
