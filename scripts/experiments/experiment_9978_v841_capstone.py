"""REQ-REPORT-9978-PROFILE: expose CPU reconciliation without model inference."""

import time

RUNNER_ENTRY_MONOTONIC = time.monotonic()
print("[exp9978] phase=runner_entry", flush=True)

from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "python")]
from carnot.reporting.v841_capstone import main

MODEL_SPECS: list[dict[str, str]] = []

if __name__ == "__main__":
    raise SystemExit(main(runner_start=RUNNER_ENTRY_MONOTONIC))
