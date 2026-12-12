#!/usr/bin/env python3
"""REQ-V854-CONTRACT-4: start clocks before imports and support cold replay."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

ENTRY_CLOCK = (time.monotonic(), datetime.now(UTC).isoformat())
PHASE_TIMINGS_S: dict[str, float] = dict.fromkeys(
    ("launch", "input_load", "owned_gates", "artifact_gates", "health_run", "publication"), 0.0
)
print(f"[exp10143] phase=runner_entry utc={ENTRY_CLOCK[1]}", flush=True)
MODEL_SPECS: list[dict[str, str]] = []
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

if __name__ == "__main__":
    from carnot.reporting.v854_contract import main

    raise SystemExit(main(entry_clock=ENTRY_CLOCK, phase_timings=PHASE_TIMINGS_S))
