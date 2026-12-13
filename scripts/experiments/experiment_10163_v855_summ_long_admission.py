#!/usr/bin/env python3
"""REQ-V855-SUMMLONG-ADMIT-5: Start clocks before imports to report the full task duration."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

BEGAN = time.monotonic()
STARTED_AT = datetime.now(UTC).isoformat()
PHASE_TIMINGS_S: dict[str, object] = {}
print(f"[exp10163] phase=runner_entry utc={STARTED_AT}", flush=True)
MODEL_SPECS: list[dict[str, str]] = []
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

if __name__ == "__main__":
    from carnot.reporting.summ_long_admission_10163 import clock_state, main

    CLOCK = clock_state(BEGAN, STARTED_AT)
    CLOCK["phases"] = PHASE_TIMINGS_S
    raise SystemExit(main(clock=CLOCK))
