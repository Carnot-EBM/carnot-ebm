#!/usr/bin/env python3
"""REQ-V848-AI2SCIENCE-LOGITS-B-5: initialize clocks before importing native/validation modules."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

ENTRY_CLOCK = (time.monotonic(), datetime.now(UTC).isoformat())
ENTRY_PHASE_TIMINGS_S = {"launch": 0.0}
print(f"[exp10067] phase=startup timestamp={ENTRY_CLOCK[1]}", flush=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.ai2science_logits_b_10067 import main

if __name__ == "__main__":
    raise SystemExit(main(entry_clock=ENTRY_CLOCK, entry_phase_timings=ENTRY_PHASE_TIMINGS_S))
