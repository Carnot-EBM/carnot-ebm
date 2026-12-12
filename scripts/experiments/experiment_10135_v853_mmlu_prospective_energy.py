#!/usr/bin/env python3
"""REQ-V853-MMLU-STAT-6: start phase clocks before loading dependencies."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

BEGAN = time.monotonic()
STARTED_AT = datetime.now(UTC).isoformat()
PHASE_TIMINGS_S: dict[str, object] = {}
print(f"[exp10135] phase=runner_entry timestamp={STARTED_AT}", flush=True)
MODEL_SPECS: list[dict[str, str]] = []
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

if __name__ == "__main__":
    from carnot.reporting.mmlu_admission_10134 import clock_state
    from carnot.reporting.mmlu_prospective_energy_10135 import main

    CLOCK = clock_state(BEGAN, STARTED_AT)
    CLOCK["phases"] = PHASE_TIMINGS_S
    raise SystemExit(main(clock=CLOCK))
