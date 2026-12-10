#!/usr/bin/env python3
"""REQ-V848-AI2SCIENCE-STATIC-6: start the clock before scientific imports."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

BEGAN = time.monotonic()
STARTED_AT = datetime.now(UTC).isoformat()
print(f"[exp10069] phase=runner_entry timestamp={STARTED_AT}", flush=True)
MODEL_SPECS: list[dict[str, str]] = []
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

if __name__ == "__main__":
    from carnot.reporting.ai2science_admission_10068 import clock_state
    from carnot.reporting.ai2science_prospective_energy_10069 import main

    raise SystemExit(main(clock=clock_state(BEGAN, STARTED_AT)))
