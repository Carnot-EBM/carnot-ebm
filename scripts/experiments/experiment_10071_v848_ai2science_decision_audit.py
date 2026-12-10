#!/usr/bin/env python3
"""REQ-V848-AI2SCIENCE-AUDIT-6: start clocks before numerical imports."""

from datetime import UTC, datetime
import os
from pathlib import Path
import sys
import time

STARTED = time.monotonic()
UTC_ORIGIN = datetime.now(UTC).isoformat()
PHASE_TIMINGS_S: dict[str, object] = {}
print(f"[exp10071] phase=runner_entry timestamp={UTC_ORIGIN}", flush=True)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.ai2science_decision_audit_10071 import main

if __name__ == "__main__":
    raise SystemExit(main(started=STARTED, utc_origin=UTC_ORIGIN, phase_timings_s=PHASE_TIMINGS_S))
