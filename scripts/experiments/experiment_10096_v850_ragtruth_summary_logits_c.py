#!/usr/bin/env python3
"""REQ-V850-SUMM-SHARD-C-6: Start clocks before imports so load time stays visible."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

STARTED, UTC_ORIGIN = time.monotonic(), datetime.now(UTC).isoformat()
PHASE_TIMINGS = dict(measurement=0.0, owned_gates=0.0, artifact_gates=0.0, health_run=0.0)
print(f"[exp10096] phase=startup utc={UTC_ORIGIN}", flush=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.ragtruth_summary_logits_c_10096 import main

if __name__ == "__main__":
    raise SystemExit(main(started=STARTED, utc_origin=UTC_ORIGIN, phase_timings=PHASE_TIMINGS))
