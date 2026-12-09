#!/usr/bin/env python3
"""REQ-REPORT-10029-CLOCK: capture real entry time before numerical imports."""

from datetime import UTC, datetime
import os
from pathlib import Path
import sys
import time

STARTED = time.monotonic()
UTC_ORIGIN = datetime.now(UTC).isoformat()
print("[exp10029] runner_entry before numerical imports", flush=True)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.truthfulqa_complete_cost_and_pad_shift_10029 import main

if __name__ == "__main__":
    raise SystemExit(main(started=STARTED, utc_origin=UTC_ORIGIN))
