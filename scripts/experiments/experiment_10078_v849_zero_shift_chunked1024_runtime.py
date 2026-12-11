#!/usr/bin/env python3
"""REQ-V849-C2-RUNTIME-6: Start the task clock before numerical imports."""

from datetime import UTC, datetime
import os
from pathlib import Path
import sys
import time

STARTED = time.monotonic()
UTC_ORIGIN = datetime.now(UTC).isoformat()
print(f"[exp10078] phase=runner_entry utc={UTC_ORIGIN}", flush=True)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.zero_shift_chunked1024_runtime_10078 import main

if __name__ == "__main__":
    raise SystemExit(main(started=STARTED, utc_origin=UTC_ORIGIN))
