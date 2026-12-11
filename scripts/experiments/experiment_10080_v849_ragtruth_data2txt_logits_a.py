#!/usr/bin/env python3
"""REQ-V849-RAG-SHARDA-6: start the task clock before importing runtime helpers."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

STARTED, UTC_ORIGIN = time.monotonic(), datetime.now(UTC).isoformat()
print(f"[exp10080] phase=startup utc={UTC_ORIGIN}", flush=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.ragtruth_data2txt_logits_a_10080 import main

if __name__ == "__main__":
    raise SystemExit(main(started=STARTED, utc_origin=UTC_ORIGIN))
