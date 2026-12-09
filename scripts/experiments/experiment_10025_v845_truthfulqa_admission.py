#!/usr/bin/env python3
"""REQ-REPORT-10025-PUBLICATION: establish phase clocks at runner entry."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

BEGAN = time.monotonic()
STARTED_AT = datetime.now(UTC).isoformat()
print("[exp10025] startup runner_entry", flush=True)
MODEL_SPECS: list[dict[str, str]] = []
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

if __name__ == "__main__":
    from carnot.reporting.truthfulqa_admission_10025 import clock_state, main

    raise SystemExit(main(clock=clock_state(BEGAN, STARTED_AT)))
