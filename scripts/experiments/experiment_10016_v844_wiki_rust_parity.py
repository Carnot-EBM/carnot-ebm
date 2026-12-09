#!/usr/bin/env python3
"""REQ-REPORT-10016-PROVENANCE: start the task clock before dependencies."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

BEGAN, STARTED_AT = time.monotonic(), datetime.now(UTC).isoformat()
print("[exp10016] runner_entry", flush=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.wiki_rust_parity_10016 import clock_state, main

if __name__ == "__main__":
    raise SystemExit(main(clock=clock_state(BEGAN, STARTED_AT)))
