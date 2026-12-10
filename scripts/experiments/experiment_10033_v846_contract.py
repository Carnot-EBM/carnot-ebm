#!/usr/bin/env python3
"""REQ-REPORT-10033-GATES: bootstrap imports for replay outside the checkout."""

from datetime import datetime, UTC
import time

ENTRY_CLOCK = (time.monotonic(), datetime.now(UTC).isoformat())
print("[exp10033] phase=runner_entry", flush=True)

from pathlib import Path
import sys

MODEL_SPECS: list[dict[str, str]] = []
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

if __name__ == "__main__":
    from carnot.reporting.v846_contract import main

    raise SystemExit(main(entry_clock=ENTRY_CLOCK))
