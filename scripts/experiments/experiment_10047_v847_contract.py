#!/usr/bin/env python3
"""REQ-V847-CONTRACT-3: bootstrap imports for replay outside the checkout."""

from datetime import datetime, UTC
import time

ENTRY_CLOCK = (time.monotonic(), datetime.now(UTC).isoformat())
PHASE_TIMINGS_S: dict[str, float] = {}
print(f"[exp10047] phase=runner_entry utc={ENTRY_CLOCK[1]}", flush=True)

from pathlib import Path
import sys

MODEL_SPECS: list[dict[str, str]] = []
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

if __name__ == "__main__":
    from carnot.reporting.v847_contract import main

    raise SystemExit(main(entry_clock=ENTRY_CLOCK))
