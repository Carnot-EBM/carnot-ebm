#!/usr/bin/env python3
"""REQ-REPORT-10036-5: initialize clocks before importing native/validation modules."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

ENTRY_CLOCK = (time.monotonic(), datetime.now(UTC).isoformat())
print("[exp10036] startup runner-entry monotonic clock initialized", flush=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.codeagent_logits_a_10036 import main

if __name__ == "__main__":
    raise SystemExit(main(entry_clock=ENTRY_CLOCK))
