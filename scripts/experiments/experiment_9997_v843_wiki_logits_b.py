#!/usr/bin/env python3
"""REQ-WIKI-9997-5: initialize clocks before importing native/validation modules."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

ENTRY_CLOCK = (time.monotonic(), datetime.now(UTC).isoformat())
print("[exp9997] startup runner-entry monotonic clock initialized", flush=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.wiki_logits_b_9997 import main

if __name__ == "__main__":
    raise SystemExit(main(entry_clock=ENTRY_CLOCK))
