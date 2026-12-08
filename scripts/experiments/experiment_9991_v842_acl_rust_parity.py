#!/usr/bin/env python3
"""REQ-ACLRUST-9991-PROVENANCE: start the task clock before loading dependencies."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

BEGAN, STARTED_AT = time.monotonic(), datetime.now(UTC).isoformat()
print("[exp9991] runner_entry", flush=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.acl_rust_parity_9991 import clock_state, main

if __name__ == "__main__":
    raise SystemExit(main(clock=clock_state(BEGAN, STARTED_AT)))
