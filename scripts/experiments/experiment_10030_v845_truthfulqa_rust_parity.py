#!/usr/bin/env python3
"""REQ-RUST-10030-PROVENANCE: start the task clock before dependencies."""

from datetime import UTC, datetime
from pathlib import Path
import os
import sys
import time

BEGAN, STARTED_AT = time.monotonic(), datetime.now(UTC).isoformat()
print("[exp10030] runner_entry", flush=True)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.truthfulqa_rust_parity_10030 import clock_state, main

if __name__ == "__main__":
    raise SystemExit(main(clock=clock_state(BEGAN, STARTED_AT)))
