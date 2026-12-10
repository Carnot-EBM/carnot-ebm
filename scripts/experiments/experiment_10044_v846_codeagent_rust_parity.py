#!/usr/bin/env python3
"""REQ-RUST-10044-PROVENANCE: start the task clock before dependencies."""

from datetime import UTC, datetime
from pathlib import Path
import os
import sys
import time

BEGAN, STARTED_AT = time.monotonic(), datetime.now(UTC).isoformat()
print("[exp10044] runner_entry", flush=True)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.codeagent_rust_parity_10044 import clock_state, main

if __name__ == "__main__":
    raise SystemExit(main(clock=clock_state(BEGAN, STARTED_AT)))
