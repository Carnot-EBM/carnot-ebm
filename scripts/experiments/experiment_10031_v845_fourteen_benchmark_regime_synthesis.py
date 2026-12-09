#!/usr/bin/env python3
"""REQ-REPORT-10031-4: own the execution clock before importing reporting code."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

STARTED_NS = time.monotonic_ns()
STARTED_AT = datetime.now(UTC).isoformat()
print("[exp10031] runner entry before reporting import", flush=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.fourteen_benchmark_regime_synthesis_10031 import main

if __name__ == "__main__":
    raise SystemExit(main(started_ns=STARTED_NS, started_at=STARTED_AT))
