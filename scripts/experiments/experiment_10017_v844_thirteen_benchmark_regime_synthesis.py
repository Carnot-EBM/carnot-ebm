#!/usr/bin/env python3
"""REQ-REPORT-10017-5: start the task clock at direct runner entry, before imports."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

STARTED_NS = time.monotonic_ns()
STARTED_AT = datetime.now(UTC).isoformat()
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.thirteen_benchmark_regime_synthesis_10017 import main

if __name__ == "__main__":
    raise SystemExit(main(started_ns=STARTED_NS, started_at=STARTED_AT))
