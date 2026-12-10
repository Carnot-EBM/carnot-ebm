#!/usr/bin/env python3
"""REQ-REPORT-10042-ARTIFACT: start timing before numerical dependency imports."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

STARTED_NS = time.monotonic_ns()
STARTED_AT = datetime.now(UTC).isoformat()
print("[exp10042] startup runner-entry monotonic clocks initialized", flush=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.codeagent_decision_audit_10042 import main

if __name__ == "__main__":
    raise SystemExit(main(started_ns=STARTED_NS, started_at=STARTED_AT))
