#!/usr/bin/env python3
"""REQ-ACL-9989-4: start clocks before importing numerical audit dependencies."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

STARTED_NS = time.monotonic_ns()
STARTED_AT = datetime.now(UTC).isoformat()
print("[exp9989] startup runner-entry monotonic clocks initialized", flush=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.acl_decision_audit_9989 import main

if __name__ == "__main__":
    raise SystemExit(main(started_ns=STARTED_NS, started_at=STARTED_AT))
