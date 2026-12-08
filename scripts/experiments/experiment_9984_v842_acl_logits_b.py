#!/usr/bin/env python3
"""REQ-ACL-9984-5: start the task clock before importing the collector."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

ENTRY = time.monotonic()
STARTED_AT = datetime.now(UTC).isoformat()
print("[exp9984] startup monotonic runner-entry clock initialized", flush=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.acl_logits_b_9984 import main

if __name__ == "__main__":
    raise SystemExit(main(entry=ENTRY, started_at=STARTED_AT))
