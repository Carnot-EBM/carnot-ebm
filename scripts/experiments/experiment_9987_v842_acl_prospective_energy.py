#!/usr/bin/env python3
"""REQ-ACL-9987-SEAL: start the task clock before importing scientific libraries."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

BEGAN = time.monotonic()
STARTED_AT = datetime.now(UTC).isoformat()
print("[exp9987] startup runner_entry", flush=True)
MODEL_SPECS: list[dict[str, str]] = []
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

if __name__ == "__main__":
    from carnot.reporting.acl_admission_9986 import clock_state
    from carnot.reporting.acl_prospective_energy_9987 import main

    raise SystemExit(main(clock=clock_state(BEGAN, STARTED_AT)))
