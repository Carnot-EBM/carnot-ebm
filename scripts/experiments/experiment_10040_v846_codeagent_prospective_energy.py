#!/usr/bin/env python3
"""REQ-REPORT-10040-SEAL: start the execution clock before scientific imports."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

BEGAN = time.monotonic()
STARTED_AT = datetime.now(UTC).isoformat()
print("[exp10040] startup runner_entry", flush=True)
MODEL_SPECS: list[dict[str, str]] = []
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

if __name__ == "__main__":
    from carnot.reporting.codeagent_admission_10039 import clock_state
    from carnot.reporting.codeagent_prospective_energy_10040 import main

    raise SystemExit(main(clock=clock_state(BEGAN, STARTED_AT)))
