#!/usr/bin/env python3
"""REQ-REPORT-10026-SEAL: establish the runner clock before scientific imports."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

BEGAN = time.monotonic()
STARTED_AT = datetime.now(UTC).isoformat()
print("[exp10026] startup runner_entry", flush=True)
MODEL_SPECS: list[dict[str, str]] = []
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

if __name__ == "__main__":
    from carnot.reporting.truthfulqa_admission_10025 import clock_state
    from carnot.reporting.truthfulqa_prospective_energy_10026 import main

    raise SystemExit(main(clock=clock_state(BEGAN, STARTED_AT)))
