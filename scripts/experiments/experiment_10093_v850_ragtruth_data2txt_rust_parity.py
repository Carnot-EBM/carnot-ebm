#!/usr/bin/env python3
"""REQ-V850-RUST-PARITY-6: start clocks before scientific imports."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

BEGAN = time.monotonic()
STARTED_AT = datetime.now(UTC).isoformat()
PHASE_TIMINGS_S: dict[str, object] = {}
print(f"[exp10093] phase=runner_entry timestamp={STARTED_AT}", flush=True)
MODEL_SPECS: list[dict[str, str]] = []
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

if __name__ == "__main__":
    from carnot.reporting.ai2science_admission_10068 import clock_state
    from carnot.reporting.ragtruth_data2txt_rust_parity_10093 import main

    CLOCK = clock_state(BEGAN, STARTED_AT)
    CLOCK["phases"] = PHASE_TIMINGS_S
    raise SystemExit(main(clock=CLOCK))
