#!/usr/bin/env python3
"""REQ-V853-MMLU-RUST-6: start clocks before scientific imports."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

BEGAN = time.monotonic()
STARTED_AT = datetime.now(UTC).isoformat()
PHASE_TIMINGS_S: dict[str, object] = {}
print(f"[exp10139] phase=runner_entry timestamp={STARTED_AT}", flush=True)
MODEL_SPECS: list[dict[str, str]] = []
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

if __name__ == "__main__":
    from carnot.reporting.mmlu_admission_10134 import clock_state
    from carnot.reporting.mmlu_rust_parity_10139 import main

    CLOCK = clock_state(BEGAN, STARTED_AT)
    CLOCK["phases"] = PHASE_TIMINGS_S
    raise SystemExit(main(clock=CLOCK))
