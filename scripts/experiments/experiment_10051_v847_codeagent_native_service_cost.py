#!/usr/bin/env python3
"""REQ-V847-COST-4: start clocks before imports to retain the full task cost."""

from datetime import UTC, datetime
import os
from pathlib import Path
import sys
import time

STARTED = time.monotonic()
UTC_ORIGIN = datetime.now(UTC).isoformat()
PHASE_TIMINGS_S: dict[str, dict[str, float]] = {}
print(f"[{UTC_ORIGIN} exp10051] runner_entry_before_numerical_imports", flush=True)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.codeagent_native_service_cost_10051 import main

if __name__ == "__main__":
    raise SystemExit(main(started=STARTED, utc_origin=UTC_ORIGIN, phases=PHASE_TIMINGS_S))
