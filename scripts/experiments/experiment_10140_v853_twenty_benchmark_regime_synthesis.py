#!/usr/bin/env python3
"""REQ-V853-SYNTH20-6: capture the runner clock before reporting imports."""

from datetime import UTC, datetime
from pathlib import Path
import sys
import time

STARTED_NS = time.monotonic_ns()
STARTED_AT = datetime.now(UTC).isoformat()
PHASE_TIMINGS_S: dict[str, object] = {}
print(f"[exp10140] {STARTED_AT} phase=runner_entry_before_import", flush=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.twenty_benchmark_regime_synthesis_10140 import main

if __name__ == "__main__":
    raise SystemExit(
        main(started_ns=STARTED_NS, started_at=STARTED_AT, phase_timings=PHASE_TIMINGS_S)
    )
