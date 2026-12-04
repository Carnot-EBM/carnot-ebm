#!/usr/bin/env python3
"""REQ-REPORT-9738-GATES: standalone cohort authority and cold replay entrypoint."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.ragtruth_cohort_runner_v823 import main

if __name__ == "__main__":
    raise SystemExit(main())
