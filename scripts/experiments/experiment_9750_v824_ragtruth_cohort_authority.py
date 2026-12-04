#!/usr/bin/env python3
"""REQ-REPORT-9750-PROTOCOL: standalone V824 authority and sealed-public replay."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.ragtruth_cohort_runner_v824 import main

if __name__ == "__main__":
    raise SystemExit(main())
