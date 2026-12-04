#!/usr/bin/env python3
"""REQ-REPORT-9754-GATES: run public-only admission from any working directory."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.ragtruth_admission_v824 import main

if __name__ == "__main__":
    raise SystemExit(main())
