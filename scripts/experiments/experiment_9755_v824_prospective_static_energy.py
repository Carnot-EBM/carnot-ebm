#!/usr/bin/env python3
"""REQ-REPORT-9755-GATES-4: run the blind fit from any working directory."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.prospective_static_v824 import main

if __name__ == "__main__":
    raise SystemExit(main())
