#!/usr/bin/env python3
"""REQ-REPORT-9882-GATES: isolated online experiment and fresh recovery workers."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.gsmplus_shifted_self_learning_9882 import main

if __name__ == "__main__":
    raise SystemExit(main())
