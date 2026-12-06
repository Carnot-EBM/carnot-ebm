#!/usr/bin/env python3
"""REQ-REPORT-9895-GATES: isolated CLI and fresh hard-exit recovery workers."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.summ_shifted_self_learning_9895 import main

if __name__ == "__main__":
    raise SystemExit(main())
