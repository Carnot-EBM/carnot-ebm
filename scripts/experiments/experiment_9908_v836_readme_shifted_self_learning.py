#!/usr/bin/env python3
"""REQ-REPORT-9908-GATES: isolated runner and fresh crash/recovery subprocess entry."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.readme_shifted_self_learning_9908 import main

if __name__ == "__main__":
    raise SystemExit(main())
