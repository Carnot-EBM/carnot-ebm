#!/usr/bin/env python3
"""REQ-REPORT-9921-GATES: isolated runner and fresh crash/recovery subprocess entry."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.tool_shifted_self_learning_9921 import main

if __name__ == "__main__":
    raise SystemExit(main())
