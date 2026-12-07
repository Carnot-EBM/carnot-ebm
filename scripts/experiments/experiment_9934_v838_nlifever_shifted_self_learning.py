#!/usr/bin/env python3
"""REQ-REPORT-9934-3: isolated runner and fresh exit73/recovery child entry."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.nlifever_shifted_self_learning_9934 import main

if __name__ == "__main__":
    raise SystemExit(main())
