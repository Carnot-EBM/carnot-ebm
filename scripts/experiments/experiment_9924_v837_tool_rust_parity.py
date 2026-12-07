#!/usr/bin/env python3
"""REQ-REPORT-9924-GATES: run frozen tool-output parity from any working directory."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.tool_rust_parity_9924 import main

if __name__ == "__main__":
    raise SystemExit(main())
