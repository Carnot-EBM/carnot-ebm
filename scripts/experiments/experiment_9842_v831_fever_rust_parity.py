#!/usr/bin/env python3
"""REQ-REPORT-9842-GATES: run the standalone parity experiment from any directory."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.fever_rust_parity_9842 import main

if __name__ == "__main__":
    raise SystemExit(main())
