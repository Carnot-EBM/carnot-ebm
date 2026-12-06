#!/usr/bin/env python3
"""REQ-REPORT-9885-GATES: run the standalone parity experiment from any directory."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.gsmplus_rust_parity_9885 import main

if __name__ == "__main__":
    raise SystemExit(main())
