#!/usr/bin/env python3
"""REQ-REPORT-9865-PUBLISH: use the same collector for live work and cold replay."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.prmbench_logits_b_9865 import main

if __name__ == "__main__":
    raise SystemExit(main())
