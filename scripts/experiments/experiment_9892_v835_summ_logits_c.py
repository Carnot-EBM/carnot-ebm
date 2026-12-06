#!/usr/bin/env python3
"""REQ-REPORT-9892-PUBLISH: use the same collector for live work and cold replay."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.summ_logits_c_9892 import main

if __name__ == "__main__":
    raise SystemExit(main())
