#!/usr/bin/env python3
"""REQ-REPORT-9756-GATES-5: expose blind learning and private recovery workers."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.lowdim_delayed_learning_v824 import main

if __name__ == "__main__":
    raise SystemExit(main())
