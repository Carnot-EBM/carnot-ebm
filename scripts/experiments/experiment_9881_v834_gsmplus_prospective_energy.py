#!/usr/bin/env python3
"""REQ-REPORT-9881-SEAL: run CPU calibration or replay while TEST labels stay closed."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.gsmplus_prospective_energy_9881 import main

if __name__ == "__main__":
    raise SystemExit(main())
