#!/usr/bin/env python3
"""REQ-REPORT-9894-SEAL: fit or cold-replay without TEST300 outcome access."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.summ_prospective_energy_9894 import main

if __name__ == "__main__":
    raise SystemExit(main())
