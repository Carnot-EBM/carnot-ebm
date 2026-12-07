#!/usr/bin/env python3
"""REQ-REPORT-9920-SEAL: fit or cold-replay while TEST300 annotations stay private."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.tool_prospective_energy_9920 import main

if __name__ == "__main__":
    raise SystemExit(main())
