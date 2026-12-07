#!/usr/bin/env python3
"""REQ-REPORT-9907-SEAL: fit or cold-replay while TEST300 annotations stay private."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.readme_prospective_energy_9907 import main

if __name__ == "__main__":
    raise SystemExit(main())
