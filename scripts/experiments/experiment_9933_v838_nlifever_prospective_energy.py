#!/usr/bin/env python3
"""REQ-NLIFEVER-9933-SEAL: fit or cold-replay with TEST300 labels unopened."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.nlifever_prospective_energy_9933 import main

if __name__ == "__main__":
    raise SystemExit(main())
