#!/usr/bin/env python3
"""REQ-MMLURUST-9962-4: run native MMLU-Pro parity from any working directory."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.mmlupro_rust_parity_9962 import main

if __name__ == "__main__":
    raise SystemExit(main())
