#!/usr/bin/env python3
"""REQ-NLIRUST-9937-4: run native NLI FEVER parity from any working directory."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.nlifever_rust_parity_9937 import main

if __name__ == "__main__":
    raise SystemExit(main())
