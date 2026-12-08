#!/usr/bin/env python3
"""REQ-SYNTHESIS-9963-5: expose the audit with an execution clock at runner entry."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.eleven_benchmark_regime_synthesis_9963 import main

if __name__ == "__main__":
    raise SystemExit(main())
