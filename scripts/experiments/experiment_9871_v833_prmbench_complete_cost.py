#!/usr/bin/env python3
"""REQ-REPORT-9871-GATES: share the CLI between leased workers and cold replay."""

from pathlib import Path
import sys

MODEL_SPECS = ["unsloth/Qwen3.8-27B-GGUF"]
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.prmbench_complete_cost_9871 import main

if __name__ == "__main__":
    raise SystemExit(main())
