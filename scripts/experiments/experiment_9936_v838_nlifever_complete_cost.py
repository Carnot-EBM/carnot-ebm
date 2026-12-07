#!/usr/bin/env python3
"""REQ-COST-9936-4: launch native workers and outside-checkout evidence replay."""

from pathlib import Path
import sys

MODEL_SPECS = ["unsloth/Qwen3.8-27B-GGUF"]
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.nlifever_complete_cost_9936 import main

if __name__ == "__main__":
    raise SystemExit(main())
