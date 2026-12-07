#!/usr/bin/env python3
"""REQ-COST-9910-4: native worker and outside-checkout replay share one owned CLI."""

from pathlib import Path
import sys

MODEL_SPECS = ["unsloth/Qwen3.8-27B-GGUF"]
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.readme_complete_cost_9910 import main

if __name__ == "__main__":
    raise SystemExit(main())
