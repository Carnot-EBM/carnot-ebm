#!/usr/bin/env python3
"""REQ-COST-9884-3: share native worker and cold replay through one owned CLI."""

from pathlib import Path
import sys

MODEL_SPECS = ["unsloth/Qwen3.8-27B-GGUF"]
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.gsmplus_complete_cost_9884 import main

if __name__ == "__main__":
    raise SystemExit(main())
