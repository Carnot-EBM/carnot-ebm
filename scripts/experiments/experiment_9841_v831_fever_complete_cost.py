#!/usr/bin/env python3
"""REQ-REPORT-9841-GATES: share the CLI between fresh workers and cold replay."""

from pathlib import Path
import sys

MODEL_SPECS = [{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}]
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.fever_complete_cost_9841 import main

if __name__ == "__main__":
    raise SystemExit(main())
