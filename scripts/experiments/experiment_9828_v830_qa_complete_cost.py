#!/usr/bin/env python3
"""REQ-REPORT-9828-GATES: give fresh GPU workers and cold replay the same CLI."""

from pathlib import Path
import sys

MODEL_SPECS = [{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}]
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.qa_complete_cost_9828 import main

if __name__ == "__main__":
    raise SystemExit(main())
