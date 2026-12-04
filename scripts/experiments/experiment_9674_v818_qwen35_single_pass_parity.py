#!/usr/bin/env python3
"""REQ-REPORT-9674-PUBLICATION: run isolated, frozen forwards without sampling."""

from pathlib import Path
import sys

MODEL_SPECS = [{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}]
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT)]

if __name__ == "__main__":
    from carnot.reporting.qwen35_single_pass_parity_9674 import main

    raise SystemExit(main())
