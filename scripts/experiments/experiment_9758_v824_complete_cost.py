#!/usr/bin/env python3
"""REQ-REPORT-9758-PUBLICATION-3: expose the same owned CLI for private children."""

from pathlib import Path
import sys

MODEL_SPECS = [{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}]
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

if __name__ == "__main__":
    from carnot.reporting.complete_cost_runner_v824 import main

    raise SystemExit(main())
