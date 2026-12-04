#!/usr/bin/env python3
"""REQ-REPORT-9774-PUBLICATION: keep worker/replay imports inside this checkout."""

from pathlib import Path
import sys

MODEL_SPECS = [{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}]
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

if __name__ == "__main__":
    from carnot.reporting.pad512_runtime_runner_9774 import main

    raise SystemExit(main())
