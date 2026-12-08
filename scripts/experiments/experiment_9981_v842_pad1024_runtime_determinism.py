#!/usr/bin/env python3
"""REQ-REPORT-9981-PUBLICATION: launch task-owned GPU1 qualification and replay."""

from pathlib import Path
import sys
import time

ENTRY_CLOCK = time.monotonic()
print("[exp9981] launcher_startup", flush=True)
MODEL_SPECS = ["unsloth/Qwen3.8-27B-GGUF"]
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

if __name__ == "__main__":
    from carnot.reporting.pad1024_runtime_runner_9981 import main

    raise SystemExit(main(entry_clock=ENTRY_CLOCK))
