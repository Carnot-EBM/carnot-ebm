#!/usr/bin/env python3
"""Exp9563 CLI: V810 contract, thirty-seven consumer shards with LPT parallel reporting scheduling and serial no-trace Victris latency lane, V780-V809 root isolation, compact sidecar offload, and replay authority."""

from pathlib import Path
import sys

MODEL_SPECS: list[dict[str, str]] = []

ROOT = Path(__file__).resolve().parents[2]
for candidate in [ROOT / "python", ROOT]:
    text = str(candidate)
    if text not in sys.path:
        sys.path.insert(0, text)


if __name__ == "__main__":
    from carnot.reporting.v810_contract import main

    raise SystemExit(main())
