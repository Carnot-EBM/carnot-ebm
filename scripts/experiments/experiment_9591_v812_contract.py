#!/usr/bin/env python3
"""Exp9591 CLI: V812 contract, forty-eight consumer shards + two split owned shards with max_workers=12 LPT parallel scheduling, non-owning --no-cov, twelve serial no-trace Victris shards, V780-V811 root isolation, compact sidecar offload, and replay authority."""

from pathlib import Path
import sys

MODEL_SPECS: list[dict[str, str]] = []

ROOT = Path(__file__).resolve().parents[2]
for candidate in [ROOT / "python", ROOT]:
    text = str(candidate)
    if text not in sys.path:
        sys.path.insert(0, text)


if __name__ == "__main__":
    from carnot.reporting.v812_contract import main

    raise SystemExit(main())
