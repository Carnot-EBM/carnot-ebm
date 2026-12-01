"""REQ-VICTRIS-9636-QUALIFY: execute v16 CPU evidence without loading a model."""

from pathlib import Path
import sys

sys.path[:0] = [
    str(Path(__file__).resolve().parents[2] / "python"),
    str(Path(__file__).resolve().parents[2]),
]

from carnot.victris.pitmonitor_evalue_guard import main  # noqa: E402

MODEL_SPECS: list[dict[str, object]] = []

if __name__ == "__main__":
    raise SystemExit(main())
