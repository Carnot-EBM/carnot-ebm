"""REQ-VICTRIS-9662-QUALIFY: run V18 CPU methods without loading a model."""

from pathlib import Path
import sys

sys.path[:0] = [
    str(Path(__file__).resolve().parents[2] / "python"),
    str(Path(__file__).resolve().parents[2]),
]

from carnot.victris.retrospective_cop_conformal import main  # noqa: E402

MODEL_SPECS: list[dict[str, object]] = []

if __name__ == "__main__":
    raise SystemExit(main())
