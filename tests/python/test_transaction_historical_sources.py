"""REQ-REPORT-8436 / REQ-REPORT-8437: retain exact historical authentication."""

import json
from pathlib import Path

import pytest

from carnot.reporting import acceleration_ceiling_8437 as ceiling
from carnot.reporting import transaction_attribution_8436 as attribution

ROOT = Path(__file__).resolve().parents[2]
PRIMARY = ROOT / ceiling.UPSTREAM


def test_original_producer_replays_after_guard_updates():
    """SCENARIO-REPORT-8436-HISTORICAL-GUARD-BYTES: original evidence stays readable."""
    assert attribution.replay(PRIMARY)


def test_historical_guard_resolution_keeps_exact_pairs(tmp_path):
    """REQ-REPORT-8436: unknown paths and forged digests get no historical redirect."""
    value = json.loads(PRIMARY.read_bytes())
    for reference in value["unchanged_guard_hashes"]:
        path = attribution.historical_guard(reference)
        assert attribution.sha256_file(path) == reference["sha256"]
        assert attribution.historical_guard(dict(reference, sha256="forged")) == Path(
            reference["path"]
        )
        foreign = dict(reference, path=str(tmp_path / Path(reference["path"]).name))
        assert attribution.historical_guard(foreign) == Path(foreign["path"])


def test_changed_historical_guard_blocks_replay(tmp_path, monkeypatch):
    """REQ-REPORT-8436: a retained name never substitutes for authentic source bytes."""
    changed = tmp_path / "changed.py"
    changed.write_text("# changed baseline\n")
    original = attribution.historical_guard
    monkeypatch.setattr(
        attribution,
        "historical_guard",
        lambda ref: changed if ref["path"].endswith("primary_publication.py") else original(ref),
    )
    assert not attribution.replay(PRIMARY)


def test_retrospective_authority_is_fully_authenticated(tmp_path):
    """SCENARIO-REPORT-8437-HISTORICAL-AUTHORITY: successor queues preserve V726 evidence."""
    private = tmp_path / "private"
    work = ceiling.measure(ROOT, tmp_path / "raw", private)
    assert not work["gate_check_summary"]
    assert work["authority"]["activated"]
    assert all(row["matched"] for row in work["authority"]["contract_rows"])
    assert len(work["rows"]) == 135


def test_changed_authority_snapshot_is_refused(tmp_path, monkeypatch):
    """REQ-REPORT-8437: a historical name cannot authorize different authority bytes."""
    value = json.loads(PRIMARY.read_bytes())
    original_read = attribution.read
    work = original_read(value["work_reference"])
    work["authority"]["authority_snapshots"]["design"]["sha256"] = "forged"
    saved = tmp_path / "work.json"
    saved.write_text(json.dumps(work))
    value["work_reference"] = attribution.reference(saved)
    monkeypatch.setattr(
        attribution,
        "read",
        lambda ref: value if ref["sha256"] == ceiling.PIN else original_read(ref),
    )
    with pytest.raises(ValueError, match="historical_authority_hash"):
        attribution.historical_authority(ROOT, tmp_path / "raw")
