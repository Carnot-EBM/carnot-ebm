"""SCENARIO-ARC-7030-ARCHIVED-INCIDENT-REPLAY: eviction preserves fixture replay."""

import json
from pathlib import Path
import shutil

import pytest

from carnot import experiment_7030_arc_gguf_model_identity_bridge as experiment

ROOT = Path(__file__).resolve().parents[2]


def archive_root(tmp_path):
    """Copy sealed incident evidence without populating the Hugging Face cache."""
    for relative in (experiment.RESULT_RELATIVE_PATH, experiment.SOURCE_PATHS[0]):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    return tmp_path


def test_archived_snapshot_after_cache_eviction(tmp_path, monkeypatch):
    """REQ-ARC-7030: historical incident topology is independent of cache retention."""
    monkeypatch.setattr(experiment, "_exp7025_snapshot_path", lambda _: None)
    checks, evidence = experiment.collect_preconditions(ROOT, tmp_path / "out.json", tmp_path)
    assert all(row["passed"] for row in checks)
    assert evidence["snapshot_source"] == "authenticated_historical_incident"
    assert evidence["cached_model_available"] is False
    assert Path(evidence["snapshot_path"]).name == experiment.FILENAME


@pytest.mark.parametrize("mutation", ["missing_archive", "changed_archive", "changed_source"])
def test_archived_snapshot_rejects_missing_or_changed_evidence(tmp_path, mutation):
    """REQ-ARC-7030: historical fallback cannot authorize changed source bytes."""
    root = archive_root(tmp_path)
    archive = root / experiment.RESULT_RELATIVE_PATH
    source = root / experiment.SOURCE_PATHS[0]
    if mutation == "missing_archive":
        archive.unlink()
    elif mutation == "changed_archive":
        archive.write_bytes(archive.read_bytes() + b"\n")
    else:
        source.write_bytes(source.read_bytes() + b"\n")
    assert experiment._archived_exp7025_snapshot_path(root) is None


def test_archived_snapshot_uses_original_recorded_path(tmp_path):
    """REQ-ARC-7030: read the recorded path only from the authenticated archive."""
    root = archive_root(tmp_path)
    original = json.loads((root / experiment.RESULT_RELATIVE_PATH).read_bytes())
    expected = original["exp7025_reproduction_rows"][0]["requested_model_path"]
    assert experiment._archived_exp7025_snapshot_path(root) == Path(expected)


def test_retained_incident_survives_a_new_primary(tmp_path):
    """REQ-ARC-7030: future publication cannot discard the original incident input."""
    root = archive_root(tmp_path)
    original = root / experiment.RESULT_RELATIVE_PATH
    retained = root / experiment.INCIDENT_ARCHIVE_PATH
    retained.parent.mkdir(parents=True)
    shutil.copyfile(original, retained)
    expected = experiment._archived_exp7025_snapshot_path(root)
    original.write_text("{}")
    assert experiment._archived_exp7025_snapshot_path(root) == expected
    retained.write_bytes(retained.read_bytes() + b"\n")
    assert experiment._archived_exp7025_snapshot_path(root) is None


def test_available_snapshot_is_found_without_archive(tmp_path):
    """REQ-ARC-7030: a real cached snapshot remains the primary discovery path."""
    spec, blob = experiment._make_snapshot_fixture(tmp_path)
    artifact = {"MODEL_SPECS": [dict(spec, model_path=str(blob))]}
    assert experiment._exp7025_snapshot_path(artifact) == Path(spec["model_path"])


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("arc_model_identity_bridge_ready_score", 1, "blocked_ready_score_invalid"),
        ("gate_check_summary", {}, "blocked_gate_check_summary_invalid"),
        ("honest_verdict", "complete_success", "blocked_verdict_invalid"),
        ("reproducibility_checksum", "forged", "reproducibility_checksum_mismatch"),
    ],
)
def test_blocked_envelopes_cannot_forge_success(tmp_path, field, value, error):
    """REQ-ARC-7030: blocked evidence retains strict envelope and checksum checks."""
    artifact = experiment.build_artifact(tmp_path, execution_date="20260905", work_dir=tmp_path)
    artifact[field] = value
    if field != "reproducibility_checksum":
        artifact["reproducibility_checksum"] = experiment.artifact_checksum(artifact)
    assert error in experiment.validate_artifact(artifact)


def test_zero_readiness_requires_a_partial_verdict(tmp_path):
    """REQ-ARC-7030: a coordinated checksum cannot conceal a contradictory verdict."""
    artifact = experiment.build_artifact(ROOT, execution_date="20260905", work_dir=tmp_path)
    artifact["arc_model_identity_bridge_ready_score"] = 0
    artifact["reproducibility_checksum"] = experiment.artifact_checksum(artifact)
    assert "partial_verdict_invalid" in experiment.validate_artifact(artifact)
