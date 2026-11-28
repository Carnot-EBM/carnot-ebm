"""SCENARIO-REPORT-6143-PRIVATE-LEGACY-OUTPUT: explicit and default private roots."""

import json
from pathlib import Path
import runpy

import pytest

from scripts.experiment_1762_stability import run_experiment_1762
from carnot.pipeline.deliverable_guard import DeliverableGuard


def test_guard_can_check_explicit_output_without_reapplying_override(tmp_path, monkeypatch):
    """REQ-INFRA-033: an explicitly rooted writer and guard select identical bytes."""
    override = tmp_path / "override"
    override.mkdir()
    monkeypatch.setenv("CARNOT_EXPERIMENT_ARTIFACT_ROOT", str(override))
    monkeypatch.setenv("CARNOT_REPO_ROOT", str(tmp_path))
    target = tmp_path / "results/report.json"
    target.parent.mkdir()
    target.write_text("{}")
    DeliverableGuard(str(target), allow_override=False).assert_written()


@pytest.mark.parametrize("explicit_root", [False, True])
def test_stability_output_honors_explicit_root_and_default_override(
    tmp_path, monkeypatch, explicit_root
):
    """REQ-LEARN-1762: an explicit root wins; default invocation stays isolated."""
    override = tmp_path / "override"
    override.mkdir()
    monkeypatch.setenv("CARNOT_EXPERIMENT_ARTIFACT_ROOT", str(override))
    private = tmp_path / "explicit"
    if explicit_root:
        private.mkdir()
        monkeypatch.setenv("CARNOT_REPO_ROOT", str(private))
        expected = private / "results/experiment_1762_stability.json"
    else:
        monkeypatch.delenv("CARNOT_REPO_ROOT", raising=False)
        expected = override / "experiment_1762_stability.json"
    value = run_experiment_1762()
    assert json.loads(expected.read_bytes()) == value
    assert value["honest_verdict"] == "success"


@pytest.mark.parametrize(
    ("script", "deliverable", "identity_field"),
    [
        ("experiment_1762_stability.py", "experiment_1762_stability.json", "experiment"),
        ("experiment_1806_kona_ebrm.py", "experiment_1806_kona_ebrm.json", "experiment_id"),
        ("experiment_1911_e2e.py", "experiment_1911_e2e.json", "experiment_id"),
    ],
)
def test_private_script_entry_publishes_readable_results(
    tmp_path, monkeypatch, script, deliverable, identity_field
):
    """SCENARIO-REPORT-6143-PRIVATE-LEGACY-OUTPUT: direct CLI entries retain local bytes."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CARNOT_REPO_ROOT", str(tmp_path))
    script_path = Path(__file__).resolve().parents[2] / "scripts" / script
    runpy.run_path(str(script_path), run_name="__main__")
    value = json.loads((tmp_path / "results" / deliverable).read_bytes())
    assert str(value[identity_field]) == script.split("_")[1]
