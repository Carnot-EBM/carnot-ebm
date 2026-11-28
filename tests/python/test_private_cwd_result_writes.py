"""SCENARIO-REPORT-6143-PRIVATE-CWD: preserve explicitly selected working directories."""

import os
from pathlib import Path

import pytest

from carnot.experiment_artifacts import ArtifactPathError, resolve_legacy_results_write_path


@pytest.mark.parametrize("writer", ["builtin", "pathlib", "os_open", "resolver"])
def test_private_cwd_result_stays_readable(tmp_path, monkeypatch, writer):
    """REQ-REPORT-6143: all legacy file interfaces keep caller-owned destinations."""
    private = tmp_path / "working"
    private.mkdir()
    override = tmp_path / "override"
    override.mkdir()
    monkeypatch.chdir(private)
    monkeypatch.setenv("CARNOT_EXPERIMENT_ARTIFACT_ROOT", str(override))
    relative = Path("results/local.json")
    if writer == "builtin":
        with open(str(relative), "w") as stream:
            stream.write("{}")
    elif writer == "pathlib":
        relative.write_text("{}")
    elif writer == "os_open":
        descriptor = os.open(str(relative), os.O_WRONLY | os.O_CREAT, 0o600)
        os.write(descriptor, b"{}")
        os.close(descriptor)
    else:
        target = resolve_legacy_results_write_path(relative, ensure_parent=True)
        target.write_text("{}")
    assert (private / relative).read_text() == "{}"
    assert not (override / "local.json").exists()


@pytest.mark.parametrize("escape", ["results/../escape.json", "results/link/escape.json"])
def test_private_cwd_rejects_escapes(tmp_path, monkeypatch, escape):
    """REQ-REPORT-6143: private CWD handling preserves traversal and symlink checks."""
    private = tmp_path / "working"
    (private / "results").mkdir(parents=True)
    (private / "results/link").symlink_to(tmp_path, target_is_directory=True)
    monkeypatch.chdir(private)
    with pytest.raises(ArtifactPathError):
        resolve_legacy_results_write_path(escape, ensure_parent=True)
    assert not (tmp_path / "escape.json").exists()
