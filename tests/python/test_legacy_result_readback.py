"""SCENARIO-REPORT-6143-LEGACY-READBACK: read and clean up redirected output."""

import io
import os
from pathlib import Path

import pytest

from carnot.paths import repo_root
from carnot.testing import tracked_results_guard as guard


@pytest.mark.parametrize("reader", ["builtin", "io", "pathlib", "os_open"])
@pytest.mark.parametrize("cleanup", ["remove", "unlink"])
def test_redirected_output_can_be_read_and_removed(tmp_path, monkeypatch, reader, cleanup):
    """REQ-REPORT-6143: all read surfaces see the bytes just written in isolation."""
    monkeypatch.chdir(repo_root())
    monkeypatch.setenv("CARNOT_EXPERIMENT_ARTIFACT_ROOT", str(tmp_path))
    relative = "results/readback_probe.json"
    Path(relative).write_text("private bytes")
    assert Path(relative).exists()
    assert os.path.exists(relative)
    assert Path(relative).stat().st_size == len("private bytes")
    if reader == "builtin":
        with open(relative) as stream:
            actual = stream.read()
    elif reader == "io":
        with io.open(relative) as stream:  # noqa: UP020 - exercise the distinct IO adapter.
            actual = stream.read()
    elif reader == "pathlib":
        actual = Path(relative).read_text()
    else:
        descriptor = os.open(relative, os.O_RDONLY)
        actual = os.read(descriptor, 100).decode()
        os.close(descriptor)
    assert actual == "private bytes"
    getattr(os, cleanup)(relative)
    assert not (tmp_path / "readback_probe.json").exists()
    assert not Path(relative).exists()


def test_unwritten_relative_sources_keep_their_location(tmp_path, monkeypatch):
    """REQ-REPORT-6143: source readers and unknown path types are unaffected."""
    monkeypatch.chdir(repo_root())
    monkeypatch.setenv("CARNOT_EXPERIMENT_ARTIFACT_ROOT", str(tmp_path))
    relative = "results/experiment_7030_arc_gguf_model_identity_bridge.json"
    assert guard._redirect_legacy_read_path(relative) == relative
    assert guard._redirect_legacy_read_path(1) == 1
    assert guard._redirect_legacy_read_path(Path(relative).resolve()) == Path(relative).resolve()


def test_readback_respects_override_lifetime(tmp_path, monkeypatch):
    """REQ-REPORT-6143: removing an override restores ordinary relative reads."""
    monkeypatch.chdir(repo_root())
    monkeypatch.setenv("CARNOT_EXPERIMENT_ARTIFACT_ROOT", str(tmp_path))
    relative = "results/readback_lifetime.json"
    Path(relative).write_text("{}")
    monkeypatch.delenv("CARNOT_EXPERIMENT_ARTIFACT_ROOT")
    assert guard._redirect_legacy_read_path(relative) == relative
    assert guard._redirect_legacy_write_path(relative, "write", ensure_parent=False) == relative


def test_descriptor_relative_file_operations_keep_their_directory(tmp_path):
    """REQ-REPORT-6143: descriptor-relative stat and cleanup retain OS semantics."""
    descriptor = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for name in ("stat", "unlink", "remove"):
            (tmp_path / name).write_text("private")
        assert os.stat("stat", dir_fd=descriptor).st_size == len("private")
        os.unlink("unlink", dir_fd=descriptor)
        os.remove("remove", dir_fd=descriptor)
        assert not (tmp_path / "unlink").exists()
        assert not (tmp_path / "remove").exists()
    finally:
        os.close(descriptor)
