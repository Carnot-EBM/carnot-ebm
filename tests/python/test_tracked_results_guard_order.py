"""SCENARIO-REPORT-6157-WORKER-GUARD-ORDER: protection before inherited redirection."""

import os
from contextlib import contextmanager
from unittest.mock import Mock

import pytest

from carnot.testing import tracked_results_guard as g


@contextmanager
def rejection():
    """Assert the rejection and consume its intentional negative-control ledger."""
    try:
        with pytest.raises(g.TrackedResultWriteError):
            yield
        assert g.recorded_violations()
    finally:
        g.clear_violations()


@pytest.fixture
def tracked(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    target = repo / "results/evidence.json"
    target.parent.mkdir(parents=True)
    target.write_text("original")
    monkeypatch.setattr(g, "_REPO_ROOT", repo)
    monkeypatch.setattr(g, "_TRACKED_RESULTS", frozenset({str(target)}))
    try:
        yield target
    finally:
        g.clear_violations()


@pytest.mark.parametrize(
    "wrapper,original,mode",
    [
        (g._compat_io_open, "_ORIGINAL_IO_OPEN", "w"),
        (g._compat_builtin_open, "_ORIGINAL_BUILTIN_OPEN", "w"),
        (g._compat_os_open, "_ORIGINAL_OS_OPEN", os.O_WRONLY),
    ],
)
def test_absolute_attempt_precedes_inherited_redirect(
    tracked, monkeypatch, wrapper, original, mode
):
    """REQ-REPORT-6157: inherited redirects cannot consume a forbidden attempt."""
    redirect = Mock(side_effect=AssertionError("inherited redirect reached"))
    with monkeypatch.context() as inherited:
        inherited.setattr(g, original, redirect)
        with rejection():
            wrapper(tracked, mode)
    redirect.assert_not_called()
    assert tracked.read_text() == "original"


def test_private_symlink_unlink_preserves_tracked_target(tracked, tmp_path):
    """REQ-REPORT-6157: deleting a private link never deletes its evidence target."""
    link = tmp_path / "private/results/evidence-link.json"
    link.parent.mkdir(parents=True)
    link.symlink_to(tracked)
    link.unlink()
    assert not link.is_symlink()
    assert tracked.read_text() == "original"


def test_tracked_symlink_name_is_protected(tracked, tmp_path, monkeypatch):
    """REQ-REPORT-6157: tracked link names remain immutable even with external targets."""
    link = tracked.parent / "tracked-link.json"
    outside = tmp_path / "outside.json"
    outside.write_text("outside")
    link.symlink_to(outside)
    monkeypatch.setattr(g, "_TRACKED_RESULTS", frozenset({str(link)}))
    with rejection():
        link.unlink()
    assert link.is_symlink()


def test_truncation_follows_the_link_to_protect_its_target(tracked, tmp_path):
    """REQ-REPORT-6157: unlink-name handling must not permit target truncation."""
    link = tmp_path / "truncate-link.json"
    link.symlink_to(tracked)
    with rejection():
        g._audit_hook("os.truncate", (str(link), 0))
    assert tracked.read_text() == "original"


def test_writer_without_override_retains_private_cwd_output(tmp_path, monkeypatch):
    """REQ-REPORT-6157: an ordinary result write retains its destination without an override."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(g.ARTIFACT_ROOT_ENV, raising=False)
    (tmp_path / "results").mkdir()
    with g._compat_io_open("results/new.json", "w") as stream:
        stream.write("private output")
    assert (tmp_path / "results/new.json").read_text() == "private output"
