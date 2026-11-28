"""SCENARIO-REPORT-9325-V793-CONTROLS: bounded cache loading and exact publication."""

import hashlib
import json
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import pytest

from carnot import reporting as r


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """Use a small private cache, independent of retained production evidence."""
    path = tmp_path / "cache.pkl"
    monkeypatch.setattr(r, "_VO_FILE", path)
    monkeypatch.setattr(r, "_VO_CACHE", {})
    value = {"affected_v789_paths": ["source.py", "é.py"], "required_by": ["consumer"]}
    data = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    canonical = r._orig_canon(value)
    file_hash = "sha256:" + hashlib.sha256(data).hexdigest()
    key = tuple((k, json.dumps(value[k], separators=(",", ":"))) for k in sorted(value))
    hit = (canonical, data, file_hash)
    path.write_bytes(pickle.dumps({key: hit}))
    return value, hit


def test_cache_load_streams_and_reuses_exact_bytes(cache, monkeypatch):
    """REQ-REPORT-9325-V793: loading never copies the entire pickle into memory."""
    value, hit = cache
    reads = []
    original_open = Path.open

    def open_cache(path, *args, **kwargs):
        if path == r._VO_FILE:
            reads.append(args)
        return original_open(path, *args, **kwargs)

    def forbid_buffered_copy(path):
        raise AssertionError("whole cache read into memory")

    monkeypatch.setattr(Path, "open", open_cache)
    monkeypatch.setattr(Path, "read_bytes", forbid_buffered_copy)
    assert r._vo_hit(value) == hit
    assert r._vo_hit(value) == hit
    assert reads == [("rb",)]
    with monkeypatch.context() as bounded:
        bounded.setattr(r, "_orig_canon", forbid_buffered_copy)
        assert r._fast_canonical_hash(value) == hit[0]
    assert r._fast_canonical_hash(dict(value, required_by=["changed"])) == r._orig_canon(
        dict(value, required_by=["changed"])
    )


def test_missing_cache_uses_ordinary_hashing(tmp_path, monkeypatch):
    """REQ-REPORT-9325-V793: private scratch caches are optional."""
    monkeypatch.setattr(r, "_VO_FILE", tmp_path / "absent.pkl")
    monkeypatch.setattr(r, "_VO_CACHE", {})
    value = {"affected_v789_paths": ["source.py"]}
    assert r._vo_hit(value) is None
    assert r._fast_canonical_hash(value) == r._orig_canon(value)
    assert r._fast_canonical_hash([1]) == r._orig_canon([1])


def test_matching_metadata_cannot_hide_changed_table(cache, tmp_path):
    """REQ-REPORT-9325-V793: full content identity authorizes cache reuse."""
    value, hit = cache
    changed = dict(value, historical_rows=[{"ready": False}])
    assert r._vo_hit(changed) is None
    assert r._fast_canonical_hash(changed) == r._orig_canon(changed) != hit[0]
    path = tmp_path / "changed.json"
    r._fast_atomic_json(path, changed)
    assert json.loads(path.read_bytes()) == changed


@pytest.mark.parametrize("historical_loaded", [False, True])
def test_cached_and_list_publication_without_import_order(
    cache, tmp_path, monkeypatch, historical_loaded
):
    """REQ-REPORT-9325-V793: publication preserves bytes and optional digest seeding."""
    digests = {}
    if historical_loaded:
        monkeypatch.setitem(
            sys.modules,
            "carnot.reporting.historical_contract_inputs",
            SimpleNamespace(_DIGESTS=digests),
        )
    else:
        monkeypatch.delitem(
            sys.modules, "carnot.reporting.historical_contract_inputs", raising=False
        )
    value, hit = cache
    for name, payload, expected in [
        ("cached.json", value, hit[1]),
        ("list.json", [1, {"a": True}], b'[\n  1,\n  {\n    "a": true\n  }\n]\n'),
        ("ordinary.json", {"a": 2}, b'{\n  "a": 2\n}\n'),
    ]:
        path = tmp_path / "nested" / name
        r._fast_atomic_json(path, payload)
        assert path.read_bytes() == expected
        assert not list(path.parent.glob(".*.tmp-*"))
        if historical_loaded and name != "ordinary.json":
            stat = path.stat()
            key = (
                str(path.resolve()),
                stat.st_ino,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
                stat.st_size,
            )
            assert digests[key] == "sha256:" + hashlib.sha256(expected).hexdigest()
        assert r._fast_sha256_file(path) == "sha256:" + hashlib.sha256(expected).hexdigest()
    assert len(digests) == (3 if historical_loaded else 0)
