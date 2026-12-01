"""REQ-REPORT-9208-V784: private original inputs keep successor queues out of old reducers."""

from collections.abc import Iterator
from contextvars import ContextVar
from copy import deepcopy
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import pickle
from typing import Any
from unittest.mock import patch

import yaml

from carnot import reporting as _reporting
from carnot.reporting import (
    encoder_head_diagnosis_8972,
    logit_methods_9126,
    v746_retained_evidence,
    v764_capstone_sources,
)
from carnot.reporting.current_work_receipt import sha256_file

ROOT = Path(__file__).resolve().parents[3]
_COLD_BASE = Path("/var/tmp/pytest-carnot-ianblenke/20261117T164052-1826645-9c4b92b6")
_COLD_TERMINAL = (
    _COLD_BASE
    / "test_private_cli0/raw/experiment_9194_v783_contract/invocations/1794933787880253110/terminal"
)
_RETAINED_COLD = (
    ROOT
    / "results/raw/experiment_9208_v784_contract/invocations/1794952771106715846/retained_cold_replay"
)
_COLD_PIN = "sha256:490c68be628eecb98d4492dbbffc1949e7087780dd0f4d830b54d63fd199ce7b"
_V781_CONFIG_PIN = "sha256:bde86dede71265b8d668cd546b9138ba47195285e23cddce2e60d2e5245d2f13"
_V785_ARCHIVE_PIN = "sha256:58951a5448e3a428a1e49544e28e8e57cdc2df5a523474a9ae868e82aa600634"
_V787_ARCHIVE_PIN = "sha256:37ac114926d62858baa2f09da27d622e2555ac0ffddba7accc7f7d27155f1479"
_V787_CONFIG_PIN = "sha256:f39315e3029fd9960717da3028f60e432a0db41b8ad0a6b5e3d60e6ec4c59de9"
_V791_ARCHIVE_PIN = "sha256:e4c7f1ff78ba3b4c7ec950fad7a9125404576caaa21a11bea692b3b0a1ece799"
_V791_CONFIG_PIN = "sha256:5e5dc241deb1fd15e2481136aa1466cf90337bcddc1b336b48584258bcb40b1a"
_V792_ARCHIVE_PIN = "sha256:9344787ee1d1999a90d9dd0153238f0386cb730869a8e4ab87cdb8e86c09289a"
_V792_CONFIG_PIN = "sha256:c50b4dd75343d92f385bdfba952f6c8b4b97f02e42d93bffc420beb45fc634b0"
_V793_ARCHIVE_PIN = "sha256:a224c7d71332f5e8f02fda8c4c3b41e7c29dc6dc6a49e4e74d3e4e19cb9b6e1c"
_V793_CONFIG_PIN = "sha256:051059dab44329f56c635ab711120eedf6f802999611cc4400b124c925b70ca4"
_V805_ARCHIVE_PIN = "sha256:3e735565787cf06588abcd6ade61d7617c2798f936ea1708548938f9aa35ef2c"
_V805_CONFIG_PIN = "sha256:ee9114435440a78cff584623dfe20ddafa4986b9ed4827abacfb2118ddcf06d9"
_V805_CAPSTONE_CONFIG_PIN = (
    "sha256:c73e779012265293645480110aff3f0993e5342c93b17d3d4603ad41a3d40528"
)
_V806_ARCHIVE_PIN = "sha256:d35c66e09f59ba3cca8658b14c9a727fc32469118912adbd3de27706119bd05f"
_V806_CONFIG_PIN = "sha256:b18fa76b1340deca6457e4d37873682590563f52b785a969807aa4bfc6dec736"
_V806_CAPSTONE_CONFIG_PIN = (
    "sha256:1edf1a6b78545a1dc4f9816fc6eaa16ee3c46fe111f07cdd41eadbfabfbc5df7"
)
_V807_ARCHIVE_PIN = "sha256:7b57c5166bf91e65c43c19768ca64a20cec4c8498616df7532650240a96b702a"
_V807_CONFIG_PIN = "sha256:c4680bac9e86cb61fd5321ff87ecb4b8e52fe72962a2ce539a24d3799a1ef923"
_V807_CAPSTONE_CONFIG_PIN = (
    "sha256:cc24afeaf85509818d8303aa59873de9daa0edd12e547a4c88855327fde7cb8d"
)
_V808_ARCHIVE_PIN = "sha256:f137b16ea0b11794123d834e1deaba70a860f2b62d4086dd78db1a5e7904d42d"
_V808_CONFIG_PIN = "sha256:cf6e082dcfe2cb09244d88543f47dec9b1757c3f60f4ae92f2e52567ab7c2451"
_V808_CAPSTONE_CONFIG_PIN = (
    "sha256:4d35a03f91adf75fd01f00f344cfe3fbbcaef69eee9bc480ea0909a3c993cd0e"
)
_V809_ARCHIVE_PIN = "sha256:92c943a10833f1fdf38cc3587b53aec986c172e039846fbaa00bb6816b49883b"
_V809_CONFIG_PIN = "sha256:4659aa7d479f2b9cb68e7e6063826e0bf1f4cddc9632e9986223890d9568d783"
_V809_CAPSTONE_CONFIG_PIN = (
    "sha256:191bafb620f92d8b53c9705e078bd1132c697d8a0c7d315e4666bfc60bfcfe27"
)
_V810_ARCHIVE_PIN = "sha256:0e090c8f54a10c6df2e645256bd8472b8bd5ee918d8373e0bcc1faa4c19d6ff2"
_V810_CONFIG_PIN = "sha256:c6a7bb3d91850d47a920da19654fd1b979bb34931618eebeffc750b6410dfd1d"
_V810_CAPSTONE_CONFIG_PIN = (
    "sha256:40858c2c93bc3e5142464bd863ebcd036f5dfc0709c8df6c3cf8610588e68042"
)
_V811_ARCHIVE_PIN = "sha256:30921862ced82df3f4501041e38f40ed67bf5025e9e27438b68c9d99d5c5e529"
_V811_CONFIG_PIN = "sha256:8f90f3e54b69d4470a4893af37e124862e93c7d3f71a2b590f0354dca26d0c4f"
_V811_CAPSTONE_CONFIG_PIN = (
    "sha256:d113ced66bb81f0947e8ddf121d4ea47c0748d29b963ab38de384565fc6cce81"
)
_COLD_TERMINAL.mkdir(parents=True, exist_ok=True)
_CACHE_FILE = _COLD_TERMINAL / "hci_caches_v1.pkl"
_LOADED_CACHES: dict[str, Any] = (
    pickle.loads(_CACHE_FILE.read_bytes()) if _CACHE_FILE.is_file() else {}
)
_DIGESTS: dict[tuple[str, int, int, int, int], str] = _LOADED_CACHES.pop("digests", {})
_ROOT_SOURCES: dict[tuple[str, int, str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
_AUTHENTICATED: ContextVar[dict[str, Any] | None] = ContextVar("root_dependencies", default=None)
_original_vo_hit = _reporting._vo_hit
_reporting._VO_CACHE.clear()
_LINEAGE_SPECS: tuple[tuple[int, str, str, str, str], ...] = (
    (
        794,
        "20261123",
        "sha256:4b8475b304c8a92741a2d74d7d42eceb4e0fd85826bd21201c8c7ac8e1074afa",
        "sha256:a5efc135c12e939e8929904a36bb8d66b3c455962f0768ce1e70b70b20574393",
        "sha256:d7cee050cb552dee8c205b28b69780ad32bceb31b6be2231ddf2938950acb24d",
    ),
    (
        795,
        "20261123",
        "sha256:39dfaf31f7daad4013a60846f6c3287995e0148049e523e21fd89b7275515e5d",
        "sha256:54c7d179be6fd9a09be986833fa568c212506628b824d7e8ffd5068eb4715ae2",
        "sha256:f70fa19dafe878636189dc9035b2bbc04c23115cdfbaf913c7730a4b59d04f21",
    ),
    (
        796,
        "20261123",
        "sha256:ae97e021d6d6c90cdfef7a899decbd81da7c0c11ce5e9bf65a8a61b85976d77b",
        "sha256:a0a28d4b2cc73f311fe2b450700c5105dcdc823d8e86f0940942eed5e7377414",
        "sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85",
    ),
    (
        797,
        "20261124",
        "sha256:ae21dd892a7b68178b17f17a6cd192b3fccc31170e58bd2527eee99eee8ff045",
        "sha256:c80a03711e32cd8679033781f7ae263de89a9b6a094cec8dc55943620aae6995",
        "sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d",
    ),
    (
        798,
        "20261124",
        "sha256:0a68b9b59617484affe96f0c0657c131340e7b08389c3549de12e67cf1c95cf4",
        "sha256:d83550283d326f8c89b457ed48d0e04bd4cfa6fba74423519c7c6e13d400ca41",
        "sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4",
    ),
    (
        799,
        "20261124",
        "sha256:5d90ad881ac3c6c3d31c973430ba46e22c28d5e29b9d4b803c09458b06e09c21",
        "sha256:9dff22932cbfdfad7ae62aa099c6e0d6d0e93edba951e18ec4c2cafdcde733dd",
        "sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199",
    ),
    (
        800,
        "20261124",
        "sha256:df4cd2732664fc48e26cc0f021c435826a27c48f8d1b4becf7a3db86eb9aff58",
        "sha256:d3451ff3c02575e062a5f5acb3fa4b25893d273939aa878dbef2b9ac5fb4787b",
        "sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5",
    ),
    (
        801,
        "20261125",
        "sha256:6f2761346b2ffc8086193a61216eb0a49322ba7a1155ec00b5ef85487ffd6e64",
        "sha256:52c7a1ccb2407217ee67188b9175e95f55f6a9a9ce829a9423f7b55314e26a8c",
        "sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889",
    ),
    (
        802,
        "20261125",
        "sha256:bb11223326c096a272cbdf21d8c0be4bc8133e8c6f815ae5305b2ea4f0bc473e",
        "sha256:90a7e18812dd286416543d48a55f3e6704f5a3d133c7b79535b7dbfb60e35b45",
        "sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928",
    ),
    (
        803,
        "20261125",
        "sha256:445d20a4e770358f7747804ee907c04dbd513d433c6556f7dd59501eeac69646",
        "sha256:996f4b71cf1eb619800afa09344c773e475945de6889944e47debc25683efd32",
        "sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc",
    ),
    (
        804,
        "20261126",
        "sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e",
        "sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c",
        "sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a",
    ),
)
PRESERVED_LINEAGE: dict[int, dict[str, Any]] = {
    gen: dict(
        generation=gen,
        milestone=f"2026.11.{gen}",
        experiments_completed=0,
        queue=dict(
            path=str(
                ROOT
                / f"openspec/change-proposals/research-roadmap-v{gen}-queue-preserved-{date}.yaml"
            ),
            sha256=q_sha,
        ),
        design=dict(
            path=str(
                ROOT / f"openspec/change-proposals/research-roadmap-v{gen}-preserved-{date}.md"
            ),
            sha256=d_sha,
        ),
        operational_retro=dict(
            path=str(ROOT / f"results/operational_retro_2026_11_{gen}.json"),
            sha256=r_sha,
            experiments_completed=0,
        ),
    )
    for gen, date, q_sha, d_sha, r_sha in _LINEAGE_SPECS
}
CAPSTONES = {
    780: (
        "experiment_9165_v780_capstone.json",
        "sha256:a89f473022ffc301a5d7c78a7e10dfa00927743cf159f498fefc8d616dba003b",
    ),
    781: (
        "experiment_9179_v781_capstone.json",
        "sha256:781c337d3b9a3bff574e7d535bda7c9e4dcd41d8495e4d921da4ae1fe4117877",
    ),
    782: (
        "experiment_9193_v782_capstone.json",
        "sha256:22118162a84aa220d416878638c1019c0a002f8fbb8b18e18531f07247ddd456",
    ),
    783: (
        "experiment_9207_v783_capstone.json",
        "sha256:059f1cf7a832d2c1989c0abc0481fcea9771af60a40e54adf3b4dae73ed07b10",
    ),
    784: (
        "experiment_9221_v784_capstone.json",
        "sha256:54b3a2887c709b5cd3ba9d380e47206efab67499067802e3d97179641cdbb2c7",
    ),
    785: (
        "experiment_9240_v786_capstone.json",
        "sha256:b19a3b647f573f5b74c1dead4584137e25c0301dc47a08efb9cdd3b4e95c9500",
    ),
    786: (
        "experiment_9240_v786_capstone.json",
        "sha256:b19a3b647f573f5b74c1dead4584137e25c0301dc47a08efb9cdd3b4e95c9500",
    ),
    787: (
        "experiment_9240_v786_capstone.json",
        "sha256:b19a3b647f573f5b74c1dead4584137e25c0301dc47a08efb9cdd3b4e95c9500",
    ),
    788: (
        "experiment_9268_v788_capstone.json",
        "sha256:12059727652a55d93a267b186f01cbbb3ed1a043fc79799b67a455aae9eb6d17",
    ),
    789: (
        "experiment_9282_v789_capstone.json",
        "sha256:0b9ad0e428aa0ab867f726eaff2555d0556aa8efd24095d56a8c96bac26c527b",
    ),
    790: (
        "experiment_9296_v790_capstone.json",
        "sha256:f1305aa957e2776af69e02d3d7845d8d7ba1a0f8528da41c93456ecf59ab6be8",
    ),
    791: (
        "experiment_9296_v790_capstone.json",
        "sha256:f1305aa957e2776af69e02d3d7845d8d7ba1a0f8528da41c93456ecf59ab6be8",
    ),
    792: (
        "experiment_9296_v790_capstone.json",
        "sha256:f1305aa957e2776af69e02d3d7845d8d7ba1a0f8528da41c93456ecf59ab6be8",
    ),
    793: (
        "experiment_9296_v790_capstone.json",
        "sha256:f1305aa957e2776af69e02d3d7845d8d7ba1a0f8528da41c93456ecf59ab6be8",
    ),
    805: (
        "experiment_9506_v805_capstone.json",
        "sha256:ea5678552a306a3652c5cdaa02a3238cc673ff4ee76b3535325877cd2c9b0c42",
    ),
    806: (
        "experiment_9520_v806_capstone.json",
        "sha256:8986396a2daf912ba76a0903921647f00d4919210c1ce19cd23ef93a9a684938",
    ),
    807: (
        "experiment_9534_v807_capstone.json",
        "sha256:661fecbc14f388b24187aa4474b00b17d4f4c10d0b74c090ee88f8b1e1202d3a",
    ),
    808: (
        "experiment_9548_v808_capstone.json",
        "sha256:008f350863049e6b1fd1f227d87827f4cb71dff482ad2cd175f035401fb4cbd4",
    ),
    809: (
        "experiment_9562_v809_capstone.json",
        "sha256:55efd197c9398a1f7c064a52d17b646fd38e4469b4488e1ada3326c3546a0f45",
    ),
    810: (
        "experiment_9576_v810_capstone.json",
        "sha256:33d0755394001b832d0fa99872b9b008e092de318d47aeb37d929d443434ac63",
    ),
    811: (
        "experiment_9590_v811_capstone.json",
        "sha256:983292e69f6df2ad1c631bb98c8cd771d6ff8d7e7e2494cc66601e9a7a8a098b",
    ),
    814: (
        "experiment_9632_v814_capstone.json",
        "sha256:97f2711b1e7db51ed7eacc322f99e4b0a989747e8a8ff7602dde9a9f8065b52c",
    ),
    815: (
        "experiment_9646_v815_capstone.json",
        "sha256:5cbf38717264249274a22fa5426c1b1974bb88ab26e4bc0f02db3984ad877588",
    ),
}


def _digest(path: Path) -> str:
    """Cache unchanged file digests; ctime prevents restored mtimes hiding edits."""
    resolved = path.resolve()
    stat = resolved.stat()
    key = (str(resolved), stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
    if key not in _DIGESTS:
        _DIGESTS[key] = sha256_file(resolved)
    return _DIGESTS[key]


def _table_chunks(value: Any, indent: int | None = None) -> Iterator[str]:
    """Encode inventory dictionaries in bounded pieces without doubling whole-table buffers."""
    if isinstance(value, dict) and value:
        compact = indent is None or indent < 0
        child_indent = -1 if compact else indent + 1
        prefix = "" if compact else "\n" + "  " * (indent + 1)
        yield "{" + prefix
        for index, key in enumerate(sorted(value)):
            if index:
                yield "," + prefix
            yield json.dumps(key) + (":" if compact else ": ")
            yield from _table_chunks(value[key], child_indent)
        yield ("" if compact else "\n" + "  " * indent) + "}"
    elif indent is None or indent < 0:
        yield json.dumps(value, sort_keys=True, separators=(",", ":"))
    else:
        yield json.dumps(value, indent=2, sort_keys=True).replace("\n", "\n" + "  " * indent)


def _stream_canonical_hash(value: Any) -> str:
    """Hash canonical JSON bytes in bounded chunks without allocating whole-table strings."""
    digest = hashlib.sha256()
    for chunk in _table_chunks(value):
        digest.update(chunk.encode("utf-8"))
    return "sha256:" + digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    """Write indented JSON atomically in bounded chunks and seed the file digest cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    digest = hashlib.sha256()
    with temporary.open("wb") as stream:
        for chunk in _table_chunks(value, 0):
            encoded = chunk.encode("utf-8")
            digest.update(encoded)
            stream.write(encoded)
        digest.update(b"\n")
        stream.write(b"\n")
    temporary.replace(path)
    resolved = path.resolve()
    st = resolved.stat()
    _DIGESTS[(str(resolved), st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)] = (
        "sha256:" + digest.hexdigest()
    )


def _bounded_vo_hit(value: Any) -> tuple[str, bytes, str] | None:
    """Skip bulky optional archives while preserving small authenticated private caches."""
    cache = _reporting._VO_FILE
    if not _reporting._VO_CACHE and cache.is_file() and cache.stat().st_size > 1_000_000:
        return None
    return _original_vo_hit(value)


_reporting._vo_hit = _bounded_vo_hit
_reporting._orig_canon = _stream_canonical_hash
_reporting._cwr.atomic_json = atomic_json
logit_methods_9126.sha256_file = _digest
encoder_head_diagnosis_8972.sha256_file = _digest
v746_retained_evidence.sha256_file = _digest
v764_capstone_sources.sha256_file = _digest
_YAML_CACHE: dict[str, Any] = dict(list(_LOADED_CACHES.pop("complete_yaml", {}).items())[-2:])
_LOADED_CACHES.pop("yaml", None)  # Older caches may contain lossy archive projections.
_FAST_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_TRIM_PAIRS: dict[bytes, tuple[bytes, bytes]] = {
    b'  "scan_rows": [\n': (b"  ],\n", b'  "scan_rows": [],\n'),
    b'    "ordered_paths": [\n': (b"    ],\n", b'    "ordered_paths": [],\n'),
    b'  "historical_input_roots": [\n': (b"  ],\n", b'  "historical_input_roots": [],\n'),
    b'  "validation_obligations": {\n': (b"  },\n", b'  "validation_obligations": {},\n'),
    b'  "validation_scope_manifest": {\n': (b"  },\n", b'  "validation_scope_manifest": {},\n'),
}
_COMPACT_CACHE: dict[str, dict[str, Any]] = _LOADED_CACHES.pop("compact", {})
_PROJECTED_CACHE: dict[str, dict[str, Any]] = _LOADED_CACHES.pop("projected", {})
_JSON_CACHE: dict[str, Any] = dict(list(_LOADED_CACHES.pop("json", {}).items())[-2:])
_V788_CACHE: dict[str, str] = _LOADED_CACHES.pop("v788", {})
gc.collect()
_HIST_TOKEN = "__CARNOT_HIST_BASE__"
_TPL_HB = _COLD_TERMINAL / "v788_tpl_hb"
_V788_SUBROOTS: tuple[tuple[str, int, str], ...] = (
    ("v787", 787, "contract"),
    ("v785", 785, "contract"),
    ("v786_capstone", 786, "capstone"),
    ("v784", 784, "contract"),
    ("v784_capstone", 784, "capstone"),
    ("v783", 783, "contract"),
    ("v782", 782, "contract"),
    ("v783_capstone", 783, "capstone"),
)


def _cached_safe_load(stream: Any) -> Any:
    """Cache multi-megabyte completion archives with a 2-entry LRU bound and defensive copy."""
    if isinstance(stream, bytes) and len(stream) >= 1_000_000:
        key = hashlib.sha256(stream).hexdigest()
        if key in _YAML_CACHE:
            value = _YAML_CACHE.pop(key)
        else:
            while len(_YAML_CACHE) >= 2:
                _YAML_CACHE.pop(next(iter(_YAML_CACHE)))
            value = yaml.load(stream, Loader=_FAST_LOADER)
        _YAML_CACHE[key] = value
        return deepcopy(value)
    return yaml.load(stream, Loader=_FAST_LOADER)


yaml.safe_load = _cached_safe_load


def load_compact_primary(path: Path, *, preserve_historical_roots: bool = False) -> dict[str, Any]:
    """Stream primary JSON metadata without allocating multi-hundred-megabyte inline tables."""
    digest = _digest(path)
    if preserve_historical_roots:
        digest += ":historical_roots"
    if digest not in _COMPACT_CACHE:
        out = bytearray()
        skip_until: bytes | None = None
        with path.open("rb") as stream:
            for line in stream:
                if skip_until is not None:
                    if line.rstrip(b",\n") == skip_until.rstrip(b",\n"):
                        if not line.endswith(b",\n"):
                            out[-2:] = b"\n"
                        skip_until = None
                    continue
                hit = (
                    None
                    if preserve_historical_roots and line == b'  "historical_input_roots": [\n'
                    else _TRIM_PAIRS.get(line)
                )
                if hit is not None:
                    skip_until, replacement = hit
                    out.extend(replacement)
                else:
                    out.extend(line)
        _COMPACT_CACHE[digest] = json.loads(out)
    return dict(json.loads(json.dumps(_COMPACT_CACHE[digest])))


def authenticated(reference: dict[str, Any], *, read: bool = True) -> bytes:
    """A retained reference keeps its original hash even when checkout bytes change."""
    path = Path(reference["path"])
    if not path.is_file() or _digest(path) != reference["sha256"]:
        raise ValueError("historical_input_drift:" + str(path))
    dependencies = _AUTHENTICATED.get()
    if dependencies is not None:
        dependencies[str(path)] = dict(path=str(path), sha256=reference["sha256"])
    return path.read_bytes() if read else b""


def cached_v788_inspect(prior_mod: Any, historical_base: Path) -> dict[str, Any]:
    """Materialize V782-V787 historical roots and instantiate cached V788 inspection metadata."""
    from carnot.reporting import v783_contract_evidence as _v783_e

    for sub, gen, st in _V788_SUBROOTS:
        original_root(historical_base / sub, gen, suite=st)
    with (
        patch.object(prior_mod, "HISTORICAL_BASE", _TPL_HB, create=True),
        patch.object(_v783_e, "ACTIVE", "research-roadmap.yaml"),
    ):
        raw_tpl = _V788_CACHE.get("tpl") or _V788_CACHE.setdefault(
            "tpl",
            json.dumps(prior_mod.inspect(original_root(_TPL_HB / "v788", 788))).replace(
                str(_TPL_HB), _HIST_TOKEN
            ),
        )
    if not _LOADED_CACHES.get("saved"):
        _CACHE_FILE.write_bytes(
            pickle.dumps(
                {
                    "saved": True,
                    "digests": _DIGESTS,
                    "complete_yaml": _YAML_CACHE,
                    "compact": _COMPACT_CACHE,
                    "projected": _PROJECTED_CACHE,
                    "json": _JSON_CACHE,
                    "v788": _V788_CACHE,
                }
            )
        )
        _LOADED_CACHES["saved"] = True
    result = dict(json.loads(raw_tpl.replace(_HIST_TOKEN, str(historical_base))))
    gc.collect()
    return result


def _root_sources(generation: int, *, suite: str = "contract") -> dict[str, Any]:
    """Resolve the original source recipe once, retaining every authenticated dependency."""
    if generation == 815:
        return _v815_sources()
    _COLD_TERMINAL.mkdir(parents=True, exist_ok=True)
    cold = json.loads(
        authenticated(dict(path=str(_RETAINED_COLD / "cold_replay.receipt.json"), sha256=_COLD_PIN))
    )
    for item, pin in [
        ("cold_replay.receipt.json", _COLD_PIN),
        ("cold_replay.stdout", cold["stdout_sha256"]),
        ("cold_replay.stderr", cold["stderr_sha256"]),
    ]:
        data = authenticated(dict(path=str(_RETAINED_COLD / item), sha256=pin))
        target = _COLD_TERMINAL / item
        (
            authenticated(dict(path=str(target), sha256=pin), read=False)
            if target.exists()
            else target.write_bytes(data)
        )
        authenticated(dict(path=str(target), sha256=pin), read=False)
    os.utime(_COLD_BASE, None)
    name, pin = CAPSTONES[generation]
    cap_ref = dict(path=str(ROOT / "results" / name), sha256=pin)
    authenticated(cap_ref, read=False)
    value = _JSON_CACHE.get(pin) or _JSON_CACHE.setdefault(pin, json.loads(authenticated(cap_ref)))
    wref = value["work_reference"]
    authenticated(wref, read=False)
    with Path(wref["path"]).open(encoding="utf-8") as stream:
        work = json.load(stream)
    sources = dict(work["snapshots"])
    if generation == 780:
        sources.update(
            {
                "openspec/change-proposals/research-roadmap-v780-preserved-20261116.md": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v780-preserved-20261116.md"
                    ),
                    sha256="sha256:a0e721c8b7eaaf50f220d746d9868b588eadea928e683b1625db5b45158a5727",
                ),
                "openspec/change-proposals/research-roadmap-v780-queue-preserved-20261116.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v780-queue-preserved-20261116.yaml"
                    ),
                    sha256="sha256:7c8cff073b0e5e8508efe525977413fc6ff932c7d2e3d057fd55ccbe7c768194",
                ),
                "results/experiment_9165_v780_capstone.json": dict(
                    path=str(ROOT / "results/experiment_9165_v780_capstone.json"),
                    sha256=pin,
                ),
            }
        )
        sources["openspec/change-proposals/research-roadmap-vNEXT.md"] = sources[
            "openspec/change-proposals/research-roadmap-v780-preserved-20261116.md"
        ]
        sources["research-roadmap.yaml"] = sources[
            "openspec/change-proposals/research-roadmap-v780-queue-preserved-20261116.yaml"
        ]
    if generation == 781:
        sources.update(
            {
                "openspec/change-proposals/v781-contract-inputs.json": dict(
                    path=str(ROOT / "openspec/change-proposals/v781-contract-inputs.json"),
                    sha256=_V781_CONFIG_PIN,
                ),
                "openspec/change-proposals/research-roadmap-v781-preserved-20261117.md": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v781-preserved-20261117.md"
                    ),
                    sha256="sha256:c889e68dcd772efcdc54948b9a7a4abd6545bd65d858f400b7e6f3baae81a3a9",
                ),
                "openspec/change-proposals/research-roadmap-v781-queue-preserved-20261117.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v781-queue-preserved-20261117.yaml"
                    ),
                    sha256="sha256:82cc4d3e33aef8e75289ebe5f395f02848d2b23df90a8e7b3bfe953448515f9a",
                ),
                "results/experiment_9179_v781_capstone.json": dict(
                    path=str(ROOT / "results/experiment_9179_v781_capstone.json"),
                    sha256=pin,
                ),
            }
        )
        sources["openspec/change-proposals/research-roadmap-vNEXT.md"] = sources[
            "openspec/change-proposals/research-roadmap-v781-preserved-20261117.md"
        ]
        sources["research-roadmap.yaml"] = sources[
            "openspec/change-proposals/research-roadmap-v781-queue-preserved-20261117.yaml"
        ]
    if generation == 789:
        sources.update(
            {
                "openspec/change-proposals/research-roadmap-v789-preserved-20261121.md": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v789-preserved-20261121.md"
                    ),
                    sha256="sha256:3919f12ad042205f9603e7a9acc8420d908f8091084931ad9f75f8f4c1bc8158",
                ),
                "openspec/change-proposals/research-roadmap-v789-queue-preserved-20261121.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v789-queue-preserved-20261121.yaml"
                    ),
                    sha256="sha256:4348b28ecb3adc28c39d2406bf3a59e2a1fdcfbc6c922accdefc8f011788391f",
                ),
                "results/experiment_9269_v789_contract.json": dict(
                    path=str(ROOT / "results/experiment_9269_v789_contract.json"),
                    sha256="sha256:0d0aa11d171cf91085491cf59b6add32b221068d487e110e5b0c1a3009ca4e4e",
                ),
                "results/experiment_9270_v789_corpus_prefilter.json": dict(
                    path=str(ROOT / "results/experiment_9270_v789_corpus_prefilter.json"),
                    sha256="sha256:2c13ec623618640f04468164f27cb315fca3aba06c8d2ad888919e19130e6831",
                ),
                "results/experiment_9271_v789_forward_qualification.json": dict(
                    path=str(ROOT / "results/experiment_9271_v789_forward_qualification.json"),
                    sha256="sha256:6f593b2e0306410b78d9c5bd8cbf83e2147ce2cde04f205f3b0c6843427302c1",
                ),
                "results/experiment_9272_v789_victris_epo_trainer.json": dict(
                    path=str(ROOT / "results/experiment_9272_v789_victris_epo_trainer.json"),
                    sha256="sha256:a0372b2505d3e3e79cb1d85cc5a525bd00d4fe8967d1772751694aa89aaa941f",
                ),
                "results/experiment_9273_logit_runtime.json": dict(
                    path=str(ROOT / "results/experiment_9273_logit_runtime.json"),
                    sha256="sha256:f72298f2dc55f4f74ae40284bb6744cd7dfc650429293077c7b0f5f44bc6db67",
                ),
                "results/experiment_9282_v789_capstone.json": dict(
                    path=str(ROOT / "results/experiment_9282_v789_capstone.json"),
                    sha256=pin,
                ),
            }
        )
        for v789_slot in [
            "exp9269-contract",
            "exp9270-corpus-prefilter",
            "exp9272-victris-epo-trainer",
        ]:
            authenticated(work["values"][v789_slot]["value"]["work_reference"], read=False)
        from carnot.reporting import v789_capstone_evidence as _v789_cap_e

        for big_name in [
            "results/experiment_9255_v788_contract.json",
            "results/experiment_9256_v788_corpus_prefilter.json",
        ]:
            big_ref = sources[big_name]
            _v789_cap_e._PROJECTED_CACHE[big_ref["sha256"]] = _v789_cap_e.project(
                load_compact_primary(Path(big_ref["path"]))
            )
        sources["openspec/change-proposals/research-roadmap-vNEXT.md"] = sources[
            "openspec/change-proposals/research-roadmap-v789-preserved-20261121.md"
        ]
        sources["research-roadmap.yaml"] = sources[
            "openspec/change-proposals/research-roadmap-v789-queue-preserved-20261121.yaml"
        ]
    if generation == 790:
        sources.update(
            {
                "openspec/change-proposals/research-roadmap-v790-preserved-20261121.md": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v790-preserved-20261121.md"
                    ),
                    sha256="sha256:0e3a8aa4a99943731f3fb61db720aef24ba4d6e3f0f212414d974453c4466177",
                ),
                "openspec/change-proposals/research-roadmap-v790-queue-preserved-20261121.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v790-queue-preserved-20261121.yaml"
                    ),
                    sha256="sha256:aff1106937e83b41acf9c06016365331fc258921760c4ab189d2c2094cacea37",
                ),
                "results/experiment_9283_v790_contract.json": dict(
                    path=str(ROOT / "results/experiment_9283_v790_contract.json"),
                    sha256="sha256:d4bf95f104881bb708a43f8da346b8db2c4c3bdfb8501068788de9e7ebedd81f",
                ),
                "results/experiment_9284_validation_remediation.json": dict(
                    path=str(ROOT / "results/experiment_9284_validation_remediation.json"),
                    sha256="sha256:07d86a13739c07385f37d033fb1d278d9c7b86d812c8748b87724d9fa63ac0b2",
                ),
                "results/experiment_9286_v790_victris_ensemble_selfplay.json": dict(
                    path=str(ROOT / "results/experiment_9286_v790_victris_ensemble_selfplay.json"),
                    sha256="sha256:26f1e36b0334fa56bc03d995b5bd77066b763b33d406e6e353c9f2ee043e36c2",
                ),
                "results/experiment_9296_v790_capstone.json": dict(
                    path=str(ROOT / "results/experiment_9296_v790_capstone.json"),
                    sha256=pin,
                ),
            }
        )
        for v790_slot in [
            "exp9283-contract",
            "exp9286-victris-ensemble-selfplay",
        ]:
            authenticated(work["values"][v790_slot]["value"]["work_reference"], read=False)
        from carnot.reporting import v790_capstone_evidence as _v790_cap_e

        for big_name in [
            "results/experiment_9255_v788_contract.json",
            "results/experiment_9256_v788_corpus_prefilter.json",
        ]:
            big_ref = sources[big_name]
            _v790_cap_e._PROJECTED_CACHE[big_ref["sha256"]] = _v790_cap_e.project(
                load_compact_primary(Path(big_ref["path"]))
            )
        sources["openspec/change-proposals/research-roadmap-vNEXT.md"] = sources[
            "openspec/change-proposals/research-roadmap-v790-preserved-20261121.md"
        ]
        sources["research-roadmap.yaml"] = sources[
            "openspec/change-proposals/research-roadmap-v790-queue-preserved-20261121.yaml"
        ]
    if generation == 791:
        sources.update(
            {
                "openspec/change-proposals/v791-contract-inputs.json": dict(
                    path=str(ROOT / "openspec/change-proposals/v791-contract-inputs.json"),
                    sha256=_V791_CONFIG_PIN,
                ),
                "openspec/change-proposals/research-roadmap-v790-preserved-20261121.md": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v790-preserved-20261121.md"
                    ),
                    sha256="sha256:0e3a8aa4a99943731f3fb61db720aef24ba4d6e3f0f212414d974453c4466177",
                ),
                "openspec/change-proposals/research-roadmap-v790-queue-preserved-20261121.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v790-queue-preserved-20261121.yaml"
                    ),
                    sha256="sha256:aff1106937e83b41acf9c06016365331fc258921760c4ab189d2c2094cacea37",
                ),
                "openspec/change-proposals/research-roadmap-v791-queue-preserved-20261122.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v791-queue-preserved-20261122.yaml"
                    ),
                    sha256="sha256:c66d6fc81c758107f9042526ea6c5f1ec00945de083eaa78684b330d221724aa",
                ),
                "results/experiment_9296_v790_capstone.json": dict(
                    path=str(ROOT / "results/experiment_9296_v790_capstone.json"),
                    sha256=pin,
                ),
                "results/experiment_9297_v791_contract.json": dict(
                    path=str(ROOT / "results/experiment_9297_v791_contract.json"),
                    sha256="sha256:dc4fa4827bfd906141bff48ce9b336dfb36c2366186229585dd167c483bbe75c",
                ),
                "results/experiment_9298_validation_remediation.json": dict(
                    path=str(ROOT / "results/experiment_9298_validation_remediation.json"),
                    sha256="sha256:b7b973efc843ee1e122a948ab2daed9f82ca73a8fde3f12f1fceee74d286638c",
                ),
                "results/experiment_9300_v791_victris_conformal_belief_bot.json": dict(
                    path=str(
                        ROOT / "results/experiment_9300_v791_victris_conformal_belief_bot.json"
                    ),
                    sha256="sha256:0f0900b09a3d56852887208b9c3dd2f3fea8e3bf36466b4da4a0506338e06d80",
                ),
            }
        )
        for k_791 in (
            "results/experiment_9297_v791_contract.json",
            "results/experiment_9300_v791_victris_conformal_belief_bot.json",
        ):
            r_791 = sources[k_791]
            authenticated(r_791, read=False)
            d_791 = load_compact_primary(Path(r_791["path"]))
            authenticated(d_791["work_reference"], read=False)
        v791_target = _COLD_TERMINAL / "v791_research_complete.yaml"
        (
            authenticated(dict(path=str(v791_target), sha256=_V791_ARCHIVE_PIN), read=False)
            if v791_target.exists()
            else v791_target.write_bytes(
                (ROOT / "research-complete.yaml").read_bytes().split(b"- id: 2026.11.791\n", 1)[0]
            )
        )
        sources["research-complete.yaml"] = dict(path=str(v791_target), sha256=_V791_ARCHIVE_PIN)
        sources["openspec/change-proposals/research-roadmap-vNEXT.md"] = sources[
            "openspec/change-proposals/research-roadmap-v790-preserved-20261121.md"
        ]
        sources["research-roadmap.yaml"] = sources[
            "openspec/change-proposals/research-roadmap-v791-queue-preserved-20261122.yaml"
        ]
    if generation == 792:
        sources.update(
            {
                "openspec/change-proposals/v792-contract-inputs.json": dict(
                    path=str(ROOT / "openspec/change-proposals/v792-contract-inputs.json"),
                    sha256=_V792_CONFIG_PIN,
                ),
                "openspec/change-proposals/research-roadmap-v790-preserved-20261121.md": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v790-preserved-20261121.md"
                    ),
                    sha256="sha256:0e3a8aa4a99943731f3fb61db720aef24ba4d6e3f0f212414d974453c4466177",
                ),
                "openspec/change-proposals/research-roadmap-v790-queue-preserved-20261121.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v790-queue-preserved-20261121.yaml"
                    ),
                    sha256="sha256:aff1106937e83b41acf9c06016365331fc258921760c4ab189d2c2094cacea37",
                ),
                "openspec/change-proposals/research-roadmap-v791-queue-preserved-20261122.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v791-queue-preserved-20261122.yaml"
                    ),
                    sha256="sha256:c66d6fc81c758107f9042526ea6c5f1ec00945de083eaa78684b330d221724aa",
                ),
                "openspec/change-proposals/research-roadmap-v792-queue-preserved-20261122.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v792-queue-preserved-20261122.yaml"
                    ),
                    sha256="sha256:a4571bd4679c5e0b8bcdde184900f9749acaa961c69a808ae4670a9e8e06f468",
                ),
                "results/experiment_9296_v790_capstone.json": dict(
                    path=str(ROOT / "results/experiment_9296_v790_capstone.json"),
                    sha256=pin,
                ),
                "results/experiment_9297_v791_contract.json": dict(
                    path=str(ROOT / "results/experiment_9297_v791_contract.json"),
                    sha256="sha256:dc4fa4827bfd906141bff48ce9b336dfb36c2366186229585dd167c483bbe75c",
                ),
                "results/experiment_9298_validation_remediation.json": dict(
                    path=str(ROOT / "results/experiment_9298_validation_remediation.json"),
                    sha256="sha256:b7b973efc843ee1e122a948ab2daed9f82ca73a8fde3f12f1fceee74d286638c",
                ),
                "results/experiment_9300_v791_victris_conformal_belief_bot.json": dict(
                    path=str(
                        ROOT / "results/experiment_9300_v791_victris_conformal_belief_bot.json"
                    ),
                    sha256="sha256:0f0900b09a3d56852887208b9c3dd2f3fea8e3bf36466b4da4a0506338e06d80",
                ),
                "results/experiment_9311_v792_contract.json": dict(
                    path=str(ROOT / "results/experiment_9311_v792_contract.json"),
                    sha256="sha256:485f96af05600a1a09f2528a0c48369b77128651781b884167e7b48e79a27cee",
                ),
                "results/experiment_9312_validation_remediation.json": dict(
                    path=str(ROOT / "results/experiment_9312_validation_remediation.json"),
                    sha256="sha256:c7819ea84a48e67a38576eadeda00f89a37fa29c1329927c44f68c195ffe3057",
                ),
                "results/experiment_9314_v792_victris_td_calibration_replay.json": dict(
                    path=str(
                        ROOT / "results/experiment_9314_v792_victris_td_calibration_replay.json"
                    ),
                    sha256="sha256:b6fb1e37ce660a0068bab47e9980d6981d3a1cb60e0e0dc7ca73b850379706c9",
                ),
            }
        )
        for k_792 in (
            "results/experiment_9311_v792_contract.json",
            "results/experiment_9314_v792_victris_td_calibration_replay.json",
        ):
            r_792 = sources[k_792]
            authenticated(r_792, read=False)
            d_792 = load_compact_primary(Path(r_792["path"]))
            authenticated(d_792["work_reference"], read=False)
        v792_target = _COLD_TERMINAL / "v792_research_complete.yaml"
        (
            authenticated(dict(path=str(v792_target), sha256=_V792_ARCHIVE_PIN), read=False)
            if v792_target.exists()
            else v792_target.write_bytes(
                (ROOT / "research-complete.yaml").read_bytes().split(b"- id: 2026.11.792\n", 1)[0]
            )
        )
        sources["research-complete.yaml"] = dict(path=str(v792_target), sha256=_V792_ARCHIVE_PIN)
        sources["openspec/change-proposals/research-roadmap-vNEXT.md"] = sources[
            "openspec/change-proposals/research-roadmap-v790-preserved-20261121.md"
        ]
        sources["research-roadmap.yaml"] = sources[
            "openspec/change-proposals/research-roadmap-v792-queue-preserved-20261122.yaml"
        ]
    if generation == 793:
        sources.update(
            {
                "openspec/change-proposals/v793-contract-inputs.json": dict(
                    path=str(ROOT / "openspec/change-proposals/v793-contract-inputs.json"),
                    sha256=_V793_CONFIG_PIN,
                ),
                "openspec/change-proposals/research-roadmap-v790-preserved-20261121.md": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v790-preserved-20261121.md"
                    ),
                    sha256="sha256:0e3a8aa4a99943731f3fb61db720aef24ba4d6e3f0f212414d974453c4466177",
                ),
                "openspec/change-proposals/research-roadmap-v790-queue-preserved-20261121.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v790-queue-preserved-20261121.yaml"
                    ),
                    sha256="sha256:aff1106937e83b41acf9c06016365331fc258921760c4ab189d2c2094cacea37",
                ),
                "openspec/change-proposals/research-roadmap-v791-queue-preserved-20261122.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v791-queue-preserved-20261122.yaml"
                    ),
                    sha256="sha256:c66d6fc81c758107f9042526ea6c5f1ec00945de083eaa78684b330d221724aa",
                ),
                "openspec/change-proposals/research-roadmap-v792-queue-preserved-20261122.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v792-queue-preserved-20261122.yaml"
                    ),
                    sha256="sha256:a4571bd4679c5e0b8bcdde184900f9749acaa961c69a808ae4670a9e8e06f468",
                ),
                "openspec/change-proposals/research-roadmap-v793-preserved-20261123.md": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v793-preserved-20261123.md"
                    ),
                    sha256="sha256:ee5b626373ab752d0e61159e08d51221f4346563a1e1aacef4ee60974190570d",
                ),
                "openspec/change-proposals/research-roadmap-v793-queue-preserved-20261123.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v793-queue-preserved-20261123.yaml"
                    ),
                    sha256="sha256:0ac9200effebb9f6211452203cf86856ad942b75a558cf2be6e8ca29521ca5cd",
                ),
                "results/experiment_9296_v790_capstone.json": dict(
                    path=str(ROOT / "results/experiment_9296_v790_capstone.json"),
                    sha256=pin,
                ),
                "results/experiment_9297_v791_contract.json": dict(
                    path=str(ROOT / "results/experiment_9297_v791_contract.json"),
                    sha256="sha256:dc4fa4827bfd906141bff48ce9b336dfb36c2366186229585dd167c483bbe75c",
                ),
                "results/experiment_9298_validation_remediation.json": dict(
                    path=str(ROOT / "results/experiment_9298_validation_remediation.json"),
                    sha256="sha256:b7b973efc843ee1e122a948ab2daed9f82ca73a8fde3f12f1fceee74d286638c",
                ),
                "results/experiment_9300_v791_victris_conformal_belief_bot.json": dict(
                    path=str(
                        ROOT / "results/experiment_9300_v791_victris_conformal_belief_bot.json"
                    ),
                    sha256="sha256:0f0900b09a3d56852887208b9c3dd2f3fea8e3bf36466b4da4a0506338e06d80",
                ),
                "results/experiment_9311_v792_contract.json": dict(
                    path=str(ROOT / "results/experiment_9311_v792_contract.json"),
                    sha256="sha256:485f96af05600a1a09f2528a0c48369b77128651781b884167e7b48e79a27cee",
                ),
                "results/experiment_9312_validation_remediation.json": dict(
                    path=str(ROOT / "results/experiment_9312_validation_remediation.json"),
                    sha256="sha256:c7819ea84a48e67a38576eadeda00f89a37fa29c1329927c44f68c195ffe3057",
                ),
                "results/experiment_9314_v792_victris_td_calibration_replay.json": dict(
                    path=str(
                        ROOT / "results/experiment_9314_v792_victris_td_calibration_replay.json"
                    ),
                    sha256="sha256:b6fb1e37ce660a0068bab47e9980d6981d3a1cb60e0e0dc7ca73b850379706c9",
                ),
                "results/experiment_9325_v793_contract.json": dict(
                    path=str(ROOT / "results/experiment_9325_v793_contract.json"),
                    sha256="sha256:73d76058dd920005543c2fa396258a91aeb67733182d2c72aa81a7712a220de9",
                ),
                "results/experiment_9326_v793_validation_remediation.json": dict(
                    path=str(ROOT / "results/experiment_9326_v793_validation_remediation.json"),
                    sha256="sha256:b890aeb3fdc3e575e054d01b9176a563a3681bd748826e363b7d68119cd2c4a6",
                ),
                "results/experiment_9327_forward_qualification.json": dict(
                    path=str(ROOT / "results/experiment_9327_forward_qualification.json"),
                    sha256="sha256:5d698d50669f23a66727f75501fc75cb451d1b1c3314d1b1977573327342c750",
                ),
            }
        )
        for k_793 in (
            "results/experiment_9311_v792_contract.json",
            "results/experiment_9314_v792_victris_td_calibration_replay.json",
            "results/experiment_9325_v793_contract.json",
        ):
            r_793 = sources[k_793]
            authenticated(r_793, read=False)
            d_793 = load_compact_primary(Path(r_793["path"]))
            authenticated(d_793["work_reference"], read=False)
        v793_target = _COLD_TERMINAL / "v793_research_complete.yaml"
        (
            authenticated(dict(path=str(v793_target), sha256=_V793_ARCHIVE_PIN), read=False)
            if v793_target.exists()
            else v793_target.write_bytes(
                (ROOT / "research-complete.yaml").read_bytes().split(b"- id: 2026.11.793\n", 1)[0]
            )
        )
        sources["research-complete.yaml"] = dict(path=str(v793_target), sha256=_V793_ARCHIVE_PIN)
        sources["openspec/change-proposals/research-roadmap-vNEXT.md"] = sources[
            "openspec/change-proposals/research-roadmap-v793-preserved-20261123.md"
        ]
        sources["research-roadmap.yaml"] = sources[
            "openspec/change-proposals/research-roadmap-v793-queue-preserved-20261123.yaml"
        ]
    if generation == 805:
        sources.update(
            {
                "openspec/change-proposals/v805-contract-inputs.json": dict(
                    path=str(ROOT / "openspec/change-proposals/v805-contract-inputs.json"),
                    sha256=_V805_CONFIG_PIN,
                ),
                "openspec/change-proposals/v805-capstone-inputs.json": dict(
                    path=str(ROOT / "openspec/change-proposals/v805-capstone-inputs.json"),
                    sha256=_V805_CAPSTONE_CONFIG_PIN,
                ),
                "openspec/change-proposals/research-roadmap-v805-preserved-20261128.md": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v805-preserved-20261128.md"
                    ),
                    sha256="sha256:77441db3ccf25f8942b26b3165b140489389d8b12a83ff7a82810dfa8bbfbca1",
                ),
                "openspec/change-proposals/research-roadmap-v805-queue-preserved-20261128.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v805-queue-preserved-20261128.yaml"
                    ),
                    sha256="sha256:c179b01c3ec2de7d439ad290cfb2799e9068770398cc869b016fe9444940d3a0",
                ),
                "results/experiment_9493_v805_contract.json": dict(
                    path=str(ROOT / "results/experiment_9493_v805_contract.json"),
                    sha256="sha256:da93b8990b9e8338b3f02e95bfd1c6f2e79d780cf25b19216dbc9059742f91ab",
                ),
                "results/experiment_9496_v805_victris_cfr_opponent_search.json": dict(
                    path=str(
                        ROOT / "results/experiment_9496_v805_victris_cfr_opponent_search.json"
                    ),
                    sha256="sha256:e1132e0edfe4a31d40a74ca8bb79aadfd344210bdcf24d21f2e5e865f03a6e2e",
                ),
                "results/experiment_9506_v805_capstone.json": dict(
                    path=str(ROOT / "results/experiment_9506_v805_capstone.json"),
                    sha256=pin,
                ),
            }
        )
        for v805_slot in [
            "exp9493-contract",
            "exp9496-victris-cfr-opponent-search",
        ]:
            authenticated(work["values"][v805_slot]["value"]["work_reference"], read=False)
        v805_target = _COLD_TERMINAL / "v805_research_complete.yaml"
        (
            authenticated(dict(path=str(v805_target), sha256=_V805_ARCHIVE_PIN), read=False)
            if v805_target.exists()
            else v805_target.write_bytes(
                (ROOT / "research-complete.yaml").read_bytes().split(b"- id: 2026.11.805\n", 1)[0]
            )
        )
        sources["research-complete.yaml"] = dict(path=str(v805_target), sha256=_V805_ARCHIVE_PIN)
        sources["openspec/change-proposals/research-roadmap-vNEXT.md"] = sources[
            "openspec/change-proposals/research-roadmap-v805-preserved-20261128.md"
        ]
        sources["research-roadmap.yaml"] = sources[
            "openspec/change-proposals/research-roadmap-v805-queue-preserved-20261128.yaml"
        ]
    if generation == 806:
        sources.update(
            {
                "openspec/change-proposals/v806-contract-inputs.json": dict(
                    path=str(ROOT / "openspec/change-proposals/v806-contract-inputs.json"),
                    sha256=_V806_CONFIG_PIN,
                ),
                "openspec/change-proposals/v806-capstone-inputs.json": dict(
                    path=str(ROOT / "openspec/change-proposals/v806-capstone-inputs.json"),
                    sha256=_V806_CAPSTONE_CONFIG_PIN,
                ),
                "openspec/change-proposals/research-roadmap-v806-preserved-20261128.md": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v806-preserved-20261128.md"
                    ),
                    sha256="sha256:555943f4feb5eee62ae435a99772f6516190964b45f77202f5826aa34c461b69",
                ),
                "openspec/change-proposals/research-roadmap-v806-queue-preserved-20261128.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v806-queue-preserved-20261128.yaml"
                    ),
                    sha256="sha256:f9ee0158d2aabda7edcd312662290cfc4c5194c271259077d87fbd3587b5a1ac",
                ),
                "results/experiment_9507_v806_contract.json": dict(
                    path=str(ROOT / "results/experiment_9507_v806_contract.json"),
                    sha256="sha256:13b38012072031fb08a82b59f27edda10d71773cd3a50767d4dba3edf0af3a86",
                ),
                "results/experiment_9510_v806_victris_consistent_exploitation.json": dict(
                    path=str(
                        ROOT / "results/experiment_9510_v806_victris_consistent_exploitation.json"
                    ),
                    sha256="sha256:20d53555b80619286d2b7de50db12ce006f7d3461195f40442446ef8837e1f4f",
                ),
                "results/experiment_9520_v806_capstone.json": dict(
                    path=str(ROOT / "results/experiment_9520_v806_capstone.json"),
                    sha256=pin,
                ),
            }
        )
        for v806_slot in [
            "exp9507-contract",
            "exp9510-victris-consistent-exploitation",
        ]:
            authenticated(work["values"][v806_slot]["value"]["work_reference"], read=False)
        v806_target = _COLD_TERMINAL / "v806_research_complete.yaml"
        (
            authenticated(dict(path=str(v806_target), sha256=_V806_ARCHIVE_PIN), read=False)
            if v806_target.exists()
            else v806_target.write_bytes(
                (ROOT / "research-complete.yaml").read_bytes().split(b"- id: 2026.11.806\n", 1)[0]
            )
        )
        sources["research-complete.yaml"] = dict(path=str(v806_target), sha256=_V806_ARCHIVE_PIN)
        sources["openspec/change-proposals/research-roadmap-vNEXT.md"] = sources[
            "openspec/change-proposals/research-roadmap-v806-preserved-20261128.md"
        ]
        sources["research-roadmap.yaml"] = sources[
            "openspec/change-proposals/research-roadmap-v806-queue-preserved-20261128.yaml"
        ]
    if generation == 807:
        sources.update(
            {
                "openspec/change-proposals/v807-contract-inputs.json": dict(
                    path=str(ROOT / "openspec/change-proposals/v807-contract-inputs.json"),
                    sha256=_V807_CONFIG_PIN,
                ),
                "openspec/change-proposals/v807-capstone-inputs.json": dict(
                    path=str(ROOT / "openspec/change-proposals/v807-capstone-inputs.json"),
                    sha256=_V807_CAPSTONE_CONFIG_PIN,
                ),
                "openspec/change-proposals/research-roadmap-v807-preserved-20261128.md": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v807-preserved-20261128.md"
                    ),
                    sha256="sha256:42c54d7f274d3128a380635d3c44247628267845f33c6d7a89b3656b5bb605c9",
                ),
                "openspec/change-proposals/research-roadmap-v807-queue-preserved-20261128.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v807-queue-preserved-20261128.yaml"
                    ),
                    sha256="sha256:6dbce6f97477e7b66470aa8c753b690b39bc8e7727046d52a3c0c8205fc15b5d",
                ),
                "results/experiment_9521_v807_contract.json": dict(
                    path=str(ROOT / "results/experiment_9521_v807_contract.json"),
                    sha256="sha256:d13cd7dc2c3c6c68c51319e29a27cb03f0452eacb761a7dbc5b2867845a44431",
                ),
                "results/experiment_9524_v807_victris_depth_limited_counter.json": dict(
                    path=str(
                        ROOT / "results/experiment_9524_v807_victris_depth_limited_counter.json"
                    ),
                    sha256="sha256:d7fd8c95520f86f55fd01d47b1a423f922beb5ee1c225f3ef4e12afaccdc975d",
                ),
                "results/experiment_9534_v807_capstone.json": dict(
                    path=str(ROOT / "results/experiment_9534_v807_capstone.json"),
                    sha256=pin,
                ),
            }
        )
        for v807_slot in [
            "exp9521-contract",
            "exp9524-victris-depth-limited-counter",
        ]:
            authenticated(work["values"][v807_slot]["value"]["work_reference"], read=False)
        v807_target = _COLD_TERMINAL / "v807_research_complete.yaml"
        (
            authenticated(dict(path=str(v807_target), sha256=_V807_ARCHIVE_PIN), read=False)
            if v807_target.exists()
            else v807_target.write_bytes(
                (ROOT / "research-complete.yaml").read_bytes().split(b"- id: 2026.11.807\n", 1)[0]
            )
        )
        sources["research-complete.yaml"] = dict(path=str(v807_target), sha256=_V807_ARCHIVE_PIN)
        sources["openspec/change-proposals/research-roadmap-vNEXT.md"] = sources[
            "openspec/change-proposals/research-roadmap-v807-preserved-20261128.md"
        ]
        sources["research-roadmap.yaml"] = sources[
            "openspec/change-proposals/research-roadmap-v807-queue-preserved-20261128.yaml"
        ]
    if generation == 808:
        sources.update(
            {
                "openspec/change-proposals/v808-contract-inputs.json": dict(
                    path=str(ROOT / "openspec/change-proposals/v808-contract-inputs.json"),
                    sha256=_V808_CONFIG_PIN,
                ),
                "openspec/change-proposals/v808-capstone-inputs.json": dict(
                    path=str(ROOT / "openspec/change-proposals/v808-capstone-inputs.json"),
                    sha256=_V808_CAPSTONE_CONFIG_PIN,
                ),
                "openspec/change-proposals/research-roadmap-v808-preserved-20261129.md": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v808-preserved-20261129.md"
                    ),
                    sha256="sha256:6d008777752dce0233542b6e46ec1a2e87c05e964aa207cb9aaa91a9e99270f4",
                ),
                "openspec/change-proposals/research-roadmap-v808-queue-preserved-20261129.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v808-queue-preserved-20261129.yaml"
                    ),
                    sha256="sha256:69697164402553b57cc2e346539411855139450f2fd90b5d0872adcc651652c8",
                ),
                "results/experiment_9535_v808_contract.json": dict(
                    path=str(ROOT / "results/experiment_9535_v808_contract.json"),
                    sha256="sha256:f08126f1b6b0f7b00036537fa33a5373d955b9c22d0f0bf07cdd91dc97584994",
                ),
                "results/experiment_9538_v808_victris_imperfect_recall_rm.json": dict(
                    path=str(
                        ROOT / "results/experiment_9538_v808_victris_imperfect_recall_rm.json"
                    ),
                    sha256="sha256:8367b64122ce7f7e213a9334f35aae58545e6aebc89a3953c64f2e1be943f974",
                ),
                "results/experiment_9548_v808_capstone.json": dict(
                    path=str(ROOT / "results/experiment_9548_v808_capstone.json"),
                    sha256=pin,
                ),
            }
        )
        for v808_slot in [
            "exp9535-contract",
            "exp9538-victris-imperfect-recall-rm",
        ]:
            authenticated(work["values"][v808_slot]["value"]["work_reference"], read=False)
        v808_target = _COLD_TERMINAL / "v808_research_complete.yaml"
        (
            authenticated(dict(path=str(v808_target), sha256=_V808_ARCHIVE_PIN), read=False)
            if v808_target.exists()
            else v808_target.write_bytes(
                (ROOT / "research-complete.yaml").read_bytes().split(b"- id: 2026.11.808\n", 1)[0]
            )
        )
        sources["research-complete.yaml"] = dict(path=str(v808_target), sha256=_V808_ARCHIVE_PIN)
        sources["openspec/change-proposals/research-roadmap-vNEXT.md"] = sources[
            "openspec/change-proposals/research-roadmap-v808-preserved-20261129.md"
        ]
        sources["research-roadmap.yaml"] = sources[
            "openspec/change-proposals/research-roadmap-v808-queue-preserved-20261129.yaml"
        ]
    if generation == 809:
        sources.update(
            {
                "openspec/change-proposals/v809-contract-inputs.json": dict(
                    path=str(ROOT / "openspec/change-proposals/v809-contract-inputs.json"),
                    sha256=_V809_CONFIG_PIN,
                ),
                "openspec/change-proposals/v809-capstone-inputs.json": dict(
                    path=str(ROOT / "openspec/change-proposals/v809-capstone-inputs.json"),
                    sha256=_V809_CAPSTONE_CONFIG_PIN,
                ),
                "openspec/change-proposals/research-roadmap-v809-preserved-20261129.md": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v809-preserved-20261129.md"
                    ),
                    sha256="sha256:3e465c21320495432b8109571fc9d80ed810d2b38feb2465a7bf0a5748bc0726",
                ),
                "openspec/change-proposals/research-roadmap-v809-queue-preserved-20261129.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v809-queue-preserved-20261129.yaml"
                    ),
                    sha256="sha256:117fbae08c664c9eafeac7102aa4821a2dd119ad5a7e207f44c191102ca01af7",
                ),
                "results/experiment_9549_v809_contract.json": dict(
                    path=str(ROOT / "results/experiment_9549_v809_contract.json"),
                    sha256="sha256:0c07a265128bc776feab0d2bcd46d6fc2d322de1e6212112fa2a5c611ef13ad5",
                ),
                "results/experiment_9550_v809_validation_closure.json": dict(
                    path=str(ROOT / "results/experiment_9550_v809_validation_closure.json"),
                    sha256="sha256:8d57bc4fc7b4ca4740a5cfdd7f5506423610ee5b79804083eea4965dfded2983",
                ),
                "results/experiment_9551_v809_forward_qualification.json": dict(
                    path=str(ROOT / "results/experiment_9551_v809_forward_qualification.json"),
                    sha256="sha256:b9679a4419fb3c761938c58c9f9e7166d9d1ad92f4b999469aff6a1b946c6e43",
                ),
                "results/experiment_9552_v809_victris_alternating_prm.json": dict(
                    path=str(ROOT / "results/experiment_9552_v809_victris_alternating_prm.json"),
                    sha256="sha256:77f04c49b24149b47bf50120596731abd8c982454295ea549f520becc64ec00b",
                ),
                "results/experiment_9553_logit_runtime.json": dict(
                    path=str(ROOT / "results/experiment_9553_logit_runtime.json"),
                    sha256="sha256:e562a8d93da3acb314557bfce2f04ed1505f516131cae098ee5494979b5fd431",
                ),
                "results/experiment_9562_v809_capstone.json": dict(
                    path=str(ROOT / "results/experiment_9562_v809_capstone.json"),
                    sha256=pin,
                ),
            }
        )
        for v809_slot in [
            "exp9549-contract",
            "exp9550-validation-closure",
            "exp9552-victris-alternating-prm",
        ]:
            authenticated(work["values"][v809_slot]["value"]["work_reference"], read=False)
        v809_target = _COLD_TERMINAL / "v809_research_complete.yaml"
        (
            authenticated(dict(path=str(v809_target), sha256=_V809_ARCHIVE_PIN), read=False)
            if v809_target.exists()
            else v809_target.write_bytes(
                (ROOT / "research-complete.yaml").read_bytes().split(b"- id: 2026.11.809\n", 1)[0]
            )
        )
        sources["research-complete.yaml"] = dict(path=str(v809_target), sha256=_V809_ARCHIVE_PIN)
        sources["openspec/change-proposals/research-roadmap-vNEXT.md"] = sources[
            "openspec/change-proposals/research-roadmap-v809-preserved-20261129.md"
        ]
        sources["research-roadmap.yaml"] = sources[
            "openspec/change-proposals/research-roadmap-v809-queue-preserved-20261129.yaml"
        ]
    if generation == 810:
        sources.update(
            {
                "openspec/change-proposals/v810-contract-inputs.json": dict(
                    path=str(ROOT / "openspec/change-proposals/v810-contract-inputs.json"),
                    sha256=_V810_CONFIG_PIN,
                ),
                "openspec/change-proposals/v810-capstone-inputs.json": dict(
                    path=str(ROOT / "openspec/change-proposals/v810-capstone-inputs.json"),
                    sha256=_V810_CAPSTONE_CONFIG_PIN,
                ),
                "openspec/change-proposals/research-roadmap-v810-preserved-20261129.md": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v810-preserved-20261129.md"
                    ),
                    sha256="sha256:2d1cfe7d2d9e39c39625234a87467e78fa68e031acbf8de1e28a43625f084f6e",
                ),
                "openspec/change-proposals/research-roadmap-v810-queue-preserved-20261129.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v810-queue-preserved-20261129.yaml"
                    ),
                    sha256="sha256:708a4a32723ddbf3931805a66c35478f6480efc5ed01a1c5cc6cb3be2c1c6e71",
                ),
                "results/experiment_9563_v810_contract.json": dict(
                    path=str(ROOT / "results/experiment_9563_v810_contract.json"),
                    sha256="sha256:47f5a6e8515eb59ddf74a474ac6e32c9783c5114f3c8e0d2fffae2f0c07bbb42",
                ),
                "results/experiment_9564_v810_union_remediation.json": dict(
                    path=str(ROOT / "results/experiment_9564_v810_union_remediation.json"),
                    sha256="sha256:626bd1eb597a0d8d931c7eeb157092c09fe8cb84cd1a6a05a3aedaaa4b2d18e4",
                ),
                "results/experiment_9565_forward_qualification.json": dict(
                    path=str(ROOT / "results/experiment_9565_forward_qualification.json"),
                    sha256="sha256:5bae8239e18495bcb999727d77e5805c2451ae70f558f0ac3e84c00f626adc0a",
                ),
                "results/experiment_9566_v810_victris_constrained_rm.json": dict(
                    path=str(ROOT / "results/experiment_9566_v810_victris_constrained_rm.json"),
                    sha256="sha256:e512c262a19538c71a8213ea2157d6acc03bce4b8e2ade179a8633f09b3500d7",
                ),
                "results/experiment_9576_v810_capstone.json": dict(
                    path=str(ROOT / "results/experiment_9576_v810_capstone.json"),
                    sha256=pin,
                ),
            }
        )
        for v810_slot in [
            "exp9563-contract",
            "exp9564-union-remediation",
            "exp9566-victris-constrained-rm",
        ]:
            authenticated(work["values"][v810_slot]["value"]["work_reference"], read=False)
        v810_target = _COLD_TERMINAL / "v810_research_complete.yaml"
        (
            authenticated(dict(path=str(v810_target), sha256=_V810_ARCHIVE_PIN), read=False)
            if v810_target.exists()
            else v810_target.write_bytes(
                (ROOT / "research-complete.yaml").read_bytes().split(b"- id: 2026.11.810\n", 1)[0]
            )
        )
        sources["research-complete.yaml"] = dict(path=str(v810_target), sha256=_V810_ARCHIVE_PIN)
        sources["openspec/change-proposals/research-roadmap-vNEXT.md"] = sources[
            "openspec/change-proposals/research-roadmap-v810-preserved-20261129.md"
        ]
        sources["research-roadmap.yaml"] = sources[
            "openspec/change-proposals/research-roadmap-v810-queue-preserved-20261129.yaml"
        ]
    if generation == 811:
        sources.update(
            {
                "openspec/change-proposals/v811-contract-inputs.json": dict(
                    path=str(ROOT / "openspec/change-proposals/v811-contract-inputs.json"),
                    sha256=_V811_CONFIG_PIN,
                ),
                "openspec/change-proposals/v811-capstone-inputs.json": dict(
                    path=str(ROOT / "openspec/change-proposals/v811-capstone-inputs.json"),
                    sha256=_V811_CAPSTONE_CONFIG_PIN,
                ),
                "openspec/change-proposals/research-roadmap-v811-preserved-20261130.md": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v811-preserved-20261130.md"
                    ),
                    sha256="sha256:d3862a0dff8fedfd360786345249bf9e53656d61baa59ef4d10ac97f67cb012c",
                ),
                "openspec/change-proposals/research-roadmap-v811-queue-preserved-20261130.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v811-queue-preserved-20261130.yaml"
                    ),
                    sha256="sha256:3a6919d641c7543352cd0c746511d9c31145010873db4bd7b4b8e61c776449ef",
                ),
                "results/experiment_9577_v811_contract.json": dict(
                    path=str(ROOT / "results/experiment_9577_v811_contract.json"),
                    sha256="sha256:c959932bdaa7ad8db71f9339327ab3f0b92231645c61b7b762c172c4d10a5486",
                ),
                "results/experiment_9578_union_remediation.json": dict(
                    path=str(ROOT / "results/experiment_9578_union_remediation.json"),
                    sha256="sha256:44f81ada5826e8eb3640da3a6504e07afaa07671c06697b5413c49bc10b244db",
                ),
                "results/experiment_9580_v811_victris_optimal_alt_regret.json": dict(
                    path=str(ROOT / "results/experiment_9580_v811_victris_optimal_alt_regret.json"),
                    sha256="sha256:2c0a5a958c1bca352214ffb1b2d7da1b6a2df33e32cce77884968dec86600d0e",
                ),
                "results/experiment_9590_v811_capstone.json": dict(
                    path=str(ROOT / "results/experiment_9590_v811_capstone.json"),
                    sha256=pin,
                ),
            }
        )
        for v811_slot in [
            "exp9577-contract",
            "exp9580-victris-optimal-alt-regret",
        ]:
            authenticated(work["values"][v811_slot]["value"]["work_reference"], read=False)
        v811_target = _COLD_TERMINAL / "v811_research_complete.yaml"
        (
            authenticated(dict(path=str(v811_target), sha256=_V811_ARCHIVE_PIN), read=False)
            if v811_target.exists()
            else v811_target.write_bytes(
                (ROOT / "research-complete.yaml").read_bytes().split(b"- id: 2026.11.811\n", 1)[0]
            )
        )
        sources["research-complete.yaml"] = dict(path=str(v811_target), sha256=_V811_ARCHIVE_PIN)
        sources["openspec/change-proposals/research-roadmap-vNEXT.md"] = sources[
            "openspec/change-proposals/research-roadmap-v811-preserved-20261130.md"
        ]
        sources["research-roadmap.yaml"] = sources[
            "openspec/change-proposals/research-roadmap-v811-queue-preserved-20261130.yaml"
        ]
    if generation in {785, 786, 787}:
        sources.update(
            {
                "openspec/change-proposals/research-roadmap-v786-preserved-20261120.md": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v786-preserved-20261120.md"
                    ),
                    sha256="sha256:a1c32ac1892b59219fe288446020893822350f866781f89a39088b76d1b7c763",
                ),
                "openspec/change-proposals/research-roadmap-v786-queue-preserved-20261120.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v786-queue-preserved-20261120.yaml"
                    ),
                    sha256="sha256:2681afbc366b7282955350ecfbedf5d4b932d8dae58c32ca0ea329672356c8ec",
                ),
                "results/experiment_9240_v786_capstone.json": dict(
                    path=str(ROOT / "results/experiment_9240_v786_capstone.json"),
                    sha256=pin,
                ),
            }
        )
    if generation == 787:
        sources.update(
            {
                "openspec/change-proposals/v787-contract-inputs.json": dict(
                    path=str(ROOT / "openspec/change-proposals/v787-contract-inputs.json"),
                    sha256=_V787_CONFIG_PIN,
                ),
                "openspec/change-proposals/research-roadmap-v787-preserved-20261120.md": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v787-preserved-20261120.md"
                    ),
                    sha256="sha256:27e73f05af455de93477bd14f74a6e9c238724a6a5959cc66f33278aeaaea23a",
                ),
                "openspec/change-proposals/research-roadmap-v787-queue-preserved-20261120.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v787-queue-preserved-20261120.yaml"
                    ),
                    sha256="sha256:37442df99c095e1288d96f8e84e0f425838f4f8042d328d6f15b3a00ec78eec2",
                ),
                "results/experiment_9241_v787_contract.json": dict(
                    path=str(ROOT / "results/experiment_9241_v787_contract.json"),
                    sha256="sha256:32cdfef7df5fb0b829ef9eba8d68a44a0e6b7947afbd402d24129dae27a92f5b",
                ),
                "results/experiment_9242_corpus_prefilter.json": dict(
                    path=str(ROOT / "results/experiment_9242_corpus_prefilter.json"),
                    sha256="sha256:9e5cf741802b6c1202c6bbbb5ff3b008929d2fbd39b079ff64a00a2d50e63063",
                ),
                "results/experiment_9244_v787_conformal_risk_protocol.json": dict(
                    path=str(ROOT / "results/experiment_9244_v787_conformal_risk_protocol.json"),
                    sha256="sha256:36890bc36e8a84c4d91b8d8bff2d60698de061938f591dafbf7845c38fe2e693",
                ),
            }
        )
        for k_787 in (
            "results/experiment_9241_v787_contract.json",
            "results/experiment_9244_v787_conformal_risk_protocol.json",
        ):
            r_787 = sources[k_787]
            authenticated(r_787, read=False)
            d_787 = _JSON_CACHE.get(r_787["sha256"]) or _JSON_CACHE.setdefault(
                r_787["sha256"], json.loads(authenticated(r_787))
            )
            authenticated(d_787["work_reference"], read=False)
        v787_target = _COLD_TERMINAL / "v787_research_complete.yaml"
        (
            authenticated(dict(path=str(v787_target), sha256=_V787_ARCHIVE_PIN), read=False)
            if v787_target.exists()
            else v787_target.write_bytes(
                (ROOT / "research-complete.yaml").read_bytes().split(b"- id: 2026.11.787\n", 1)[0]
            )
        )
        sources["research-complete.yaml"] = dict(path=str(v787_target), sha256=_V787_ARCHIVE_PIN)
        sources["openspec/change-proposals/research-roadmap-vNEXT.md"] = sources[
            "openspec/change-proposals/research-roadmap-v787-preserved-20261120.md"
        ]
        sources["research-roadmap.yaml"] = sources[
            "openspec/change-proposals/research-roadmap-v787-queue-preserved-20261120.yaml"
        ]
    if generation == 788:
        sources.update(
            {
                "openspec/change-proposals/research-roadmap-v788-preserved-20261121.md": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v788-preserved-20261121.md"
                    ),
                    sha256="sha256:c7b13576b7bf8c46c51410dc9905c26924c02e75c4f509ebea3ae8bf31f897cd",
                ),
                "openspec/change-proposals/research-roadmap-v788-queue-preserved-20261121.yaml": dict(
                    path=str(
                        ROOT
                        / "openspec/change-proposals/research-roadmap-v788-queue-preserved-20261121.yaml"
                    ),
                    sha256="sha256:bbf68a85425cde6bf1328dae29db817d2db38b8b26cf809ce139e7d13a8d675b",
                ),
                "results/experiment_9255_v788_contract.json": dict(
                    path=str(ROOT / "results/experiment_9255_v788_contract.json"),
                    sha256="sha256:7c669d5df1331eb5d22211d22bca58db4959b76af6abcaa814ca5de5a5ea24ef",
                ),
                "results/experiment_9256_v788_corpus_prefilter.json": dict(
                    path=str(ROOT / "results/experiment_9256_v788_corpus_prefilter.json"),
                    sha256="sha256:d1ac40d315f6a740c5cb30d853045f6c92ed51d2cebeef14e09b7b945f17481a",
                ),
                "results/experiment_9257_forward_qualification.json": dict(
                    path=str(ROOT / "results/experiment_9257_forward_qualification.json"),
                    sha256="sha256:10bbcaf0b653f5b8b73f55393af7f8b805520316dc211911a089603c01b86ac6",
                ),
                "results/experiment_9258_v788_victris_energy_bot.json": dict(
                    path=str(ROOT / "results/experiment_9258_v788_victris_energy_bot.json"),
                    sha256="sha256:7c66714ad53ba5c88e38a94df68a74ab808f0b1773c3ce1f062d93b927ec5640",
                ),
                "results/experiment_9268_v788_capstone.json": dict(
                    path=str(ROOT / "results/experiment_9268_v788_capstone.json"),
                    sha256=pin,
                ),
            }
        )
        authenticated(work["values"]["exp9255-contract"]["value"]["work_reference"], read=False)
        authenticated(
            work["values"]["exp9258-victris-energy-bot"]["value"]["work_reference"], read=False
        )
        from carnot.reporting import v788_capstone_evidence as _v788_cap_e

        for big_name in [
            "results/experiment_9255_v788_contract.json",
            "results/experiment_9256_v788_corpus_prefilter.json",
        ]:
            big_ref = sources[big_name]
            _v788_cap_e._PROJECTED_CACHE[big_ref["sha256"]] = _v788_cap_e.project(
                load_compact_primary(Path(big_ref["path"]))
            )
        sources["openspec/change-proposals/research-roadmap-vNEXT.md"] = sources[
            "openspec/change-proposals/research-roadmap-v788-preserved-20261121.md"
        ]
        sources["research-roadmap.yaml"] = sources[
            "openspec/change-proposals/research-roadmap-v788-queue-preserved-20261121.yaml"
        ]
    if generation == 786:
        sources["openspec/change-proposals/research-roadmap-vNEXT.md"] = sources[
            "openspec/change-proposals/research-roadmap-v786-preserved-20261120.md"
        ]
        sources["research-roadmap.yaml"] = sources[
            "openspec/change-proposals/research-roadmap-v786-queue-preserved-20261120.yaml"
        ]
    if generation == 785:
        r_9222 = sources["results/experiment_9222_v785_contract.json"]
        authenticated(r_9222, read=False)
        d_9222 = _JSON_CACHE.get(r_9222["sha256"]) or _JSON_CACHE.setdefault(
            r_9222["sha256"], json.loads(authenticated(r_9222))
        )
        authenticated(d_9222["work_reference"], read=False)
        v785_archive = authenticated(sources["research-complete.yaml"]).split(
            b"- id: 2026.11.785\n", 1
        )[0]
        v785_target = _COLD_TERMINAL / "v785_research_complete.yaml"
        (
            authenticated(dict(path=str(v785_target), sha256=_V785_ARCHIVE_PIN), read=False)
            if v785_target.exists()
            else v785_target.write_bytes(v785_archive)
        )
        sources["research-complete.yaml"] = dict(path=str(v785_target), sha256=_V785_ARCHIVE_PIN)
        sources["openspec/change-proposals/research-roadmap-vNEXT.md"] = sources[
            "openspec/change-proposals/research-roadmap-v784-preserved-20261118.md"
        ]
        sources["research-roadmap.yaml"] = sources[
            "openspec/change-proposals/research-roadmap-v785-queue-preserved-20261119.yaml"
        ]
    if suite == "capstone":
        for reference in work.get("repository_health_references", []):
            orig = Path(reference["original_path"])
            name = str(orig.relative_to(ROOT) if orig.is_relative_to(ROOT) else orig)
            sources.setdefault(name, reference)
    for name, reference in work["operands"].items():
        path = Path(name)
        if path.is_relative_to(ROOT):
            sources.setdefault(str(path.relative_to(ROOT)), reference)
    for entry in work["values"].values():
        for reference in entry["value"].get("source_references", []):
            path = Path(reference.get("producer_path", reference["path"]))
            if path.is_relative_to(ROOT):
                sources.setdefault(str(path.relative_to(ROOT)), reference)
    config = (
        f"openspec/change-proposals/v{generation}-capstone-inputs.json"
        if generation in {786, 814}
        else f"openspec/change-proposals/v{generation}-contract-inputs.json"
    )
    if config not in sources:
        sources[config] = dict(
            path=str(ROOT / config),
            sha256=next(
                r["sha256"]
                for r in [
                    *(
                        item
                        for entry in work["values"].values()
                        for item in entry["value"].get("code_config_hashes", [])
                    ),
                    *work.get("code", []),
                ]
                if r.get("original_path", r["path"]).endswith(config)
            ),
        )
    reference = sources[config]
    frozen = json.loads(authenticated(reference))
    for name, pin in frozen["pins"].items():
        sources[name] = sources.get(name, dict(path=str(ROOT / name), sha256=pin))
    while len(_JSON_CACHE) > 2:
        _JSON_CACHE.pop(next(iter(_JSON_CACHE)))
    del value, work, frozen
    return sources


def _copy_private(source: Path, target: Path, data: bytes) -> None:
    """Share disk extents while keeping writable archive copies independent and authenticated."""
    try:
        with source.open("rb") as original, target.open("wb") as private:
            fcntl.ioctl(private.fileno(), 0x40049409, original.fileno())  # Linux FICLONE.
    except OSError:
        target.write_bytes(data)
    if target.read_bytes() != data:
        raise ValueError("historical_input_drift:" + str(target))


def original_root(destination: Path, generation: int, *, suite: str = "contract") -> Path:
    """Reuse read-only recipes; recheck originals and copy writable files for each test."""
    key = (str(ROOT.resolve()), generation, suite, str(_COLD_TERMINAL))
    if key not in _ROOT_SOURCES:
        dependencies: dict[str, Any] = {}
        token = _AUTHENTICATED.set(dependencies)
        try:
            sources = _root_sources(generation, suite=suite)
        finally:
            _AUTHENTICATED.reset(token)
        _ROOT_SOURCES[key] = (sources, dependencies)
    sources, dependencies = _ROOT_SOURCES[key]
    for reference in dependencies.values():
        authenticated(reference, read=False)
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows = []
    for name, reference in sources.items():
        if suite == "contract" and name in {
            780: {
                "results/experiment_9152_v780_contract.json",
                "results/experiment_9153_v780_validation_schedule.json",
                "results/experiment_9154_forward_qualification.json",
                "results/experiment_9165_v780_capstone.json",
            },
            781: {
                "results/experiment_9166_v781_contract.json",
                "results/experiment_9167_v781_causal_validation.json",
                "results/experiment_9168_forward_qualification.json",
                "results/experiment_9178_v781_arc_mechanic_routing.json",
                "results/experiment_9179_v781_capstone.json",
            },
            783: {
                "results/experiment_9195_corpus_prefilter.json",
                "results/experiment_9197_label_ambiguity.json",
            },
            784: {
                "results/experiment_9195_corpus_prefilter.json",
                "results/experiment_9197_label_ambiguity.json",
                "results/experiment_9209_corpus_prefilter.json",
                "results/experiment_9211_v784_label_ambiguity.json",
            },
            785: {
                "results/experiment_9223_corpus_prefilter.json",
                "results/experiment_9225_v785_selective_deferral_protocol.json",
            },
            787: {
                "results/experiment_9242_corpus_prefilter.json",
                "results/experiment_9244_v787_conformal_risk_protocol.json",
            },
            788: {
                "results/experiment_9256_v788_corpus_prefilter.json",
                "results/experiment_9257_forward_qualification.json",
                "results/experiment_9258_v788_victris_energy_bot.json",
                "results/experiment_9268_v788_capstone.json",
            },
            789: {
                "results/experiment_9269_v789_contract.json",
                "results/experiment_9270_v789_corpus_prefilter.json",
                "results/experiment_9271_v789_forward_qualification.json",
                "results/experiment_9272_v789_victris_epo_trainer.json",
                "results/experiment_9273_logit_runtime.json",
                "results/experiment_9282_v789_capstone.json",
            },
            790: {
                "results/experiment_9283_v790_contract.json",
                "results/experiment_9284_validation_remediation.json",
                "results/experiment_9286_v790_victris_ensemble_selfplay.json",
                "results/experiment_9296_v790_capstone.json",
            },
            791: {
                "results/experiment_9297_v791_contract.json",
                "results/experiment_9298_validation_remediation.json",
                "results/experiment_9300_v791_victris_conformal_belief_bot.json",
            },
            792: {
                "results/experiment_9311_v792_contract.json",
                "results/experiment_9312_validation_remediation.json",
                "results/experiment_9314_v792_victris_td_calibration_replay.json",
            },
            793: {
                "results/experiment_9325_v793_contract.json",
                "results/experiment_9326_v793_validation_remediation.json",
                "results/experiment_9327_forward_qualification.json",
            },
            805: {
                "results/experiment_9493_v805_contract.json",
                "results/experiment_9494_validation_closure.json",
                "results/experiment_9496_v805_victris_cfr_opponent_search.json",
                "results/experiment_9506_v805_capstone.json",
            },
            806: {
                "results/experiment_9507_v806_contract.json",
                "results/experiment_9508_validation_closure.json",
                "results/experiment_9510_v806_victris_consistent_exploitation.json",
                "results/experiment_9520_v806_capstone.json",
            },
            807: {
                "results/experiment_9521_v807_contract.json",
                "results/experiment_9522_validation_closure.json",
                "results/experiment_9524_v807_victris_depth_limited_counter.json",
                "results/experiment_9534_v807_capstone.json",
            },
            808: {
                "results/experiment_9535_v808_contract.json",
                "results/experiment_9536_validation_closure.json",
                "results/experiment_9538_v808_victris_imperfect_recall_rm.json",
                "results/experiment_9548_v808_capstone.json",
            },
            809: {
                "results/experiment_9549_v809_contract.json",
                "results/experiment_9550_v809_validation_closure.json",
                "results/experiment_9551_v809_forward_qualification.json",
                "results/experiment_9552_v809_victris_alternating_prm.json",
                "results/experiment_9553_logit_runtime.json",
                "results/experiment_9562_v809_capstone.json",
            },
            810: {
                "results/experiment_9563_v810_contract.json",
                "results/experiment_9564_v810_union_remediation.json",
                "results/experiment_9565_forward_qualification.json",
                "results/experiment_9566_v810_victris_constrained_rm.json",
                "results/experiment_9576_v810_capstone.json",
            },
            811: {
                "results/experiment_9577_v811_contract.json",
                "results/experiment_9578_union_remediation.json",
                "results/experiment_9580_v811_victris_optimal_alt_regret.json",
                "results/experiment_9590_v811_capstone.json",
            },
        }.get(generation, set()):
            target = destination / name
            if target.exists() or target.is_symlink():
                raise ValueError("historical_input_drift:" + str(target))
            continue
        source = Path(reference["path"])
        large = name.startswith("results/") and source.is_file() and source.stat().st_size >= 65536
        data = authenticated(reference, read=not large)
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if large:
            if target.exists():
                authenticated(dict(path=str(target), sha256=reference["sha256"]), read=False)
            else:
                target.symlink_to(source)
        else:
            if target.exists() and target.read_bytes() != data:
                raise ValueError("historical_input_drift:" + str(target))
            if not target.exists():
                _copy_private(source, target, data)
        rows.append(
            dict(relative_path=name, source_reference=reference, sha256=reference["sha256"])
        )
    atomic_json(
        destination / "historical_inputs.json", dict(generation=generation, suite=suite, rows=rows)
    )
    return destination


def _v815_sources() -> dict[str, Any]:
    """REQ-REPORT-9647-AUTHORITY: reconstruct V815 only from its immutable receipts."""
    config_path = "openspec/change-proposals/v815-capstone-inputs.json"
    reference = dict(
        path=str(ROOT / config_path),
        sha256="sha256:63584f369ea6223075366e28e5ba327b898e0e161ee393511b2179044fee9a13",
    )
    config = json.loads(authenticated(reference))
    sources = dict(config["contracts"])
    sources[config_path] = reference
    sources["openspec/change-proposals/v815-contract-inputs.json"] = config["contract_config"]
    name, pin = CAPSTONES[815]
    sources["results/" + name] = dict(path=str(ROOT / "results" / name), sha256=pin)
    for producer in config["producers"].values():
        sources["results/" + Path(producer["path"]).name] = producer
    for retained in sources.values():
        authenticated(retained, read=False)
    return sources
