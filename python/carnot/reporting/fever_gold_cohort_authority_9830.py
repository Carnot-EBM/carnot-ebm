"""Seal grounded claims before deriving evaluator outcomes, without model inference.

Source class strata are needed for balanced admission. They are not binary
outcomes: those are derived only after authenticating the public role seal.
Independence concerns recorded canonical exposure, not unknown pretraining.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import sys
import time
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from carnot.reporting import halueval_general_cohort_9763 as g

Json = dict[str, Any]
PARQUET_READ: Any = pq.read_table
ROOT = g.ROOT
SEED = 9830
SOURCE = (
    Path.home()
    / ".cache/huggingface/datasets/copenlu___fever_gold_evidence/default/0.0.0"
    / "a6b8d891d393e97a4efac791afffb2d7de5e57c6/fever_gold_evidence-test.arrow"
)
SOURCE_SHA256 = "sha256:436f9f4b06d859eccf81cb08a3cf3470240dfee9fa9e54f8f9b2aa304b1eee73"
MODEL, MODEL_SHA256 = g.MODEL, g.MODEL_SHA256
GATE_POLICY = "current_milestone_only_v1"
PATTERNS = (
    "results/raw/*cohort_authority*/public_roster.json",
    "results/raw/*cohort_authority*/manifest.json",
    "results/experiment_*fever*.json",
    "results/experiment_*halueval*.json",
    "results/experiment_*ragtruth*.json",
    "data/*fever*.*",
)
ROW_FIELDS = {
    "item_id",
    "source_row_id",
    "original_id",
    "claim",
    "evidence",
    "tokens_cond",
    "tokens_uncond",
    "total_tokens_cond",
    "total_tokens_uncond",
    "answer_start",
    "answer_end",
    "answer_start_uncond",
    "answer_end_uncond",
    "answer_token_count",
    "static_role",
    "shard",
    "selection_order",
}


def progress(phase: str) -> None:
    """Flushed boundaries let operators distinguish work from a stalled process."""
    print(f"[exp9830] {phase}", flush=True)


def runner_identity() -> Json:
    """Each persisted receipt identifies the process that actually produced it."""
    return dict(
        pid=os.getpid(), hostname=platform.node(), python=sys.version, executable=sys.executable
    )


def identity(source_id: str) -> str:
    """Dataset names prevent collisions with unrelated local row counters."""
    return "fever/gold:" + source_id


def clean_evidence(evidence: Any) -> str:
    """Titles and line numbers are provenance, not sentences to feed the model."""
    sentences = []
    for triple in evidence:
        if len(triple) != 3 or not isinstance(triple[2], str):
            raise ValueError("invalid gold evidence triple")
        text = triple[2]
        for before, after in [
            ("-LRB-", "("),
            ("-RRB-", ")"),
            ("-LSB-", "["),
            ("-RSB-", "]"),
            ("-LCB-", "{"),
            ("-RCB-", "}"),
            ("``", '"'),
            ("''", '"'),
        ]:
            text = text.replace(before, after)
        text = re.sub(r"\s+([,.;:!?\)\]\}])", r"\1", " ".join(text.split()))
        text = re.sub(r"([\(\[\{])\s+", r"\1", text)
        if text and text not in sentences:
            sentences.append(text)
    return "\n".join(sentences)


def source_rows(source: Path) -> list[Json]:
    """The cached Arrow stream is the authority; no network or dataset code runs."""
    table: Any = pa.ipc.open_stream(str(source)).read_all()
    return list(table.to_pylist())


def public_rows(source: Path) -> list[Json]:
    """Keep only source strata for admission, withholding evaluator outcomes."""
    rows = []
    for row in source_rows(source):
        evidence = clean_evidence(row["evidence"])
        claim = row["claim"].strip()
        if (
            row["label"] in {"SUPPORTS", "REFUTES"}
            and claim
            and evidence
            and "\n" not in claim
            and len(claim) + len(evidence) <= 1600
        ):
            rows.append(
                dict(
                    id=str(row["id"]),
                    original_id=row["original_id"],
                    claim=claim,
                    evidence=evidence,
                    stratum=row["label"],
                )
            )
    return rows


def historical_files(root: Path) -> list[Path]:
    """Explicit globs avoid walking arbitrary results trees and numeric sidecars."""
    paths = set()
    for pattern in PATTERNS:
        for path in root.glob(pattern):
            if (
                "experiment_9830" not in str(path.relative_to(root))
                and path.suffix in {".json", ".jsonl", ".csv", ".tsv", ".parquet", ".arrow", ".txt"}
                and (
                    path.stat().st_size <= 5_000_000
                    or any(tag in path.name for tag in ("corpus", "roster", "manifest"))
                )
            ):
                paths.add(path.resolve())
    return sorted(paths)


def documents(path: Path) -> Iterator[Any]:
    """Read only discovered corpus formats, preserving numeric original IDs."""
    if path.suffix in {".parquet", ".arrow"}:
        table: Any = (
            PARQUET_READ(path)
            if path.suffix == ".parquet"
            else pa.ipc.open_stream(str(path)).read_all()
        )
        yield from table.to_pylist()
    elif path.suffix in {".csv", ".tsv"}:
        with path.open() as stream:
            yield from csv.DictReader(stream, delimiter="\t" if path.suffix == ".tsv" else ",")
    elif path.suffix == ".jsonl":
        for line in path.read_text().splitlines():
            if line.strip():
                yield json.loads(line)
    else:
        yield g.decode_document(path.read_text())


def inventory(root: Path, candidates: list[Json]) -> Json:
    """Match candidate indexes against canonical exposure without token-array work."""
    aliases: dict[str, set[str]] = {}
    prose_index: dict[str, set[str]] = {}
    for row in candidates:
        sid = row["id"]
        for alias in (
            sid,
            str(row["original_id"]),
            "fever-" + str(row["original_id"]),
            identity(sid),
        ):
            aliases.setdefault(alias, set()).add(sid)
        for field in ("claim", "evidence"):
            for shingle in g.shingles(row[field]):
                prose_index.setdefault(shingle, set()).add(sid)
    id_hits: set[str] = set()
    prose_hits: set[str] = set()
    files = historical_files(root)
    heartbeat = time.monotonic()

    def visit(value: Any, field: str = "", fever: bool = False) -> None:
        if isinstance(value, dict):
            fever = fever or any(
                "fever" in str(value.get(k, "")).lower()
                for k in ("dataset", "source", "source_name", "corpus")
            )
            for key, child in value.items():
                visit(child, key.lower(), fever)
        elif isinstance(value, list):
            if value and not isinstance(value[0], (int, float)) or field.endswith(("_id", "_ids")):
                for child in value:
                    visit(child, field, fever)
        elif isinstance(value, (str, int)):
            text = str(value)
            if (
                field in g.ID_FIELDS
                or field in {"example_id", "original_id", "source_row_id"}
                or field.endswith(("_id", "_ids"))
            ):
                if fever or text.startswith(("fever-", "fever/", "fever:")):
                    id_hits.update(aliases.get(text, ()))
            if isinstance(value, str):
                for shingle in g.shingles(value):
                    prose_hits.update(prose_index.get(shingle, ()))

    for path in files:
        for doc in documents(path):
            visit(doc, fever="fever" in path.name.lower())
            if time.monotonic() - heartbeat >= 60:
                progress(f"exposure heartbeat file={path.name}")
                heartbeat = time.monotonic()
    return dict(
        files=[g.reference(p) for p in files],
        files_checked=len(files),
        id_overlap_ids=sorted(id_hits),
        prose_overlap_ids=sorted(prose_hits),
        shingle_words=12,
        normalization="NFKC/casefold/Unicode words per prose body",
        limitations=["Unknown unrecorded access and model pretraining are not certified."],
    )


def token_lengths(model: Any, row: Json) -> Json:
    """The answer slice includes its tokenized leading space, never the newline."""
    measured: Json = {}
    suffixes = []
    newline = model.tokenize(b"\n", add_bos=False, special=False)
    for name, prefix in [("cond", f"Evidence: {row['evidence']}\nClaim:"), ("uncond", "Claim:")]:
        start = model.tokenize(prefix.encode(), add_bos=False, special=False)
        tokens = model.tokenize(
            (prefix + " " + row["claim"] + "\n").encode(), add_bos=False, special=False
        )
        if not newline or tokens[: len(start)] != start or tokens[-len(newline) :] != newline:
            raise ValueError("claim token boundary merged")
        end = len(tokens) - len(newline)
        measured.update(
            {
                f"tokens_{name}": tokens,
                f"total_tokens_{name}": len(tokens),
                "answer_start" + ("_uncond" if name == "uncond" else ""): len(start),
                "answer_end" + ("_uncond" if name == "uncond" else ""): end,
            }
        )
        suffixes.append(tokens[len(start) : end])
    if suffixes[0] != suffixes[1]:
        raise ValueError("claim token boundary mismatch")
    measured["answer_token_count"] = len(suffixes[0])
    return measured


def rank(row: Json) -> str:
    """Stable hashes prevent input order or outcomes from choosing easier claims."""
    return hashlib.sha256(f"{SEED}:rank:{row['id']}".encode()).hexdigest()


def eligible(rows: list[Json], inv: Json, model: Any) -> tuple[list[Json], Json]:
    """Exposure and duplicate passages are rejected before balanced admission."""
    blocked = set(inv["id_overlap_ids"]) | set(inv["prose_overlap_ids"])
    seen: set[str] = set()
    seen_prose: set[str] = set()
    clean = []
    rejected = dict(exposure=0, duplicate=0, tokens=0)
    heartbeat = time.monotonic()
    for row in sorted(rows, key=rank):
        prose = g.shingles(row["claim"]) | g.shingles(row["evidence"])
        claim_key = " ".join(row["claim"].casefold().split())
        if row["id"] in blocked:
            rejected["exposure"] += 1
        elif row["id"] in seen or claim_key in seen or prose & seen_prose:
            rejected["duplicate"] += 1
        else:
            try:
                measured = token_lengths(model, row)
            except ValueError:
                rejected["tokens"] += 1
                continue
            if (
                not row["claim"].strip()
                or max(measured["total_tokens_cond"], measured["total_tokens_uncond"]) > 512
            ):
                rejected["tokens"] += 1
            else:
                clean.append(dict(row, **measured))
                seen.update((row["id"], claim_key))
                seen_prose.update(prose)
        if time.monotonic() - heartbeat >= 60:
            progress(f"tokenization heartbeat eligible={len(clean)}")
            heartbeat = time.monotonic()
    return clean, rejected


def partition(candidates: list[Json]) -> list[Json]:
    """Interleaving source strata balances every role before outcome derivation."""
    pools = [
        sorted((r for r in candidates if r["stratum"] == s), key=rank)[:450]
        for s in ("SUPPORTS", "REFUTES")
    ]
    if any(len(pool) != 450 for pool in pools):
        raise ValueError("need 450 eligible claims per source stratum")
    rows = []
    for i, row in enumerate(r for pair in zip(*pools, strict=True) for r in pair):
        public = {k: v for k, v in row.items() if k not in {"id", "stratum"}}
        rows.append(
            dict(
                public,
                item_id=identity(row["id"]),
                source_row_id=row["id"],
                static_role="TRAIN450" if i < 450 else "CAL150" if i < 600 else "TEST300",
                shard="abc"[i // 300],
                selection_order=i,
            )
        )
    return rows


def protocol() -> Json:
    """Separate marginal-risk SCoRE from a PAC betting adaptation to avoid false guarantees."""
    p = g.protocol()
    p["templates"] = dict(
        conditional="Evidence: {evidence}\nClaim: {claim}\n",
        unconditional="Claim: {claim}\n",
        add_bos=False,
        special=False,
        L_pad=512,
        answer_range="claim tokens including tokenized leading space; exclude terminal newline; reject merged boundaries",
    )
    p["bootstrap"].update(seed=SEED, unit="independent FEVER TEST300 claim")
    p["selection"] = dict(
        seed=SEED,
        identity="fever/gold:<cached id>",
        rank='SHA256(UTF8("9830:rank:"+id)); ascending; first450 per source stratum; interleave SUPPORTS/REFUTES',
        roles="first450 TRAIN; next150 CAL; last300 TEST; successive300 shards",
        labels="Source strata used for balance only; binary outcomes derive after authenticated seal; 0=SUPPORTS, 1=REFUTES; evaluator vault never opened",
    )
    p["selective_certification"] = dict(
        calibration_role="CAL150 only",
        alpha=[0.1, 0.2, 0.4],
        delta=0.05,
        grid=[j / 100 for j in range(101)],
        acceptance="p(error)<=j/100; choose largest certified coverage; ascending threshold ties; empty set uncertifiable",
        safer_clopper_pearson=dict(
            citation="https://arxiv.org/abs/2510.10193",
            formula="n=accepted CAL count; k=accepted errors; upper=1 if k=n else beta.isf(.05/101,k+1,n-k); certify upper<=alpha",
            scope="SAFER-inspired fixed-grid accepted-risk adaptation, not reproduction of its sample-then-filter theorem",
        ),
        score_evalue=dict(
            citation="https://arxiv.org/abs/2603.24704",
            formula="Eq4.1: for hypothetical test score s and loss l in[0,1], choose largest j with sum_i[y_i*1(p_i<=j/100)]+l*1(s<=j/100)<=151*alpha; e_l(s)=151*1(s<=j/100)/(sum_i[y_i*1(p_i<=j/100)]+l); no feasible j ->0; zero denominator ->infinity; e(s)=inf_l e_l(s); deploy if e(s)>=1/alpha",
            scope="Expected marginal deployment risk; not a conditional accepted-risk PAC certificate",
        ),
        pac_betting_comparison=dict(
            citation="https://arxiv.org/abs/2010.09686",
            formula="E(r)=integral_0^r q^k*(1-q)^(n-k)dq/[r^(k+1)*(1-r)^(n-k)]; upper solves logE=log(101/.05); n=0 uncertifiable; k=n upper=1",
            scope="Added lower-alternative uniform Bernoulli mixture; not SCoRE theorem",
        ),
        legacy_hoeffding_scrc=dict(
            citation="https://arxiv.org/abs/2512.12844",
            formula="min(1,k/n+sqrt(log(101/.05)/(2*n))); n=0 uncertifiable",
        ),
        target_certificate_claimed=False,
        validity="Freeze score transforms before target calibration; CAL reuse or unverified exchangeability prevents independent certification; report violations separately",
    )
    p["cross_dataset_transfer"] = dict(
        source="V830 HaluEval/qa (Exp9825 fitted heads)",
        target="V831 FEVER Gold Evidence",
        target_certificate_claimed=False,
        contrast="Frozen source TRAIN450 transforms/heads and CAL150 policies versus FEVER TRAIN450 fit and CAL150 calibration; identical unopened TEST300",
        bootstrap="10000 paired TEST300 draws shared across arms; seed9830; no TEST tuning",
    )
    p["online"]["prior"] = "Frozen V830 HaluEval/qa Exp9825 heads; no FEVER TEST labels"
    p["online"]["stream"] = "FEVER TRAIN450 only; blocks of30 by answer length then selection order"
    return p


def content(value: Json) -> Json:
    """Timing and process receipts do not change the sealed scientific content."""
    return {
        k: v
        for k, v in value.items()
        if k not in {"gate_policy", "runner_identity", "phase_timings_s"}
    }


def verify_seal(seal_ref: Json) -> Json:
    """Verify role and token structure before authorizing any outcome derivation."""
    seal = g.read_reference(seal_ref)
    if content(g.read_reference(seal["protocol_reference"])) != protocol():
        raise ValueError("protocol drift")
    rows = g.read_reference(seal["public_roster_reference"])["rows"]
    if len(rows) != 900 or len({r["source_row_id"] for r in rows}) != 900:
        raise ValueError("public roster size drift")
    for i, row in enumerate(rows):
        if (
            set(row) != ROW_FIELDS
            or row["selection_order"] != i
            or row["static_role"] != ("TRAIN450" if i < 450 else "CAL150" if i < 600 else "TEST300")
            or row["shard"] != "abc"[i // 300]
            or row["item_id"] != identity(row["source_row_id"])
        ):
            raise ValueError("public roster role/schema drift")
        a, b = row["answer_start"], row["answer_end"]
        x, y = row["answer_start_uncond"], row["answer_end_uncond"]
        if not (
            0 < a < b < len(row["tokens_cond"]) == row["total_tokens_cond"] <= 512
            and 0 < x < y < len(row["tokens_uncond"]) == row["total_tokens_uncond"] <= 512
            and b - a == y - x == row["answer_token_count"] >= 1
            and row["tokens_cond"][a:b] == row["tokens_uncond"][x:y]
        ):
            raise ValueError("public roster token drift")
    for s in "abc":
        if g.read_reference(seal[f"shard_{s}_reference"])["rows"] != [
            r for r in rows if r["shard"] == s
        ]:
            raise ValueError("public shard drift")
    return dict(rows=rows)


def evaluator_rows(source: Path, seal: Json) -> list[Json]:
    """Authenticate the public seal first, then convert source strata to outcomes."""
    selected = verify_seal(seal)["rows"]
    labels = {str(row["id"]): row["label"] for row in source_rows(source)}
    return [
        dict(
            item_id=row["item_id"],
            label={"SUPPORTS": 0, "REFUTES": 1}[labels[row["source_row_id"]]],
        )
        for row in selected
    ]


def vault_blob(value: Json) -> bytes:
    """A digest of the bytes being written avoids reopening the private vault."""
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()


def write_vault(path: Path, value: Json) -> Json:
    """Exclusive creation prevents accidental evaluator reuse or overwrite."""
    blob = vault_blob(value)
    with path.open("xb") as stream:
        stream.write(blob)
        stream.flush()
        os.fsync(stream.fileno())
    path.chmod(0o400)
    return dict(path=str(path.resolve()), sha256="sha256:" + hashlib.sha256(blob).hexdigest())


def reductions(rows: list[Json]) -> Json:
    """Headline counts are recomputed from sealed units, not manually supplied."""
    return dict(
        item_count=len(rows),
        max_total_tokens=max(r["total_tokens_cond"] for r in rows),
        source_id_overlap_count=0,
        prose_shingle_overlap_count=0,
        role_counts=dict(Counter(r["static_role"] for r in rows)),
        rows=[
            dict(
                unit_id=r["item_id"],
                total_tokens_cond=r["total_tokens_cond"],
                total_tokens_uncond=r["total_tokens_uncond"],
                answer_token_count=r["answer_token_count"],
            )
            for r in rows
        ],
        per_unit_rows=[
            dict(
                unit_id=r["item_id"],
                static_role=r["static_role"],
                shard=r["shard"],
                answer_token_count=r["answer_token_count"],
            )
            for r in rows
        ],
    )


def build(root: Path, raw: Path, source: Path, model_path: Path, factory: Any = None) -> Json:
    """Seal public roles durably, then write evaluator outcomes without reading them back."""
    began = time.monotonic()
    phases: Json = {}
    runner = runner_identity()

    def metadata() -> Json:
        return dict(gate_policy=GATE_POLICY, runner_identity=runner, phase_timings_s=dict(phases))

    def emit(name: str, value: Json) -> Json:
        return g.write_json(raw / name, dict(value, **metadata()))

    progress("authentication_before")
    source_ref, model_ref = g.reference(source), g.reference(model_path)
    if source_ref["sha256"] != SOURCE_SHA256 or model_ref["sha256"] != MODEL_SHA256:
        raise ValueError("source/tokenizer authentication failed")
    phases["authentication"] = time.monotonic() - began
    progress("authentication_after public_projection_before")
    rows = public_rows(source)
    progress(f"public_projection_after rows={len(rows)} exposure_before")
    scan_start = time.monotonic()
    inv = inventory(root, rows)
    scan_duration = time.monotonic() - scan_start
    phases["exposure_scan"] = time.monotonic() - began
    phases["exposure_scan_files_checked"] = inv["files_checked"]
    phases["exposure_scan_wall_time_s"] = scan_duration
    inv_ref = emit("exposure_inventory.json", inv)
    progress(f"exposure_after files={inv['files_checked']} tokenizer_metadata_before")
    model = g.load_tokenizer(model_path, factory)
    progress("tokenizer_metadata_after filtering_before")
    try:
        clean, rejected = eligible(rows, inv, model)
    finally:
        model.close()
    selected = partition(clean)
    phases["tokenization"] = time.monotonic() - began
    progress(f"filtering_after eligible={len(clean)} public_seal_before")
    refs = dict(public_roster_reference=emit("public_roster.json", dict(rows=selected)))
    for s in "abc":
        refs[f"shard_{s}_reference"] = emit(
            f"shard_{s}.json", dict(rows=[r for r in selected if r["shard"] == s])
        )
    protocol_ref = emit("protocol.json", protocol())
    seal_ref = emit(
        "seal.json",
        dict(
            **refs,
            protocol_reference=protocol_ref,
            inventory_reference=inv_ref,
            source_reference=source_ref,
            model_reference=model_ref,
            eligible_identity_checksum=g.hash_value(sorted(r["id"] for r in clean)),
            sealed_monotonic_ns=time.monotonic_ns(),
            seed=SEED,
        ),
    )
    verify_seal(seal_ref)
    phases["public_seal"] = time.monotonic() - began
    progress("public_seal_after evaluator_derivation_before")
    access_ns = time.monotonic_ns()
    label_metadata = dict(
        **metadata(),
        public_seal_sha256=seal_ref["sha256"],
        label_access_monotonic_ns=access_ns,
        roles_sealed_before_label_access=True,
    )
    labels = evaluator_rows(source, seal_ref)
    label_ref = write_vault(raw / "evaluator_labels.json", dict(label_metadata, rows=labels))
    phases["evaluator_seal"] = time.monotonic() - began
    progress("evaluator_derivation_after vault_unopened")
    return dict(
        **refs,
        **reductions(selected),
        seal_reference=seal_ref,
        evaluator_labels_reference=label_ref,
        label_metadata=label_metadata,
        inventory_reference=inv_ref,
        source_reference=source_ref,
        model_reference=model_ref,
        target_model=dict(
            reference=model_ref,
            role="gguf_tokenizer_metadata_only",
            hf_id="unsloth/Qwen3.8-27B-GGUF",
            inference_invoked=False,
            inference_weights_loaded=False,
        ),
        gate_policy=GATE_POLICY,
        runner_identity=runner,
        root=str(root.resolve()),
        roles_sealed_before_label_access=True,
        evaluator_labels_unopened=True,
        label_access_monotonic_ns=access_ns,
        eligible_candidate_count=len(clean),
        excluded_counts=rejected,
        exposure_scan_files_checked=inv["files_checked"],
        exposure_scan_wall_time_s=scan_duration,
        preregistered_protocol=protocol(),
        phase_timings_s=phases,
    )


def verify_work(work: Json, factory: Any = None) -> bool:
    """Cold replay recomputes admission and expected labels without opening the vault."""
    progress("cold_replay_authentication_before")
    for key, expected in [("source_reference", SOURCE_SHA256), ("model_reference", MODEL_SHA256)]:
        if work[key]["sha256"] != expected or g.reference(Path(work[key]["path"])) != work[key]:
            raise ValueError("work authentication failed")
    checked = verify_seal(work["seal_reference"])
    seal = g.read_reference(work["seal_reference"])
    for key in [
        "public_roster_reference",
        *[f"shard_{s}_reference" for s in "abc"],
        "source_reference",
        "model_reference",
        "inventory_reference",
    ]:
        if work[key] != seal[key]:
            raise ValueError("work authority drift")
    progress("cold_replay_authentication_after exposure_before")
    source = Path(work["source_reference"]["path"])
    inv = inventory(Path(work["root"]), public_rows(source))
    if inv != content(g.read_reference(work["inventory_reference"])):
        raise ValueError("inventory drift")
    progress("cold_replay_exposure_after tokenizer_metadata_before")
    model = g.load_tokenizer(Path(work["model_reference"]["path"]), factory)
    try:
        clean, rejected = eligible(public_rows(source), inv, model)
    finally:
        model.close()
    selected = partition(clean)
    if (
        selected != checked["rows"]
        or rejected != work["excluded_counts"]
        or len(clean) != work["eligible_candidate_count"]
        or g.hash_value(sorted(r["id"] for r in clean)) != seal["eligible_identity_checksum"]
        or any(work[k] != v for k, v in reductions(selected).items())
        or work["preregistered_protocol"] != protocol()
        or work["exposure_scan_files_checked"] != inv["files_checked"]
    ):
        raise ValueError("replayed work drift")
    label_metadata = work["label_metadata"]
    expected_blob = vault_blob(
        dict(label_metadata, rows=evaluator_rows(source, work["seal_reference"]))
    )
    vault_stat = Path(work["evaluator_labels_reference"]["path"]).stat()
    if (
        work["label_access_monotonic_ns"] <= seal["sealed_monotonic_ns"]
        or label_metadata["label_access_monotonic_ns"] != work["label_access_monotonic_ns"]
        or label_metadata["public_seal_sha256"] != work["seal_reference"]["sha256"]
        or work["evaluator_labels_reference"]["sha256"]
        != "sha256:" + hashlib.sha256(expected_blob).hexdigest()
        or vault_stat.st_size != len(expected_blob)
        or vault_stat.st_mode & 0o222
    ):
        raise ValueError("evaluator seal drift")
    progress("cold_replay_after vault_unopened")
    return True
