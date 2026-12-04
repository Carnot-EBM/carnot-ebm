"""Seal a second-domain authority without evaluating detector performance.

The labelled source necessarily supplies response text. Only the selected text
and ID-derived strata enter selection; evaluator outcomes are derived after the
public seal. This is procedural blinding, not cryptographic label secrecy.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import os
from pathlib import Path
import platform
import re
import sys
import time
from typing import Any
import unicodedata

from carnot.reporting import halueval_general_cohort_9763 as g

Json = dict[str, Any]
ROOT = g.ROOT
SEED = 9804
SOURCE = (
    Path.home()
    / ".cache/huggingface/hub/datasets--pminervini--HaluEval/blobs/dcade191fe15536a0e833d642f3566fe1352b0cf8df3b984d62ad5f312725ced"
)
SOURCE_SHA256 = "sha256:dcade191fe15536a0e833d642f3566fe1352b0cf8df3b984d62ad5f312725ced"
MODEL, MODEL_SHA256 = g.MODEL, g.MODEL_SHA256
GENERAL = ROOT / "results/experiment_9763_v825_halueval_general_cohort_authority.json"
GENERAL_SHA256 = "sha256:73010f146c68a226ad63a199a4f3bf627fde7ad975b9b58f827439e7f3bd93da"
PUBLIC_COLUMNS = ["knowledge", "dialogue_history", "right_response", "hallucinated_response"]
ROW_FIELDS = set(
    [
        "item_id",
        "source_row_id",
        "knowledge",
        "dialogue_history",
        "response",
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
    ]
)


def progress(phase: str) -> None:
    """Keep long metadata scans visible without exposing response text or labels."""
    print(f"[exp9804] {phase}", flush=True)


def identity(row_id: str) -> str:
    """Namespacing avoids confusing unrelated datasets' local row counters."""
    return "halueval/dialogue:" + row_id


def polarity(row_id: str) -> int:
    """The fixed ID bit selects one column before any response is inspected."""
    return hashlib.sha256(f"{SEED}:{row_id}".encode()).digest()[0] % 2


def public_rows(source: Path) -> list[Json]:
    """Discard the unused response and column provenance before public selection."""
    rows = g.read_columns(source, PUBLIC_COLUMNS)
    return [
        dict(
            ID=str(i),
            knowledge=r["knowledge"],
            dialogue_history=r["dialogue_history"],
            response=r[PUBLIC_COLUMNS[2 + polarity(str(i))]],
        )
        for i, r in enumerate(rows)
    ]


def historical_files(root: Path) -> list[Path]:
    """Include prior general authorities and raw shards; omit only our own run."""
    paths = set()
    heartbeat = time.monotonic()
    for base in ("data", "results"):
        for directory, dirs, names in os.walk(root / base):
            dirs[:] = sorted(
                d
                for d in dirs
                if (base == "data" or d not in g.SKIP_DIRS) and "experiment_9804" not in d
            )
            for name in names:
                path = Path(directory) / name
                if (
                    "experiment_9804" not in name
                    and name != "evaluator_labels.json"
                    and path.suffix in {".json", ".jsonl", ".parquet", ".csv", ".tsv"}
                    and (
                        base == "data"
                        or (Path(directory) == root / "results" and name.startswith("experiment_"))
                        or any(
                            t in name.casefold()
                            for t in (
                                "corpus",
                                "manifest",
                                "roster",
                                "exposure",
                                "cohort",
                                "authority",
                                "shard_",
                            )
                        )
                    )
                ):
                    paths.add(path)
            if time.monotonic() - heartbeat >= 60:
                progress(f"discovery heartbeat {directory}")
                heartbeat = time.monotonic()
    return sorted(paths)


def is_dialogue(text: str) -> bool:
    """Only declared dialogue provenance qualifies a bare local identity."""
    return {"halueval", "dialogue"} <= set(re.findall("[a-z]+", text.casefold()))


def inventory(root: Path, candidates: list[Json]) -> Json:
    """Compare prose values, never JSON key boilerplate, against candidate shingles."""
    index: dict[str, set[str]] = {}
    ids = {str(r["ID"]) for r in candidates}
    for row in candidates:
        for key in ("knowledge", "dialogue_history", "response"):
            for shingle in g.shingles(row[key]):
                index.setdefault(shingle, set()).add(str(row["ID"]))
    id_hits: set[str] = set()
    first_words = {shingle.split(" ", 1)[0] for shingle in index}
    prose_hits: set[str] = set()
    files: list[Json] = []
    pending = historical_files(root)
    seen: set[str] = set()
    parsed: set[tuple[str, bool]] = set()
    seen_prose: set[bytes] = set()
    heartbeat = time.monotonic()

    def visit(value: Any, field: str = "", same: bool = False) -> None:
        nonlocal heartbeat
        if time.monotonic() - heartbeat >= 60:
            progress(f"inventory heartbeat files={len(files)}")
            heartbeat = time.monotonic()
        if isinstance(value, dict):
            if set(value) == {"line", "path", "executed", "excluded"}:
                return
            same = (
                same
                or any(
                    isinstance(v, str) and is_dialogue(v)
                    for k, v in value.items()
                    if k
                    in {
                        "source_name",
                        "source_path",
                        "dataset",
                        "dataset_name",
                        "corpus",
                        "source_corpus",
                    }
                )
                or (
                    "halueval" in str(value.get("dataset", "")).casefold()
                    and value.get("config") == "dialogue"
                )
            )
            if field == "files" and set(value) == {"path", "sha256"}:
                path = Path(value["path"])
                path = path if path.is_absolute() else root / path
                if path.suffix in {".json", ".jsonl", ".parquet", ".csv", ".tsv"} and any(
                    path.resolve().is_relative_to((root / base).resolve())
                    for base in ("data", "results")
                ):
                    if g.reference(path)["sha256"] != value["sha256"]:
                        raise ValueError("historical reference mismatch")
                    pending.append(path)
            for key, child in value.items():
                if key != "shingles":
                    visit(
                        child,
                        field
                        if field in {"source_bytes", "normalized_contents"}
                        else key.casefold(),
                        same,
                    )
        elif isinstance(value, list):
            if (
                field not in g.ID_FIELDS
                and not field.endswith(("_id", "_ids"))
                and all(isinstance(v, (int, float, type(None))) for v in value)
            ):
                return
            for child in value:
                visit(child, field, same)
        elif isinstance(value, (str, int)):
            text = str(value)
            if field in g.ID_FIELDS or field.endswith(("_id", "_ids")):
                if text.startswith("halueval/dialogue:") and text.split(":", 1)[1] in ids:
                    id_hits.add(text.split(":", 1)[1])
                elif same and text in ids:
                    id_hits.add(text)
            if isinstance(value, str):
                if field in {"source_bytes", "normalized_contents"}:
                    try:
                        value = bytes.fromhex(value).decode(errors="replace")
                    except ValueError:
                        pass
                    visit(g.decode_document(value), same=same)
                    return
                digest = hashlib.sha256(value.encode()).digest()
                if digest not in seen_prose:
                    seen_prose.add(digest)
                    words = re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold())
                    for offset in range(len(words) - 11):
                        if words[offset] in first_words:
                            prose_hits.update(index.get(" ".join(words[offset : offset + 12]), ()))

    while pending:
        path = pending.pop()
        name = str(path.resolve())
        if name in seen:
            continue
        seen.add(name)
        progress(f"inventory_file_before {path}")
        ref = g.reference(path)
        files.append(ref)
        content_identity = (ref["sha256"], is_dialogue(str(path)))
        if content_identity not in parsed:
            parsed.add(content_identity)
            for doc in g.documents(path):
                visit(doc, same=content_identity[1])
        progress(f"inventory_file_after files={len(files)}")
    return dict(
        files=sorted(files, key=lambda r: r["path"]),
        id_overlap_ids=sorted(id_hits),
        prose_overlap_ids=sorted(prose_hits),
        shingle_words=12,
        normalization="NFKC/casefold/Unicode words within each prose body",
        identity_policy="halueval/dialogue:<zero-based parquet row>; local IDs require dialogue provenance",
        limitations=[
            "Unrecorded access and model pretraining are unknown; preserved snapshots are noncanonical."
        ],
    )


def token_lengths(model: Any, row: Json) -> Json:
    """Keep literal prompts while excluding the terminal newline from answer logits."""
    measured: Json = {}
    suffixes = []
    newline = model.tokenize(b"\n", add_bos=False, special=False)
    for name, prefix in [
        (
            "cond",
            f"Knowledge: {row['knowledge']}\nDialogue:\n{row['dialogue_history']}\nAssistant:",
        ),
        ("uncond", "Assistant:"),
    ]:
        start = model.tokenize(prefix.encode(), add_bos=False, special=False)
        tokens = model.tokenize(
            (prefix + " " + row["response"] + "\n").encode(), add_bos=False, special=False
        )
        if not newline or tokens[: len(start)] != start or tokens[-len(newline) :] != newline:
            raise ValueError("response token boundary merged")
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
        raise ValueError("response token boundary mismatch")
    measured["answer_token_count"] = len(suffixes[0])
    return measured


def eligible(rows: list[Json], inv: Json, model: Any) -> tuple[list[Json], Json]:
    """Exposure, text and length checks cannot consult evaluator outcomes."""
    blocked = set(inv["id_overlap_ids"]) | set(inv["prose_overlap_ids"])
    seen: set[str] = set()
    seen_prose: set[str] = set()
    clean: list[Json] = []
    rejected = dict(exposure=0, duplicate=0, tokens=0)
    heartbeat = time.monotonic()
    for row in sorted(
        rows, key=lambda r: hashlib.sha256(f"{SEED}:rank:{r['ID']}".encode()).hexdigest()
    ):
        sid = str(row["ID"])
        query = " ".join(unicodedata.normalize("NFKC", row["dialogue_history"]).casefold().split())
        prose = set().union(
            *(g.shingles(row[k]) for k in ("knowledge", "dialogue_history", "response"))
        )
        if sid in blocked:
            rejected["exposure"] += 1
        elif sid in seen or query in seen or prose & seen_prose:
            rejected["duplicate"] += 1
        else:
            try:
                measured = token_lengths(model, row)
            except ValueError:
                rejected["tokens"] += 1
                continue
            if (
                measured["answer_token_count"] < 4
                or max(measured["total_tokens_cond"], measured["total_tokens_uncond"]) > 512
            ):
                rejected["tokens"] += 1
            else:
                clean.append(
                    dict(
                        item_id=identity(sid),
                        source_row_id=sid,
                        **{k: row[k] for k in ("knowledge", "dialogue_history", "response")},
                        **measured,
                    )
                )
                seen.update([sid, query])
                seen_prose.update(prose)
        if time.monotonic() - heartbeat >= 60:
            progress(f"tokenization heartbeat clean={len(clean)}")
            heartbeat = time.monotonic()
    return clean, rejected


def partition(candidates: list[Json]) -> list[Json]:
    """Balance fixed hash strata without observing correctness outcomes."""
    pools = [
        sorted(
            (r for r in candidates if polarity(r["source_row_id"]) == bit),
            key=lambda r: (
                hashlib.sha256(f"{SEED}:rank:{r['source_row_id']}".encode()).hexdigest(),
                r["item_id"],
            ),
        )[:450]
        for bit in (0, 1)
    ]
    if any(len(pool) != 450 for pool in pools):
        raise ValueError("need 450 eligible rows per ID-derived stratum")
    selected = [row for pair in zip(*pools, strict=True) for row in pair]
    return [
        dict(
            r,
            static_role="TRAIN450" if i < 450 else "CAL150" if i < 600 else "TEST300",
            shard="abc"[i // 300],
            selection_order=i,
        )
        for i, r in enumerate(selected)
    ]


def protocol() -> Json:
    """Freeze fair comparisons and shift diagnostics without claiming a certificate."""
    p = g.protocol()
    p["templates"] = dict(
        conditional="Knowledge: {knowledge}\nDialogue:\n{dialogue_history}\nAssistant: {response}\n",
        unconditional="Assistant: {response}\n",
        add_bos=False,
        special=False,
        answer_range="leading response space through response; exclude terminal newline; reject merged boundaries",
    )
    p["selection"] = dict(
        seed=SEED,
        identity="halueval/dialogue:<zero-based parquet row>",
        polarity='SHA256(UTF8("9804:"+row_id)).digest()[0] % 2; one selected response only',
        rank='SHA256(UTF8("9804:rank:"+row_id)); ascending hex; first450 per fixed stratum, interleaved',
        roles="first450 TRAIN; next150 CAL; last300 TEST; shards successive300",
        labels="derive only after authenticated public seal; no evaluator vault inspection",
    )
    p["bootstrap"].update(seed=SEED, unit="independent dialogue TEST300 row")
    p["cross_dataset_transfer"] = dict(
        source="V827 HaluEval/general (Exp9791)",
        target="V828 HaluEval/dialogue",
        source_cohort_authority_sha256=GENERAL_SHA256,
        contrast="frozen general TRAIN450 transform/coefficients and CAL150 temperature/threshold vs dialogue TRAIN450 fit and CAL150 calibration; same unopened TEST300",
        metrics=["AUROC", "Brier", "accepted coverage", "accepted hallucination risk"],
        paper="https://arxiv.org/abs/2606.29054v2",
        target_certificate_claimed=False,
        loss="binary selected-response hallucination, M=1",
        targets=[0.1, 0.2, 0.4],
        delta=0.05,
        feasibility="minimum abstention=max(0,(mu-alpha)/(1-alpha)); report CAL estimate and uncertainty separately",
        certification="CAL150 only: thresholds j/100 for j=0..100; Hoeffding upper risk=min(1,empirical accepted risk+sqrt(log(101/0.05)/(2*n_accepted))); empty accepted set uncertifiable",
        shift="source calibration is not exchangeable target calibration; report frozen transfer risk violations without claiming target certification",
        monitor="full feedback only after sealed block predictions; anytime Hoeffding union delta_t=.05/(t*(t+1)); target labels never tune prior thresholds",
        bootstrap="paired TEST300 draws shared across frozen-transfer and target-fit arms; no TEST tuning",
    )
    p["online"]["prior"] = (
        "frozen V827/general TRAIN-only coefficients; all general TEST access is historical development"
    )
    p["online"]["stream"] = (
        "TRAIN450 only, blocks of30 ordered by answer_token_count then selection_order"
    )
    return p


def verify_seal(seal_ref: Json) -> Json:
    """Reconstruct role assignments and token slices instead of trusting rewritten hashes."""
    seal = g.read_reference(seal_ref)
    if g.read_reference(seal["protocol_reference"]) != protocol():
        raise ValueError("protocol drift")
    rows = g.read_reference(seal["public_roster_reference"])["rows"]
    candidates = [
        {k: v for k, v in r.items() if k not in {"static_role", "shard", "selection_order"}}
        for r in rows
    ]
    if (
        any(set(r) != ROW_FIELDS for r in rows)
        or len(rows) != 900
        or len({r["source_row_id"] for r in rows}) != 900
        or rows != partition(candidates)
    ):
        raise ValueError("public roster drift")
    for row in rows:
        a, b = row["answer_start"], row["answer_end"]
        x, y = row["answer_start_uncond"], row["answer_end_uncond"]
        if not (
            row["item_id"] == identity(row["source_row_id"])
            and 0 < a < b < len(row["tokens_cond"]) == row["total_tokens_cond"] <= 512
            and 0 < x < y < len(row["tokens_uncond"]) == row["total_tokens_uncond"] <= 512
            and b - a == y - x == row["answer_token_count"] >= 4
            and row["tokens_cond"][a:b] == row["tokens_uncond"][x:y]
        ):
            raise ValueError("roster token drift")
    for shard in "abc":
        if g.read_reference(seal[f"shard_{shard}_reference"])["rows"] != [
            r for r in rows if r["shard"] == shard
        ]:
            raise ValueError("shard drift")
    return dict(item_count=900, rows=rows)


def evaluator_rows(rows: list[Json], seal: Json) -> list[Json]:
    """Only an authenticated public seal authorizes deriving evaluator outcomes."""
    verify_seal(seal)
    return [dict(item_id=r["item_id"], label=polarity(r["source_row_id"])) for r in rows]


def reductions(rows: list[Json]) -> Json:
    """Recompute headline counts from sealed rows so summaries cannot drift."""
    return dict(
        item_count=len(rows),
        max_total_tokens=max(max(r["total_tokens_cond"], r["total_tokens_uncond"]) for r in rows),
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
    """Durably publish roles before deriving labels; never reopen the evaluator vault."""
    began = time.monotonic()
    phases: Json = {}
    progress("authenticate_before")
    source_ref, model_ref = g.reference(source), g.reference(model_path)
    if source_ref["sha256"] != SOURCE_SHA256 or model_ref["sha256"] != MODEL_SHA256:
        raise ValueError("source/tokenizer authentication failed")
    general_ref = g.reference(GENERAL)
    if general_ref["sha256"] != GENERAL_SHA256:
        raise ValueError("general authority authentication failed")
    phases["authentication"] = time.monotonic() - began
    progress("authenticate_after public_projection_before")
    rows = public_rows(source)
    progress(f"public_projection_after rows={len(rows)} exposure_before")
    inv = inventory(root, rows)
    inv_ref = g.write_json(raw / "exposure_inventory.json", inv)
    phases["exposure_complete"] = time.monotonic() - began
    progress(f"exposure_after files={len(inv['files'])} tokenizer_metadata_before")
    model = g.load_tokenizer(model_path, factory)
    progress("tokenizer_metadata_after filtering_before")
    try:
        clean, rejected = eligible(rows, inv, model)
    finally:
        model.close()
    selected = partition(clean)
    phases["tokenization_complete"] = time.monotonic() - began
    progress(f"filtering_after eligible={len(clean)} public_seal_before")
    refs = dict(
        public_roster_reference=g.write_json(raw / "public_roster.json", dict(rows=selected))
    )
    for shard in "abc":
        refs[f"shard_{shard}_reference"] = g.write_json(
            raw / f"shard_{shard}.json", dict(rows=[r for r in selected if r["shard"] == shard])
        )
    protocol_ref = g.write_json(raw / "protocol.json", protocol())
    seal_ref = g.write_json(
        raw / "seal.json",
        dict(
            **refs,
            protocol_reference=protocol_ref,
            inventory_reference=inv_ref,
            source_reference=source_ref,
            model_reference=model_ref,
            general_authority_reference=general_ref,
            eligible_identity_checksum=g.hash_value(sorted(r["item_id"] for r in clean)),
            sealed_monotonic_ns=time.monotonic_ns(),
            seed=SEED,
        ),
    )
    verify_seal(seal_ref)
    phases["public_sealed"] = time.monotonic() - began
    progress("public_seal_after evaluator_derivation_before")
    access_ns = time.monotonic_ns()
    labels = evaluator_rows(selected, seal_ref)
    label_ref = g.write_json(
        raw / "evaluator_labels.json",
        dict(
            rows=labels,
            public_seal_sha256=seal_ref["sha256"],
            label_access_monotonic_ns=access_ns,
            roles_sealed_before_label_access=True,
        ),
    )
    phases["evaluator_sealed"] = time.monotonic() - began
    progress("evaluator_derivation_after vault_unopened")
    return dict(
        **refs,
        **reductions(selected),
        seal_reference=seal_ref,
        evaluator_labels_reference=label_ref,
        inventory_reference=inv_ref,
        source_reference=source_ref,
        model_reference=model_ref,
        general_authority_reference=general_ref,
        target_model=dict(
            reference=model_ref,
            role="gguf_tokenizer_metadata_only",
            inference_invoked=False,
            inference_weights_loaded=False,
        ),
        gate_policy="current_milestone_only_v1",
        runner_identity=dict(
            pid=os.getpid(), hostname=platform.node(), python=sys.version, executable=sys.executable
        ),
        root=str(root.resolve()),
        roles_sealed_before_label_access=True,
        evaluator_labels_unopened=True,
        label_access_monotonic_ns=access_ns,
        eligible_candidate_count=len(clean),
        excluded_counts=rejected,
        historical_exposure_file_count=len(inv["files"]),
        preregistered_protocol=protocol(),
        phase_timings_s=phases,
    )


def verify_work(work: Json, factory: Any = None) -> bool:
    """Cold replay redoes exposure, exact tokenization and selection without opening labels."""
    progress("cold_replay_authenticate_before")
    for key, expected in [
        ("source_reference", SOURCE_SHA256),
        ("model_reference", MODEL_SHA256),
        ("general_authority_reference", GENERAL_SHA256),
    ]:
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
        "general_authority_reference",
    ]:
        if work[key] != seal[key]:
            raise ValueError("work authority drift")
    progress("cold_replay_authenticate_after exposure_before")
    rows = public_rows(Path(work["source_reference"]["path"]))
    inv = inventory(Path(work["root"]), rows)
    if inv != g.read_reference(work["inventory_reference"]):
        raise ValueError("inventory drift")
    progress("cold_replay_exposure_after tokenizer_before")
    model = g.load_tokenizer(Path(work["model_reference"]["path"]), factory)
    try:
        clean, rejected = eligible(rows, inv, model)
    finally:
        model.close()
    selected = partition(clean)
    if (
        selected != checked["rows"]
        or rejected != work["excluded_counts"]
        or g.hash_value(sorted(r["item_id"] for r in clean)) != seal["eligible_identity_checksum"]
        or any(work[k] != v for k, v in reductions(selected).items())
    ):
        raise ValueError("replayed work drift")
    label_payload = dict(
        rows=evaluator_rows(selected, work["seal_reference"]),
        public_seal_sha256=work["seal_reference"]["sha256"],
        label_access_monotonic_ns=work["label_access_monotonic_ns"],
        roles_sealed_before_label_access=True,
    )
    import json

    blob = (json.dumps(label_payload, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
    if (
        work["label_access_monotonic_ns"] <= seal["sealed_monotonic_ns"]
        or work["evaluator_labels_reference"]["sha256"]
        != "sha256:" + hashlib.sha256(blob).hexdigest()
        or g.reference(Path(work["evaluator_labels_reference"]["path"]))
        != work["evaluator_labels_reference"]
    ):
        raise ValueError("evaluator seal drift")
    progress("cold_replay_after vault_unopened")
    return True
