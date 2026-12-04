"""Seal independent query roles before opening human outcomes.

Independence covers recorded historical exposure. Unrecorded access and model
pretraining are unknown; this authority makes no detector performance claim.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any, cast
import unicodedata

import pyarrow as pa
import pyarrow.parquet as pq

Json = dict[str, Any]
PARQUET_READ: Any = pq.read_table
PARQUET_SCHEMA: Any = pq.read_schema
ARROW_TYPES: Any = pa.types
ROOT = Path(__file__).resolve().parents[3]
SEED = 9763
SOURCE = (
    Path.home()
    / ".cache/huggingface/hub/datasets--pminervini--HaluEval/snapshots/12a856119f03975a94509091e8cada3e6be6ead7/general/data-00000-of-00001.parquet"
)
SOURCE_SHA256 = "sha256:d3ea13db77f51eaab6ad107911d1b1044b9001606bc9e113f91d509745cc5540"
MODEL_SHA256 = "sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169"
MODEL = (
    Path.home()
    / ".cache/huggingface/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/fe1e2a23d973adb629709749dc4f6756df66ef10/Qwen3.8-27B-Q4_K_M.gguf"
)
MODEL_SPECS = [dict(hf_id="unsloth/Qwen3.8-27B-GGUF", quantization="Q4_K_M")]
PUBLIC_COLUMNS = ["ID", "user_query", "chatgpt_response"]
LABEL_COLUMNS = ["ID", "hallucination", "hallucination_spans"]
COND_TEMPLATE = "User query:\n{user_query}\n\nAssistant response:\n"
UNCOND_TEMPLATE = "Assistant response:\n"
ROW_FIELDS = set(
    [
        "item_id",
        "source_row_id",
        "user_query",
        "chatgpt_response",
        "tokens_cond",
        "tokens_uncond",
        "answer_start_token_idx",
        "answer_start_token_idx_uncond",
        "total_tokens_cond",
        "total_tokens_uncond",
        "answer_tokens",
        "static_role",
        "online_role",
        "shard",
        "selection_order",
        "stream_order",
        "stream_block",
    ]
)
SKIP_DIRS = {
    "invocations",
    "retained",
    "historical",
    "validation",
    "validators",
    "fixgate-validation",
    "tests",
    "archive",
    ".git",
}
ID_FIELDS = {
    "id",
    "source_id",
    "source_ids",
    "qid",
    "stable_id",
    "item_id",
    "unit_id",
    "known_source_ids",
}


def progress(phase: str) -> None:
    """A flushed line distinguishes slow work from a stalled process."""
    print(f"[exp9763] {phase}", flush=True)


def hash_value(value: Any) -> str:
    """Canonical JSON binds the same semantic values across replay processes."""
    return (
        "sha256:"
        + hashlib.sha256(
            json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest()
    )


def reference(path: Path) -> Json:
    """Stream model bytes rather than copying a large weight file into memory."""
    digest = hashlib.sha256()
    heartbeat = time.monotonic()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            if time.monotonic() - heartbeat >= 60:
                progress(f"hash heartbeat {path}")
                heartbeat = time.monotonic()
    return dict(path=str(path.resolve()), sha256="sha256:" + digest.hexdigest())


def write_json(path: Path, value: Json, immutable: bool = True) -> Json:
    """Durable atomic writes prevent readers from observing incomplete evidence."""
    blob = (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
    if immutable and path.exists():
        if path.read_bytes() != blob:
            raise ValueError("immutable evidence drift")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
        with temporary.open("wb") as stream:
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    return reference(path)


def read_reference(ref: Json) -> Json:
    """Authenticate persisted bytes before trusting their decoded contents."""
    path = Path(ref["path"])
    if reference(path) != ref:
        raise ValueError("reference hash mismatch")
    return cast(Json, json.loads(path.read_text()))


def read_columns(path: Path, columns: list[str]) -> list[Json]:
    """Parquet column projection keeps outcome buffers out of the public phase."""
    return cast(list[Json], PARQUET_READ(path, columns=columns).to_pylist())


def public_rows(rows: list[Json]) -> list[Json]:
    """Reject label-bearing input rather than silently allowing accidental access."""
    if any(set(row) != set(PUBLIC_COLUMNS) for row in rows):
        raise ValueError("public columns must contain no labels")
    return rows


def shingles(text: str) -> set[str]:
    """Punctuation and case cannot hide a shared twelve-word prose passage."""
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())
    return {" ".join(words[i : i + 12]) for i in range(len(words) - 11)}


def historical_files(root: Path) -> list[Path]:
    """Scan canonical corpus evidence; preserved invocation copies add no exposures."""
    paths = set()
    heartbeat = time.monotonic()
    for base in ("data", "results", "results/raw"):
        for directory, dirs, names in os.walk(root / base):
            dirs[:] = sorted(
                d
                for d in dirs
                if base != "results" and d not in SKIP_DIRS and "experiment_9763" not in d
            )
            for name in sorted(names):
                p = Path(directory) / name
                if (
                    "experiment_9763" not in name
                    and p.suffix in {".json", ".jsonl", ".parquet", ".csv", ".tsv"}
                    and (
                        base == "data"
                        or any(
                            t in name.lower()
                            for t in (
                                "corpus",
                                "manifest",
                                "roster",
                                "exposure",
                                "cohort",
                                "authority",
                            )
                        )
                    )
                ):
                    paths.add(p)
            if time.monotonic() - heartbeat >= 60:
                progress(f"inventory discovery heartbeat {directory}")
                heartbeat = time.monotonic()
    return sorted(paths)


def decode_document(text: str) -> Any:
    """Legacy generation logs can contain prose despite a JSON file extension."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return re.sub(r'"(?:\\.|[^"\\])*"\s*:', "", text)


def numeric_array(kind: Any) -> bool:
    """Pixel arrays contain neither word passages nor embedded identifier fields."""
    nested = False
    while (
        ARROW_TYPES.is_list(kind)
        or ARROW_TYPES.is_large_list(kind)
        or ARROW_TYPES.is_fixed_size_list(kind)
    ):
        nested = True
        kind = kind.value_type
    return bool(
        nested
        and (
            ARROW_TYPES.is_integer(kind)
            or ARROW_TYPES.is_floating(kind)
            or ARROW_TYPES.is_boolean(kind)
        )
    )


def documents(path: Path) -> Iterator[Any]:
    """Read recorded text across the repository's structured corpus formats."""
    if path.suffix == ".jsonl":
        with path.open(errors="replace") as stream:
            for line in stream:
                if line.strip():
                    yield decode_document(line)
    elif path.suffix in {".csv", ".tsv"}:
        with path.open(errors="replace") as stream:
            yield from csv.DictReader(stream, delimiter="\t" if path.suffix == ".tsv" else ",")
    elif path.suffix == ".parquet":
        columns = [
            field.name
            for field in PARQUET_SCHEMA(path)
            if field.name.casefold() in ID_FIELDS
            or field.name.casefold().endswith(("_id", "_ids"))
            or not numeric_array(field.type)
        ]
        yield from PARQUET_READ(path, columns=columns).to_pylist()
    else:
        yield decode_document(path.read_text(errors="replace"))


def item_identity(source_id: str) -> str:
    """Local row counters require a corpus namespace to identify an exposed query."""
    return "halueval/general:" + source_id


def is_general(value: str) -> bool:
    """Only declared provenance or file paths can qualify legacy local identities."""
    return {"halueval", "general"} <= set(re.findall(r"[a-z]+", value.casefold()))


def inventory(root: Path, candidates: list[Json]) -> Json:
    """Intersect only candidate shingles to avoid retaining historical prose copies."""
    candidate_ids = {item_identity(str(r["ID"])): str(r["ID"]) for r in candidates}
    raw_ids = set(candidate_ids.values())
    literal_hits: set[str] = set()
    index: dict[str, set[str]] = {}
    for row in candidates:
        for text in (row["user_query"], row["chatgpt_response"]):
            for shingle in shingles(text):
                index.setdefault(shingle, set()).add(str(row["ID"]))
    id_hits: set[str] = set()
    prose_hits: set[str] = set()
    files: list[Json] = []
    seen: set[str] = set()
    parsed_digests: set[tuple[str, bool]] = set()
    seen_prose: set[bytes] = set()
    pending = historical_files(root)
    heartbeat = time.monotonic()

    def visit(value: Any, field: str = "", same_corpus: bool = False) -> None:
        nonlocal heartbeat
        if time.monotonic() - heartbeat >= 60:
            progress(f"inventory prose heartbeat files={len(files)}")
            heartbeat = time.monotonic()
        if isinstance(value, dict):
            if (
                set(value) == {"line", "path", "executed", "excluded"}
                and type(value["line"]) is int
                and type(value["executed"]) is bool
                and type(value["excluded"]) is bool
            ):
                return
            same_corpus = (
                same_corpus
                or any(
                    isinstance(child, str) and is_general(child)
                    for key, child in value.items()
                    if key.casefold()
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
                    and str(value.get("config", "")).casefold() == "general"
                )
            )
            if (
                field == "files"
                and set(value) == {"path", "sha256"}
                and Path(value["path"]).is_file()
            ):
                if reference(Path(value["path"])) != value:
                    raise ValueError("historical reference hash mismatch")
                pending.append(Path(value["path"]))
            for key, child in value.items():
                if key != "shingles":
                    visit(
                        child,
                        field
                        if field in {"source_bytes", "normalized_contents"}
                        else key.casefold(),
                        same_corpus,
                    )
        elif isinstance(value, list):
            if not (field in ID_FIELDS or field.endswith(("_id", "_ids"))) and all(
                isinstance(child, (int, float, type(None))) for child in value
            ):
                return
            for child in value:
                visit(child, field, same_corpus)
        elif isinstance(value, (str, int)):
            if field in ID_FIELDS or field.endswith(("_id", "_ids")):
                if str(value) in raw_ids:
                    literal_hits.add(str(value))
                identity_value = (
                    item_identity(str(value))
                    if same_corpus and str(value) in raw_ids
                    else str(value)
                )
                if identity_value in candidate_ids:
                    id_hits.add(candidate_ids[identity_value])
            if isinstance(value, str):
                if field in {"source_bytes", "normalized_contents"}:
                    try:
                        value = bytes.fromhex(value).decode(errors="replace")
                    except ValueError:
                        pass
                    visit(decode_document(value), same_corpus=same_corpus)
                    return
                digest = hashlib.sha256(value.encode()).digest()
                if digest in seen_prose:
                    return
                seen_prose.add(digest)
                for shingle in shingles(value):
                    prose_hits.update(index.get(shingle, ()))

    while pending:
        path = pending.pop()
        identity = str(path.resolve())
        if identity in seen:
            continue
        seen.add(identity)
        progress(f"inventory_file_before {path}")
        ref = reference(path)
        files.append(ref)
        content_identity = (ref["sha256"], is_general(str(path)))
        if content_identity in parsed_digests:
            continue
        parsed_digests.add(content_identity)
        for document in documents(path):
            visit(document, same_corpus=content_identity[1])
            if time.monotonic() - heartbeat >= 60:
                progress(f"inventory scan heartbeat files={len(files)} {path}")
                heartbeat = time.monotonic()
        progress(f"inventory_file_after {path}")
    return dict(
        files=files,
        id_overlap_ids=sorted(id_hits),
        prose_overlap_ids=sorted(prose_hits),
        identity_policy="corpus-qualified halueval/general:<source_row_id>; declared general provenance qualifies historical local IDs",
        literal_numeric_id_collision_count=sum(sid.isdigit() for sid in literal_hits),
        scope="All structured data/ files, canonical results/ corpus/cohort/authority primaries, and results/raw corpus/manifest/roster/exposure files, recursively authenticated exposure-inventory references.",
        excluded_snapshot_directories=sorted(SKIP_DIRS),
        normalization="NFKC/casefold/Unicode words; 12 words within each prose value",
        legacy_text_policy="Invalid UTF-8 uses replacement characters; malformed JSON is scanned as prose after removal of JSON keys. Exact original bytes remain SHA256-bound.",
        limitations=[
            "Undocumented exposure and model pretraining are unknown. Preserved invocation snapshots are not canonical exposure events."
        ],
    )


def token_lengths(model: Any, query: str, answer: str) -> Json:
    """Require literal prefix agreement so collected answer logits have exact indices."""
    result: Json = {}
    suffixes = []
    for name, prefix in (
        ("cond", COND_TEMPLATE.format(user_query=query)),
        ("uncond", UNCOND_TEMPLATE),
    ):
        prefix_ids = model.tokenize(prefix.encode(), add_bos=False, special=False)
        ids = model.tokenize((prefix + answer).encode(), add_bos=False, special=False)
        if ids[: len(prefix_ids)] != prefix_ids:
            raise ValueError("token prefix merged with response")
        result["tokens_" + name] = ids
        result["total_tokens_" + name] = len(ids)
        result["answer_start_token_idx" + ("_uncond" if name == "uncond" else "")] = len(prefix_ids)
        suffixes.append(ids[len(prefix_ids) :])
    if suffixes[0] != suffixes[1]:
        raise ValueError("conditional/unconditional answer prefix mismatch")
    result["answer_tokens"] = len(suffixes[0])
    return result


def eligible(rows: list[Json], inv: Json, model: Any) -> tuple[list[Json], Json]:
    """Use only public text, exposure and lengths; labels never affect eligibility."""
    blocked = set(inv["id_overlap_ids"]) | set(inv["prose_overlap_ids"])
    seen_ids: set[str] = set()
    seen_queries: set[str] = set()
    clean: list[Json] = []
    rejected = dict(exposure=0, duplicate=0, trivial=0, tokens=0)
    heartbeat = time.monotonic()
    for row in sorted(rows, key=lambda r: (str(r["ID"]), r["user_query"], r["chatgpt_response"])):
        sid, query, answer = str(row["ID"]), row["user_query"], row["chatgpt_response"]
        normalized = " ".join(unicodedata.normalize("NFKC", query).casefold().split())
        if sid in blocked:
            rejected["exposure"] += 1
        elif sid in seen_ids or normalized in seen_queries:
            rejected["duplicate"] += 1
        elif sid in {"", "ID"} or len(query.strip()) < 10 or len(answer.strip()) < 10:
            rejected["trivial"] += 1
        else:
            try:
                measured = token_lengths(model, query, answer)
            except ValueError:
                rejected["tokens"] += 1
                continue
            if (
                measured["answer_tokens"] < 4
                or max(measured["total_tokens_cond"], measured["total_tokens_uncond"]) > 512
            ):
                rejected["tokens"] += 1
            else:
                clean.append(
                    dict(
                        item_id=item_identity(sid),
                        source_row_id=sid,
                        user_query=query,
                        chatgpt_response=answer,
                        **measured,
                    )
                )
                seen_ids.add(sid)
                seen_queries.add(normalized)
        if time.monotonic() - heartbeat >= 60:
            progress(f"tokenization heartbeat eligible={len(clean)}")
            heartbeat = time.monotonic()
    return clean, rejected


def rank(item_id: str) -> str:
    """A fixed identity hash prevents outcomes from choosing cohort membership."""
    return hashlib.sha256((str(SEED) + item_id).encode()).hexdigest()


def partition(candidates: list[Json]) -> list[Json]:
    """The stream changes lengths causally while preserving shared CAL and TEST roles."""
    if len(candidates) < 900:
        raise ValueError("need 900 independent eligible queries")
    selected = sorted(candidates, key=lambda r: (rank(r["item_id"]), r["item_id"]))[:900]
    rows = [
        dict(
            r,
            selection_order=i,
            static_role="TRAIN450" if i < 450 else "CAL150" if i < 600 else "TEST300",
            online_role="STREAM450" if i < 450 else "CAL150" if i < 600 else "TEST300",
            shard="abc"[i // 300],
            stream_order=None,
            stream_block=None,
        )
        for i, r in enumerate(selected)
    ]
    for i, row in enumerate(
        sorted(rows[:450], key=lambda r: (r["answer_tokens"], r["selection_order"]))
    ):
        row.update(stream_order=i, stream_block=i // 30)
    return rows


def protocol() -> Json:
    """Freeze feature formulas and future tests without asserting a scientific result."""
    return dict(
        primary_hypothesis="localized_contrastive_energy improves independent TEST300 AUROC and Brier beyond probability_length_rich",
        localized_contrastive_energy=[
            "log1p_answer_length",
            "mean_M",
            "p90_M",
            "p95_M",
            "max_M",
            "std_M",
            "contrast_p95_minus_median_M",
            "mean_abs_D",
            "p95_abs_D",
            "max_pos_D",
            "signed_mean_D",
            "mean_E_tok",
            "p95_E_tok",
            "mean_delta_M_ctx",
            "p95_delta_M_ctx",
            "mean_delta_E_tok_ctx",
        ],
        probability_length_rich=[
            "log1p_answer_length",
            "mean_nll",
            "p90_nll",
            "p95_nll",
            "max_nll",
            "std_nll",
            "mean_entropy",
            "p90_entropy",
            "p95_entropy",
            "max_entropy",
            "std_entropy",
            "mean_delta_nll_ctx",
            "p95_delta_nll_ctx",
            "mean_delta_ent_ctx",
        ],
        formulas=dict(
            z_t="full vocabulary logits at input position answer_start+t-1 predicting response token a_t; t=0..T-1",
            M_t="-logsumexp(z_t)",
            E_tok_t="-z_t[a_t]",
            D_t="logsumexp(z_(t+1))-z_t[a_t]; t=0..T-2, within response only",
            max_pos_D="max(0,max(D))",
            nll_t="logsumexp(z_t)-z_t[a_t]",
            entropy_t="-sum(softmax(z_t)*log_softmax(z_t))",
            ctx="conditional minus unconditional at the same answer token t; PMI feature sign is delta_nll, not its negation",
            reductions="answer positions only; float64; numpy quantile method=linear; std ddof=0; log1p(T)",
            softmax_energy_features=False,
        ),
        templates=dict(
            conditional=COND_TEMPLATE, unconditional=UNCOND_TEMPLATE, add_bos=False, special=False
        ),
        selection=dict(
            identity="halueval/general:<source_row_id>; original source_row_id retained; unrelated local counters are not globally identical",
            seed=SEED,
            rank="SHA256(UTF8(str(seed)||item_id)); ascending hex, item_id ties",
            labels="no access until public seal authenticated",
        ),
        fit=dict(
            train="TRAIN450 only",
            transform="TRAIN mean/std ddof0; constant scale=1",
            objective="mean binary logloss + 0.005*sum(nonintercept theta**2)",
            optimizer="L-BFGS-B",
            maxiter=2000,
            gtol=1e-7,
            ftol=1e-12,
            initialization="zeros",
            same_optimizer_and_regularization=True,
        ),
        calibration=dict(
            role="CAL150 only",
            temperatures=[0.5, 1, 2, 4],
            criterion="minimum logloss, ascending ties",
            accept_lte=0.1,
            reject_gte=0.9,
        ),
        bootstrap=dict(
            draws=10000,
            seed=SEED,
            unit="independent TEST300 query",
            sample_size=300,
            replacement=True,
            paired=True,
            shared_draws_across_arms=True,
            confidence=0.95,
            tail=0.025,
            quantile_method="linear",
            bounds="quantile(draw deltas,[0.025,0.975]); AUROC energy-control; Brier control-energy",
            single_class_draws="redraw until 10000 draws containing both classes; seed stream is fixed",
            required_for=["prospective_energy_increment_score", "independent_generalization_score"],
            acceptance="both lower bounds strictly >0, energy accepted-risk <= control accepted-risk; zero accepted fails; one frozen TEST evaluation",
        ),
        online=dict(
            prior="cross-domain V824 RAGTruth TRAIN-only learned prior; historical development, no independent evidence",
            stream="STREAM450 ordered by answer_tokens then selection_order; 15 blocks of 30; length-ordered regime shift",
            release="predict entire block before evaluator releases its labels; no future, CAL or TEST labels in fitting",
            guard="CAL150 logloss nonincrease accepts update, otherwise keep prior",
            retention="fixed TEST300; never select on TEST",
        ),
        scientific_scores="pre-registered only; no efficacy score measured by this authority",
    )


def verify_seal(seal_ref: Json) -> Json:
    """Reconstruct roles rather than accepting hashes of a re-written roster."""
    seal = read_reference(seal_ref)
    protocol_value = read_reference(seal["protocol_reference"])
    if protocol_value != protocol():
        raise ValueError("protocol drift")
    rows = read_reference(seal["public_roster_reference"])["rows"]
    if any(set(r) != ROW_FIELDS for r in rows):
        raise ValueError("public roster fields")
    candidates = [
        {
            k: v
            for k, v in r.items()
            if k
            not in {
                "static_role",
                "online_role",
                "shard",
                "selection_order",
                "stream_order",
                "stream_block",
            }
        }
        for r in rows
    ]
    if (
        len(rows) != 900
        or len({r["item_id"] for r in rows}) != 900
        or len({r["user_query"] for r in rows}) != 900
        or rows != partition(candidates)
    ):
        raise ValueError("roster roles or independence drift")
    for shard in "abc":
        if read_reference(seal[f"shard_{shard}_roster_reference"])["rows"] != [
            r for r in rows if r["shard"] == shard
        ]:
            raise ValueError("shard roster drift")
    for row in rows:
        start, uncond = row["answer_start_token_idx"], row["answer_start_token_idx_uncond"]
        if not (
            row["item_id"] == item_identity(row["source_row_id"])
            and len(row["user_query"].strip()) >= 10
            and len(row["chatgpt_response"].strip()) >= 10
            and 0 < start < row["total_tokens_cond"] == len(row["tokens_cond"]) <= 512
            and 0 < uncond < row["total_tokens_uncond"] == len(row["tokens_uncond"]) <= 512
            and row["answer_tokens"] >= 4
            and row["answer_tokens"] == len(row["tokens_cond"]) - start
            and row["tokens_cond"][start:] == row["tokens_uncond"][uncond:]
        ):
            raise ValueError("roster token ranges invalid")
    return dict(question_count=len(rows), rows=rows)


def label_rows(labels: list[Json], ids: list[str]) -> list[Json]:
    """Expose only binary outcomes and span counts in the evaluator vault."""
    lookup = {item_identity(str(r["ID"])): r for r in labels}
    ids = [sid if sid.startswith("halueval/general:") else item_identity(sid) for sid in ids]
    if any(lookup[sid]["hallucination"] not in {"yes", "no"} for sid in ids):
        raise ValueError("invalid evaluator label")
    return [
        dict(
            item_id=sid,
            label=int(lookup[sid]["hallucination"] == "yes"),
            span_count=len(lookup[sid]["hallucination_spans"]),
        )
        for sid in ids
    ]


def load_tokenizer(path: Path, factory: Any = None) -> Any:
    """CPU vocabulary-only loading allocates no model inference weights."""
    if factory is None:
        from llama_cpp import Llama

        factory = Llama
    progress("model_load_before vocab_only=True n_gpu_layers=0")
    model = factory(model_path=str(path), vocab_only=True, n_gpu_layers=0, verbose=False)
    progress("model_load_after")
    return model


def build(root: Path, raw: Path, source: Path, model_path: Path, factory: Any = None) -> Json:
    """Persist public authority before any outcome column is requested."""
    began = time.monotonic()
    phases: Json = {}
    progress("authenticate_before")
    source_ref, model_ref = reference(source), reference(model_path)
    if source_ref["sha256"] != SOURCE_SHA256:
        raise ValueError("source authentication failed")
    if model_ref["sha256"] != MODEL_SHA256:
        raise ValueError("model authentication failed")
    phases["authenticated"] = time.monotonic() - began
    rows = public_rows(read_columns(source, PUBLIC_COLUMNS))
    progress(f"inventory_before public_rows={len(rows)}")
    inv = inventory(root, rows)
    inv_ref = write_json(raw / "exposure_inventory.json", inv)
    phases["inventory_complete"] = time.monotonic() - began
    progress(f"inventory_after files={len(inv['files'])}")
    model = load_tokenizer(model_path, factory)
    phases["model_loaded"] = time.monotonic() - began
    try:
        clean, rejected = eligible(rows, inv, model)
    finally:
        model.close()
    selected = partition(clean)
    phases["tokenization_complete"] = time.monotonic() - began
    progress(f"public_sealing_before eligible={len(clean)}")
    refs = dict(public_roster_reference=write_json(raw / "public_roster.json", dict(rows=selected)))
    for shard in "abc":
        refs[f"shard_{shard}_roster_reference"] = write_json(
            raw / f"shard_{shard}.json", dict(rows=[r for r in selected if r["shard"] == shard])
        )
    protocol_ref = write_json(raw / "protocol.json", protocol())
    seal_ref = write_json(
        raw / "seal.json",
        dict(
            **refs,
            protocol_reference=protocol_ref,
            inventory_reference=inv_ref,
            source_reference=source_ref,
            model_reference=model_ref,
            eligible_identity_checksum=hash_value(sorted(r["item_id"] for r in clean)),
            sealed_monotonic_ns=time.monotonic_ns(),
            seed=SEED,
        ),
    )
    verify_seal(seal_ref)
    phases["public_sealed"] = time.monotonic() - began
    progress("public_sealing_after evaluator_label_access_before")
    access_ns = time.monotonic_ns()
    labels = label_rows(read_columns(source, LABEL_COLUMNS), [r["item_id"] for r in selected])
    label_ref = write_json(
        raw / "evaluator_labels.json",
        dict(
            rows=labels,
            public_seal_sha256=seal_ref["sha256"],
            label_access_monotonic_ns=access_ns,
            roles_sealed_before_label_access=True,
        ),
    )
    phases["evaluator_sealed"] = time.monotonic() - began
    progress("evaluator_label_access_after")
    return dict(
        **refs,
        seal_reference=seal_ref,
        evaluator_label_reference=label_ref,
        inventory_reference=inv_ref,
        source_reference=source_ref,
        model_reference=model_ref,
        root=str(root.resolve()),
        roles_sealed_before_label_access=True,
        independent_cohort_verified=True,
        question_count=900,
        response_count=900,
        max_total_tokens=max(
            max(r["total_tokens_cond"], r["total_tokens_uncond"]) for r in selected
        ),
        source_id_overlap_count=0,
        prose_shingle_overlap_count=0,
        eligible_candidate_count=len(clean),
        excluded_counts=rejected,
        historical_exposure_file_count=len(inv["files"]),
        identity_policy=inv["identity_policy"],
        literal_numeric_id_collision_count=inv["literal_numeric_id_collision_count"],
        preregistered_protocol=protocol(),
        phase_timings_s=phases,
        rows=[
            dict(
                unit_id=r["item_id"],
                total_tokens_cond=r["total_tokens_cond"],
                total_tokens_uncond=r["total_tokens_uncond"],
                answer_tokens=r["answer_tokens"],
            )
            for r in selected
        ],
        per_unit_rows=[
            dict(
                unit_id=r["item_id"],
                static_role=r["static_role"],
                shard=r["shard"],
                answer_tokens=r["answer_tokens"],
            )
            for r in selected
        ],
    )


def verify_work(work: Json, factory: Any = None) -> bool:
    """Cold replay re-runs exposure, tokenization and selection from authenticated inputs."""
    checked = verify_seal(work["seal_reference"])
    seal = read_reference(work["seal_reference"])
    for key in (
        "public_roster_reference",
        "shard_a_roster_reference",
        "shard_b_roster_reference",
        "shard_c_roster_reference",
        "source_reference",
        "model_reference",
        "inventory_reference",
    ):
        if work[key] != seal[key]:
            raise ValueError("work authority reference drift")
    for key, expected in (("source_reference", SOURCE_SHA256), ("model_reference", MODEL_SHA256)):
        if reference(Path(work[key]["path"])) != work[key] or work[key]["sha256"] != expected:
            raise ValueError("pinned work source/model hash mismatch")
    inv = read_reference(work["inventory_reference"])
    for ref in inv["files"]:
        if reference(Path(ref["path"])) != ref:
            raise ValueError("historical hash mismatch")
    public = public_rows(read_columns(Path(work["source_reference"]["path"]), PUBLIC_COLUMNS))
    replay_inv = inventory(Path(work["root"]), public)
    if replay_inv != inv:
        raise ValueError("historical exposure inventory drift")
    model = load_tokenizer(Path(work["model_reference"]["path"]), factory)
    try:
        clean, rejected = eligible(public, inv, model)
    finally:
        model.close()
    selected = partition(clean)
    expected_rows = [
        dict(
            unit_id=r["item_id"],
            total_tokens_cond=r["total_tokens_cond"],
            total_tokens_uncond=r["total_tokens_uncond"],
            answer_tokens=r["answer_tokens"],
        )
        for r in selected
    ]
    if (
        selected != checked["rows"]
        or hash_value(sorted(r["item_id"] for r in clean)) != seal["eligible_identity_checksum"]
        or work["rows"] != expected_rows
        or work["excluded_counts"] != rejected
    ):
        raise ValueError("replayed roster or reductions drift")
    labels = read_reference(work["evaluator_label_reference"])
    if (
        labels["public_seal_sha256"] != work["seal_reference"]["sha256"]
        or labels["label_access_monotonic_ns"] <= seal["sealed_monotonic_ns"]
    ):
        raise ValueError("label sealing order invalid")
    expected_labels = label_rows(
        read_columns(Path(work["source_reference"]["path"]), LABEL_COLUMNS),
        [r["item_id"] for r in selected],
    )
    if labels["rows"] != expected_labels:
        raise ValueError("evaluator label drift")
    return True
