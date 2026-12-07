"""Authenticate and seal balanced expert-domain questions without model inference.

Trusted sampling reads source annotations. Public consumers receive one answer
per unique question and no labels; replay reconstructs the private commitment.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import time
from typing import Any, cast

from carnot.reporting import fever_gold_cohort_authority_9830 as f
from carnot.reporting import halueval_general_cohort_9763 as g
from carnot.reporting.nlifever_cohort_authority_9927 import auc, normalized

Json = dict[str, Any]
ROOT, MODEL, MODEL_SHA256 = g.ROOT, g.MODEL, g.MODEL_SHA256
SOURCE = Path.home() / (
    ".cache/huggingface/hub/datasets--TIGER-Lab--MMLU-Pro/snapshots/"
    "b189ec765aa7ed75c8acfea42df31fdae71f97be/data/test-00000-of-00001.parquet"
)
SOURCE_SHA256 = "sha256:0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"
CONTRACT = ROOT / "results/experiment_9939_v839_contract.json"
CONTRACT_SHA256 = "sha256:42360387107113da70eb293c7d86b5561a849b027757b27105cbde30b36ad748"
SEED, GATE_POLICY = 9940, "current_milestone_only_v1"
DOMAINS = (
    "law",
    "economics",
    "health",
    "psychology",
    "biology",
    "history",
    "philosophy",
    "business",
)
QUOTAS = dict(
    TRAIN360=(23, 23, 23, 23, 22, 22, 22, 22),
    CAL240=(15,) * 8,
    TEST300=(19, 19, 19, 19, 19, 19, 18, 18),
)
PRIOR = (9738, 9750, 9763, 9794, 9804, 9817, 9830, 9843, 9862, 9875, 9888, 9901, 9914, 9927)
PUBLIC_FIELDS = set(
    [
        "item_id",
        "role",
        "shard_id",
        "question_id",
        "domain",
        "src_family",
        "conditional_prompt",
        "unconditional_prompt",
        "answer_text",
        "token_counts",
        "answer_token_span",
        "answer_char_len",
        "question_char_len",
    ]
)


def progress(phase: str) -> None:
    """Flush phase boundaries so external supervision sees ongoing work."""
    print(f"[exp9940] {phase}", flush=True)


def rank(row: Json, purpose: str = "question") -> str:
    """Domain-separated hashes give deterministic selection independent of input order."""
    return hashlib.sha256(f"9940:{purpose}:{row['question_id']}".encode()).hexdigest()


def project(rows: list[Json]) -> list[Json]:
    """Choose the exact closest incorrect option before token or exposure filtering."""
    candidates = []
    seen: set[int] = set()
    seen_questions: set[str] = set()
    for r in sorted(rows, key=lambda r: (r["question_id"], g.hash_value(r))):
        if r["category"] not in DOMAINS or r["question_id"] in seen:
            continue
        seen.add(r["question_id"])
        key = normalized(r["question"])
        if key in seen_questions:
            continue
        seen_questions.add(key)
        options, gold_index = r["options"], r["answer_index"]
        gold = options[gold_index].strip()
        choices = [
            (abs(len(a.strip()) - len(gold)), i, a.strip())
            for i, a in enumerate(options)
            if i != gold_index
            and a.strip() != gold
            and len(a.strip()) >= 12
            and abs(len(a.strip()) - len(gold)) <= max(8, 0.25 * len(gold))
        ]
        if not choices:
            continue
        _, hard_index, hard = min(choices)
        candidates.append(
            dict(
                question_id=r["question_id"],
                domain=r["category"],
                question=r["question"].strip(),
                src_family=r["src"],
                _answers=[gold, hard],
                _gold_index=gold_index,
                _distractor_index=hard_index,
            )
        )
    return candidates


def measure(model: Any, row: Json, answer: str) -> Json:
    """Verify literal prompts and identical nonempty answer token slices."""
    counts, spans, prompts, tails = {}, {}, {}, []
    for name, prefix in (
        (
            "conditional",
            f"Domain: {row['domain']}\nQuestion:\n{row['question']}\nCandidate Answer:\n",
        ),
        ("unconditional", "Candidate Answer:\n"),
    ):
        start = model.tokenize(prefix.encode(), add_bos=False, special=False)
        tokens = model.tokenize((prefix + answer).encode(), add_bos=False, special=False)
        if len(tokens) > 500 or tokens[: len(start)] != start or len(tokens) - len(start) < 5:
            raise ValueError("token budget or answer boundary failure")
        counts[name], spans[name], prompts[name + "_prompt"] = (
            len(tokens),
            [len(start), len(tokens)],
            prefix + answer,
        )
        tails.append(tokens[len(start) :])
    if tails[0] != tails[1]:
        raise ValueError("answer token slice mismatch")
    return dict(prompts, token_counts=dict(counts, answer=len(tails[0])), answer_token_span=spans)


def inventory(root: Path, candidates: list[Json]) -> Json:
    """Check all retained prior roster prose against candidate question/answer shingles."""
    index: dict[str, set[int]] = {}
    for r in candidates:
        for answer in r["_answers"]:
            text = f"Domain: {r['domain']}\nQuestion:\n{r['question']}\nCandidate Answer:\n{answer}"
            for shingle in g.shingles(text) | g.shingles("Candidate Answer:\n" + answer):
                index.setdefault(shingle, set()).add(r["question_id"])
    paths: list[Path] = []
    authorities: set[int] = set()
    for directory in sorted((root / "results/raw").glob("experiment_*")):
        parts = directory.name.split("_")
        if len(parts) > 2 and parts[1].isdigit() and 9738 <= int(parts[1]) <= 9939:
            retained = sorted(directory.rglob("public_roster.json"))
            paths.extend(retained)
            if retained:
                authorities.add(int(parts[1]))
    if not set(PRIOR) <= authorities or len(paths) < 18:
        raise ValueError("missing prior roster authorities/copies")
    hits: set[int] = set()

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            if value and not isinstance(value[0], (int, float)):
                for child in value:
                    visit(child)
        elif isinstance(value, str):
            for shingle in g.shingles(value):
                hits.update(index.get(shingle, ()))

    refs = []
    for path in paths:
        ref = g.reference(path)
        visit(g.read_reference(ref))
        refs.append(ref)
        progress(f"exposure roster={len(refs)}/{len(paths)} overlaps={len(hits)}")
    return dict(
        files=refs,
        files_checked=len(refs),
        required_authorities=list(PRIOR),
        overlap_question_ids=sorted(hits),
        shingle_words=12,
        scope="all retained V823-V838 public roster copies; pretraining exposure unknown",
    )


def admission(
    root: Path, source: Path, model_path: Path, factory: Any = None
) -> tuple[list[Json], Json, Json]:
    """Authenticate input bytes before parsing, then test both answers without inference."""
    progress("authentication before")
    if (
        g.reference(source)["sha256"] != SOURCE_SHA256
        or g.reference(model_path)["sha256"] != MODEL_SHA256
        or g.reference(CONTRACT)["sha256"] != CONTRACT_SHA256
    ):
        raise ValueError("source/tokenizer/contract authentication failed")
    contract = json.loads(CONTRACT.read_text())
    if contract["experiment_id"] != 9939 or contract["contract_ready_score"] != 1:
        raise ValueError("contract authentication failed")
    progress("authentication after parquet_read before")
    import pyarrow.parquet as pq

    reader: Any = pq.read_table
    rows = cast(list[Json], reader(source).to_pylist())
    candidates = project(rows)
    progress(f"parquet_read after rows={len(rows)} projected={len(candidates)} exposure before")
    inv = inventory(root, candidates)
    blocked = set(inv["overlap_question_ids"])
    progress("exposure after tokenizer_load before vocab_only=true")
    model = g.load_tokenizer(model_path, factory)
    progress("tokenizer_load after admission before")
    clean, excluded = [], dict(exposure=0, tokens=0)
    heartbeat = time.monotonic()
    try:
        for i, r in enumerate(candidates):
            if r["question_id"] in blocked:
                excluded["exposure"] += 1
            else:
                try:
                    measurements = [measure(model, r, answer) for answer in r["_answers"]]
                except ValueError:
                    excluded["tokens"] += 1
                else:
                    clean.append(dict(r, _measurements=measurements))
            if time.monotonic() - heartbeat >= 30:
                progress(f"admission checked={i + 1}/{len(candidates)} eligible={len(clean)}")
                heartbeat = time.monotonic()
    finally:
        model.close()
    progress(f"admission after eligible={len(clean)} excluded={excluded}")
    return clean, inv, excluded


def partition(candidates: list[Json]) -> tuple[list[Json], Json, Json]:
    """Freeze unique role pools, pair covariates, then assign exactly balanced classes."""
    pools = {d: sorted([r for r in candidates if r["domain"] == d], key=rank) for d in DOMAINS}
    selected: list[Json] = []
    balance: Json = {}
    for role, quotas in QUOTAS.items():
        balance[role] = {}
        for domain, n in zip(DOMAINS, quotas, strict=True):
            pool, pools[domain] = pools[domain][: 2 * n], pools[domain][2 * n :]
            if len(pool) != 2 * n:
                raise ValueError("insufficient unique domain/role pool")
            pool.sort(key=lambda r: (len(r["question"]), len(r["_answers"][0]), rank(r)))
            for i in range(0, len(pool), 2):
                for y, r in enumerate(sorted(pool[i : i + 2], key=lambda r: rank(r, "class"))):
                    selected.append(
                        dict(
                            r,
                            role=role,
                            _label=y,
                            answer_text=r["_answers"][y],
                            **r["_measurements"][y],
                        )
                    )
            balance[role][domain] = {str(y): n for y in (0, 1)}
    selected = [
        r
        for role in QUOTAS
        for r in sorted((r for r in selected if r["role"] == role), key=lambda r: rank(r, "public"))
    ]
    selected = [
        dict(
            r,
            item_id=f"mmlupro:{r['question_id']}",
            shard_id="ABC"[i // 300],
            answer_char_len=len(r["answer_text"]),
            question_char_len=len(r["question"]),
        )
        for i, r in enumerate(selected)
    ]
    lengths: Json = {}
    for role in ("all", *QUOTAS):
        rows = selected if role == "all" else [r for r in selected if r["role"] == role]
        observed = {
            field + "_auroc": auc(
                [r["_label"] for r in rows], [r[field + "_char_len"] for r in rows]
            )
            for field in ("answer", "question")
        }
        # Public names retain the length metric, not a source annotation.
        observed = {k.replace("_auroc", "_len_auroc"): v for k, v in observed.items()}
        if not all(0.45 <= v <= 0.55 for v in observed.values()):
            raise ValueError(f"length shortcut AUROC failed for {role}: {observed}; no resampling")
        lengths[role] = observed
    lengths.update(lengths["all"])
    progress(f"selection after items={len(selected)} length_aurocs={lengths['all']}")
    return selected, balance, lengths


def public_rows(selected: list[Json]) -> list[Json]:
    """An exact allowlist prevents source annotations from leaking to consumers."""
    return [{k: r[k] for k in sorted(PUBLIC_FIELDS)} for r in selected]


def question_text(row: Json) -> str:
    """Recover just the literal question from the allowlisted public prompt."""
    prefix = f"Domain: {row['domain']}\nQuestion:\n"
    return str(row["conditional_prompt"])[len(prefix) : -len(row["unconditional_prompt"]) - 1]


def validate_public(rows: list[Json]) -> None:
    """Reject label leakage, reused questions, changed roles, prompts or token boundaries."""
    if any(set(r) != PUBLIC_FIELDS for r in rows):
        raise ValueError("public schema leakage")
    if len(rows) != 900 or len({r["question_id"] for r in rows}) != 900:
        raise ValueError("public independence drift")
    for i, r in enumerate(rows):
        role = "TRAIN360" if i < 360 else "CAL240" if i < 600 else "TEST300"
        expected = f"Domain: {r['domain']}\nQuestion:\n"
        if (
            r["role"] != role
            or r["shard_id"] != "ABC"[i // 300]
            or r["domain"] not in DOMAINS
            or r["item_id"] != f"mmlupro:{r['question_id']}"
            or r["unconditional_prompt"] != "Candidate Answer:\n" + r["answer_text"]
            or not r["conditional_prompt"].startswith(expected)
            or not r["conditional_prompt"].endswith("\n" + r["unconditional_prompt"])
            or r["answer_char_len"] != len(r["answer_text"])
            or r["question_char_len"]
            != len(r["conditional_prompt"]) - len(expected) - len(r["unconditional_prompt"]) - 1
        ):
            raise ValueError("public role/prompt drift")
        for name in ("conditional", "unconditional"):
            start, end = r["answer_token_span"][name]
            if not (
                0 < start < end == r["token_counts"][name] <= 500
                and end - start == r["token_counts"]["answer"] >= 5
            ):
                raise ValueError("public token drift")

    if len({normalized(question_text(r)) for r in rows}) != 900:
        raise ValueError("public repeated question drift")


def target_model(ref: Json) -> Json:
    """Vocabulary metadata is provenance only, never a model forward pass."""
    return dict(
        hf_id="unsloth/Qwen3.8-27B-GGUF",
        role="gguf_tokenizer_metadata_only",
        vocab_only=True,
        inference_invoked=False,
        inference_weights_loaded=False,
        sha256=MODEL_SHA256,
        reference=ref,
    )


def reductions(rows: list[Json], inv: Json) -> Json:
    """Derive every count and per-unit row from the sealed public roster."""
    return dict(
        item_count=len(rows),
        unique_question_text_count=len({normalized(question_text(r)) for r in rows}),
        unique_question_count=len({r["question_id"] for r in rows}),
        prior_exposure_overlap_count=len(
            {r["question_id"] for r in rows} & set(inv["overlap_question_ids"])
        ),
        split_counts=dict(Counter(r["role"] for r in rows)),
        max_total_tokens=max(
            r["token_counts"][name] for r in rows for name in ("conditional", "unconditional")
        ),
        public_roster_contains_no_labels=all(set(r) == PUBLIC_FIELDS for r in rows),
        rows=[
            dict(
                unit_id=r["item_id"],
                total_tokens_cond=r["token_counts"]["conditional"],
                total_tokens_uncond=r["token_counts"]["unconditional"],
            )
            for r in rows
        ],
        per_unit_rows=[
            dict(
                unit_id=r["item_id"],
                question_id=r["question_id"],
                role=r["role"],
                shard_id=r["shard_id"],
                domain=r["domain"],
            )
            for r in rows
        ],
    )


def evaluator_rows(selected: list[Json]) -> list[Json]:
    """Materialize evaluator-only annotations after public roles have been committed."""
    return [
        dict(
            item_id=r["item_id"],
            question_id=r["question_id"],
            y=r["_label"],
            gold_index=r["_gold_index"],
            distractor_index=r["_distractor_index"],
        )
        for r in selected
    ]


def build(root: Path, raw: Path, source: Path, model_path: Path, factory: Any = None) -> Json:
    """Seal the public roster before exclusively creating a read-only evaluator vault."""
    clean, inv, excluded = admission(root, source, model_path, factory)
    selected, balance, lengths = partition(clean)
    rows = public_rows(selected)
    validate_public(rows)
    progress("public_seal before")
    public = g.write_json(raw / "public_roster.json", dict(rows=rows))
    sealed_ns = time.monotonic_ns()
    seal = g.write_json(
        raw / "role_seal.json",
        dict(
            public_roster_sha256=public["sha256"],
            roles_sealed_timestamp_ns=sealed_ns,
            random_seed=SEED,
        ),
    )
    progress("public_seal after evaluator_materialization before")
    materialized_ns = time.monotonic_ns()
    metadata = dict(public_roster_sha256=public["sha256"], role_seal_sha256=seal["sha256"])
    vault_dir = raw / "evaluator_vault"
    vault_dir.mkdir(mode=0o700)
    vault = f.write_vault(
        vault_dir / "evaluator_labels.json", dict(metadata, rows=evaluator_rows(selected))
    )
    inv_ref = g.write_json(raw / "exposure_inventory.json", inv)
    progress("evaluator_materialization after seal_verification complete vault_unopened=true")
    model_ref = g.reference(model_path)
    return dict(
        **reductions(rows, inv),
        root=str(root.resolve()),
        public_roster_reference=public,
        role_seal_reference=seal,
        evaluator_labels_reference=vault,
        inventory_reference=inv_ref,
        source_references=dict(test=g.reference(source)),
        model_reference=model_ref,
        contract_reference=g.reference(CONTRACT),
        target_model=target_model(model_ref),
        eligible_counts=dict(Counter(r["domain"] for r in clean)),
        excluded_counts=excluded,
        domain_balance_summary=balance,
        length_anti_shortcut_summary=lengths,
        roles_sealed_timestamp_ns=sealed_ns,
        label_materialization_timestamp_ns=materialized_ns,
        vault_metadata=metadata,
        evaluator_labels_unopened=True,
        gate_policy=GATE_POLICY,
        source_annotations_accessed_for_stratification=True,
        roles_sealed_before_label_access_scope="trusted sampler uses source annotations; evaluator file materialized only after public role seal",
    )


def verify_work(work: Json, factory: Any = None) -> bool:
    """Replay all selection from pinned source bytes without opening retained labels."""
    progress("cold_replay before")
    rows = g.read_reference(work["public_roster_reference"])["rows"]
    validate_public(rows)
    seal = g.read_reference(work["role_seal_reference"])
    if (
        seal.get("public_roster_sha256") != work["public_roster_reference"]["sha256"]
        or seal.get("roles_sealed_timestamp_ns") != work["roles_sealed_timestamp_ns"]
        or not work["roles_sealed_timestamp_ns"] < work["label_materialization_timestamp_ns"]
        or work["target_model"] != target_model(work["model_reference"])
    ):
        raise ValueError("public seal/tokenizer drift")
    clean, inv, excluded = admission(
        Path(work["root"]),
        Path(work["source_references"]["test"]["path"]),
        Path(work["model_reference"]["path"]),
        factory,
    )
    selected, balance, lengths = partition(clean)
    if (
        rows != public_rows(selected)
        or inv != g.read_reference(work["inventory_reference"])
        or excluded != work["excluded_counts"]
        or balance != work["domain_balance_summary"]
        or lengths != work["length_anti_shortcut_summary"]
        or work["contract_reference"] != g.reference(CONTRACT)
        or any(work[k] != v for k, v in reductions(rows, inv).items())
    ):
        raise ValueError("replayed reduction drift")
    metadata = dict(
        public_roster_sha256=work["public_roster_reference"]["sha256"],
        role_seal_sha256=work["role_seal_reference"]["sha256"],
    )
    blob = f.vault_blob(dict(metadata, rows=evaluator_rows(selected)))
    ref = work["evaluator_labels_reference"]
    stat = Path(ref["path"]).stat()
    if (
        work["vault_metadata"] != metadata
        or not work["evaluator_labels_unopened"]
        or ref["sha256"] != "sha256:" + hashlib.sha256(blob).hexdigest()
        or stat.st_size != len(blob)
        or stat.st_mode & 0o222
    ):
        raise ValueError("private evaluator vault drift")
    progress("cold_replay after identical_public_roster_and_vault_digest=true")
    return True
