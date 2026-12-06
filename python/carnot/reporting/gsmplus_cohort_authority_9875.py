"""Seal a fresh GSM-Plus cohort without inference or evaluator-vault reads.

Seed families, rather than perturbations, are the independent experimental units.
Source answers establish valid pairs; binary candidate outcomes are assigned only
once the candidate-free public role roster and protocol have been sealed.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import os
from pathlib import Path
import time
import unicodedata
from typing import Any

from carnot.reporting import fever_gold_cohort_authority_9830 as f
from carnot.reporting import halueval_general_cohort_9763 as g

Json = dict[str, Any]
ROOT, MODEL, MODEL_SHA256 = g.ROOT, g.MODEL, g.MODEL_SHA256
SOURCE = (
    Path.home()
    / ".cache/huggingface/datasets/qintongli___gsm-plus/default/0.0.0/3b708db57b96a16e8e3368ed2956990c0809440e/gsm-plus-test.arrow"
)
SOURCE_SHA256 = "sha256:7562c5024e392edb1460e149a871bdc6226b4d5737336ac9eefe39f4d0ba43c6"
SEED = 9875
GATE_POLICY = "current_milestone_only_v1"
TYPES = (
    "numerical substitution",
    "digit expansion",
    "integer-decimal-fraction conversion",
    "adding operation",
    "reversing operation",
)
PRIOR = (9738, 9750, 9763, 9794, 9804, 9817, 9830, 9843, 9862)
PROSE = {
    "question",
    "seed_question",
    "solution",
    "seed_solution",
    "answer_text",
    "user_query",
    "chatgpt_response",
    "dialogue_history",
    "knowledge",
    "response",
    "claim",
    "evidence",
    "prior_steps",
    "step",
    "candidate",
}
ROLE_FIELDS = {
    "item_id",
    "source_row_id",
    "seed_question_sha256",
    "question",
    "perturbation_type",
    "selection_order",
    "static_role",
    "shard",
}
TOKEN_FIELDS = {
    "tokens_cond",
    "tokens_uncond",
    "total_tokens_cond",
    "total_tokens_uncond",
    "answer_start",
    "answer_start_uncond",
    "answer_end",
    "answer_end_uncond",
    "answer_token_count",
}


def progress(phase: str) -> None:
    """Flush boundaries and loop heartbeats for the supervising operator."""
    print(f"[exp9875] {phase}", flush=True)


def question_hash(question: str) -> str:
    """Normalize seed identities so spelling variants cannot cross splits."""
    return hashlib.sha256(
        " ".join(unicodedata.normalize("NFKC", question).casefold().split()).encode()
    ).hexdigest()


def cached_rows(source: Path) -> list[Json]:
    """Reuse only the authenticated local test cache; never download a corpus."""
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    import datasets

    load_dataset: Any = getattr(datasets, "load_dataset")

    dataset = load_dataset(
        "qintongli/GSM-Plus", split="test", download_mode="reuse_cache_if_exists"
    )
    if [Path(row["filename"]).resolve() for row in dataset.cache_files] != [source.resolve()]:
        raise ValueError("unexpected dataset cache")
    return list(dataset)


def project(rows: list[Json]) -> list[Json]:
    """Reject missing, identical, or unsupported source pairs before tokenization."""
    clean = []
    for i, raw in enumerate(rows):
        keys = ("question", "seed_question", "solution", "seed_solution", "answer", "seed_answer")
        if not all(
            isinstance(raw.get(k), str) and raw[k].strip() and raw[k].strip().casefold() != "none"
            for k in keys
        ):
            continue
        row = {k: raw[k].strip() for k in keys}
        if (
            raw.get("perturbation_type") not in TYPES
            or row["answer"] == row["seed_answer"]
            or row["solution"] == row["seed_solution"]
            or row["question"] == row["seed_question"]
        ):
            continue
        clean.append(
            dict(
                row,
                source_row_id=str(i),
                perturbation_type=raw["perturbation_type"],
                seed_question_sha256=question_hash(row["seed_question"]),
            )
        )
    return clean


def inventory(root: Path, candidates: list[Json]) -> Json:
    """Scan every prior public roster's prose without touching numeric token arrays."""
    index: dict[str, set[str]] = {}
    for row in candidates:
        for key in ("question", "seed_question", "solution", "seed_solution"):
            for shingle in g.shingles(row[key]):
                index.setdefault(shingle, set()).add(row["seed_question_sha256"])
    hits: set[str] = set()
    files = []
    heartbeat = time.monotonic()

    def visit(value: Any, field: str = "") -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if not key.startswith("tokens_"):
                    visit(child, key)
        elif isinstance(value, list):
            if value and not isinstance(value[0], (int, float)):
                for child in value:
                    visit(child, field)
        elif isinstance(value, str) and field in PROSE:
            for shingle in g.shingles(value):
                hits.update(index.get(shingle, ()))

    for exp in PRIOR:
        paths = sorted((root / "results/raw").glob(f"experiment_{exp}_*/**/public_roster.json"))
        if not paths:
            raise ValueError(f"missing prior cohort {exp}")
        for path in paths:
            ref = g.reference(path)
            visit(g.read_reference(ref))
            files.append(ref)
            if time.monotonic() - heartbeat >= 60:
                progress(f"exposure heartbeat files={len(files)}")
                heartbeat = time.monotonic()
    return dict(
        files=files,
        files_checked=len(files),
        prior_experiments=list(PRIOR),
        overlap_seed_ids=sorted(hits),
        shingle_words=12,
        normalization="NFKC/casefold/Unicode words per prose body",
        scope="All recorded prior cohort rosters; unknown exposure and pretraining unverified",
    )


def measure(model: Any, row: Json, candidate: str) -> Json:
    """Tokenize the exact two prompts and require the same candidate token slice."""
    result: Json = {}
    suffixes = []
    for name, prefix in [
        ("cond", f"Question: {row['question']}\nSolution:\n"),
        ("uncond", "Solution:\n"),
    ]:
        start = model.tokenize(prefix.encode(), add_bos=False, special=False)
        tokens = model.tokenize((prefix + candidate).encode(), add_bos=False, special=False)
        tail = "_uncond" if name == "uncond" else ""
        result.update(
            {
                f"tokens_{name}": tokens,
                f"total_tokens_{name}": len(tokens),
                "answer_start" + tail: len(start),
                "answer_end" + tail: len(tokens),
            }
        )
        suffixes.append(tokens[len(start) :])
        if tokens[: len(start)] != start:
            raise ValueError("candidate token boundary merged")
    if not suffixes[0] or suffixes[0] != suffixes[1]:
        raise ValueError("candidate token boundary mismatch")
    result["answer_token_count"] = len(suffixes[0])
    return result


def rank(row: Json) -> str:
    """Use a new hash domain with no outcome-dependent ranking."""
    return hashlib.sha256(
        f"9875:rank:{row['seed_question_sha256']}:{row['source_row_id']}".encode()
    ).hexdigest()


def eligible(rows: list[Json], inv: Json, model: Any) -> tuple[list[Json], Json]:
    """Check all four prompt lengths before any seed or perturbation is selected."""
    clean = []
    rejected = dict(tokens=0, exposure=0)
    blocked = set(inv["overlap_seed_ids"])
    heartbeat = time.monotonic()
    for row in sorted(rows, key=rank):
        if row["seed_question_sha256"] in blocked:
            rejected["exposure"] += 1
            continue
        try:
            arms = [measure(model, row, row[k]) for k in ("solution", "seed_solution")]
        except ValueError:
            rejected["tokens"] += 1
            continue
        if max(a[f"total_tokens_{k}"] for a in arms for k in ("cond", "uncond")) > 512:
            rejected["tokens"] += 1
        else:
            clean.append(dict(row, arms=arms))
        if time.monotonic() - heartbeat >= 60:
            progress(f"tokenization heartbeat eligible_pairs={len(clean)}")
            heartbeat = time.monotonic()
    return clean, rejected


def partition(candidates: list[Json]) -> list[Json]:
    """Reserve rare strata first, then interleave to balance every role and shard."""
    pools = {
        kind: sorted((r for r in candidates if r["perturbation_type"] == kind), key=rank)
        for kind in TYPES
    }
    chosen: dict[str, list[Json]] = {}
    seen: set[str] = set()
    for kind in sorted(
        TYPES, key=lambda k: (len({r["seed_question_sha256"] for r in pools[k]}), k)
    ):
        chosen[kind] = []
        for row in pools[kind]:
            if row["seed_question_sha256"] not in seen and len(chosen[kind]) < 180:
                chosen[kind].append(row)
                seen.add(row["seed_question_sha256"])
        if len(chosen[kind]) != 180:
            raise ValueError("need 180 distinct unused seed families per perturbation type")
    return [
        dict(
            row,
            item_id="gsmplus/test:" + row["source_row_id"],
            selection_order=i,
            static_role="TRAIN450" if i < 450 else "CAL150" if i < 600 else "TEST300",
            shard="abc"[i // 300],
        )
        for i, row in enumerate(
            row for group in zip(*(chosen[k] for k in TYPES), strict=True) for row in group
        )
    ]


def support_plan(alpha: float, delta: float) -> Json:
    """Avoid a mathematically impossible first CP test without observing CAL150."""
    import math

    n_min = math.ceil(math.log(delta) / math.log1p(-alpha))
    start_tick = max(5, math.ceil((n_min + 5) / 150 * 20))
    return dict(
        n_min=n_min, q_start=start_tick / 20, quantiles=[j / 20 for j in range(start_tick, 19)]
    )


def protocol() -> Json:
    """Freeze both calibration lanes and diagnostic anchors before label assignment."""
    base = g.protocol()
    return dict(
        primary="localized_contrastive_energy",
        comparator="probability_length_rich",
        fairness="GAP-ORACLE-DISTINCT; same answer tokens, vocabulary, folds, fitting budget and TEST300",
        features={
            k: base[k]
            for k in ("localized_contrastive_energy", "probability_length_rich", "formulas", "fit")
        },
        templates=dict(
            conditional="Question: {question}\nSolution:\n{candidate}",
            unconditional="Solution:\n{candidate}",
            add_bos=False,
            special=False,
            L_pad=512,
        ),
        selection=dict(
            seed=SEED,
            rank="ascending SHA256(9875:rank:<seed hash>:<source row>); rare strata first; interleave five types",
            independent_unit="normalized seed_question",
            per_type=180,
            roles="0:450 TRAIN450; 450:600 CAL150; 600:900 TEST300",
            shards="0:300 a; 300:600 b; 600:900 c",
            labels="After candidate-free role seal: (selection_order//5)%2; 0=solution; 1=seed_solution",
        ),
        lane_a=f.protocol()["selective_certification"],
        zero_leakage_pure_cal150=dict(
            calibration_role="CAL150 only; threshold certification only",
            temperature=dict(
                role="TRAIN450 only",
                folds=5,
                candidates=[0.5, 1, 2, 4],
                assignment="within label and type: index%5",
                training="fit transforms/heads on other360, predict held-out90; minimize pooled OOF logloss; ascending ties; refit TRAIN450 before CAL access",
            ),
            fst_cp=dict(
                name="Minimum-Support OOF-Quantile FST-CP",
                citation="2609.37493",
                care_citation="2606.08969",
                alpha=[0.1, 0.2, 0.4],
                delta=0.05,
                formula="n_min=ceil(ln(delta)/ln(1-alpha)); q_start=max(.25,ceil(((n_min+5)/150)/.05)*.05)",
                support_plans={str(a): support_plan(a, 0.05) for a in (0.1, 0.2, 0.4)},
                sequence_source="TRAIN450 OOF score quantiles only; linear quantiles; retain first tied threshold",
                cal150_access_for_sequence=False,
                rule="At frozen ascending thresholds: n=accepted CAL150, k=errors; upper=1 for n=0 or k=n, else beta.isf(delta_family,k+1,n-k); stop at first upper>alpha; choose last passed; no skip",
                multiplicity="Freeze head count H before CAL; delta_family=.05/(H*3); recompute n_min and q_start at delta_family; no within-sequence divisor",
                limitation="Minimum-support is an OOF design target, not guaranteed realized CAL support; empty quantile sequence or first failure gives no certificate",
            ),
            e_closure=dict(
                authors="Bai & Ramdas",
                citation="2610.35821",
                loss="marginal wrong-submission y*1(accepted)",
                plan="recertify bounded-loss e-values using unused expected-risk budget on hypothetical augmented samples; compare unrecertified CRC on same TEST300",
                scope="exchangeable marginal expected loss; separate from CP conditional accepted-risk guarantee",
            ),
            restrictions="No CAL150 temperature/head/feature/sequence selection; TEST300 once after freezing",
        ),
        diagnostics=dict(
            CoLD="length-debiasing: train-only residualization against log1p(answer length); compare raw and residual scores",
            PACR="step-confidence-slope: frozen within-solution token/step confidence slope; diagnostic only",
        ),
        bootstrap=dict(
            seed=SEED,
            sample_size=300,
            draws=10000,
            unit="independent TEST300 seed family",
            paired=True,
        ),
        prior_result="V833 PRMBench TEST200 closed AUROC null (-0.46pp), Brier gain +.0191 CI95 [.0045,.0335]; preserved, no retuning",
        target_certificate_claimed=False,
        scientific_efficacy_measured=False,
    )


def labels(rows: list[Json]) -> list[Json]:
    """Derive binary outcomes only for an already sealed role assignment."""
    return [dict(item_id=r["item_id"], label=(r["selection_order"] // 5) % 2) for r in rows]


def public_rows(selected: list[Json]) -> list[Json]:
    """Materialize one candidate per sealed role without exposing outcome columns."""
    return [
        dict(
            {k: row[k] for k in ROLE_FIELDS},
            candidate=row[
                "solution" if (row["selection_order"] // 5) % 2 == 0 else "seed_solution"
            ],
            **row["arms"][(row["selection_order"] // 5) % 2],
        )
        for row in selected
    ]


def verify_seal(seal_ref: Json) -> Json:
    """Check public structure and tokens, without requesting evaluator bytes."""
    seal = g.read_reference(seal_ref)
    if g.read_reference(seal["protocol_reference"]) != protocol():
        raise ValueError("protocol drift")
    rows = g.read_reference(seal["public_roster_reference"])["rows"]
    roles = g.read_reference(seal["role_roster_reference"])["rows"]
    if (
        len(rows) != 900
        or len({r["seed_question_sha256"] for r in rows}) != 900
        or roles != [{k: r[k] for k in ROLE_FIELDS} for r in rows]
        or Counter(r["perturbation_type"] for r in rows) != dict.fromkeys(TYPES, 180)
    ):
        raise ValueError("roster independence or roles drift")
    for i, row in enumerate(rows):
        if (
            set(row) != ROLE_FIELDS | TOKEN_FIELDS | {"candidate"}
            or row["selection_order"] != i
            or row["static_role"] != ("TRAIN450" if i < 450 else "CAL150" if i < 600 else "TEST300")
            or row["shard"] != "abc"[i // 300]
            or row["perturbation_type"] != TYPES[i % 5]
            or row["item_id"] != "gsmplus/test:" + row["source_row_id"]
        ):
            raise ValueError("public role/schema drift")
        a, b = row["answer_start"], row["answer_start_uncond"]
        if not (
            0 < a < row["answer_end"] == len(row["tokens_cond"]) == row["total_tokens_cond"] <= 512
            and 0
            < b
            < row["answer_end_uncond"]
            == len(row["tokens_uncond"])
            == row["total_tokens_uncond"]
            <= 512
            and row["tokens_cond"][a:] == row["tokens_uncond"][b:]
            and len(row["tokens_cond"]) - a == row["answer_token_count"] >= 1
        ):
            raise ValueError("public token drift")
    for shard in "abc":
        if g.read_reference(seal[f"shard_{shard}_reference"])["rows"] != [
            r for r in rows if r["shard"] == shard
        ]:
            raise ValueError("public shard drift")
    return dict(rows=rows)


def reductions(rows: list[Json]) -> Json:
    """Recompute all headline counts directly from public experimental units."""
    return dict(
        item_count=len(rows),
        unique_seed_question_count=len({r["seed_question_sha256"] for r in rows}),
        max_total_tokens=max(r[f"total_tokens_{k}"] for r in rows for k in ("cond", "uncond")),
        exposure_overlap_count=0,
        perturbation_type_counts=dict(Counter(r["perturbation_type"] for r in rows)),
        split_counts=dict(Counter(r["static_role"] for r in rows)),
        rows=[
            dict(
                unit_id=r["item_id"],
                total_tokens_cond=r["total_tokens_cond"],
                total_tokens_uncond=r["total_tokens_uncond"],
            )
            for r in rows
        ],
        per_unit_rows=[
            dict(
                unit_id=r["item_id"],
                static_role=r["static_role"],
                shard=r["shard"],
                perturbation_type=r["perturbation_type"],
            )
            for r in rows
        ],
    )


def admission(
    root: Path, source: Path, model_path: Path, factory: Any
) -> tuple[list[Json], Json, Json]:
    """Authenticate both pinned inputs before scanning and vocabulary-only work."""
    progress("authentication_before")
    if (
        g.reference(source)["sha256"] != SOURCE_SHA256
        or g.reference(model_path)["sha256"] != MODEL_SHA256
    ):
        raise ValueError("source/tokenizer authentication failed")
    progress("authentication_after cached_dataset_before")
    candidates = project(cached_rows(source))
    progress(f"cached_dataset_after pairs={len(candidates)} exposure_before")
    inv = inventory(root, candidates)
    progress(f"exposure_after files={inv['files_checked']} tokenizer_metadata_before")
    model = g.load_tokenizer(model_path, factory)
    progress("tokenizer_metadata_after dual_arm_filter_before")
    try:
        clean, rejected = eligible(candidates, inv, model)
    finally:
        model.close()
    progress(
        f"dual_arm_filter_after pairs={len(clean)} seeds={len({r['seed_question_sha256'] for r in clean})}"
    )
    return clean, rejected, inv


def build(root: Path, raw: Path, source: Path, model_path: Path, factory: Any = None) -> Json:
    """Seal candidate-free roles before assigning candidates and creating the vault."""
    began = time.monotonic()
    clean, rejected, inv = admission(root, source, model_path, factory)
    selected = partition(clean)
    admitted_at = time.monotonic() - began
    progress("role_seal_before")
    role_ref = g.write_json(
        raw / "role_roster.json", dict(rows=[{k: r[k] for k in ROLE_FIELDS} for r in selected])
    )
    protocol_ref = g.write_json(raw / "protocol.json", protocol())
    role_seal = g.write_json(
        raw / "role_seal.json",
        dict(
            role_roster_reference=role_ref,
            protocol_reference=protocol_ref,
            sealed_monotonic_ns=time.monotonic_ns(),
        ),
    )
    sealed_ns = g.read_reference(role_seal)["sealed_monotonic_ns"]
    progress("role_seal_after candidate_assignment_before")
    assigned_ns = time.monotonic_ns()
    rows = public_rows(selected)
    refs = dict(public_roster_reference=g.write_json(raw / "public_roster.json", dict(rows=rows)))
    for shard in "abc":
        refs[f"shard_{shard}_reference"] = g.write_json(
            raw / f"shard_{shard}.json", dict(rows=[r for r in rows if r["shard"] == shard])
        )
    refs.update(
        role_roster_reference=role_ref,
        role_seal_reference=role_seal,
        protocol_reference=protocol_ref,
        source_reference=g.reference(source),
        model_reference=g.reference(model_path),
        inventory_reference=g.write_json(raw / "exposure_inventory.json", inv),
    )
    seal_ref = g.write_json(
        raw / "seal.json",
        dict(
            refs,
            roles_sealed_monotonic_ns=sealed_ns,
            label_assignment_monotonic_ns=assigned_ns,
            eligible_identity_checksum=g.hash_value([r["source_row_id"] for r in clean]),
        ),
    )
    verify_seal(seal_ref)
    progress("candidate_assignment_after evaluator_vault_before")
    metadata = dict(
        public_seal_sha256=seal_ref["sha256"], label_assignment_monotonic_ns=assigned_ns
    )
    label_ref = f.write_vault(raw / "evaluator_labels.json", dict(metadata, rows=labels(rows)))
    progress("evaluator_vault_after unopened=true")
    return dict(
        refs,
        **reductions(rows),
        seal_reference=seal_ref,
        evaluator_labels_reference=label_ref,
        label_metadata=metadata,
        label_assignment_monotonic_ns=assigned_ns,
        root=str(root.resolve()),
        eligible_candidate_count=len(clean),
        eligible_unique_seed_count=len({r["seed_question_sha256"] for r in clean}),
        excluded_counts=rejected,
        roles_sealed_before_label_access=True,
        evaluator_labels_unopened=True,
        target_model=dict(
            reference=refs["model_reference"],
            sha256=MODEL_SHA256,
            hf_id="unsloth/Qwen3.8-27B-GGUF",
            role="gguf_tokenizer_metadata_only",
            vocab_only=True,
            n_gpu_layers=0,
            inference_invoked=False,
            inference_weights_loaded=False,
        ),
        gate_policy=GATE_POLICY,
        preregistered_protocol=protocol(),
        phase_timings_s=dict(
            admission=dict(start_s=0.0, end_s=admitted_at, duration_s=admitted_at),
            sealing=dict(
                start_s=admitted_at,
                end_s=time.monotonic() - began,
                duration_s=time.monotonic() - began - admitted_at,
            ),
        ),
    )


def verify_work(work: Json, factory: Any = None) -> bool:
    """Reproduce public selection and expected vault digest without reading labels."""
    progress("cold_replay_before")
    for key, expected in [("source_reference", SOURCE_SHA256), ("model_reference", MODEL_SHA256)]:
        if work[key]["sha256"] != expected or g.reference(Path(work[key]["path"])) != work[key]:
            raise ValueError("work authentication drift")
    seal = g.read_reference(work["seal_reference"])
    checked = verify_seal(work["seal_reference"])["rows"]
    if any(work[k] != v for k, v in seal.items() if k.endswith("_reference")):
        raise ValueError("work authority drift")
    role_seal = g.read_reference(work["role_seal_reference"])
    if (
        role_seal["role_roster_reference"] != work["role_roster_reference"]
        or role_seal["protocol_reference"] != work["protocol_reference"]
        or not role_seal["sealed_monotonic_ns"]
        == seal["roles_sealed_monotonic_ns"]
        < work["label_assignment_monotonic_ns"]
        == seal["label_assignment_monotonic_ns"]
    ):
        raise ValueError("role seal chronology drift")
    clean, rejected, inv = admission(
        Path(work["root"]),
        Path(work["source_reference"]["path"]),
        Path(work["model_reference"]["path"]),
        factory,
    )
    if inv != g.read_reference(work["inventory_reference"]):
        raise ValueError("inventory drift")
    rows = public_rows(partition(clean))
    if (
        rows != checked
        or rejected != work["excluded_counts"]
        or len(clean) != work["eligible_candidate_count"]
        or g.hash_value([r["source_row_id"] for r in clean]) != seal["eligible_identity_checksum"]
        or work["preregistered_protocol"] != protocol()
        or any(work[k] != v for k, v in reductions(rows).items())
    ):
        raise ValueError("replayed reduction drift")
    expected_blob = f.vault_blob(dict(work["label_metadata"], rows=labels(rows)))
    stat = Path(work["evaluator_labels_reference"]["path"]).stat()
    if (
        work["label_metadata"]
        != dict(
            public_seal_sha256=work["seal_reference"]["sha256"],
            label_assignment_monotonic_ns=work["label_assignment_monotonic_ns"],
        )
        or work["evaluator_labels_reference"]["sha256"]
        != "sha256:" + hashlib.sha256(expected_blob).hexdigest()
        or stat.st_size != len(expected_blob)
        or stat.st_mode & 0o222
    ):
        raise ValueError("evaluator vault drift")
    progress("cold_replay_after vault_unopened=true")
    return True
