"""Seal PRMBench reasoning steps for later auditing without inference or vault reads.

Both original and modified arms pass eligibility before a question is selected.
Alternating ranked questions supplies balanced roles without outcome-dependent
admission. Exposure means recorded public cohort exposure, not pretraining.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import unicodedata
from typing import Any

from carnot.reporting import fever_gold_cohort_authority_9830 as f
from carnot.reporting import halueval_general_cohort_9763 as g

Json = dict[str, Any]
ROOT, MODEL, MODEL_SHA256 = g.ROOT, g.MODEL, g.MODEL_SHA256
SOURCE = Path(
    "/home/ianblenke/.cache/huggingface/hub/datasets--hitsmy--PRMBench_Preview/snapshots/5cc7683d0ae5797f84d7aeac0607966f277c39e1/prmbench_preview.jsonl"
)
SOURCE_SHA256 = "sha256:3efe79ff688751369da6161635c247318611032071ee46cde6a20a95125bc966"
SEED = 9862
UNEVALUATED_ROSTER = "results/raw/experiment_9843_v831_prmbench_cohort_authority/public_roster.json"
UNEVALUATED_ROSTER_SHA256 = (
    "sha256:4eb1c021f0a0d7f5ac94392a8a6955d48d57c31646123aa7ef69cdab71e6d546"
)
PROOF_ARTIFACTS: list[tuple[str, str, Json]] = [
    (
        "results/experiment_9843_v831_prmbench_cohort_authority.json",
        "sha256:1aef6594dd6bdd4f43b126e75c40136c831429683f472fc1d19d1b71680462b6",
        {"prmbench_cohort_authority_ready_score": 0, "evaluator_labels_unopened": True},
    ),
    (
        "results/experiment_9844_prmbench_logits_a.json",
        "sha256:7ca5ae0f4defb19e6adedfc97958fade8df3bdc27ae8b226d5680e431ce43fd1",
        {"honest_verdict": "blocked_gate_check_failed", "duration_s": 0.0},
    ),
    (
        "results/experiment_9845_prmbench_logits_b.json",
        "sha256:ba9d79d59a23ef085d3531f71a998ea5ea268bc76369fa60e279174104294507",
        {"honest_verdict": "blocked_gate_check_failed", "duration_s": 0.0},
    ),
    (
        "results/experiment_9846_prmbench_logits_c.json",
        "sha256:9fe1f90751f38cde0ff2d02527a1a2c1f7339ce1b1397c734283569f52fa42d4",
        {"honest_verdict": "blocked_gate_check_failed", "duration_s": 0.0},
    ),
    (
        "results/experiment_9849_v832_prmbench_cohort_authority.json",
        "sha256:e5331edc054717237c2635b89f7470b3edf78afb1128f9681a532ad1b930ba7f",
        {
            "item_count": 0,
            "prmbench_cohort_authority_ready_score": 0,
            "evaluator_labels_unopened": True,
        },
    ),
    (
        "results/experiment_9851_prmbench_logits_a.json",
        "sha256:b59e5648788ede0ca63cc722a4d408e73b8175a669007d136298c1745d682cf2",
        {"honest_verdict": "blocked_gate_check_failed", "duration_s": 0.0},
    ),
    (
        "results/experiment_9852_prmbench_logits_b.json",
        "sha256:5ced5446910cfd5f0670fda15f2eb32db1dc38a5396a9dea3810b646fd20c22d",
        {"honest_verdict": "blocked_gate_check_failed", "duration_s": 0.0},
    ),
    (
        "results/experiment_9853_prmbench_logits_c.json",
        "sha256:ced009e5e80c5bcd1cb9e203122be984575ae33504d44121c54e955247a13730",
        {"honest_verdict": "blocked_gate_check_failed", "duration_s": 0.0},
    ),
]
GATE_POLICY = "current_milestone_only_v1"
CATEGORIES = (
    "domain_inconsistency",
    "redundency",
    "circular",
    "step_contradiction",
    "counterfactual",
    "confidence",
    "deception",
    "missing_condition",
)
PATTERNS = (
    "results/raw/*cohort*/public_roster.json",
    "results/raw/*cohort*/manifest.json",
    "results/raw/*cohort*/roster.json",
    "results/raw/*cohort*/cohort.json",
    "results/raw/*cohort*/**/public_roster.json",
)
TOKEN_FIELDS = {
    "tokens_cond",
    "tokens_uncond",
    "total_tokens_cond",
    "total_tokens_uncond",
    "answer_start",
    "answer_end",
    "answer_start_uncond",
    "answer_end_uncond",
    "answer_token_count",
}
ROW_FIELDS = TOKEN_FIELDS | {
    "item_id",
    "source_row_id",
    "question_sha256",
    "question",
    "prior_steps",
    "step",
    "step_index",
    "category",
    "static_role",
    "shard",
    "selection_order",
}


def progress(phase: str) -> None:
    """Flush phase boundaries so the operator can distinguish work from a stall."""
    print(f"[exp9862] {phase}", flush=True)


def authenticate_contract(root: Path) -> Json:
    """Bind the current contract bytes and reject an unready upstream contract."""
    ref = g.reference(root / "results/experiment_9861_v833_contract.json")
    contract = g.read_reference(ref)
    if contract.get("contract_ready_score") != 1 or contract.get("gate_policy") != GATE_POLICY:
        raise ValueError("V833 contract not ready")
    return ref


def question_hash(question: str) -> str:
    """Equivalent Unicode, case and whitespace spellings share one question ID."""
    normalized = " ".join(unicodedata.normalize("NFKC", question).casefold().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def source_candidates(source: Path) -> list[Json]:
    """Project only the first differing step after an unchanged reasoning prefix."""
    rows = []
    for line in source.read_text().splitlines():
        row = json.loads(line)
        original, modified = row.get("original_process"), row.get("modified_process")
        errors, question = row.get("error_steps"), row.get("question")
        if (
            not isinstance(original, list)
            or not isinstance(modified, list)
            or not isinstance(errors, list)
            or not errors
            or type(errors[0]) is not int
            or not isinstance(question, str)
            or not question.strip()
            or row.get("classification") not in CATEGORIES
        ):
            continue
        idx = errors[0] - 1
        if (
            not 0 <= idx < min(len(original), len(modified))
            or original[:idx] != modified[:idx]
            or not all(isinstance(step, str) for step in original[: idx + 1] + modified[: idx + 1])
            or original[idx].strip() == modified[idx].strip()
        ):
            continue
        rows.append(
            dict(
                source_row_id=str(row["idx"]),
                question=question.strip(),
                question_sha256=question_hash(question),
                prior_steps="\n".join(original[:idx]),
                correct=original[idx].strip(),
                error=modified[idx].strip(),
                step_index=idx,
                category=row["classification"],
            )
        )
    return rows


def authenticate_exclusion(root: Path) -> Json:
    """Require the pinned roster and all eight typed zero-evaluation receipts."""
    roster = g.reference(root / UNEVALUATED_ROSTER)
    if roster["sha256"] != UNEVALUATED_ROSTER_SHA256:
        raise ValueError("unevaluated roster authentication failed")
    artifacts = []
    for relative, expected, fields in PROOF_ARTIFACTS:
        ref = g.reference(root / relative)
        if ref["sha256"] != expected:
            raise ValueError("zero-evaluation proof hash mismatch")
        receipt = g.read_reference(ref)
        if any(type(receipt.get(k)) is not type(v) or receipt[k] != v for k, v in fields.items()):
            raise ValueError("zero-evaluation proof field mismatch")
        artifacts.append(dict(reference=ref, verified_fields=dict(fields)))
    return dict(
        verified=True,
        rule="Authenticated Evaluated-Exposure Rule; every unproved roster remains exposure",
        excluded_roster_reference=roster,
        artifacts=artifacts,
    )


def inventory(root: Path, candidates: list[Json], current_raw: Path | None = None) -> Json:
    """Index candidates against bounded public corpora, skipping numeric buffers."""
    proof = authenticate_exclusion(root)
    files = sorted(
        {
            path.resolve()
            for pattern in PATTERNS
            for path in root.glob(pattern)
            if (current_raw is None or path.parent.resolve() != current_raw.resolve())
            and path.resolve() != Path(proof["excluded_roster_reference"]["path"])
        }
    )
    aliases: dict[str, set[str]] = {}
    prose: dict[str, set[str]] = {}
    for row in candidates:
        qid, sid = row["question_sha256"], row["source_row_id"]
        for alias in (sid, "prmbench/preview:" + sid, "prmbench:" + sid, qid):
            aliases.setdefault(alias, set()).add(qid)
        for field in ("question", "prior_steps", "correct", "error"):
            for shingle in g.shingles(row[field]):
                prose.setdefault(shingle, set()).add(qid)
    ids: set[str] = set()
    shared: set[str] = set()

    def visit(value: Any, field: str = "") -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                visit(child, key.lower())
        elif isinstance(value, list):
            if value and not isinstance(value[0], (int, float)):
                for child in value:
                    visit(child, field)
        elif isinstance(value, str):
            if field in {"id", "idx", "question_sha256"} or field.endswith(("_id", "_ids")):
                ids.update(aliases.get(value, ()))
            for shingle in g.shingles(value):
                shared.update(prose.get(shingle, ()))

    heartbeat = time.monotonic()
    for path in files:
        for document in f.documents(path):
            visit(document)
        if time.monotonic() - heartbeat >= 60:
            progress(f"exposure heartbeat file={path.name}")
            heartbeat = time.monotonic()
    return dict(
        unevaluated_prior_exclusion_proof=proof,
        files=[g.reference(p) for p in files],
        files_checked=len(files),
        id_overlap_ids=sorted(ids),
        prose_overlap_ids=sorted(shared),
        shingle_words=12,
        normalization="NFKC/casefold/Unicode words per prose body",
        limitations=[
            "Only bounded recorded public corpora; unknown access and pretraining are not certified."
        ],
    )


def token_lengths(model: Any, row: Json, step: str) -> Json:
    """Keep the leading space in an identical answer slice under both templates."""
    measured: Json = {}
    suffixes = []
    prior = "\nPrior steps:\n" + row["prior_steps"] if row["prior_steps"] else ""
    conditional = f"Question: {row['question']}{prior}\nNext step:"
    newline = model.tokenize(b"\n", add_bos=False, special=False)
    for name, prefix in [("cond", conditional), ("uncond", "Next step:")]:
        start = model.tokenize(prefix.encode(), add_bos=False, special=False)
        tokens = model.tokenize((prefix + " " + step + "\n").encode(), add_bos=False, special=False)
        if not newline or tokens[: len(start)] != start or tokens[-len(newline) :] != newline:
            raise ValueError("step token boundary merged")
        end = len(tokens) - len(newline)
        tail = "_uncond" if name == "uncond" else ""
        measured.update(
            {
                f"tokens_{name}": tokens,
                f"total_tokens_{name}": len(tokens),
                "answer_start" + tail: len(start),
                "answer_end" + tail: end,
            }
        )
        suffixes.append(tokens[len(start) : end])
    if suffixes[0] != suffixes[1]:
        raise ValueError("step token boundary mismatch")
    if len(suffixes[0]) < 2:
        raise ValueError("need at least two answer tokens")
    measured["answer_token_count"] = len(suffixes[0])
    return measured


def candidate_rank(row: Json) -> str:
    """Source idx hashes resolve duplicate questions without looking at outcomes."""
    return hashlib.sha256(("9862:cand:" + row["source_row_id"]).encode()).hexdigest()


def eligible(rows: list[Json], inv: Json, model: Any) -> tuple[list[Json], Json]:
    """Check both step arms before deduplicating questions or assigning labels."""
    blocked = set(inv["id_overlap_ids"]) | set(inv["prose_overlap_ids"])
    clean, seen = [], set()
    rejected = dict(exposure=0, tokens=0, duplicate=0)
    heartbeat = time.monotonic()
    for row in sorted(rows, key=candidate_rank):
        if row["question_sha256"] in blocked:
            rejected["exposure"] += 1
            continue
        try:
            arms = [token_lengths(model, row, row[k]) for k in ("correct", "error")]
        except ValueError:
            rejected["tokens"] += 1
            continue
        if max(arm[f"total_tokens_{name}"] for arm in arms for name in ("cond", "uncond")) > 512:
            rejected["tokens"] += 1
        elif row["question_sha256"] in seen:
            rejected["duplicate"] += 1
        else:
            clean.append(dict(row, arms=arms))
            seen.add(row["question_sha256"])
        if time.monotonic() - heartbeat >= 60:
            progress(f"tokenization heartbeat eligible={len(clean)}")
            heartbeat = time.monotonic()
    return clean, rejected


def partition(candidates: list[Json]) -> list[Json]:
    """Rank questions once; alternating arms balance every fixed role and shard."""
    ranked = sorted(
        candidates,
        key=lambda row: hashlib.sha256(
            ("9862:rank:" + row["question_sha256"]).encode()
        ).hexdigest(),
    )
    if len(ranked) < 600:
        raise ValueError("need 600 eligible unique questions")
    rows = []
    for i, row in enumerate(ranked[:600]):
        public = {k: v for k, v in row.items() if k not in {"correct", "error", "arms"}}
        rows.append(
            dict(
                public,
                **row["arms"][i % 2],
                step=row["correct" if i % 2 == 0 else "error"],
                item_id="prmbench/preview:" + row["source_row_id"],
                selection_order=i,
                static_role="TRAIN300" if i < 300 else "CAL100" if i < 400 else "TEST200",
                shard="abc"[i // 200],
            )
        )
    return rows


def protocol() -> Json:
    """Freeze standard and pure calibration plans before any evaluator is created."""
    p: Json = json.loads(
        json.dumps(f.protocol())
        .replace("TRAIN450", "TRAIN300")
        .replace("CAL150", "CAL100")
        .replace("TEST300", "TEST200")
        .replace("151", "101")
    )
    p["templates"] = dict(
        conditional="Question: {question}\nPrior steps:\n{prefix}\nNext step: {step}\n",
        conditional_without_prior="Question: {question}\nNext step: {step}\n",
        unconditional="Next step: {step}\n",
        add_bos=False,
        special=False,
        L_pad=512,
        answer_range="step tokens including tokenized leading space; exclude terminal newline; reject merged boundaries; at least2 tokens",
    )
    p["bootstrap"].update(seed=SEED, sample_size=200, unit="independent PRMBench TEST200 question")
    p["fit"]["train"] = "TRAIN300 only"
    p["calibration"]["role"] = "CAL100 only"
    p["selection"] = dict(
        seed=SEED,
        identity="prmbench/preview:<source idx>",
        question_identity="SHA256(NFKC/casefold/collapsed whitespace question)",
        deduplication='eligible candidates only; ascending SHA256("9862:cand:"+source idx)',
        rank='ascending SHA256("9862:rank:"+question_sha256); first600; both arms eligible before selection',
        roles="0:300 TRAIN300; 300:400 CAL100; 400:600 TEST200; successive200 shards A/B/C",
        labels="even selection_order correct y=0; odd error y=1; derive after authenticated public seal; vault never opened",
    )
    p["cross_dataset_transfer"] = dict(
        source="Frozen V831 FEVER heads, subject to authenticated V833 retention",
        target="V833 PRMBench reasoning steps",
        target_certificate_claimed=False,
        contrast="Frozen source heads versus target TRAIN300 fit; shared unopened TEST200",
        bootstrap="10000 paired TEST200 draws shared across arms; seed9862; no TEST tuning",
    )
    p["online"].update(
        prior="Frozen V831 FEVER heads; no PRMBench TEST labels",
        stream="PRMBench TRAIN300 only; blocks of30 by answer length then selection order",
    )
    p["standard_protocol"] = dict(
        temperature_role="CAL100 only; adaptive reuse reported, no pure certificate",
        comparison="Exp9830 feature, logistic-fit and SAFER/SCoRE/PAC-betting/SCRC plans with role sizes adapted",
    )
    p["zero_leakage_pure_cal100"] = dict(
        calibration_role="CAL100 only",
        temperature=dict(
            role="TRAIN300 only",
            folds=5,
            assignment="Within each parity class in selection_order, round-robin fold=index_within_class%5",
            training="For each fold, fit transforms and heads on other240 only; predict held-out60",
            candidates=[0.5, 1, 2, 4],
            criterion="minimum pooled300 OOF logloss; ascending ties",
            refit="Freeze OOF temperature; refit transforms and heads on all TRAIN300 before CAL100 access",
        ),
        fst_cp=dict(
            citation="https://arxiv.org/abs/2609.37493",
            ordering="ascending empirical TRAIN300 OOF score quantiles; numpy quantile method=linear; retain first occurrence of ties; fixed before any CAL100 access",
            quantiles=[
                0.10,
                0.15,
                0.20,
                0.25,
                0.30,
                0.35,
                0.40,
                0.45,
                0.50,
                0.60,
                0.70,
                0.80,
                0.90,
            ],
            sequence_source="TRAIN300 OOF scores only",
            cal100_access_for_sequence=False,
            nonempty_cal_support_guaranteed=False,
            care_citation="https://arxiv.org/abs/2606.08969",
            rule="At each threshold n=accepted CAL100, k=errors; upper=1 for n=0 or k=n, else beta.isf(delta_family,k+1,n-k); stop at first upper>alpha; choose last passed; first failure gives no certificate",
            delta_family="0.05/(number of frozen heads * 3 risk targets); no threshold-grid divisor within a sequence",
            empty="n=0 stops the sequence; do not skip or change sequence using CAL scores or outcomes; TRAIN quantiles cannot guarantee nonempty CAL support",
            scope="Fixed-sequence CP adaptation for independent question units; no present certificate",
        ),
        comparisons=[
            "SAFER grid-adjusted CP",
            "SCoRE marginal-risk e-values",
            "PAC betting comparison",
            "SCRC Hoeffding",
        ],
        alpha=[0.1, 0.2, 0.4],
        delta=0.05,
        e_closure_recertification=dict(
            citation="https://arxiv.org/abs/2610.35821",
            alpha=[0.1, 0.2, 0.4],
            role="CAL100 only; frozen TRAIN transforms, heads, temperatures and quantile sequence",
            plan="For the known bounded wrong-submission loss family, recertify normalized-loss e-values over each hypothetical augmented sample using unused expected-risk budget, then select only actions certified by that enlarged menu; compare against unrecertified CRC on identical TEST200 draws",
            scope="Expected loss under finite exchangeability; CP accepted-risk FWER remains a separate guarantee; no theorem claiming uniform CP slack improvement",
            certificate_claimed=False,
        ),
        restrictions="CAL100 used only for threshold certification; no temperature, feature, head or sequence selection; TEST200 once after freezing",
    )
    p["tail_crc_diagnostics"] = dict(
        citation="https://arxiv.org/abs/2611.31065v3",
        publication="2026-11",
        score="mean largest ceil(0.1*T) answer-token NLL values; compare mean/sum NLL and tail entropy",
        calibration="CAL100 only on frozen scores; wrong-submission loss y*1(score<=threshold); finite-sample CRC correction (sum_loss+1)/101",
        scope="Step-level diagnostics adapting answer-tail statistics; no solver adaptation or theorem reproduction",
        certificate_claimed=False,
    )
    p["stepwise_marginal_information_gain"] = dict(
        citation="https://arxiv.org/abs/2602.01034",
        formula="L_k=mean_j log p(reference_answer_j | question, reasoning_prefix_1:k, reference_answer_<j); MIG_k=max(0,L_k-max_{i<k} L_i)",
        scope="Separate future diagnostic requiring a reference answer and extra teacher-forced passes; current step-energy delta is not MIG; never read evaluator labels or claim measured MIG in this authority",
        measured=False,
    )
    p["cross_dataset_transfer"].update(
        sources=[
            dict(milestone="V831", domain="FEVER", experiment_id=9838),
            dict(milestone="V830", domain="QA", experiment_id=9825),
            dict(milestone="V829", domain="dialogue", experiment_id=9812),
            dict(milestone="V828", domain="general", experiment_id=9799),
        ],
        rule="Authenticate each frozen source head and transform; zero target fitting for transfer; retain source policy but claim no target certificate; compare four sources with target fit using the same unopened TEST200 and shared bootstrap draws",
    )
    p["delta_prm_diagnostics"] = dict(
        formula="gain_t=log p(step_t|question,prior,step_<t)-log p(step_t|step_<t); step_gain=mean_t gain_t=-mean_delta_nll_ctx",
        measured=False,
        scope="Conditional versus unconditional likelihood-gain diagnostic; no current inference",
    )
    p["online"].update(
        prior="Frozen V831 FEVER heads; no PRMBench TEST labels",
        stream="PRMBench STREAM300 = TRAIN300 only; blocks of30 by answer length then selection order",
        shadows=["CA-OCRC 2611.17059", "BayesianPRM 2610.23223", "OCS", "DeltaPRM"],
        interference="All shadows non-interfering: no changes to frozen static heads, TEST200, calibration lanes or label-release schedule",
    )
    return p


def verify_seal(seal_ref: Json) -> Json:
    """Authenticate public structure and token slices before authorizing outcomes."""
    seal = g.read_reference(seal_ref)
    proof = authenticate_exclusion(Path(seal["root"]))
    if g.read_reference(seal["inventory_reference"])["unevaluated_prior_exclusion_proof"] != proof:
        raise ValueError("unevaluated prior exclusion proof drift")
    if g.read_reference(seal["protocol_reference"]) != protocol():
        raise ValueError("protocol drift")
    rows = g.read_reference(seal["public_roster_reference"])["rows"]
    if (
        len(rows) != 600
        or len({r["question_sha256"] for r in rows}) != 600
        or len({r["source_row_id"] for r in rows}) != 600
    ):
        raise ValueError("public roster size or question drift")
    for i, row in enumerate(rows):
        if (
            set(row) != ROW_FIELDS
            or row["selection_order"] != i
            or row["static_role"] != ("TRAIN300" if i < 300 else "CAL100" if i < 400 else "TEST200")
            or row["shard"] != "abc"[i // 200]
            or row["item_id"] != "prmbench/preview:" + row["source_row_id"]
            or row["question_sha256"] != question_hash(row["question"])
        ):
            raise ValueError("public roster role/schema drift")
        a, b, x, y = (
            row[k]
            for k in ("answer_start", "answer_end", "answer_start_uncond", "answer_end_uncond")
        )
        if not (
            0 < a < b < len(row["tokens_cond"]) == row["total_tokens_cond"] <= 512
            and 0 < x < y < len(row["tokens_uncond"]) == row["total_tokens_uncond"] <= 512
            and b - a == y - x == row["answer_token_count"] >= 2
            and row["tokens_cond"][a:b] == row["tokens_uncond"][x:y]
        ):
            raise ValueError("public roster token drift")
    for shard in "abc":
        if g.read_reference(seal[f"shard_{shard}_reference"])["rows"] != [
            r for r in rows if r["shard"] == shard
        ]:
            raise ValueError("public shard drift")
    return dict(rows=rows)


def evaluator_rows(seal: Json) -> list[Json]:
    """Only after seal authentication, materialize the preregistered parity labels."""
    return [
        dict(item_id=row["item_id"], label=row["selection_order"] % 2)
        for row in verify_seal(seal)["rows"]
    ]


def reductions(rows: list[Json]) -> Json:
    """Recompute counts from sealed units without consulting evaluator labels."""
    return dict(
        item_count=len(rows),
        max_total_tokens=max(r[f"total_tokens_{k}"] for r in rows for k in ("cond", "uncond")),
        source_id_overlap_count=0,
        prose_shingle_overlap_count=0,
        category_counts=dict(Counter(r["category"] for r in rows)),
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
                category=r["category"],
                answer_token_count=r["answer_token_count"],
            )
            for r in rows
        ],
    )


def build(root: Path, raw: Path, source: Path, model_path: Path, factory: Any = None) -> Json:
    """Persist public roles and protocol before exclusively writing an unopened vault."""
    began = time.monotonic()
    phases: Json = {}
    boundary = began

    def finish_phase(name: str) -> None:
        nonlocal boundary
        end = time.monotonic()
        phases[name] = dict(start_s=boundary - began, end_s=end - began, duration_s=end - boundary)
        boundary = end

    progress("authentication_before")
    source_ref, model_ref = g.reference(source), g.reference(model_path)
    if source_ref["sha256"] != SOURCE_SHA256 or model_ref["sha256"] != MODEL_SHA256:
        raise ValueError("source/tokenizer authentication failed")
    finish_phase("launch")
    progress("authentication_after candidate_projection_before")
    candidates = source_candidates(source)
    progress(f"candidate_projection_after pairs={len(candidates)} exposure_before")
    scan_start = time.monotonic()
    inv = inventory(root, candidates, raw)
    scan_duration = time.monotonic() - scan_start
    finish_phase("exposure_scan")
    inv_ref = g.write_json(raw / "exposure_inventory.json", inv)
    progress(
        f"exposure_after files={inv['files_checked']} wall_time_s={scan_duration:.3f} tokenizer_metadata_before"
    )
    model = g.load_tokenizer(model_path, factory)
    progress("tokenizer_metadata_after dual_arm_eligibility_before")
    try:
        clean, rejected = eligible(candidates, inv, model)
    finally:
        model.close()
    if len(clean) < 600:
        progress(f"admission_failed unique={len(clean)} required=600; no evaluator created")
        return dict(
            phase_clock_origin_monotonic=began,
            raw=str(raw.resolve()),
            root=str(root.resolve()),
            admission_complete=False,
            source_reference=source_ref,
            model_reference=model_ref,
            inventory_reference=inv_ref,
            seal_reference=None,
            public_roster_reference=None,
            shard_a_reference=None,
            shard_b_reference=None,
            shard_c_reference=None,
            evaluator_labels_reference=None,
            rows=[],
            per_unit_rows=[],
            role_counts={},
            category_counts=dict.fromkeys(CATEGORIES, 0),
            item_count=0,
            max_total_tokens=max(
                (
                    a[f"total_tokens_{k}"]
                    for r in clean
                    for a in r["arms"]
                    for k in ("cond", "uncond")
                ),
                default=0,
            ),
            source_id_overlap_count=0,
            prose_shingle_overlap_count=0,
            roles_sealed_before_label_access=False,
            evaluator_labels_unopened=True,
            eligible_candidate_count=len(clean),
            excluded_counts=rejected,
            exposure_rejected_question_count=len(
                set(inv["id_overlap_ids"]) | set(inv["prose_overlap_ids"])
            ),
            unevaluated_prior_exclusion_proof=inv["unevaluated_prior_exclusion_proof"],
            exposure_scan_files_checked=inv["files_checked"],
            exposure_scan_wall_time_s=scan_duration,
            preregistered_protocol=protocol(),
            phase_timings_s=phases,
            gate_policy=GATE_POLICY,
            protocol_reference=g.write_json(raw / "protocol.json", protocol()),
            target_model=dict(
                hf_id="unsloth/Qwen3.8-27B-GGUF",
                role="gguf_tokenizer_metadata_only",
                inference_invoked=False,
                inference_weights_loaded=False,
                reference=model_ref,
            ),
            admission_failure="fewer than 600 unique questions after prior-public-corpus exposure rejection",
        )
    selected = partition(clean)
    finish_phase("tokenizer_metadata")
    progress(f"dual_arm_eligibility_after unique={len(clean)} public_seal_before")
    refs = dict(
        public_roster_reference=g.write_json(raw / "public_roster.json", dict(rows=selected))
    )
    for shard in "abc":
        refs[f"shard_{shard}_reference"] = g.write_json(
            raw / f"shard_{shard}.json", dict(rows=[r for r in selected if r["shard"] == shard])
        )
    seal_ref = g.write_json(
        raw / "seal.json",
        dict(
            **refs,
            protocol_reference=g.write_json(raw / "protocol.json", protocol()),
            source_reference=source_ref,
            model_reference=model_ref,
            inventory_reference=inv_ref,
            eligible_identity_checksum=g.hash_value(sorted(r["question_sha256"] for r in clean)),
            root=str(root.resolve()),
            sealed_monotonic_ns=time.monotonic_ns(),
            seed=SEED,
        ),
    )
    verify_seal(seal_ref)

    progress("public_seal_after evaluator_derivation_before")
    access_ns = time.monotonic_ns()
    metadata = dict(
        public_seal_sha256=seal_ref["sha256"],
        label_access_monotonic_ns=access_ns,
        roles_sealed_before_label_access=True,
        runner_identity=f.runner_identity(),
        gate_policy=GATE_POLICY,
    )
    label_ref = f.write_vault(
        raw / "evaluator_labels.json", dict(metadata, rows=evaluator_rows(seal_ref))
    )
    Path(label_ref["path"]).chmod(0o444)
    finish_phase("sealing")
    progress("evaluator_seal_after vault_unopened")
    return dict(
        **refs,
        **reductions(selected),
        phase_clock_origin_monotonic=began,
        raw=str(raw.resolve()),
        admission_complete=True,
        exposure_rejected_question_count=len(
            set(inv["id_overlap_ids"]) | set(inv["prose_overlap_ids"])
        ),
        root=str(root.resolve()),
        seal_reference=seal_ref,
        protocol_reference=g.read_reference(seal_ref)["protocol_reference"],
        source_reference=source_ref,
        model_reference=model_ref,
        inventory_reference=inv_ref,
        evaluator_labels_reference=label_ref,
        label_metadata=metadata,
        label_access_monotonic_ns=access_ns,
        target_model=dict(
            hf_id="unsloth/Qwen3.8-27B-GGUF",
            role="gguf_tokenizer_metadata_only",
            inference_invoked=False,
            inference_weights_loaded=False,
            reference=model_ref,
        ),
        roles_sealed_before_label_access=True,
        evaluator_labels_unopened=True,
        gate_policy=GATE_POLICY,
        eligible_candidate_count=len(clean),
        excluded_counts=rejected,
        unevaluated_prior_exclusion_proof=inv["unevaluated_prior_exclusion_proof"],
        exposure_scan_files_checked=inv["files_checked"],
        exposure_scan_wall_time_s=scan_duration,
        preregistered_protocol=protocol(),
        phase_timings_s=phases,
    )


def verify_work(work: Json, factory: Any = None) -> bool:
    """Replay source admission and compare a regenerated vault digest without opening it."""
    progress("cold_replay_authentication_before")
    for key, expected in [("source_reference", SOURCE_SHA256), ("model_reference", MODEL_SHA256)]:
        if work[key]["sha256"] != expected or g.reference(Path(work[key]["path"])) != work[key]:
            raise ValueError("work authentication failed")
    if work["unevaluated_prior_exclusion_proof"] != authenticate_exclusion(Path(work["root"])):
        raise ValueError("unevaluated prior exclusion proof drift")
    if not work["admission_complete"]:
        candidates = source_candidates(Path(work["source_reference"]["path"]))
        inv = inventory(Path(work["root"]), candidates, Path(work["raw"]))
        model = g.load_tokenizer(Path(work["model_reference"]["path"]), factory)
        try:
            clean, rejected = eligible(candidates, inv, model)
        finally:
            model.close()
        if (
            len(clean) >= 600
            or len(clean) != work["eligible_candidate_count"]
            or rejected != work["excluded_counts"]
            or inv != g.read_reference(work["inventory_reference"])
            or work["evaluator_labels_reference"] is not None
        ):
            raise ValueError("replayed failed admission drift")
        progress("cold_replay_after admission failure confirmed; no vault exists")
        return True
    checked = verify_seal(work["seal_reference"])
    seal = g.read_reference(work["seal_reference"])
    for key in [
        "protocol_reference",
        "public_roster_reference",
        *[f"shard_{s}_reference" for s in "abc"],
        "source_reference",
        "model_reference",
        "inventory_reference",
    ]:
        if work[key] != seal[key]:
            raise ValueError("work authority drift")
    progress("cold_replay_authentication_after exposure_before")
    candidates = source_candidates(Path(work["source_reference"]["path"]))
    inv = inventory(Path(work["root"]), candidates, Path(work["raw"]))
    if inv != g.read_reference(work["inventory_reference"]):
        raise ValueError("inventory drift")
    progress("cold_replay_exposure_after tokenizer_metadata_before")
    model = g.load_tokenizer(Path(work["model_reference"]["path"]), factory)
    try:
        clean, rejected = eligible(candidates, inv, model)
    finally:
        model.close()
    selected = partition(clean)
    if (
        selected != checked["rows"]
        or rejected != work["excluded_counts"]
        or len(clean) != work["eligible_candidate_count"]
        or g.hash_value(sorted(r["question_sha256"] for r in clean))
        != seal["eligible_identity_checksum"]
        or any(work[k] != value for k, value in reductions(selected).items())
        or work["preregistered_protocol"] != protocol()
        or work["exposure_scan_files_checked"] != inv["files_checked"]
    ):
        raise ValueError("replayed work drift")
    metadata = work["label_metadata"]
    expected_blob = f.vault_blob(dict(metadata, rows=evaluator_rows(work["seal_reference"])))
    vault_stat = Path(work["evaluator_labels_reference"]["path"]).stat()
    if (
        work["label_access_monotonic_ns"] <= seal["sealed_monotonic_ns"]
        or metadata["label_access_monotonic_ns"] != work["label_access_monotonic_ns"]
        or metadata["public_seal_sha256"] != work["seal_reference"]["sha256"]
        or work["evaluator_labels_reference"]["sha256"]
        != "sha256:" + hashlib.sha256(expected_blob).hexdigest()
        or vault_stat.st_size != len(expected_blob)
        or vault_stat.st_mode & 0o222
        or not work["roles_sealed_before_label_access"]
        or not work["evaluator_labels_unopened"]
    ):
        raise ValueError("evaluator seal drift")
    progress("cold_replay_after vault_unopened")
    return True
