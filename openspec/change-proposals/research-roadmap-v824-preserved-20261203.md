# Carnot Research Roadmap v824: Qwen3.8-27B Flash-Attn & Bit-Exact Consensus-3of7 Determinism Qualification & Exp9733 Cost Repair, Unexposed 3-Task RAGTruth (QA+Data2txt+Summary) Prospective raw_energy Verification, Low-Dim Continuous Energy Learning, and Victris v25 Counterfactual/Non-Monotonic/Bandit Conformal Guard

**Milestone:** 2026.12.824
**Created:** 2026-12-03 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.12.823, complete (`experiments_completed=5` in `results/operational_retro_2026_12_823.json`, `sha256:f6a70b5366fe1594f33d3e71169f3574f135be2c95252888172fa806e0a6fa8f`, `43.8 min` total, zero adversarial flags). V823 passed read-only contract qualification (`Exp9735`), Victris `v24_exp9737` (`Exp9737`), and 12-outcome capstone reconciliation (`Exp9746`). Forensic audits of `Exp9736` and `Exp9738` pinpointed the two exact root causes that blocked V823's prospective cohort run.
**Execution contract:** Exactly **13 tasks, Exp9747 through Exp9759**, in the order below, across **four phases**. The full embedded YAML contract below equals `research-roadmap-next.yaml` byte for byte, including prompts, gates, and model metadata.

The [V823 preserved queue](research-roadmap-v823-queue-preserved-20261203.yaml) (`sha256:14adb4101a92535ebf322084ff7afcc1b951f4861dc4f99d51f943d5dd7df94b`) and [V823 preserved design](research-roadmap-v823-preserved-20261203.md) (`sha256:e86cec6c35d80e74e2e27448e708040e41017313c82055072f2aba98374a5ffa`) are saved byte for byte alongside `openspec/change-proposals/v823-contract-inputs.json` (`sha256:0e977a81cd79919e544dd2eab261d5c08ed95fe4070b49ad473583b1f714fa11`), `openspec/change-proposals/v823-capstone-inputs.json` (`sha256:a8010a15507cc738ae64de99c8d0f93ed5512af073cb63183bb8fb6cb560d8ac`), `results/operational_retro_2026_12_823.json`, and all V823 result artifacts (`Exp9735`–`Exp9738`, `Exp9739`, `Exp9740`, `Exp9745`, `Exp9746`). The active queue (`research-roadmap.yaml`), conductor (`scripts/research_conductor.py`), completion archive, and exclusion manifest stay unchanged.

## What V823 proved and why V824 advances the north star

| Experiment / Milestone | Observed outcome | What it does not establish |
|---|---|---|
| V823 Contract (`Exp9735`) & Capstone (`Exp9746`) | **BOTH PASSED (`contract_ready_score=1`, `v822_lineage_retained_score=1`, `reconciliation_ready_score=1`, zero adversarial flags)**: kept `historical_contract_inputs.py` read-only and retained all V822 receipts under `current_milestone_only_v1`. | Does not qualify V824's 13-task contract or isolate V823 artifacts. |
| Dual-GPU Determinism Canary (`Exp9736`) | **FORENSIC BREAKTHROUGH (`runtime_determinism_ready_score=0`, `1067.4s`, zero flags)**: across 1,000 live forwards (5 `flash_attn=False` rungs), GPU0 (`7/200`, `5/200`) and GPU1 (`7/200`, `11/200`, `8/200`) failed at identical ~3.5–5.5% rates while sharing the exact same majority SHA256 (`6acdeed1...` / `f04a0018...`). All 45 sampled glitch onsets hit odd token indices `85..137` (`p < 3e-14`) and repeats 67/122 produced the exact same tensor (`sha256:548de661...`), proving an upstream `llama.cpp 0.3.33` `qwen35` CUDA kernel race rather than GPU0 hardware failure. | Did not test `flash_attn=True` or a bit-exact `consensus_3of7` wrapper, so `Exp9739`, `Exp9740`, and `Exp9745` gate-blocked. |
| RAGTruth Cohort Authority (`Exp9738`) | **FORENSIC BREAKTHROUGH (`cohort_authority_ready_score=0`, `question_count=49`, `rejection_counts={exposure: 930, siblings: 10, tokens: 0}`)**: exposed that all 2,515 RAGTruth `train` `source_id`s were previously touched (leaving 450 ID-disjoint `test`-split `source_id`s: 150 QA, 150 Data2txt, 150 Summary) and 5-word prompt shingles falsely rejected 93/150 QA items on common English phrases. | QA-only had a hard ceiling of 150 < 300; expanding to all 3 `test` tasks with 12-word prose-body exclusion yields `307 >= 300` clean `<=1024`-token `source_id`s (`40.8%` hallucination rate). |
| Victris `v24_exp9737` (`Exp9737`) | **PASSED (`victris_v24_ready_score=1`, `verdict_class=null` offline, 24 generations, `max_tick_ms=0.96`)**: qualified Semi-Bandit OCP (`2604.17984`), Corrupted-Feedback OCP (`2605.20515`), and CSA (`2605.20270`) cleanly under the 1000 ms reply gate. | Offline qualification only (`arena_sim` absent); does not yet include Counterfactual IPW OCP (`2609.30811`), Non-Monotonic CRC (`2602.20151`), or Conformal Bandits (`2512.09850`). |
| V822 Exposed `raw_energy` & `Exp9733` Carryover | V822 (`Exp9730`/`Exp9732`) proved pure binary Gibbs `raw_energy` (`[0,4,5,6]`) beats `probability_length` (`+8.50pp` AUROC, Brier gain `+0.02363`, CI95 `[+0.00285, +0.04373]`) and `combined_donor` (`+12.11pp` AUROC) on exposed V776 `TEST100`, while 57-col splines failed `86%` of `CAL50` checks (`Exp9731`) and `Exp9733` failed on the same ~4% CUDA race + `SUBSTRATE_CLASS_MISMATCH`. | `GAP-ORACLE-DISTINCT` stays open until prospective unexposed generalization passes, and complete service cost stays open until `Exp9758` closes `Exp9733` cleanly. |

## Three biggest gaps between current state and PRD

1. **FR-12 / North Star (`GAP-ORACLE-DISTINCT`): prospective oracle-distinct verification on a truly unexposed human-labeled multi-task cohort.** V823 proved RAGTruth QA-only has only 150 unexposed `test`-split `source_id`s. V824 (`Exp9750`) seals **300 completely unexposed, ID-disjoint and 12-word-prose-body-disjoint RAGTruth `test`-split `source_id`s (900 responses stratified across `QA`, `Data2txt`, and `Summary`, all `<=1024` Qwen3.8-27B tokens)** — empirically verified on disk to have `307 >= 300` clean candidates (`40.8%` hallucination rate) — splits collection into three right-sized 100-qid / 300-answer shards (`Exp9751`–`Exp9753`), admits and cold-recomputes them (`Exp9754`), fits and seals blind prospective `raw_energy` + 6 controls/secondary arms (`Exp9755`), and audits sealed `TEST100` once (`Exp9757`, `independent_generalization_score=1` iff all pre-registered unexposed bounds pass).
2. **FR-05/FR-08/NFR-01: bit-exact deterministic `qwen35` CUDA execution and unflagged complete-service cost.** `Exp9736` proved `llama.cpp 0.3.33` has an identical ~4% single-pass CUDA kernel race on both GPU0 and GPU1 under `flash_attn=False`. `Exp9748` tests 3 untested `flash_attn=True` 200-repeat rungs on GPU1 using majority-hash reference, and qualifies **bit-exact 3-of-N consensus (`consensus_3of7`, `k=3` identical SHA256 passes, `max_attempts=7`, `P(wrong) < 1e-5`, verified `0/100` at `L_pad=256` and `0/30` at `L_pad=1024` + 3-process bit-exact parity + isolated CPU alignment)** as a built-in deterministic fallback if all single-pass rungs still glitch. `Exp9758` then repairs V822 `Exp9733`'s complete service cost with `0.000000` cross-process drift and zero `SUBSTRATE_CLASS_MISMATCH` flags.
3. **FR-06/FR-11: autonomous continuous self-learning under selection-biased logging and low-dimensional energy heads.** `Exp9756` tests low-dimensional 5-parameter `adaptive_raw_energy` and 2-parameter `energy_scale_bias` against frozen/donor/57-col baselines on unexposed RAGTruth with real E2E-020 fresh-subprocess crash recovery plus V824 conformal shadows. In parallel, `Exp9749` advances Victris to `v25_exp9749` with Counterfactual IPW Online Conformal Prediction (`2609.30811`), Non-Monotonic Conformal Risk Control (`2602.20151`), Conformal Bandits (`2512.09850`), and 25-generation Conformal Elo (external 1000 ms reply gate only).

The November 7 north star stays the oracle-distinct verifier. ARC stays opportunistic and is not scheduled in V824. Generator weights stay frozen.

## Research recorded before experiment design

The V824 scan in [research-references.md](../../research-references.md) checks all primary arXiv topics and all six secondary channels on 2026-12-03 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| *Counterfactual Online Conformal Prediction Under Adaptive Logging* ([`arXiv:2609.30811`](https://arxiv.org/abs/2609.30811), Sep 2026) | IPW-debiased online conformal guard in `Exp9749` (`v25_exp9749`), non-interfering shadow in `Exp9756`–`Exp9757`, overhead in `Exp9758` | External 1000 ms reply gate only in `Exp9749`; shadow only in `Exp9756`–`Exp9758` |
| *Conformal Risk Control for Non-Monotonic Losses* ([`arXiv:2602.20151`](https://arxiv.org/abs/2602.20151), Angelopoulos, Feb 2026) | Non-monotonic multi-parameter risk-control guard in `Exp9749`, non-interfering shadow in `Exp9756`–`Exp9757`, overhead in `Exp9758` | Offline qualification when `arena_sim` is absent; non-interfering shadow in `Exp9756`–`Exp9758` |
| *Conformal Bandits Under Weak Arm Separability* ([`arXiv:2512.09850`](https://arxiv.org/abs/2512.09850), Dec 2025 / 2026) | Conformal bandit arm selector in `Exp9749`, non-interfering shadow in `Exp9756`–`Exp9757`, overhead in `Exp9758` | Never alters primary static/online acceptance bounds |
| *Spilled Energy in Large Language Models* ([`arXiv:2602.18671`](https://arxiv.org/abs/2602.18671), Minut et al., ICLR 2026) | Direct theoretical anchor for pre-registered primary `raw_energy` (`[0,4,5,6]`) in `Exp9755`–`Exp9757` | Single-pass frozen logits only; zero generator weight updates |
| *SCoRE: Conformal Selective Prediction with General Risk Control* ([`arXiv:2603.24704`](https://arxiv.org/abs/2603.24704), Mar 2026) | Non-interfering continuous Brier/selective-risk e-value shadow in `Exp9756`–`Exp9757` and overhead in `Exp9758` | Descriptive shadow only |
| *CCHD* (`2606.08158`) and *LaaB* (`2605.03971`, ACL 2026) | Deferred post-cohort reference leads in `Exp9757` | Reference leads only; V824 keeps single-pass frozen logits pure |
| *Parallel Densely Connected PIM with Inertia* (`2604.17109`), *Multi-FPGA Sparse Boltzmann NQS* (`2512.24558`), `AndresCdo/kan-rust`, `srigas/jaxKAN`, *NRGPT*, OpenReview ICLR 2026 Concept-Level EBM, Extropic Summer 2026 / $75M CHIPS LOI / `THRML`, Logical Intelligence `Kona` | External hardware operation-mapping and solver leads in `Exp9758` | External leads only; zero local FPGA, ASIC, optical, or TSU speedup claims |
| V823 `Exp9736` dual-GPU identical ~4% odd-position `qwen35` CUDA race & `Exp9738` 3-task 12-word prose-body 307-source audit | `flash_attn=True` 3-rung ablation + built-in `consensus_3of7` fallback in `Exp9748`; stratified 300-qid 3-task RAGTruth cohort in `Exp9750` | Measured empirically on local dual RTX 3090s, isolated CPU, and pinned `data/ragtruth/` |

## Architecture

```mermaid
flowchart TD
  O["Authenticated V780-V823 lineage (Exp9735/Exp9737/Exp9746 passes + Exp9736/Exp9738/Exp9733 forensic receipts) & data/ragtruth/ test split"]
  P["Validation Gate Policy (current_milestone_only_v1) + Non-Mutation Rule: historical_contract_inputs.py read-only; non-blocking health_run"]
  C["Exp9747: V824 13-task contract, read-only historical_contract_inputs.py, V780-V823 isolation, monotonic phase_timings_s"]
  D["Exp9748: 3 flash_attn=True GPU1 rungs + built-in consensus_3of7 bit-exact fallback + L_pad=256 & L_pad=1024 qualification"]
  V["Exp9749: Victris v25 Counterfactual IPW OCP (2609.30811), Non-Monotonic CRC (2602.20151), Conformal Bandits (2512.09850), 25-Gen Elo"]
  R["Exp9750: Unexposed 3-task RAGTruth (QA+Data2txt+Summary, 12-word prose disjoint, <=1024 tok) 300-qid / 3-shard cohort & raw_energy seal"]
  A["Exp9751: RAGTruth Shard A (qids 0:100, 300 answers, L_pad=1024)"]
  B["Exp9752: RAGTruth Shard B (qids 100:200, 300 answers, L_pad=1024)"]
  G["Exp9753: RAGTruth Shard C (qids 200:300, 300 answers, L_pad=1024)"]
  M["Exp9754: Unexposed 900-answer RAGTruth admission + 90-vector cold recompute + static/online views"]
  S["Exp9755: Prospective static binary Gibbs energy (primary raw_energy + 5 controls + KAN-TSL 2503.01195)"]
  L["Exp9756: Low-dim adaptive_raw_energy & energy_scale_bias vs 57-col baselines + E2E-020 crash recovery + V824 shadows"]
  E["Exp9757: One-shot sealed TEST100 audit (GAP-ORACLE-DISTINCT) + QA/Data2txt/Summary slices + low-dim learning + V824 shadows"]
  K["Exp9758: Repaired V822 Exp9733 complete cost (0.0 cross-process drift, zero SUBSTRATE_CLASS_MISMATCH) + optional RAGTruth cost & HW map"]
  Z["Exp9759: Unconditional 13-outcome V824 capstone reconciliation preserving V789-V823 lineage"]
  P --> C --> D
  O --> C
  C --> R
  D --> A --> M
  D --> B --> M
  D --> G --> M
  R --> A
  R --> B
  R --> G
  R --> M
  M --> S --> E
  M --> L --> E
  C -. "static & online method authorities" .-> S
  C -. "online method authority" .-> L
  D --> K
  O -. "V822 Exp9730/Exp9731 heads" .-> K
  S -. "optional RAGTruth static cost" .-> K
  L -. "optional RAGTruth online cost" .-> K
  E --> Z
  K --> Z
  V --> Z
  C --> Z
```

Labels stay strictly outside model inputs. Role sealing in `Exp9750` occurs strictly before label inspection. `TEST100` labels stay unopened until `Exp9757` authenticates `Exp9755`'s `prediction_seal` and `Exp9756`'s `online_prediction_seal`. All six model tasks run teacher-forced forwards or CPU `vocab_only=True` tokenization and generate zero tokens.

## Phase 1 — Read-Only V824 Contract, Flash-Attn / Consensus-3of7 Determinism Qualification, and Victris v25 (Exp9747–Exp9749)

`Exp9747` qualifies the 13-task V824 (`2026.12.824`) contract, isolates V780–V823 data-driven inside `v824-contract-inputs.json` without modifying `historical_contract_inputs.py`, retains all V822 and V823 receipts, and emits monotonic `phase_timings_s`.

`Exp9748` closes `Exp9736`'s upstream `llama.cpp 0.3.33` `qwen35` CUDA kernel race in two layers: it tests 3 previously untested `flash_attn=True` 200-repeat rungs on GPU1 using majority-hash reference, and qualifies built-in bit-exact 3-of-N consensus (`consensus_3of7`: repeat forward passes until 3 emit the exact same SHA256 hash, `max_attempts=7`, verified `0/100` at `L_pad=256`, `0/30` at `L_pad=1024`, 3-process bit-exact parity, and isolated CPU alignment on all 6 pilot units) if all single-pass rungs still glitch. It emits `runtime_determinism_ready_score=1` and `pad1024_ready_score=1` with non-`blocked_*` live verdicts.

`Exp9749` advances FR-11 continuous self-learning in Victris from `v24_exp9737` to `v25_exp9749` without modifying older Victris modules, implementing Counterfactual IPW Online Conformal Prediction (`2609.30811`), Non-Monotonic Conformal Risk Control (`2602.20151`), Conformal Bandits (`2512.09850`), and 25-generation Conformal Elo under the external 1000 ms reply budget gate only.

## Phase 2 — Unexposed 3-Task RAGTruth Cohort Authority, 3-Shard Frozen Qwen3.8-27B Logits, and Admission (Exp9750–Exp9754)

`Exp9750` closes `Exp9738`'s 49-item ceiling by scanning all three ID-disjoint RAGTruth `test`-split tasks (`QA`, `Data2txt`, `Summary` = 450 `source_id`s) with prose-body 12-word shingle exclusion across all 39 exposed files plus all 2,515 exposed RAGTruth `train` sources (verified on disk to yield `307 >= 300` clean `<=1024`-token sources, `40.8%` hallucination rate), sealing exact 300 stratified `source_id`s (900 open-weight sibling responses) into blind static/online roles and three balanced 100-qid shards (`shard_a`, `shard_b`, `shard_c`), and pre-registering `raw_energy` (`[0,4,5,6]`) as primary.

`Exp9751`, `Exp9752`, and `Exp9753` collect Shards A (`0:100`), B (`100:200`), and C (`200:300`) — 300 answers each — on frozen `unsloth/Qwen3.8-27B-GGUF` at `L_pad=1024` under `Exp9748`'s verified runtime (`single_pass` or `consensus_3of7`) with per-qid checkpoints and 5-qid end-of-shard determinism spot-checks. `Exp9754` admits all 300 qids / 900 answers, cold-recomputes 90 archived raw answer vectors, and publishes unified static and online feature views.

## Phase 3 — Prospective Oracle-Distinct Static Energy, Low-Dimensional Continuous Self-Learning, and Sealed Audit (Exp9755–Exp9757)

`Exp9755` fulfills the `Energy-Based Calibrated-Decision Training Floor` on the unexposed 3-task RAGTruth cohort by fitting and sealing 7 calibrated arms on `TRAIN150`/`CAL50` strictly before opening `TEST100` labels: pre-registered primary `raw_energy` (`[0,4,5,6]`), `raw_energy_donor`, `probability_length`, `combined`, `combined_donor`, `prevalence`, and secondary 1D-KAN TSL (`2503.01195`).

`Exp9756` tests low-dimensional 5-parameter `adaptive_raw_energy` and 2-parameter `energy_scale_bias` against `frozen_raw_energy`, `donor_raw_energy`, and the 6 unchanged `Exp9132` 57-column baselines with real E2E-020 fresh-subprocess crash recovery plus non-interfering `2609.30811`/`2602.20151`/`2512.09850`/`2603.24704` and carried V823 shadows.

`Exp9757` authenticates `Exp9755` and `Exp9756` prediction seals before opening `Exp9750`'s `TEST100` labels once, testing primary `raw_energy` against `probability_length` and `raw_energy_donor` (10,000 paired `TEST100` qid bootstrap draws, tail `0.05/2`; `independent_generalization_score=1` iff all pre-registered unexposed bounds pass), reporting per-`task_type` (`QA`/`Data2txt`/`Summary`) slices, auditing low-dim continuous self-learning, and recording V824 shadows and deferred leads (`2602.18671`, `2606.08158`, `2605.03971`, `2604.15945`, `2507.07731`).

## Phase 4 — Repaired Complete Service Cost, Hardware Operation Limits, and Reconciliation (Exp9758–Exp9759)

`Exp9758` closes V822 `Exp9733`'s sole failure across 3 fresh processes on `Exp9748`'s 0-mismatch config (`single_pass` or `consensus_3of7`), proving `0.000000` cross-process drift with zero `SUBSTRATE_CLASS_MISMATCH` flags, measuring durable low-dim adaptation + V824 conformal guard overhead + optional `L_pad=1024` RAGTruth service cost, computing Amdahl ceilings `1/(1-f)`, and recording V824 verified external hardware/solver leads (`2604.17109`, `2512.24558`, `AndresCdo/kan-rust`, `srigas/jaxKAN`, `NRGPT`, OpenReview Concept-Level EBM, Extropic Summer 2026 / $75M CHIPS LOI / `THRML`, Logical Intelligence `Kona`).

`Exp9759` unconditionally reconciles all 13 V824 outcomes (`Exp9747`–`Exp9759`), recomputes stable historical G1–G4 via `scripts/publication_gate.py --json`, preserves V789–V823 lineage without modifying `historical_contract_inputs.py`, emits monotonic `phase_timings_s`, enforces `<10 MB` primary JSON via hashed sidecars, and freezes honest continuation boundaries for V825.

## Complete cost and hardware requirements

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 24-thread / 125 GiB host: current-milestone gating checks first under `current_milestone_only_v1` with `historical_contract_inputs.py` read-only, then time-limited non-blocking `health_run` across older shards; CPU `vocab_only=True` tokenizer in `Exp9750`; isolated `CUDA_VISIBLE_DEVICES=""` CPU alignment in `Exp9748`; small-head fitting, bootstrap, and durable E2E-020 recovery. |
| Private disk | At least 4 GiB free for designated raw vectors, hashed sidecars, per-qid checkpoints, and logs. |
| Dual RTX 3090 24 GB (GPU0 / GPU1) | Verify CUDA offload under exclusive `GpuLease`. `Exp9748` tests 3 `flash_attn=True` GPU1 rungs + built-in `consensus_3of7` fallback; `Exp9751`–`Exp9753` and `Exp9758` run on `Exp9748`'s 0-mismatch verified device and mode. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`, `architecture=qwen35`); pin GGUF, embedded tokenizer, and `llama.cpp` hashes; `generated_tokens=0` across all 6 model tasks (`Exp9748`, `Exp9750`–`Exp9753`, `Exp9758`). |
| Victris `arena-sim` wheel | Optional local wheel (`sha256:5393811ad663f2b1c9fdf5dac9a83f317894fc04c39463bdda7551762c5a010c`); absent wheel qualifies `Exp9749` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`). |
| KV260 / PolarFire / GateMate / Wishlist | Preserve existing KV260 `k_max<=5`, PolarFire Linux CPU, and unchanged GateMate JTAG blocker. `2604.17109`, `2512.24558`, `AndresCdo/kan-rust`, Extropic `Z1`/`THRML`/CHIPS, Logical Intelligence `Kona`, NPU, and larger FPGAs stay external leads with zero local speedup claims. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at each phase boundary, before and after minute-scale calls, and inside long loops (60s heartbeat) so every silence gap stays below 600 seconds. Files over 200 lines must be written in chunks of at most 200 lines with progress messages between calls. Each task stops measurement by 3300 seconds, reserving 1200 seconds for verification and 300 seconds for publication within the 4800-second hard cap. Every task obeys `gate_policy = current_milestone_only_v1`, keeps `historical_contract_inputs.py` unmodified, emits monotonic `phase_timings_s`, and records required field `health_run`.

`Exp9747`, `Exp9748`, and `Exp9750` use Claude Opus (`max_turns=100`) for read-only contract isolation, dual-layer `flash_attn=True` / `consensus_3of7` runtime determinism qualification, and conservative 3-task RAGTruth cohort authority sealing. Formulaic 3-shard forward collection and admission (`Exp9751`–`Exp9754`) use Codex `gpt-6.1-sol`. Victris v25, prospective static energy, low-dimensional continuous learning, prospective audit, complete cost repair, and capstone reconciliation (`Exp9749`, `Exp9755`–`Exp9759`, each `max_turns=50`) use Claude Sonnet. All six model tasks declare `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) with `model_load_no_generation` (`generated_tokens=0`); all seven CPU tasks declare `no_model_load` and `MODEL_SPECS: []`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp9747`, `Exp9749`, and `Exp9759` have no structured upstream gate; `Exp9751`, `Exp9752`, and `Exp9753` share independent gates.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp9747-contract | None; authenticate own inputs |
| exp9748-runtime-determinism | exp9747-contract.contract_ready_score; exp9747-contract.v823_lineage_retained_score |
| exp9749-victris-counterfactual-nonmono-bandits | None; authenticate own inputs |
| exp9750-ragtruth-cohort-authority | exp9747-contract.contract_ready_score |
| exp9751-ragtruth-logits-a | exp9748-runtime-determinism.runtime_determinism_ready_score; exp9748-runtime-determinism.pad1024_ready_score; exp9750-ragtruth-cohort-authority.cohort_authority_ready_score |
| exp9752-ragtruth-logits-b | exp9748-runtime-determinism.runtime_determinism_ready_score; exp9748-runtime-determinism.pad1024_ready_score; exp9750-ragtruth-cohort-authority.cohort_authority_ready_score |
| exp9753-ragtruth-logits-c | exp9748-runtime-determinism.runtime_determinism_ready_score; exp9748-runtime-determinism.pad1024_ready_score; exp9750-ragtruth-cohort-authority.cohort_authority_ready_score |
| exp9754-ragtruth-admission | exp9751-ragtruth-logits-a.logits_a_ready_score; exp9752-ragtruth-logits-b.logits_b_ready_score; exp9753-ragtruth-logits-c.logits_c_ready_score; exp9750-ragtruth-cohort-authority.cohort_authority_ready_score |
| exp9755-prospective-static-energy | exp9754-ragtruth-admission.admission_ready_score; exp9747-contract.static_methods_ready_score |
| exp9756-lowdim-delayed-learning | exp9754-ragtruth-admission.admission_ready_score; exp9747-contract.online_methods_ready_score |
| exp9757-prospective-decision-audit | exp9754-ragtruth-admission.admission_ready_score; exp9755-prospective-static-energy.static_predictions_ready_score; exp9756-lowdim-delayed-learning.online_predictions_ready_score |
| exp9758-complete-cost | exp9748-runtime-determinism.runtime_determinism_ready_score |
| exp9759-capstone | None; authenticate own inputs |

## Task contract

Exactly 13 tasks, Exp9747 through Exp9759, in this exact order. Each path is a distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp9747-contract | results/experiment_9747_v824_contract.json |
| 2 | 1 | exp9748-runtime-determinism | results/experiment_9748_v824_runtime_determinism.json |
| 3 | 1 | exp9749-victris-counterfactual-nonmono-bandits | results/experiment_9749_v824_victris_counterfactual_nonmono_bandits.json |
| 4 | 2 | exp9750-ragtruth-cohort-authority | results/experiment_9750_v824_ragtruth_cohort_authority.json |
| 5 | 2 | exp9751-ragtruth-logits-a | results/experiment_9751_v824_ragtruth_logits_a.json |
| 6 | 2 | exp9752-ragtruth-logits-b | results/experiment_9752_v824_ragtruth_logits_b.json |
| 7 | 2 | exp9753-ragtruth-logits-c | results/experiment_9753_v824_ragtruth_logits_c.json |
| 8 | 2 | exp9754-ragtruth-admission | results/experiment_9754_v824_ragtruth_admission.json |
| 9 | 3 | exp9755-prospective-static-energy | results/experiment_9755_v824_prospective_static_energy.json |
| 10 | 3 | exp9756-lowdim-delayed-learning | results/experiment_9756_v824_lowdim_delayed_learning.json |
| 11 | 3 | exp9757-prospective-decision-audit | results/experiment_9757_v824_prospective_decision_audit.json |
| 12 | 4 | exp9758-complete-cost | results/experiment_9758_v824_complete_cost.json |
| 13 | 4 | exp9759-capstone | results/experiment_9759_v824_capstone.json |

## Planning verification

Verify exact object and table parity between the embedded YAML contract below and `research-roadmap-next.yaml`, prompt brace encoding, backward gate field existence, four-field `prior_failures` compliance, operation-accurate model metadata, `gate_policy = current_milestone_only_v1` compliance, and all roadmap linters (`exclusion_manifest_lint.py`, `harness_fit_lint.py`, `overdue_priority_lint.py`, `audit_roadmap_gates.py`). Planning does not activate the queue or execute any proposed experiment.

## Full machine-readable contract

```yaml
milestone: 2026.12.824
milestone_title: Qwen3.8-27B Flash-Attn & Bit-Exact Consensus-3of7 Determinism Qualification & Exp9733 Cost Repair, Unexposed
  3-Task RAGTruth (QA+Data2txt+Summary) Prospective raw_energy Verification, Low-Dim Continuous Energy Learning, and Victris
  v25 Counterfactual/Non-Monotonic/Bandit Conformal Guard
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp9747-contract
  title: 'Exp9747: Qualify 13-task V824 contract with read-only historical_contract_inputs.py (V780-V823 data-driven isolation),
    retain V822/V823 receipts, and emit monotonic phase_timings_s under current_milestone_only_v1'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.824
  deliverable: results/experiment_9747_v824_contract.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  prior_failures:
  - experiment_id: exp9647-contract
    verdict: complete_disqualified_v816_contract
    addressed_by: In V816, Exp9647 (results/experiment_9647_v816_contract.json, sha256:b9f9760478c51e0b663245accaa88c15311ba0168c96b6d49f48023b9ec7ee79)
      passed 7 of 8 gating checks (owned_tests, ruff_check, ruff_format, mypy, spec_coverage, owned_coverage, cold_replay)
      plus replay_authority_ready_score=1, v815_validation_retained_score=1, source_ready_score=1, static_methods_ready_score=1,
      and online_methods_ready_score=1. It failed solely on direct_importers (duration_s=1800.08, exit=-9) because Exp9647
      modified python/carnot/reporting/historical_contract_inputs.py (commit a01e02f166, +26 lines), pulling all 44 older
      historical test files (test_v780_* through test_v815_*) into one -n 4 gating subprocess. Contrast V815 Exp9633, which
      did NOT modify historical_contract_inputs.py, isolated V780-V814 data-driven inside v815-contract-inputs.json, and passed
      all gating checks in 26.7s. Exp9660 explicitly forbids modifying historical_contract_inputs.py or any other pre-existing
      shared Python module, isolates V780-V816 purely in v817-contract-inputs.json + v817_contract_evidence.py (reading history.CAPSTONES[815]
      read-only and authenticating V816 capstone Exp9659 in v817-contract-inputs.json), and runs all 45+ historical test suites
      inside the post-gate 600s non-blocking health_run.
    retire_if_same_verdict: true
  - experiment_id: exp9619-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V814 (results/operational_retro_2026_11_814.json, sha256:4c3d1ba0b3376db8830f41c55591dff08b4d039e41bd80c190ff0ae1f66f6a8b),
      Exp9619 skipped pre-tests three times before 23:04 UTC because a stale .git/index.lock blocked checkpoint commits. At
      23:04 UTC (commit 7eba13f760), the operator cleared the stale lock, added full process-tree kill, and enacted VALIDATION
      GATE POLICY (current_milestone_only_v1). Exp9633 runs on the unblocked checkout with gating checks scoped strictly to
      V815-created/changed code plus direct importers, zero wall-clock assertions, and older consumer shards moved to a time-limited
      non-blocking health_run.
    retire_if_same_verdict: true
  - experiment_id: exp9605-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9605-contract never launched across all 3 attempts because
      HEAD remained at 84522c99f7 and the five uncommitted V811-V812 test files (including untracked 75.8 KB test_v812_contract_9591.py)
      still exceeded the conductor's 1200s sequential (-n 0) smart-subset pre-test cap; zero v813 files were written. V814
      preserves V813 byte-for-byte (design sha256:a8e78f546cbc29ade74e4eda516ea7b758148a75a17ccf8bfc47f6ef6ee6859e, queue
      sha256:008d1b9ee8816440ad44d27eb1786a13ef725e2b0b7822e07b9a1a76802562ed), requires committing those five uncommitted
      V811-V812 test files before activation, reuses on-disk v812_contract.py directly as lean <200-line v814_contract thin
      wrappers (50 balanced consumer shards, max_workers=12, non-owning --no-cov), isolates V812-V813, and keeps test_v814_contract_9619.py
      strictly <180s sequential (-n 0) with 100.0 percent owned statement coverage.
    retire_if_same_verdict: true
  - experiment_id: exp9591-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: 'In V812 (results/operational_retro_2026_11_812.json, sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53,
      experiments_completed=0), Exp9591 Attempt 1 wrote all five V812 contract/evidence/test files (py_compile clean) before
      hitting the 4802s hard wall-clock cap without writing results/experiment_9591_v812_contract.json; Attempts 2-3 then
      hit the conductor''s 1200s sequential (-n 0) smart-subset pre-test timeout because the four uncommitted V811 test files
      (721.74s in Exp9590) plus the untracked 75.8 KB test_v812_contract_9591.py exceeded 1200s together. Exp9605 closes both
      bottlenecks: (1) flags the operator/conductor pre-activation checkpoint commit so uncommitted V811/V812 tests clear
      git status before V813 starts; (2) implements python/carnot/reporting/v813_contract.py and v813_contract_evidence.py
      as lean <200-line thin wrappers reusing v812_contract.py''s max_workers=12 LPT pool, non-owning --no-cov parallel_no_trace
      lane, and split v805-v807/v811 halves while adding split v812_contract_a/b (50 balanced consumer shards = 38 parallel
      reporting + 12 serial no-trace Victris); and (3) keeps tests/python/test_v813_contract_9605.py strictly <180s sequential
      (-n 0) via module-scoped memoized fixtures while keeping 100.0 percent owned statement coverage with zero exclusions.'
    retire_if_same_verdict: true
  - experiment_id: exp9577-contract
    verdict: complete_disqualified_v811_contract
    addressed_by: 'In V811, Exp9577 (results/experiment_9577_v811_contract.json, sha256:c959932bdaa7ad8db71f9339327ab3f0b92231645c61b7b762c172c4d10a5486,
      5,093,970 bytes) passed all 30/30 parallel reporting shards, all 3,203 gate checks (0 failed), and the <10 MB compact
      sidecar cap. It disqualified solely on two wall-clock bottlenecks: (1) unsplit owned_tests hit the 1800s per-shard cap
      (1800.04s, exit=-9) under coverage tracing and 8-worker contention; (2) total CPU-seconds across 41 shards reached 20,314s
      (+1800s owned_tests), exhausting the 4800s deadline during direct_consumers_v808_victris (deadline=26.4s) and killing
      v809_victris, v810_victris, ruff, mypy, and spec_coverage. Exp9591 closes both bottlenecks without weakening any assertion:
      it splits owned_tests into balanced owned_tests_a + owned_tests_b, splits unsplit >1000s historical shards (v805_contract
      12+12, v806_contract 14+14, v807_contract 15+15) plus v811_contract (17+17) for 48 consumer shards (36 LPT parallel
      reporting + 12 serial no-trace Victris), restricts coverage run tracing to the four owning shards (owned_tests_a, owned_tests_b,
      direct_consumers_core, direct_consumers_v783) while running the other 34 historical reporting shards in parallel_no_trace
      (--no-cov + unset COVERAGE_*), and raises ThreadPoolExecutor(max_workers=12) on the 24-thread / 125 GiB host.'
    retire_if_same_verdict: true
  - experiment_id: exp9535-contract
    verdict: complete_disqualified_v808_contract
    addressed_by: 'In V808, Exp9535 (results/experiment_9535_v808_contract.json, sha256:f08126f1b6b0f7b00036537fa33a5373d955b9c22d0f0bf07cdd91dc97584994,
      4,582,579 bytes) passed ALL 29 of 29 consumer shards (21 parallel_coverage reporting shards + 8 serial_no_trace Victris
      shards), all 2,555 gate checks, and the <10 MB compact sidecar cap. It disqualified solely because Attempt 1 missed
      3 lines [13, 17, 19] (99.67 percent) in scripts/experiments/experiment_9535_v808_contract.py before Attempt 2 fixed
      child() (11/11 statements covered in inv2) and timed out under chronological tail-straggler scheduling (owned_tests
      1585.9s, v807_contract 1042s, v806_contract 903s, v805_contract 901s). Exp9549 splits test_v808_contract_9535.py into
      two disjoint 15-node shards (33 shards total: 24 parallel reporting + 9 serial no-trace Victris), sorts parallel_commands
      LPT-first inside max_workers=8, and enforces a <15s pre-flight 100 percent CLI coverage gate before launching the 33-shard
      qualification run.'
    retire_if_same_verdict: true
  - experiment_id: exp9521-contract
    verdict: complete_disqualified_v807_contract
    addressed_by: In V807, Exp9521 (results/experiment_9521_v807_contract.json, sha256:d13cd7dc2c3c6c68c51319e29a27cb03f0452eacb761a7dbc5b2867845a44431)
      passed 22 of 23 consumer shards (including all 4 serial_no_trace Victris shards v791_victris/v792_victris/v805_victris/v806_victris,
      100 percent owned statement coverage, and exact 14-task parity). It disqualified solely on direct_consumers_v790 (test_victris_ensemble_selfplay_9286.py:269,
      691.1s) because three legacy Victris test files (test_victris_energy_bot_9258.py in v788_contract_b, test_victris_epo_trainer_9272.py
      in v789, and test_victris_ensemble_selfplay_9286.py in v790) remained bundled inside parallel_coverage shards under
      8-worker contention and coverage run tracing. Exp9535 extracts all three legacy Victris test files into dedicated serial_no_trace
      shards alongside v791/v792/v805/v806/v807 (21 parallel_coverage reporting shards + 8 serial_no_trace Victris shards
      = 29 consumer shards), adds a permanent regression check forbidding any Victris test in parallel_coverage, offloads
      bulky tables to hashed sidecars so primary JSONs stay strictly under 10 MB, and qualifies contract_ready_score=1 and
      replay_authority_ready_score=1.
    retire_if_same_verdict: true
  - experiment_id: exp9507-contract
    verdict: complete_disqualified_v806_contract
    addressed_by: In V806, Exp9507 (sha256:13b38012072031fb08a82b59f27edda10d71773cd3a50767d4dba3edf0af3a86) completely fixed
      the _YAML_CACHE memory-leak and mutation regression, passing 18 of 20 consumer shards (all 8 formerly leaking historical
      shards plus v805_contract and v805_capstone), 100 percent owned statement coverage, and exact 14-task parity. It disqualified
      solely on direct_consumers_v791_victris (test_victris_conformal_belief_9300.py:313, 26.4s) and direct_consumers_v805_victris
      (test_victris_cfr_opponent_search_9496.py:409, 40.2s) because v806_contract.py dispatched Victris latency-sensitive
      shards inside ThreadPoolExecutor(max_workers=8) wrapped in coverage run tracing even though Victris imports zero owned
      reporting files, causing occasional ticks to exceed 5.0ms under 8-worker L3/SMT contention + trace overhead. Exp9521
      runs the 4 Victris consumer shards serially (concurrency=1) after the 8-worker reporting pool drains and without coverage
      tracing overhead, while preserving every Victris assertion and 100 percent owned reporting coverage across the 19 reporting
      shards + owned_tests.
    retire_if_same_verdict: true
  - experiment_id: exp9493-contract
    verdict: complete_disqualified_v805_contract
    addressed_by: 'In V805, the 11-milestone pre-test timeout wall cleared (116 passed in 244.24s) and Exp9493 (sha256:da93b8990b9e8338b3f02e95bfd1c6f2e79d780cf25b19216dbc9059742f91ab)
      passed 9 of 17 consumer shards, 100 percent owned coverage, and exact 14-task parity, failing solely on 8 historical
      consumer shards (v788_contract_a, v788_contract_b, v788_capstone, v789, v790, v791_contract, v792_contract, v793_contract)
      due to two exact defects in python/carnot/reporting/historical_contract_inputs.py from commit 5a0cda32f1: (1) _cached_safe_load
      lowered _YAML_CACHE from 1_000_000 bytes to 100_000 bytes/str without an LRU size bound or defensive copy, triggering
      Memory leak: +541..+957MB teardown errors under pytest_memory_watchdog.py on all 8 shards, and (2) test_v788_contract_9255.py:651
      failed assert e.authority(root)[''ready''] in v788_contract_b from mutable cached YAML/root-state leakage. Exp9507 repairs
      both defects without weakening the 500 MB watchdog or any assertion, isolates V805 byte-for-byte, and qualifies all
      20 bounded consumer shards cleanly.'
    retire_if_same_verdict: true
  - experiment_id: exp9479-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V804, exp9479-contract never executed (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9479 could
      launch. V805 preserves V804 byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e,
      design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c), flags the operator pre-test checkpoint
      prerequisite before activation, isolates V793-V804 with read-only root memoization in Exp9493, closes the 4 Exp9326
      residuals in Exp9494, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy Control ICML 2026 Spotlight
      reference-policy likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame refinement, 2605.27482
      E2-LoRA ICML 2026 principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding payoff-guided verification
      allocation, 2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann Attention Ising-coupling lead,
      2608.27072 Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9465-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V803, exp9465-contract never executed (experiments_completed=0, results/operational_retro_2026_11_803.json
      sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9465 could
      launch. V804 preserves V803 byte-for-byte (queue sha256:445d20a4e770358f7747804ee907c04dbd513d433c6556f7dd59501eeac69646,
      design sha256:996f4b71cf1eb619800afa09344c773e475945de6889944e47debc25683efd32), flags the operator pre-test checkpoint
      prerequisite before activation, isolates V793-V803 with read-only root memoization in Exp9479, closes the 4 Exp9326
      residuals in Exp9480, and integrates V804 arXiv/conference findings (2611.25981 Safe Subgame Resolving four-term safety
      certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise conformal risk control, CompCRC
      additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence + OpenReview 2026 KAN risk regimes,
      2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507 Specification-Guided Decoding,
      2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty, GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9451-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V802, exp9451-contract never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9437-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V801, exp9437-contract never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9423-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V800, exp9423-contract never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9409-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V799, exp9409-contract never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9395-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V798, exp9395-contract never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9381-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V797, exp9381-contract never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9367-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V796, exp9367-contract never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9353-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V795, exp9353-contract never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9339-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V794, exp9339-contract never executed (experiments_completed=0) because the 39-file uncommitted sequential
      (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added test_v793_validation_remediation_9326.py,
      and generation 793 was not yet isolated in historical_contract_inputs.py. V795 preserves V794 bytes, isolates generation
      793 plus read-only root memoization in Exp9353, closes the 4 Exp9326 residuals in Exp9354, and integrates V795 arXiv
      findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404, 2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9311-contract
    verdict: complete_blocked_v792_contract
    addressed_by: Exp9311 passed replay_authority_ready_score=1 across all 14 consumer shards, source_ready_score=1, static_methods_ready_score=1,
      online_methods_ready_score=1, and required_checks_passed=True. It blocked solely because V792 shipped 4 YAML tasks against
      a stale V790 design document. V793 programmatically writes both matching 14-task files together (exp9325-exp9338) with
      verified object/table/brace parity, isolates V792, raises v788_contract_b deadline to 1800s, and adds v792 shards (16
      total).
    retire_if_same_verdict: true
  - experiment_id: exp9297-contract
    verdict: complete_blocked_v791_contract
    addressed_by: Exp9297 failed for two exact reasons — V791 shipped only 9 YAML tasks against a stale V790 design doc, and
      direct_consumers_v788_contract timed out at 1200.06s (28 of 29 tests passed). V792 writes both matching 14-task files
      together and splits direct_consumers_v788_contract into two disjoint fast node-list shards (part a and part b) while
      isolating V791 into dedicated contract and victris shards (14 fast shards total).
    retire_if_same_verdict: true
  - experiment_id: exp9283-contract
    verdict: complete_disqualified_v790_contract
    addressed_by: Retain prior failure. Exp9283 timed out on direct_consumers_v788; Exp9311 splits v788_contract into two
      fast disjoint shards and isolates V780-V791 historical roots.
    retire_if_same_verdict: true
  - experiment_id: exp9241-contract
    verdict: complete_blocked_v787_contract
    addressed_by: Retain prior failure. Exp9311 keeps compact hashed sidecars (<10 MB primary), exact owned_changed_paths
      parity, and 14 balanced consumer shards.
    retire_if_same_verdict: true
  - experiment_id: exp9227-contract
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Commit 5930e6195a cleared smart pre-test skips and V792 embeds all 14 tasks verbatim.
    retire_if_same_verdict: true
  - experiment_id: exp9222-contract
    verdict: complete_blocked_v785_contract
    addressed_by: Retain prior failure. V792 mechanically verifies exact 14-task object and table parity across both contract
      files.
    retire_if_same_verdict: true
  - experiment_id: exp9208-contract
    verdict: complete_disqualified_v784_contract
    addressed_by: Retain prior failure. Exp9311 splits v788_contract into two disjoint shards and isolates V780-V791 historical
      roots.
    retire_if_same_verdict: true
  - experiment_id: exp9194-contract
    verdict: complete_disqualified_v783_contract
    addressed_by: Retain prior failure. Protocol-owner cold replay and isolated roots hold across V780-V791.
    retire_if_same_verdict: true
  - experiment_id: exp7329-contract
    verdict: complete_disqualified_v644_contract_mismatched_or_invalid
    addressed_by: Retain prior failure. V792 verifies all 14 ordered task objects across research-roadmap-vNEXT.md and research-roadmap.yaml.
    retire_if_same_verdict: true
  - experiment_id: exp7421-contract-ingestion
    verdict: complete_disqualified_stale_markdown_contract_with_method_ingestion
    addressed_by: Retain prior failure. V792 preserves V791 queue bytes and embeds research-roadmap-next.yaml verbatim inside
      research-roadmap-vNEXT.md.
    retire_if_same_verdict: true
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nIn V823 (2026.12.823), results/operational_retro_2026_12_823.json\
    \ (sha256:f6a70b5366fe1594f33d3e71169f3574f135be2c95252888172fa806e0a6fa8f) recorded 5 executed experiments across 43.8\
    \ minutes with zero adversarial flags:\n- Exp9735 (sha256:b4f15552c6256fd9489b62d34833ea75e2bfd4f2504f30368398dc2e7d3d11bf,\
    \ 775.4s): PASSED (contract_ready_score=1, v822_lineage_retained_score=1, read-only historical_contract_inputs.py, 8/8\
    \ gating checks).\n- Exp9736 (sha256:b02f98fa77201db562d3993d7286561a6265c252045b19b56ef9ac5979102c18, 1067.4s): NULL\
    \ (runtime_determinism_ready_score=0, pad1024_ready_score=0, zero adversarial flags). Forensic inspection of all 5 rungs\
    \ (1,000 live forwards at L_pad=256) proved GPU0 and GPU1 share the exact same ~3.5-5.5 percent sporadic glitch rate (gpu0_fp32_nographs_nb256\
    \ 7/200, gpu0_fp32_blocking_nopinned 5/200 where repeat 0 itself glitched, gpu1_default_nographs_nb256 7/200, gpu1_fp32_nographs_nb256\
    \ 11/200, gpu1_default_blocking_nopinned 8/200; overall clean 962/1000 = 96.2 percent) and share the exact same majority\
    \ SHA256 (6acdeed1... for FP32 cuBLAS; f04a0018... for default). Every sampled glitch onset (45/45) occurred at an odd\
    \ token index (85..137, p < 3e-14), and repeats 67 and 122 on GPU1 produced the exact same glitched tensor (first_pos=115,\
    \ max_err=6.6396, sha256:548de661...), ruling out GPU0 hardware faults and isolating an upstream llama.cpp 0.3.33 qwen35\
    \ CUDA kernel race.\n- Exp9737 (sha256:9330f80f4bb086cea8878f5e25c2c8928ea040bee9b86cd2e657d09087d649e9, 345.0s): PASSED\
    \ (victris_v24_ready_score=1, verdict_class=null offline, 24 generations, max_tick_ms=0.96).\n- Exp9738 (sha256:8f84cb3896381581abdc5ea6795bf91de6e69430dc9244b8e61842957d9b526d,\
    \ 220.2s): NULL (cohort_authority_ready_score=0, question_count=49, rejection_counts: exposure=930, siblings=10, tokens=0).\
    \ Forensic audit proved two exact causes: (1) all 2,515 RAGTruth train source_ids were previously exposed, leaving 450\
    \ ID-disjoint test-split source_ids (150 QA + 150 Data2txt + 150 Summary), so QA-only capped the pool at 150 < 300; and\
    \ (2) 5-word shingles collided with common English phrases (\"what is the difference between\", \"on one side of the\"\
    ), falsely rejecting 93/150 QA items. Direct verification on disk across all 3 RAGTruth test tasks using 12-word prose-body\
    \ shingle exclusion against all 39 exposed files confirms 307 >= 300 clean unexposed source_ids (143 QA, 84 Data2txt,\
    \ 80 Summary, all <=1024 Qwen3.8-27B tokens, 3 good open-weight siblings each, 376/921 = 40.8 percent hallucination rate).\n\
    - Exp9739, Exp9740, Exp9745 gate-blocked on Exp9736/Exp9738; Exp9741-Exp9744 skipped upstream; Exp9746 (sha256:90d68e513d2ebe8907e9132d351de5d23aae36a09c2a1dcd12a78affb0aa0d87,\
    \ 217.9s) PASSED (reconciliation_ready_score=1, verdict_class=positive).\n\nV823 is preserved byte-for-byte in openspec/change-proposals/research-roadmap-v823-preserved-20261203.md\
    \ (sha256:e86cec6c35d80e74e2e27448e708040e41017313c82055072f2aba98374a5ffa) and openspec/change-proposals/research-roadmap-v823-queue-preserved-20261203.yaml\
    \ (sha256:14adb4101a92535ebf322084ff7afcc1b951f4861dc4f99d51f943d5dd7df94b), alongside openspec/change-proposals/v823-contract-inputs.json\
    \ (sha256:0e977a81cd79919e544dd2eab261d5c08ed95fe4070b49ad473583b1f714fa11) and openspec/change-proposals/v823-capstone-inputs.json\
    \ (sha256:a8010a15507cc738ae64de99c8d0f93ed5512af073cb63183bb8fb6cb560d8ac).\nV822 proved on exposed V776 TEST100 that\
    \ pure binary Gibbs raw_energy ([0, 4, 5, 6]) reaches AUROC=0.7204 and Brier=0.2120, beating probability_length (+8.50pp\
    \ AUROC, Brier gain +0.02363, CI95 [+0.00285, +0.04373]) and combined_donor (+12.11pp AUROC, Brier gain +0.02712, CI95\
    \ [+0.00690, +0.04723]), while 57-col adaptive_spline had 43/50 (86 percent) updates rejected by CAL50 in Exp9731.\n\n\
    VALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,\
    \ in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and every other\
    \ *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks include every\
    \ existing test that imports a changed module. If there is nothing to check, or a check did not run, the gate fails.\n\
    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.\
    \ Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every\
    \ failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency,\
    \ test duration, shard duration) is a reported measurement. It is never part of pass or fail, and new tests do not assert\
    \ it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication\
    \ checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports\
    \ a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v823_contract_evidence.py and python/carnot/reporting/v823_contract.py\
    \ (READ-ONLY proven read-only pattern with --diff-filter=a modified_modules() git-diff isolation and monotonic phase_timings_s)\n\
    - openspec/change-proposals/v823-contract-inputs.json\n- python/carnot/reporting/historical_contract_inputs.py (READ-ONLY\
    \ — DO NOT MODIFY THIS FILE!)\n- openspec/change-proposals/research-roadmap-vNEXT.md and research-roadmap.yaml (activated\
    \ V824 queue)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9747: Qualify the 13-task V824 (2026.12.824)\
    \ execution contract, retain passed V815/V819/V822/V823 receipts (including Exp9735/Exp9737/Exp9746 passes plus Exp9736/Exp9738\
    \ forensic null receipts and Exp9733 forensic receipt), isolate V780-V823 data-driven in v824-contract-inputs.json WITHOUT\
    \ modifying historical_contract_inputs.py, and emit explicit monotonic phase_timings_s under gate_policy = current_milestone_only_v1.\
    \ Deliver results/experiment_9747_v824_contract.json.\n1. CRITICAL NON-MUTATION RULE: Do NOT modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any pre-existing shared Python module. Create ONLY new V824-owned files:\n   - python/carnot/reporting/v824_contract_evidence.py\n\
    \   - python/carnot/reporting/v824_contract.py\n   - scripts/experiments/experiment_9747_v824_contract.py\n   - tests/python/test_v824_contract_9747.py\n\
    \   - openspec/change-proposals/v824-contract-inputs.json\n   Define local test fixtures in tests/python/test_v824_contract_9747.py\
    \ so zero older zero-external-importer checks are violated.\n2. Isolate V780-V823 byte-for-byte in openspec/change-proposals/v824-contract-inputs.json,\
    \ read history.CAPSTONES[815] read-only, and authenticate V823 preserved design/queue plus all V823 artifacts (Exp9735-Exp9738,\
    \ Exp9739, Exp9740, Exp9745, Exp9746) and results/operational_retro_2026_12_823.json, alongside V822 Exp9723-Exp9734.\n\
    3. Authenticate exact 13-task V824 parity between openspec/change-proposals/research-roadmap-vNEXT.md and the activated\
    \ V824 YAML (Exp9747-Exp9759), plus immutable upstream authorities (Exp9097, Exp9126, Exp9132, Exp9211/Exp9225/Exp9244,\
    \ Exp9633-Exp9635, Exp9687, V822 Exp9723-Exp9734, and V823 Exp9735-Exp9738/Exp9746).\n4. Record explicit monotonic phase_timings_s\
    \ (authority_inspection_s, gating_checks_s, cold_replay_s, health_run_s, publication_s) and task_classification=synthesis_only.\n\
    5. Enforce gate_policy = current_milestone_only_v1: gate strictly on V824-owned tests + direct importers (0 pre-existing),\
    \ scoped ruff check/format, strict mypy, check_spec_coverage.py, 100.0 percent owned statement coverage (zero exclusions),\
    \ cold replay, and <10 MB primary JSON. Run older historical shards afterward in a 600s non-blocking health_run (affects_gate=false).\n\
    MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit\
    \ a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after every call that can take\
    \ minutes (model load, forward pass, benchmark, or subprocess), and inside any long loop with a 60-second heartbeat so\
    \ every silence gap stays below 600 seconds. Write any file over 200 lines in chunks of at most 200 lines with a progress\
    \ message between tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9747-* and SCENARIO-REPORT-9747-* covering gate_policy = current_milestone_only_v1, read-only historical_contract_inputs.py,\
    \ V823 preservation/retention, and monotonic phase_timings_s.\n3. Verify historical_contract_inputs.py is unmodified.\
    \ Implement the five V824-owned files in <=200-line chunks with zero wall-clock test assertions. Add unit tests verifying\
    \ OWNED excludes historical_contract_inputs.py, modified_modules() isolates later tasks' new files, V780-V823 authenticate\
    \ data-driven, v823_lineage_retained_score and v822_lineage_retained_score authenticate V823/V822 receipts, and phase_timings_s\
    \ is non-negative and monotonic.\n4. Run all gating checks first (owned pytest with 100.0 percent statement coverage,\
    \ zero pre-existing importers check, ruff check/format, strict mypy, spec coverage, cold replay).\n5. Run the 600s time-limited\
    \ non-blocking health_run over older historical/consumer shards and record exact ran/passed/failed/timeouts lists and\
    \ elapsed seconds in health_run.\n6. Offload bulky tables to hashed sidecars so results/experiment_9747_v824_contract.json\
    \ stays < 10,485,760 bytes. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict, publish\
    \ atomically, and reconcile openspec/, _bmad/traceability.md, ops/status.md, and ops/changelog.md.\n\nREQUIRED ARTIFACT\
    \ FIELDS:\n- experiment_id (9747), milestone (2026.12.824), task_id (exp9747-contract), run_date, duration_s, phase_timings_s,\
    \ task_classification (synthesis_only), random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_deterministic_contract_v824),\
    \ inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v824_contract\
    \ or complete_disqualified_v824_contract.\n- verdict_class: positive | disqualified | blocked | null | partial.\n- contract_ready_score:\
    \ integer 0/1.\n- replay_authority_ready_score: integer 0/1.\n- v823_lineage_retained_score: integer 0/1 (1 iff V823 preserved\
    \ design/queue, Exp9735/Exp9737/Exp9746 passes, Exp9736/Exp9738 forensic null receipts, and operational_retro_2026_12_823.json\
    \ authenticate).\n- v822_lineage_retained_score: integer 0/1 (1 iff V822 preserved design/queue and Exp9723-Exp9734 authenticate).\n\
    - source_ready_score: integer 0/1.\n- static_methods_ready_score: integer 0/1.\n- online_methods_ready_score: integer\
    \ 0/1.\n- gating_checks, owned_statement_coverage, rows, per_unit_rows, gate_check_summary, preconditions_checked, sample_size_budget,\
    \ field_principles, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u\
    \ scripts/experiments/experiment_9747_v824_contract.py --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9748-runtime-determinism
  title: 'Exp9748: Qualify bit-exact Qwen3.8-27B L_pad=256 & L_pad=1024 determinism via 3 untested flash_attn=True 200-repeat
    GPU1 rungs + built-in consensus_3of7 bit-exact fallback and isolated CPU alignment'
  phase: 1
  track: inference
  priority: high
  requires_gpu: true
  max_turns: 100
  estimated_wall_time_min: 40
  per_unit_rows: true
  milestone: 2026.12.824
  deliverable: results/experiment_9748_v824_runtime_determinism.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: &id001
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  model: opus
  agent_type: claude
  gated_on:
  - upstream: exp9747-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  - upstream: exp9747-contract
    artifact_field: v823_lineage_retained_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9736-runtime-determinism
    verdict: complete_null_v823_runtime_determinism
    addressed_by: In V823, Exp9736 (sha256:b02f98fa77201db562d3993d7286561a6265c252045b19b56ef9ac5979102c18) proved GPU0 and
      GPU1 share an identical ~3.5-5.5 percent sporadic odd-position glitch rate across all 5 flash_attn=False rungs (962/1000
      clean, identical majority SHA256 on both GPUs, 45/45 onsets at odd token indices 85..137, repeats 67/122 bit-identical
      glitch sha256:548de661...), isolating an upstream llama.cpp 0.3.33 qwen35 CUDA kernel race. Exp9748 tests 3 previously
      untested flash_attn=True 200-repeat rungs on GPU1 using majority-hash reference (fixing repeat-0 glitch bias) and qualifies
      built-in bit-exact consensus_3of7 fallback (3 identical SHA256 forwards, max 7 attempts, P(wrong)<1e-5, 0/100 at L_pad=256
      and 0/30 at L_pad=1024) if all single-pass rungs still glitch.
    retire_if_same_verdict: true
  - experiment_id: exp9733-complete-cost
    verdict: complete_blocked_complete_cost
    addressed_by: In V822, Exp9733 (sha256:d937fb81677e7a613195605d1edaf3ef169def9f4ad10271f5c5a61bffdf089d) exposed a 1.62
      percent (32/1980) single-process sporadic glitch rate on Exp9724's cuda_gpu0_fp32_nographs_nb256 config (undetected
      by a 20-repeat canary where (1-0.0162)^20=72.2%). Exp9736 runs a 5-rung 200-repeat stress canary across GPU0, GPU0+CUDA_LAUNCH_BLOCKING+NO_PINNED,
      GPU1 default_nographs, GPU1 fp32_nographs_nb256, and GPU1+blocking+no-pinned, qualifies both L_pad=256 and L_pad=1024
      on the 0/200 rung, and forbids blocked_* verdicts after live GPU runs.
    retire_if_same_verdict: true
  - experiment_id: exp9712-logit-runtime
    verdict: complete_null_frozen_logit_runtime
    addressed_by: In V821, Exp9712 (results/experiment_9712_v821_logit_runtime.json, sha256:6532f6f4ff196f38c9e101af5f9bf5efb9a2b0566f5869e05e1cc01fd980cfb8,
      610.1s, flagged_adversarial=False) passed 35 of 36 checks, achieving 103/103 bit-exact 0.000000 L_pad=256 GPU0 forwards
      with GGML_CUDA_DISABLE_GRAPHS=1 (20/20 canary repeats, 6/6 pilot, 4/4 boundary, 10/10 pad invariance, 34/34+1/1 prefixes,
      L=1024 VRAM 17312 MB, 3/3 shard budgets) and verified true CPU-only isolation (CUDA_VISIBLE_DEVICES='', backend_counts=[1],
      0 CUDA compute buffers). It failed solely on cpu_reference_rows because L_pad=256 (>128) uses cuBLAS FP16-dequantization
      vs CPU AVX Q4_K x Q8_K (unlike Exp9687 unpadded Unit 0 L=20 and Unit 1 L=77 which ran MMQ), leaving top1=1.0000, mean_abs_delta_nll=0.0174/0.0207,
      nll r=0.999994/0.999344, and entropy r=0.999004/0.999277 while shift-sensitive raw-logit -LSE shifted 1.318 on 7-token
      Unit 0 pos=16 (marginal_energy r=0.957420, spill r=0.974566) and 1.841 on 43-token Unit 1 pos=50 (r=0.989520/0.989953).
      Exp9724 tests 4 compiled L_pad=256 CUDA env configs against isolated CPU on Units 0-1, expands isolated CPU alignment
      to ALL 6 pilot units (N=449 answer tokens, L=20..183, where L_pad=256 vs unpadded Exp9687 already hits pooled marginal_energy
      r=0.9985 and spill r=0.9982), keeps every GPU determinism and per-unit probability-parity gate strictly unchanged, and
      enforces pooled energy r>=0.985 + Exp9126 7-feature MAE bounds.
    retire_if_same_verdict: true
  - experiment_id: exp9700-logit-runtime
    verdict: complete_null_frozen_logit_runtime
    addressed_by: 'In V820, Exp9700 (results/experiment_9700_v820_logit_runtime.json, sha256:a22e19455289542761597168d61419b27ea6c64608bd021c2561143b7c7a403d,
      550.9s, 84 GPU0 forwards, flagged_adversarial=False) passed 32/34 gates including 10/10 bit-exact pad-token invariance,
      5/6 pilot rows, 33/34 padded prefixes, 1024-token VRAM cap (17362 MB, oom_count=0), and 3/3 shard budgets (length_bucket_splits=0).
      Forensic audit proved two exact defects: (1) omitting GGML_CUDA_DISABLE_GRAPHS=1 and GGML_CUDA_DISABLE_FUSION=1 caused
      3/83 (3.6 percent) sporadic mid-sequence onset glitches (forward-46 pos>=113, forward-54 boundary-127 repeat pos>=79,
      forward-76 boundary-129 cross pos>=129) while every other forward of those units matched baseline bit-exact 0.00000;
      and (2) cpu_reference ran n_gpu_layers=0 with CUDA_VISIBLE_DEVICES=0 still set, reserving CUDA0 compute buffer (1247.15
      MiB). Exp9712 fixes both via a 5-rung 20-repeat boundary-127 determinism stress canary (GGML_CUDA_DISABLE_GRAPHS=1,
      +GGML_CUDA_DISABLE_FUSION=1, +n_batch=256, +GGML_CUDA_NO_PINNED=1, +GPU1 isolation fallback) plus a truly isolated CUDA_VISIBLE_DEVICES=''''
      CPU-only reference subprocess.'
    retire_if_same_verdict: true
  - experiment_id: exp9689-logit-runtime
    verdict: complete_null_frozen_logit_runtime
    addressed_by: In V819, Exp9689 (results/experiment_9689_v819_logit_runtime.json, sha256:931cbe4f675bb4ef7dd60fee9be1fd32d8b172086b1ab1bd3b3b5f53015f386e,
      491.8s, 107 live GPU0 forwards, flagged_adversarial=False) passed 28/30 gates including 34/34 bit-exact same-length
      causal rows (0.00000), 6/6 same-prompt and 6/6 cross-prompt isolation (0.00000), 1024-token VRAM envelope (17364 MB
      peak, 7.11 GiB free, oom_count=0), and all 3 shard budgets. It failed solely on unpadded cross-bucket rows (k=64 on
      truthfulqa_s00573__gemma-2-9b with 5 answer tokens yielding 4/5=0.80 top1, plus boundary-127/128/129) because variable
      batch lengths cross ggml_cuda_should_use_mmq GEMM buckets. Exp9689 lengths.json also proved all 900 answers have total_tokens
      in [20, 183] (split 422/259/219 across three GEMM buckets). Exp9700 right-pads every sequence (<=256 tokens) to fixed
      length L_pad=256 using deterministic pad_id=model.token_eos() and slices logits[:len(tokens)], eliminating the 422/259/219
      length-bucket confound and making all prefix cutoffs bit-exact 0.00000 while verifying pad-token invariance, single-pass
      CPU alignment, and the 1024-token VRAM envelope.
    retire_if_same_verdict: true
  - experiment_id: exp9676-logit-runtime
    verdict: blocked_gate_check_failed
    addressed_by: In V818, Exp9676 (results/experiment_9676_logit_runtime.json, sha256:9159375f917fc9b5fa8c2e6a638e674596975cb870431c75a6ada4b242788525)
      blocked at conductor_pre_gate because Exp9674 returned diagnosis_ready_score=0 on cross-bucket raw_parity. In V819,
      Exp9687 separates same-length causal prefix invariance (bit-exact raw_parity=True) from cross-bucket metric invariance
      (top1>=0.95, mean_dNLL<=0.05, r>=0.99) and tests real compiled libggml-cuda.so runtime flags, and Exp9689 explicitly
      consumes mode=='single_pass_unchunked_n1024' (fixing V818 Exp9676's stale legacy mode strings).
    retire_if_same_verdict: true
  - experiment_id: exp9663-logit-runtime
    verdict: blocked_gate_check_failed
    addressed_by: In V817, Exp9663 (results/experiment_9663_logit_runtime.json, sha256:e0748ae21d89564c147ed30bb98a66dc6cd3725d75c7f0c73f5207576e37ca4d)
      was pre-gate blocked solely because Exp9661 returned diagnosis_ready_score=0 due to multi-call chunk boundaries and
      the triangle-inequality CPU(c=1) vs CPU(c=128) gate bug. In V818, Exp9674 qualifies single-pass unchunked n_batch=1024,
      n_ubatch=1024 (zero chunk boundaries for all <=1024-token panel texts) against single-pass CPU(c=1024), unblocking Exp9676.
    retire_if_same_verdict: true
  - experiment_id: exp9650-logit-runtime
    verdict: blocked_gate_check_failed
    addressed_by: In V816, this task was pre-emptively gate-blocked solely because Exp9647 (sha256:b9f9760478c51e0b663245accaa88c15311ba0168c96b6d49f48023b9ec7ee79)
      modified historical_contract_inputs.py and timed out on direct_importers (1800.08s, contract_ready_score=0), cascade-blocking
      Exp9648-Exp9658. In V817, Exp9660 keeps historical_contract_inputs.py read-only (mirroring V815 Exp9633's 26.7s pass),
      unlocking Exp9661 qwen35 chunk-parity diagnosis and downstream frozen Qwen3.8-27B collection and evaluation.
    retire_if_same_verdict: true
  - experiment_id: exp9637-logit-runtime
    verdict: complete_measured_frozen_logit_runtime_blocked
    addressed_by: In V815, Exp9637 (sha256:3aa1a1909f953d47c490f8c029268a46071df98ff21484774282e9749679f8c8) loaded unsloth/Qwen3.8-27B-GGUF
      Q4_K_M onto GPU0 and passed bit-exact context_reset and all 3 shard budgets, failing solely on qwen35 serial-vs-chunk128
      raw-logit parity (max_abs_error 0.7608..6.5525). In V816, Exp9648 isolates the exact hybrid Gated DeltaNet memory-clear
      / CUDA-graph / flash_attn / GEMV-vs-GEMM cause against a CPU reference anchor, and Exp9650 qualifies Exp9648's verified
      recommended_runtime_config with cross-prompt isolation.
    retire_if_same_verdict: true
  - experiment_id: exp9623-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V814, exp9623-logit-runtime cascade-skipped behind Exp9619's pre-unblock .git/index.lock pre-test timeout.
      In V815, the stale lock is cleared and Phase 1 (Exp9633-Exp9635) runs natively under VALIDATION GATE POLICY (current_milestone_only_v1),
      unblocking Phase 2-4 execution cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9609-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9609-logit-runtime cascade-skipped after ungated exp9605-contract
      retired on 3x 1200s sequential (-n 0) smart-subset pre-test timeouts caused by uncommitted V811-V812 test files. V814
      unblocks exp9619-contract via pre-activation checkpoint commit, lean <200-line v812_contract thin wrappers, and <180s
      owned tests so all downstream V814 gates evaluate against fresh V814 artifacts.
    retire_if_same_verdict: true
  - experiment_id: exp9595-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9595-logit-runtime cascade-skipped after exp9591-contract and exp9593-forward-qualification retired. V813 unblocks
      Phase 1 via thin-wrapper v812_contract reuse, pre-activation checkpoint hygiene, and <180s owned tests before qualifying
      frozen unsloth/Qwen3.8-27B-GGUF forwards in Exp9609.
    retire_if_same_verdict: true
  - experiment_id: exp9581-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V811, Exp9581 cascade-skipped behind Exp9579 after Exp9577 timed out on unsplit owned_tests and 8-worker
      coverage-traced reporting shards. V812 unblocks Phase 1 via Exp9591-Exp9593 (split owned/contract shards, non-owning
      --no-cov, max_workers=12).
    retire_if_same_verdict: true
  - experiment_id: exp9567-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V810, exp9567-logit-runtime cascade-skipped because exp9565-forward-qualification pre-gate blocked on
      exp9564-union-remediation (sha256:626bd1eb597a0d8d931c7eeb157092c09fe8cb84cd1a6a05a3aedaaa4b2d18e4). Exp9578 closes
      all three Exp9564 scheduling/budget residuals and Exp9579 qualifies the three-lane clean-env union to unblock Exp9581.
    retire_if_same_verdict: true
  - experiment_id: exp9553-logit-runtime
    verdict: blocked_gate_check_failed
    addressed_by: In V809, exp9553-logit-runtime was refused at conductor pre-gate solely because exp9551-forward-qualification
      returned forward_validation_ready_score=0 due to four mechanical union defects. In V810, Exp9564 closes all four Exp9551
      defects and Exp9565 runs the unified 8-worker LPT union to qualify forward_validation_ready_score=1 before Exp9567 launches.
    retire_if_same_verdict: true
  - experiment_id: exp9539-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V808, exp9539-logit-runtime cascade-skipped solely because exp9535-contract disqualified on 3 uncovered
      Attempt-1 CLI lines and Attempt-2 tail-straggler timeout despite passing 29/29 shards. Exp9549 enforces a <15s pre-flight
      100% CLI coverage gate, splits v808_contract into two 15-node shards, and schedules parallel shards LPT-first to unblock
      exp9553-logit-runtime.
    retire_if_same_verdict: true
  - experiment_id: exp9525-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V807, exp9525-logit-runtime cascade-skipped solely because exp9521-contract disqualified on direct_consumers_v790
      (test_victris_ensemble_selfplay_9286.py:269 still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris
      files (9258, 9272, 9286) into serial_no_trace (29 shards total), unblocking Exp9536-Exp9537 and the Phase 2-4 human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9511-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V806, exp9511-logit-runtime cascade-skipped after exp9507-contract disqualified solely on 2 Victris shards
      run under 8-worker contention + coverage tracing. Exp9521 runs the 4 Victris shards serially without coverage tracing
      so all 23 consumer shards pass and unblock Phase 2-4.
    retire_if_same_verdict: true
  - experiment_id: exp9497-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V805, exp9497-logit-runtime skipped on retired upstream after Exp9493 disqualified on the _YAML_CACHE
      memory-leak (+541..+957MB) and mutable-cache bug across 8 historical consumer shards and Exp9494 was refused at pre-gate.
      In V806, Exp9507 repairs both defects first, unblocking Exp9508, Exp9509, and the complete frozen Qwen3.8-27B human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9483-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V804, exp9483-logit-runtime pre-emptively gate-skipped (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) after ungated upstream Exp9479 hit the 1200s
      sequential (-n 0) smart-subset pre-test cap (36 uncommitted V789-V793 test files from HEAD ca5b54da3a). V805 preserves
      V804 byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, lands read-only root memoization in Exp9493,
      closes the 4 Exp9326 residuals in Exp9494, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy
      Control ICML 2026 Spotlight reference-policy likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame
      refinement, 2605.27482 E2-LoRA ICML 2026 principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding
      payoff-guided verification allocation, 2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann
      Attention Ising-coupling lead, 2608.27072 Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and
      ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9469-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V803, exp9469-logit-runtime was pre-emptively skipped (blocked_upstream_retired, experiments_completed=0,
      results/operational_retro_2026_11_803.json sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc)
      because upstream Exp9465 never executed behind the 1200s uncommitted smart-subset pre-test wall (HEAD ca5b54da3a). V804
      preserves V803 byte-for-byte, flags operator pre-test checkpoint relief before activation, isolates V793-V803 with read-only
      root memoization in Exp9479, closes the 4 Exp9326 residuals in Exp9480, and integrates V804 findings (2611.25981 Safe
      Subgame Resolving four-term safety certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise
      conformal risk control, CompCRC additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence
      + OpenReview 2026 KAN risk regimes, 2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507
      Specification-Guided Decoding, 2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty,
      GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9455-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V802, exp9455-logit-runtime never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9441-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V801, exp9441-logit-runtime never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9427-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V800, exp9427-logit-runtime never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9413-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V799, exp9413-logit-runtime never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9399-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V798, exp9399-logit-runtime never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9385-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V797, exp9385-logit-runtime never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9371-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V796, exp9371-logit-runtime never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9357-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V795, exp9357-logit-runtime never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9343-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V794, exp9343-logit-runtime never executed (experiments_completed=0) because the 39-file uncommitted
      sequential (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added
      test_v793_validation_remediation_9326.py, and generation 793 was not yet isolated in historical_contract_inputs.py.
      V795 preserves V794 bytes, isolates generation 793 plus read-only root memoization in Exp9353, closes the 4 Exp9326
      residuals in Exp9354, and integrates V795 arXiv findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404,
      2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9329-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: exp9329-logit-runtime pre-emptively gate-blocked in V793 solely because Exp9326 disqualified on 4 residual
      mechanical defects (after passing 12/13 Exp9271 shards). V794 Exp9340 closes all 4 residuals and unblocks Exp9341 ->
      exp9343-logit-runtime.
    retire_if_same_verdict: true
  - experiment_id: exp9301-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: Exp9301 skipped in V791 after Exp9297 blocked on planner mismatch and v788 timeout; V792 Exp9311 passed
      replay_authority_ready_score=1 (14/14 shards) and V793 fixes contract parity in Exp9325 so Exp9326-Exp9327 unblock Exp9329.
    retire_if_same_verdict: true
  - experiment_id: exp9287-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9287 skipped in V790 on v788 timeout, now eliminated by Exp9311 split shards.
    retire_if_same_verdict: true
  - experiment_id: exp9273-logit-runtime
    verdict: blocked_gate_check_failed
    addressed_by: Exp9273 skipped in V789 because Exp9271 emitted forward_validation_ready_score=0 due to five mechanical
      shard defects. Exp9284 fixes and verifies all five defects so Exp9285 qualifies forward_validation_ready_score=1 and
      unblocks Exp9287.
    retire_if_same_verdict: true
  - experiment_id: exp9259-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9259 skipped in V788.
    retire_if_same_verdict: true
  - experiment_id: exp9245-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9245 skipped in V787.
    retire_if_same_verdict: true
  - experiment_id: exp9231-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9231 skipped in V786.
    retire_if_same_verdict: true
  - experiment_id: exp9226-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9226 skipped in V785.
    retire_if_same_verdict: true
  - experiment_id: exp9212-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9212 skipped in V784.
    retire_if_same_verdict: true
  - experiment_id: exp9198-logit-runtime
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9283-Exp9285 resolve contract, five measured shard defects, and complete validation
      before Exp9287 loads Qwen3.8-27B.
    retire_if_same_verdict: true
  - experiment_id: exp9183-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9287 gates on Exp9285 forward_validation_ready_score==1 and Exp9283 static_methods_ready_score==1.
    retire_if_same_verdict: true
  - experiment_id: exp9169-logit-runtime
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9287 runs only after the complete validation chain passes.
    retire_if_same_verdict: true
  - experiment_id: exp9155-logit-runtime
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9287 budgets three 100-qid/300-answer shards from measured per-token forward clocks.
    retire_if_same_verdict: true
  - experiment_id: exp9142-logit-runtime
    verdict: blocked_gate_check_failed
    addressed_by: Retain prior failure. Exp9285 uses measured single-pass qualification.
    retire_if_same_verdict: true
  - experiment_id: exp9127-logit-runtime
    verdict: blocked_gate_check_failed
    addressed_by: Retain prior failure. Exp9287 uses teacher-forced serial and chunk128 forwards with operation-accurate model_load_no_generation
      receipts.
    retire_if_same_verdict: true
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nIn V823 (2026.12.823), results/operational_retro_2026_12_823.json\
    \ (sha256:f6a70b5366fe1594f33d3e71169f3574f135be2c95252888172fa806e0a6fa8f) recorded 5 executed experiments across 43.8\
    \ minutes with zero adversarial flags:\n- Exp9735 (sha256:b4f15552c6256fd9489b62d34833ea75e2bfd4f2504f30368398dc2e7d3d11bf,\
    \ 775.4s): PASSED (contract_ready_score=1, v822_lineage_retained_score=1, read-only historical_contract_inputs.py, 8/8\
    \ gating checks).\n- Exp9736 (sha256:b02f98fa77201db562d3993d7286561a6265c252045b19b56ef9ac5979102c18, 1067.4s): NULL\
    \ (runtime_determinism_ready_score=0, pad1024_ready_score=0, zero adversarial flags). Forensic inspection of all 5 rungs\
    \ (1,000 live forwards at L_pad=256) proved GPU0 and GPU1 share the exact same ~3.5-5.5 percent sporadic glitch rate (gpu0_fp32_nographs_nb256\
    \ 7/200, gpu0_fp32_blocking_nopinned 5/200 where repeat 0 itself glitched, gpu1_default_nographs_nb256 7/200, gpu1_fp32_nographs_nb256\
    \ 11/200, gpu1_default_blocking_nopinned 8/200; overall clean 962/1000 = 96.2 percent) and share the exact same majority\
    \ SHA256 (6acdeed1... for FP32 cuBLAS; f04a0018... for default). Every sampled glitch onset (45/45) occurred at an odd\
    \ token index (85..137, p < 3e-14), and repeats 67 and 122 on GPU1 produced the exact same glitched tensor (first_pos=115,\
    \ max_err=6.6396, sha256:548de661...), ruling out GPU0 hardware faults and isolating an upstream llama.cpp 0.3.33 qwen35\
    \ CUDA kernel race.\n- Exp9737 (sha256:9330f80f4bb086cea8878f5e25c2c8928ea040bee9b86cd2e657d09087d649e9, 345.0s): PASSED\
    \ (victris_v24_ready_score=1, verdict_class=null offline, 24 generations, max_tick_ms=0.96).\n- Exp9738 (sha256:8f84cb3896381581abdc5ea6795bf91de6e69430dc9244b8e61842957d9b526d,\
    \ 220.2s): NULL (cohort_authority_ready_score=0, question_count=49, rejection_counts: exposure=930, siblings=10, tokens=0).\
    \ Forensic audit proved two exact causes: (1) all 2,515 RAGTruth train source_ids were previously exposed, leaving 450\
    \ ID-disjoint test-split source_ids (150 QA + 150 Data2txt + 150 Summary), so QA-only capped the pool at 150 < 300; and\
    \ (2) 5-word shingles collided with common English phrases (\"what is the difference between\", \"on one side of the\"\
    ), falsely rejecting 93/150 QA items. Direct verification on disk across all 3 RAGTruth test tasks using 12-word prose-body\
    \ shingle exclusion against all 39 exposed files confirms 307 >= 300 clean unexposed source_ids (143 QA, 84 Data2txt,\
    \ 80 Summary, all <=1024 Qwen3.8-27B tokens, 3 good open-weight siblings each, 376/921 = 40.8 percent hallucination rate).\n\
    - Exp9739, Exp9740, Exp9745 gate-blocked on Exp9736/Exp9738; Exp9741-Exp9744 skipped upstream; Exp9746 (sha256:90d68e513d2ebe8907e9132d351de5d23aae36a09c2a1dcd12a78affb0aa0d87,\
    \ 217.9s) PASSED (reconciliation_ready_score=1, verdict_class=positive).\n\nV823 is preserved byte-for-byte in openspec/change-proposals/research-roadmap-v823-preserved-20261203.md\
    \ (sha256:e86cec6c35d80e74e2e27448e708040e41017313c82055072f2aba98374a5ffa) and openspec/change-proposals/research-roadmap-v823-queue-preserved-20261203.yaml\
    \ (sha256:14adb4101a92535ebf322084ff7afcc1b951f4861dc4f99d51f943d5dd7df94b), alongside openspec/change-proposals/v823-contract-inputs.json\
    \ (sha256:0e977a81cd79919e544dd2eab261d5c08ed95fe4070b49ad473583b1f714fa11) and openspec/change-proposals/v823-capstone-inputs.json\
    \ (sha256:a8010a15507cc738ae64de99c8d0f93ed5512af073cb63183bb8fb6cb560d8ac).\nV822 proved on exposed V776 TEST100 that\
    \ pure binary Gibbs raw_energy ([0, 4, 5, 6]) reaches AUROC=0.7204 and Brier=0.2120, beating probability_length (+8.50pp\
    \ AUROC, Brier gain +0.02363, CI95 [+0.00285, +0.04373]) and combined_donor (+12.11pp AUROC, Brier gain +0.02712, CI95\
    \ [+0.00690, +0.04723]), while 57-col adaptive_spline had 43/50 (86 percent) updates rejected by CAL50 in Exp9731.\n\n\
    WHY V824 CLOSES EXP9736 PERMANENTLY:\nExp9736 proved both RTX 3090 GPUs (GPU0 and GPU1) fail at nearly identical ~3.5-5.5\
    \ percent rates on all 5 flash_attn=False configs while sharing the exact same bit-exact majority SHA256 (962/1000 clean;\
    \ 45/45 glitch onsets at odd token indices 85..137; repeats 67 and 122 on GPU1 produced the exact same glitched tensor\
    \ sha256:548de661...). This proves an upstream llama.cpp 0.3.33 qwen35 CUDA kernel race, NOT GPU0 hardware failure.\n\
    Exp9748 tests two clean layers in order:\n- Stage A: Three previously untested single-pass flash_attn=True configs on\
    \ GPU1 (200 repeats each at L_pad=256). If any single-pass config hits 0/200 glitches and aligns to isolated CPU, lock\
    \ in single_pass (1.0x speed).\n- Stage B (built-in deterministic fallback if all 3 single-pass configs still glitch):\
    \ Bit-Exact 3-of-N Consensus (consensus_3of7: clear context/memory between passes, repeat forward passes until 3 passes\
    \ produce the EXACT same SHA256 logit vector, max 7 attempts; fail if no 3-match). Because single-pass clean rate is ~96.2\
    \ percent and max single-glitch recurrence is <=0.01, P(wrong 3-match) < 1e-5 per call and expected passes/call is ~3.12.\
    \ Stress-test consensus_3of7 across 100 independent consensus calls at L_pad=256 (requiring 0/100 bit-exact mismatches\
    \ and 3-process bit-exact cross-process parity) while recording exact consensus_telemetry (mean_passes_per_call, max_passes_per_call,\
    \ single_pass_glitch_rate, retry_overhead_ratio).\n- Stage C: Qualify both L_pad=256 (all 6 pilot units N=449 isolated\
    \ CPU alignment + pad invariance + 3-process bit-exact match) and L_pad=1024 (30 independent calls 0/30 mismatches + pad\
    \ invariance + VRAM headroom oom_count=0 + 2-unit isolated CPU alignment) using the winning 0-mismatch mode (single_pass\
    \ or consensus_3of7).\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting\
    \ instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score\
    \ and every other *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks\
    \ include every existing test that imports a changed module. If there is nothing to check, or a check did not run, the\
    \ gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository\
    \ health run. Run it after the gating checks, with a time limit. The artifact field health_run is required: record what\
    \ ran, and every failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock\
    \ timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass or fail, and\
    \ new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts\
    \ and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in\
    \ every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/runtime_determinism_9736.py,\
    \ runtime_determinism_worker_9736.py, runtime_determinism_runner_9736.py (READ-ONLY — do NOT edit or import from tests!)\n\
    - results/experiment_9736_v823_runtime_determinism.json and results/experiment_9724_v822_logit_runtime.json (authenticated\
    \ 6-unit isolated CPU reference)\n- python/carnot/reporting/complete_cost_worker_v822.py (GpuLease + CUDA env handling)\n\
    - openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9748: Qualify bit-exact deterministic frozen unsloth/Qwen3.8-27B-GGUF\
    \ (Q4_K_M, qwen35) runtime at both L_pad=256 and L_pad=1024 by testing 3 untested flash_attn=True 200-repeat single-pass\
    \ rungs on GPU1 and qualifying bit-exact consensus_3of7 fallback if all single-pass rungs still exhibit llama.cpp 0.3.33's\
    \ ~4 percent kernel race. Deliver results/experiment_9748_v824_runtime_determinism.json.\n1. NON-MUTATION RULE: Do NOT\
    \ modify any pre-existing Python file or import older tests. Create ONLY new V824-owned files:\n   - python/carnot/reporting/runtime_determinism_9748.py\n\
    \   - python/carnot/reporting/runtime_determinism_worker_9748.py\n   - python/carnot/reporting/runtime_determinism_runner_9748.py\n\
    \   - scripts/experiments/experiment_9748_v824_runtime_determinism.py\n   - tests/python/test_runtime_determinism_9748.py\n\
    \   Define local test fixtures inside tests/python/test_runtime_determinism_9748.py so zero pre-existing importers exist.\n\
    2. Stage A (single-pass flash_attn=True ablation on GPU1, L_pad=256, 200 repeats each on boundary-127, exclusive GpuLease):\n\
    \   - Rung 1: gpu1_fa_default_nographs_nb256 (CUDA_VISIBLE_DEVICES=1, flash_attn=True, GGML_CUDA_DISABLE_GRAPHS=1, CUBLAS_WORKSPACE_CONFIG=:4096:8,\
    \ n_batch=256, n_ubatch=256)\n   - Rung 2: gpu1_fa_fp32_nographs_nb256 (+ GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1)\n   -\
    \ Rung 3: gpu1_fa_fp32_nographs_nofusion_nb256 (+ GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1, GGML_CUDA_DISABLE_FUSION=1)\n\
    \   Compare each rung against its majority SHA256 hash (NOT blindly repeat 0, fixing Exp9736's repeat-0-glitch artifact!)\
    \ and record exact glitch_count/200, glitch_indices, distinct_hashes, and 2-unit isolated CPU alignment. Stop Stage A\
    \ early and select single_pass if a rung hits 0/200 glitches and passes CPU alignment.\n3. Stage B (if all 3 Stage A rungs\
    \ have glitch_count > 0): Select the highest-CPU-alignment base config (preferring gpu1_fa_default_nographs_nb256 or gpu1_default_nographs_nb256)\
    \ and wrap it in bit-exact consensus_3of7 (repeat forward passes with full context/memory clear until 3 passes emit the\
    \ exact same SHA256 hash, max_attempts=7). Run 100 independent consensus calls on boundary-127 at L_pad=256 requiring\
    \ 0/100 mismatches against the canonical hash, plus 3 fresh independent subprocesses verifying 0.000000 cross-process\
    \ drift. Record full consensus_telemetry (mean_passes_per_call, max_passes_per_call, single_pass_glitch_rate, retry_overhead_ratio,\
    \ total_raw_forwards).\n4. Stage C (dual-padding qualification on the winning 0-mismatch mode — single_pass or consensus_3of7):\n\
    \   - L_pad=256: verify all 6 pilot units (N=449 answer tokens) against truly isolated CUDA_VISIBLE_DEVICES=\"\" CPU (backend_counts=[1],\
    \ cuda_compute_buffer_occurrences=0, per-unit top1>=0.95, mean_dNLL<=0.05, nll/entropy r>=0.99, marginal_energy/spill\
    \ r>=0.95, pooled r>=0.985), pad-token invariance (pad_a != pad_b -> 0.000000), and 3-process bit-exact parity.\n   -\
    \ L_pad=1024: verify 30 independent calls on boundary-127 at L_pad=1024 (0/30 mismatches), pad-token invariance (0.000000),\
    \ VRAM headroom (oom_count=0, peak_used_mb, minimum_free_mb), and 2-unit isolated CPU alignment.\n5. VERDICT DISCIPLINE:\
    \ NEVER emit honest_verdict starting with blocked_* after running live GPU forwards (avoid SUBSTRATE_CLASS_MISMATCH).\
    \ Emit complete_positive_v824_runtime_determinism (verdict_class=positive) iff runtime_determinism_ready_score==1 and\
    \ pad1024_ready_score==1; otherwise emit complete_null_v824_runtime_determinism (verdict_class=null).\n6. Stop live GPU\
    \ measurement by 3300s to reserve time for verification and publication within the 4800s cap. Enforce gate_policy = current_milestone_only_v1\
    \ with 100.0 percent owned statement coverage, ruff, strict mypy, check_spec_coverage.py, and non-blocking 300s health_run.\n\
    MODEL_SPECS: [unsloth/Qwen3.8-27B-GGUF Q4_K_M]. Requested inference_substrate_class: model_load_no_generation. generated_tokens=0.\n\
    \nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after\
    \ every call that can take minutes (model load, forward pass, benchmark, or subprocess), and inside any long loop with\
    \ a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over 200 lines in chunks of at most\
    \ 200 lines with a progress message between tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9748-* and SCENARIO-REPORT-9748-* covering flash_attn=True ablation, majority-hash glitch detection,\
    \ consensus_3of7 deterministic fallback, dual L_pad=256/L_pad=1024 qualification, isolated CPU alignment, and non-blocked\
    \ live verdicts.\n3. Implement the five V824-owned files in <=200-line chunks with zero wall-clock test assertions and\
    \ local test fixtures. Unit-test consensus_3of7 (clean 3-pass, 1-glitch 4-pass, duplicate-glitch resistance, max-attempts\
    \ failure), majority-hash comparison, and isolated CPU stderr verification.\n4. Execute Stage A, Stage B (if triggered),\
    \ and Stage C on GPU1 + isolated CPU, printing flushed progress every 20 repeats and at every stage boundary.\n5. Run\
    \ gating checks (owned pytest 100.0 percent coverage, zero pre-existing importers, ruff check/format, strict mypy, spec\
    \ coverage) followed by the 300s non-blocking health_run.\n6. Offload bulky per-repeat arrays to hashed sidecars so results/experiment_9748_v824_runtime_determinism.json\
    \ stays < 10 MB. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict, publish atomically,\
    \ and reconcile specs/ops.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9748), milestone (2026.12.824), task_id (exp9748-runtime-determinism),\
    \ run_date, duration_s, phase_timings_s, task_classification (compute_bound), random_seed, reproducibility_checksum, MODEL_SPECS,\
    \ inference_substrate, inference_substrate_class (model_load_no_generation), generated_tokens (0), verifier_is_oracle\
    \ (false), concurrent_model_count (1), runner_identity, gpu_telemetry.\n- gate_policy: current_milestone_only_v1.\n- health_run:\
    \ object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v824_runtime_determinism\
    \ or complete_null_v824_runtime_determinism.\n- verdict_class: positive | null | disqualified | blocked | partial.\n-\
    \ runtime_determinism_ready_score: integer 0/1 (1 iff winning mode hits 0 mismatches at L_pad=256 + 3-process bit-exact\
    \ match + all-6-unit isolated CPU alignment + all current gating checks pass).\n- pad1024_ready_score: integer 0/1 (1\
    \ iff the same winning mode hits 0/30 mismatches at L_pad=1024 + pad invariance + VRAM headroom + 2-unit isolated CPU\
    \ alignment).\n- execution_mode (single_pass | consensus_3of7), consensus_telemetry, qualified_runtime_config_pad256,\
    \ qualified_runtime_config_pad1024, stress_canary_rows, consensus_canary_rows, pad1024_canary_rows, cpu_reference_rows,\
    \ root_cause_classification, rows, per_unit_rows, gate_check_summary, owned_statement_coverage, current_work_receipts.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9748_v824_runtime_determinism.py\
    \ --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9749-victris-counterfactual-nonmono-bandits
  title: 'Exp9749: Advance Victris FR-11 continuous self-learning to v25 with Counterfactual IPW OCP (2609.30811), Non-Monotonic
    CRC (2602.20151), Conformal Bandits (2512.09850), and 25-Gen Elo'
  phase: 1
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.824
  deliverable: results/experiment_9749_v824_victris_counterfactual_nonmono_bandits.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prior_failures:
  - experiment_id: exp9608-victris-stability-conformal-ocrc
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9608-victris-stability-conformal-ocrc never launched across
      all 3 attempts solely because the five uncommitted V811-V812 test files timed out the 1200s sequential (-n 0) smart-subset
      pre-test. V814 clears the pre-test wall via pre-activation checkpoint hygiene and <180s owned tests, scrubs COVERAGE_*
      on every direct_consumers subprocess (closing Exp9580's sole failure), and advances Victris continuous self-learning
      to v15_exp9622 with Online Conformal Shielding under Coupled Distribution Shifts (NeurIPS 2026), Two-Sided Conformal
      Evidence Sets (2611.10335), CAELUM (2611.10738), CARM (2611.06151), TRACE (2611.34954), plus v13/v14 stability/smoothed/CA-OCRC/Blackwell-ACI/Semi-Bandit
      modules and 15-generation Conformal Elo.
    retire_if_same_verdict: true
  - experiment_id: exp9594-victris-conformal-regret-blackwell
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9594-victris-conformal-regret-blackwell never launched across 3 attempts solely because the 1200s sequential (-n
      0) smart-subset pre-test timed out on the five uncommitted V811-V812 test files left after Exp9591 Attempt 1. V813 clears
      the pre-test wall via pre-activation checkpoint hygiene and <180s owned tests, scrubs COVERAGE_* on every direct_consumers
      subprocess (closing Exp9580's sole failure), and advances Victris continuous self-learning to v14_exp9608 with Stability-Compensated
      Threshold Calibration (2611.21384), Smoothed Small-Set Conformal Testing (2611.27315), False-Abstention Control (2611.21379),
      CA-OCRC (2611.17059), Universal Delayed OCO (2610.28058), Conformal Regret Calibration (2611.11973), Blackwell-ACI (2510.15824),
      Semi-Bandit OCP (2604.17984), and 14-generation Conformal Elo.
    retire_if_same_verdict: true
  - experiment_id: exp9580-victris-optimal-alt-regret
    verdict: complete_disqualified_victris_v12_optimal_alt_regret
    addressed_by: In V811, Exp9580 (results/experiment_9580_v811_victris_optimal_alt_regret.json, sha256:2c0a5a958c1bca352214ffb1b2d7da1b6a2df33e32cce77884968dec86600d0e,
      168,152 bytes) passed all 6 algorithmic checks and 100.0 percent owned coverage (434 + 10 statements). It disqualified
      solely because validation receipt 1 (test_victris_constrained_rm_9566.py, exit=1, 25.94s) ran without scrubbing inherited
      COVERAGE_FILE/COVERAGE_RCFILE/COVERAGE_PROCESS_START env vars, contaminating crm.measure()'s <5.0 ms/tick latency window.
      Exp9594 explicitly scrubs COVERAGE_* on every direct_consumers subprocess with a permanent clean-env regression check,
      authenticates v1-v11 (ready_score==1) while recording Exp9580 (ready_score==0) honestly, and advances Victris continuous
      self-learning (FR-11) to v13_exp9594 with Conformal Regret Calibration (2611.11973), Stationarity-Based Nonconvex Regret
      (2611.27218), Blackwell-Approachable ACI (2510.15824), Adversarial Semi-Bandit OCP (2604.17984), and 13-generation Conformal
      Elo.
    retire_if_same_verdict: true
  - experiment_id: exp9482-victris-cfr-opponent-search
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V804, exp9482-victris-cfr-opponent-search never executed (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap. V805 preserves V804
      byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, isolates V793-V804 with read-only root memoization
      in Exp9493, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy Control ICML 2026 Spotlight reference-policy
      likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame refinement, 2605.27482 E2-LoRA ICML 2026
      principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding payoff-guided verification allocation,
      2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann Attention Ising-coupling lead, 2608.27072
      Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9468-victris-cfr-opponent-search
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V803, exp9468-victris-cfr-opponent-search never executed (experiments_completed=0, results/operational_retro_2026_11_803.json
      sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9465 could
      launch. V804 preserves V803 byte-for-byte (queue sha256:445d20a4e770358f7747804ee907c04dbd513d433c6556f7dd59501eeac69646,
      design sha256:996f4b71cf1eb619800afa09344c773e475945de6889944e47debc25683efd32), flags the operator pre-test checkpoint
      prerequisite before activation, isolates V793-V803 with read-only root memoization in Exp9479, closes the 4 Exp9326
      residuals in Exp9480, and integrates V804 arXiv/conference findings (2611.25981 Safe Subgame Resolving four-term safety
      certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise conformal risk control, CompCRC
      additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence + OpenReview 2026 KAN risk regimes,
      2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507 Specification-Guided Decoding,
      2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty, GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9454-victris-cfr-opponent-search
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V802, exp9454-victris-cfr-opponent-search never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9440-victris-cfr-opponent-search
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V801, exp9440-victris-cfr-opponent-search never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9426-victris-cfr-opponent-search
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V800, exp9426-victris-cfr-opponent-search never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9412-victris-cfr-opponent-search
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V799, exp9412-victris-cfr-opponent-search never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9398-victris-cfr-opponent-search
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V798, exp9398-victris-cfr-opponent-search never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9384-victris-cfr-opponent-search
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V797, exp9384-victris-cfr-opponent-search never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9370-victris-cfr-opponent-search
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V796, exp9370-victris-cfr-opponent-search never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9356-victris-cfr-opponent-search
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V795, exp9356-victris-cfr-opponent-search never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9342-victris-cfr-opponent-search
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V794, exp9342-victris-cfr-opponent-search never executed (experiments_completed=0) because the 39-file
      uncommitted sequential (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326
      added test_v793_validation_remediation_9326.py, and generation 793 was not yet isolated in historical_contract_inputs.py.
      V795 preserves V794 bytes, isolates generation 793 plus read-only root memoization in Exp9353, closes the 4 Exp9326
      residuals in Exp9354, and integrates V795 arXiv findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404,
      2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9328-victris-cfr-opponent-search
    verdict: skipped_pretests_failing
    addressed_by: Exp9328 never executed in V793 (skipped 3x on conductor pre-test failure after Exp9326 left reporting files
      mid-state; neither subgame_cfr.py nor opponent_mixture.py exists yet). Exp9342 runs on the clean V794 checkout and extends
      the 6-generation audit with NeurIPS 2026 Conformal Elo ranking intervals (arXiv:2606.13221).
    retire_if_same_verdict: true
  - experiment_id: exp9258-victris-energy-bot
    verdict: complete_blocked_arena_sim_wheel_missing
    addressed_by: Exp9258 qualified the baseline Gibbs scorer, Exp9272 qualified the EPO trainer and Gym adapter (victris_trainer_ready_score=1),
      Exp9286 qualified the K=5 ensemble calibrated selector and K=3 self-play RSI tournament (victris_selfplay_ready_score=1),
      Exp9300 qualified the fog-of-war belief tracker and online ACI conformal policy (victris_conformal_belief_ready_score=1),
      and Exp9314 qualified the multi-step TD(lambda) calibrated horizon critic, continual-calibration replay buffer, and
      replay/Bradley-Terry auditor (victris_td_calibration_ready_score=1, max_tick_ms=0.7515). Exp9328 advances further with
      real-time depth-limited CFR / regret-matching subgame search (arXiv:2605.19928, 2605.14277) leaf-evaluated by the TD(lambda)
      calibrated horizon-energy critic plus an online non-stationary opponent-mixture adapter (arXiv:2602.07205) under a strict
      sub-5ms per-tick CPU budget.
    retire_if_same_verdict: true
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nIn V823 (2026.12.823), results/operational_retro_2026_12_823.json\
    \ (sha256:f6a70b5366fe1594f33d3e71169f3574f135be2c95252888172fa806e0a6fa8f) recorded 5 executed experiments across 43.8\
    \ minutes with zero adversarial flags:\n- Exp9735 (sha256:b4f15552c6256fd9489b62d34833ea75e2bfd4f2504f30368398dc2e7d3d11bf,\
    \ 775.4s): PASSED (contract_ready_score=1, v822_lineage_retained_score=1, read-only historical_contract_inputs.py, 8/8\
    \ gating checks).\n- Exp9736 (sha256:b02f98fa77201db562d3993d7286561a6265c252045b19b56ef9ac5979102c18, 1067.4s): NULL\
    \ (runtime_determinism_ready_score=0, pad1024_ready_score=0, zero adversarial flags). Forensic inspection of all 5 rungs\
    \ (1,000 live forwards at L_pad=256) proved GPU0 and GPU1 share the exact same ~3.5-5.5 percent sporadic glitch rate (gpu0_fp32_nographs_nb256\
    \ 7/200, gpu0_fp32_blocking_nopinned 5/200 where repeat 0 itself glitched, gpu1_default_nographs_nb256 7/200, gpu1_fp32_nographs_nb256\
    \ 11/200, gpu1_default_blocking_nopinned 8/200; overall clean 962/1000 = 96.2 percent) and share the exact same majority\
    \ SHA256 (6acdeed1... for FP32 cuBLAS; f04a0018... for default). Every sampled glitch onset (45/45) occurred at an odd\
    \ token index (85..137, p < 3e-14), and repeats 67 and 122 on GPU1 produced the exact same glitched tensor (first_pos=115,\
    \ max_err=6.6396, sha256:548de661...), ruling out GPU0 hardware faults and isolating an upstream llama.cpp 0.3.33 qwen35\
    \ CUDA kernel race.\n- Exp9737 (sha256:9330f80f4bb086cea8878f5e25c2c8928ea040bee9b86cd2e657d09087d649e9, 345.0s): PASSED\
    \ (victris_v24_ready_score=1, verdict_class=null offline, 24 generations, max_tick_ms=0.96).\n- Exp9738 (sha256:8f84cb3896381581abdc5ea6795bf91de6e69430dc9244b8e61842957d9b526d,\
    \ 220.2s): NULL (cohort_authority_ready_score=0, question_count=49, rejection_counts: exposure=930, siblings=10, tokens=0).\
    \ Forensic audit proved two exact causes: (1) all 2,515 RAGTruth train source_ids were previously exposed, leaving 450\
    \ ID-disjoint test-split source_ids (150 QA + 150 Data2txt + 150 Summary), so QA-only capped the pool at 150 < 300; and\
    \ (2) 5-word shingles collided with common English phrases (\"what is the difference between\", \"on one side of the\"\
    ), falsely rejecting 93/150 QA items. Direct verification on disk across all 3 RAGTruth test tasks using 12-word prose-body\
    \ shingle exclusion against all 39 exposed files confirms 307 >= 300 clean unexposed source_ids (143 QA, 84 Data2txt,\
    \ 80 Summary, all <=1024 Qwen3.8-27B tokens, 3 good open-weight siblings each, 376/921 = 40.8 percent hallucination rate).\n\
    - Exp9739, Exp9740, Exp9745 gate-blocked on Exp9736/Exp9738; Exp9741-Exp9744 skipped upstream; Exp9746 (sha256:90d68e513d2ebe8907e9132d351de5d23aae36a09c2a1dcd12a78affb0aa0d87,\
    \ 217.9s) PASSED (reconciliation_ready_score=1, verdict_class=positive).\n\nV823 is preserved byte-for-byte in openspec/change-proposals/research-roadmap-v823-preserved-20261203.md\
    \ (sha256:e86cec6c35d80e74e2e27448e708040e41017313c82055072f2aba98374a5ffa) and openspec/change-proposals/research-roadmap-v823-queue-preserved-20261203.yaml\
    \ (sha256:14adb4101a92535ebf322084ff7afcc1b951f4861dc4f99d51f943d5dd7df94b), alongside openspec/change-proposals/v823-contract-inputs.json\
    \ (sha256:0e977a81cd79919e544dd2eab261d5c08ed95fe4070b49ad473583b1f714fa11) and openspec/change-proposals/v823-capstone-inputs.json\
    \ (sha256:a8010a15507cc738ae64de99c8d0f93ed5512af073cb63183bb8fb6cb560d8ac).\nV822 proved on exposed V776 TEST100 that\
    \ pure binary Gibbs raw_energy ([0, 4, 5, 6]) reaches AUROC=0.7204 and Brier=0.2120, beating probability_length (+8.50pp\
    \ AUROC, Brier gain +0.02363, CI95 [+0.00285, +0.04373]) and combined_donor (+12.11pp AUROC, Brier gain +0.02712, CI95\
    \ [+0.00690, +0.04723]), while 57-col adaptive_spline had 43/50 (86 percent) updates rejected by CAL50 in Exp9731.\n\n\
    This task fulfills Carnot's Continuous Self-Learning (FR-11) mandate by advancing Victris from v24_exp9737 (Exp9737 PASSED,\
    \ 24 generations, max_tick_ms=0.96) to v25_exp9749 using three newly verified 2025-2026 conformal papers logged in research-references.md:\n\
    1. Counterfactual Online Conformal Prediction Under Adaptive Logging (arXiv:2609.30811, Sep 2026): inverse-propensity-weighted\
    \ (IPW) online conformal recursion that debiases coverage when deployed policy actions alter which labels are logged.\n\
    2. Conformal Risk Control for Non-Monotonic Losses (arXiv:2602.20151, Angelopoulos, Feb 2026): finite-sample conformal\
    \ risk control over non-monotonic multi-parameter loss surfaces.\n3. Conformal Bandits: Bringing Statistical Validity\
    \ and Reward Efficiency Under Weak Arm Separability (arXiv:2512.09850, Dec 2025 / 2026): finite-sample valid conformal\
    \ bandit arm selection under weak arm separability.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy\
    \ overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts,\
    \ including contract_ready_score and every other *_ready_score, depend only on checks of the code that this milestone\
    \ creates or changes. Those checks include every existing test that imports a changed module. If there is nothing to check,\
    \ or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\
    \ suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact field health_run\
    \ is required: record what ran, and every failure and timeout. A health run result never changes a gate, a verdict, or\
    \ a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never\
    \ part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a\
    \ gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/victris/semibandit_corrupted_csa_conformal.py\
    \ (READ-ONLY — do NOT edit any older Victris module!)\n- results/experiment_9737_v823_victris_semibandit_corrupted_csa.json\n\
    - openspec/capabilities/victris-energy-bot/spec.md\n\nTASK:\n\nExp9749: Advance FR-11 continuous self-learning in Victris\
    \ to v25_exp9749 with Counterfactual Online Conformal Prediction Under Adaptive Logging (2609.30811), Non-Monotonic Conformal\
    \ Risk Control (2602.20151), Conformal Bandits (2512.09850), and 25-generation Conformal Elo under the external 1000 ms\
    \ reply budget gate only. Deliver results/experiment_9749_v824_victris_counterfactual_nonmono_bandits.json.\n1. NON-MUTATION\
    \ RULE: Do NOT modify any older Victris or reporting file. Create ONLY new V824-owned files:\n   - python/carnot/victris/counterfactual_nonmono_bandit_conformal.py\n\
    \   - python/carnot/reporting/victris_v25_runner_9749.py\n   - scripts/experiments/experiment_9749_v824_victris_counterfactual_nonmono_bandits.py\n\
    \   - tests/python/test_victris_counterfactual_nonmono_bandits_9749.py\n2. Implement exact mathematical operators for:\n\
    \   - CounterfactualIPWOnlineConformalGuard (2609.30811): propensity-clipped IPW coverage recursion comparing naive vs\
    \ IPW-debiased miscoverage under selection-biased logging.\n   - NonMonotonicConformalRiskController (2602.20151): non-monotonic\
    \ bounded-loss risk certification over multi-parameter decision grids without assuming monotonicity.\n   - ConformalBanditArmSelector\
    \ (2512.09850): conformalized arm-selection confidence sets preserving coverage and regret under weak arm separability.\n\
    \   - 25-generation Conformal Elo archive extending v1_exp9258..v24_exp9737 to v25_exp9749.\n3. TIMING RULE: Assert ONLY\
    \ the external Victris 1000 ms reply budget (within_1000ms_budget=true). Do NOT add any internal <5 ms wall-clock test\
    \ assertion; report tick_latency_measurements purely as measurement.\n4. HONEST ARENA BOUNDARY: Check for arena_sim-0.83.0.whl\
    \ (sha256:5393811ad663f2b1c9fdf5dac9a83f317894fc04c39463bdda7551762c5a010c). When absent, qualify cleanly offline with\
    \ arena_sim_installed=false, heldout_matches_played=0, verdict_class=null, honest_verdict=complete_null_victris_v25_counterfactual_nonmono_bandits,\
    \ and victris_v25_ready_score=1 (making zero arena-strength claims).\n5. Enforce gate_policy = current_milestone_only_v1:\
    \ 100.0 percent owned statement coverage, zero pre-existing importers, ruff check/format, strict mypy, check_spec_coverage.py,\
    \ monotonic phase_timings_s, <10 MB primary JSON, and a 180s non-blocking health_run.\nMODEL_SPECS: []. Requested inference_substrate_class:\
    \ no_model_load. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`)\
    \ at each phase boundary, before and after every call that can take minutes (model load, forward pass, benchmark, or subprocess),\
    \ and inside any long loop with a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over\
    \ 200 lines in chunks of at most 200 lines with a progress message between tool calls. Never write one huge file in one\
    \ tool call.\n2. Update openspec/capabilities/victris-energy-bot/spec.md with REQ-VICTRIS-9749-* and SCENARIO-VICTRIS-9749-*\
    \ covering IPW counterfactual online conformal recursion (2609.30811), non-monotonic CRC (2602.20151), conformal bandits\
    \ (2512.09850), 25-generation Elo, and external 1000 ms reply budget.\n3. Implement the four V824-owned files in <=200-line\
    \ chunks with zero internal wall-clock assertions and deterministic seeds.\n4. Run gating checks (owned pytest 100.0 percent\
    \ coverage, zero pre-existing importers, ruff check/format, strict mypy, spec coverage) followed by the 180s non-blocking\
    \ health_run.\n5. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict, publish results/experiment_9749_v824_victris_counterfactual_nonmono_bandits.json\
    \ atomically, and reconcile specs/ops.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9749), milestone (2026.12.824),\
    \ task_id (exp9749-victris-counterfactual-nonmono-bandits), run_date, duration_s, phase_timings_s, task_classification\
    \ (synthesis_only), random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_victris_v25_offline),\
    \ inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_null_victris_v25_counterfactual_nonmono_bandits\
    \ or complete_positive_victris_v25_counterfactual_nonmono_bandits.\n- verdict_class: null | positive | disqualified |\
    \ blocked | partial.\n- victris_v25_ready_score: integer 0/1.\n- within_1000ms_budget, heldout_matches_played, arena_sim_installed,\
    \ tick_latency_measurements, counterfactual_ipw_rows, nonmonotonic_crc_rows, conformal_bandit_rows, conformal_elo_rows\
    \ (25 generations), rows, per_unit_rows, gate_check_summary, owned_statement_coverage, current_work_receipts.\n\nRun command:\
    \ cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9749_v824_victris_counterfactual_nonmono_bandits.py\
    \ --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9750-ragtruth-cohort-authority
  title: 'Exp9750: Seal 300 unexposed ID-disjoint and 12-word-prose-disjoint RAGTruth test-split source_ids (900 answers stratified
    across QA+Data2txt+Summary, <=1024 tok) into 3 shards with raw_energy pre-registration'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.824
  deliverable: results/experiment_9750_v824_ragtruth_cohort_authority.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: opus
  agent_type: claude
  gated_on:
  - upstream: exp9747-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9738-ragtruth-cohort-authority
    verdict: complete_null_v823_ragtruth_cohort
    addressed_by: In V823, Exp9738 (sha256:8f84cb3896381581abdc5ea6795bf91de6e69430dc9244b8e61842957d9b526d) yielded only
      49/300 QA source_ids because all 2,515 RAGTruth train source_ids were previously exposed (leaving only 150 QA test source_ids
      < 300) and 5-word prompt shingles falsely collided on common English phrases (93/150 QA rejected). Exp9750 expands to
      all 3 ID-disjoint RAGTruth test tasks (QA, Data2txt, Summary = 450 test source_ids) with 12-word prose-body shingle
      exclusion against all 39 exposed files, verified on disk to yield 307 >= 300 clean <=1024-token source_ids (143 QA,
      84 Data2txt, 80 Summary, 40.8 percent hallucination rate) split into 3 shards.
    retire_if_same_verdict: true
  - experiment_id: exp8084-fresh-cohort-methods
    verdict: complete_blocked_available_history
    addressed_by: Exp8084 required 768 RAGTruth groups across all task types. Direct disk check on 2026-12-02 confirmed data/ragtruth/
      has 857 QA source_ids untouched by Exp7994 (519 with max_chars<=3000 and all 3 open-weight siblings). Exp9738 seals
      300 unexposed shingle-disjoint QA source_ids (900 answers, <=1024 Qwen3.8-27B tokens) before reading labels and pre-registers
      raw_energy.
    retire_if_same_verdict: true
  - experiment_id: exp7994-development-cohort
    verdict: complete_null_development_cohort
    addressed_by: Exp7994 used 384 RAGTruth source_ids (132 QA) as a development cohort. Exp9738 excludes all Exp7994/Exp3669/Exp8084/realistic_factual_corpus/Exp9097
      source_ids and 5-word shingles first.
    retire_if_same_verdict: true
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nIn V823 (2026.12.823), results/operational_retro_2026_12_823.json\
    \ (sha256:f6a70b5366fe1594f33d3e71169f3574f135be2c95252888172fa806e0a6fa8f) recorded 5 executed experiments across 43.8\
    \ minutes with zero adversarial flags:\n- Exp9735 (sha256:b4f15552c6256fd9489b62d34833ea75e2bfd4f2504f30368398dc2e7d3d11bf,\
    \ 775.4s): PASSED (contract_ready_score=1, v822_lineage_retained_score=1, read-only historical_contract_inputs.py, 8/8\
    \ gating checks).\n- Exp9736 (sha256:b02f98fa77201db562d3993d7286561a6265c252045b19b56ef9ac5979102c18, 1067.4s): NULL\
    \ (runtime_determinism_ready_score=0, pad1024_ready_score=0, zero adversarial flags). Forensic inspection of all 5 rungs\
    \ (1,000 live forwards at L_pad=256) proved GPU0 and GPU1 share the exact same ~3.5-5.5 percent sporadic glitch rate (gpu0_fp32_nographs_nb256\
    \ 7/200, gpu0_fp32_blocking_nopinned 5/200 where repeat 0 itself glitched, gpu1_default_nographs_nb256 7/200, gpu1_fp32_nographs_nb256\
    \ 11/200, gpu1_default_blocking_nopinned 8/200; overall clean 962/1000 = 96.2 percent) and share the exact same majority\
    \ SHA256 (6acdeed1... for FP32 cuBLAS; f04a0018... for default). Every sampled glitch onset (45/45) occurred at an odd\
    \ token index (85..137, p < 3e-14), and repeats 67 and 122 on GPU1 produced the exact same glitched tensor (first_pos=115,\
    \ max_err=6.6396, sha256:548de661...), ruling out GPU0 hardware faults and isolating an upstream llama.cpp 0.3.33 qwen35\
    \ CUDA kernel race.\n- Exp9737 (sha256:9330f80f4bb086cea8878f5e25c2c8928ea040bee9b86cd2e657d09087d649e9, 345.0s): PASSED\
    \ (victris_v24_ready_score=1, verdict_class=null offline, 24 generations, max_tick_ms=0.96).\n- Exp9738 (sha256:8f84cb3896381581abdc5ea6795bf91de6e69430dc9244b8e61842957d9b526d,\
    \ 220.2s): NULL (cohort_authority_ready_score=0, question_count=49, rejection_counts: exposure=930, siblings=10, tokens=0).\
    \ Forensic audit proved two exact causes: (1) all 2,515 RAGTruth train source_ids were previously exposed, leaving 450\
    \ ID-disjoint test-split source_ids (150 QA + 150 Data2txt + 150 Summary), so QA-only capped the pool at 150 < 300; and\
    \ (2) 5-word shingles collided with common English phrases (\"what is the difference between\", \"on one side of the\"\
    ), falsely rejecting 93/150 QA items. Direct verification on disk across all 3 RAGTruth test tasks using 12-word prose-body\
    \ shingle exclusion against all 39 exposed files confirms 307 >= 300 clean unexposed source_ids (143 QA, 84 Data2txt,\
    \ 80 Summary, all <=1024 Qwen3.8-27B tokens, 3 good open-weight siblings each, 376/921 = 40.8 percent hallucination rate).\n\
    - Exp9739, Exp9740, Exp9745 gate-blocked on Exp9736/Exp9738; Exp9741-Exp9744 skipped upstream; Exp9746 (sha256:90d68e513d2ebe8907e9132d351de5d23aae36a09c2a1dcd12a78affb0aa0d87,\
    \ 217.9s) PASSED (reconciliation_ready_score=1, verdict_class=positive).\n\nV823 is preserved byte-for-byte in openspec/change-proposals/research-roadmap-v823-preserved-20261203.md\
    \ (sha256:e86cec6c35d80e74e2e27448e708040e41017313c82055072f2aba98374a5ffa) and openspec/change-proposals/research-roadmap-v823-queue-preserved-20261203.yaml\
    \ (sha256:14adb4101a92535ebf322084ff7afcc1b951f4861dc4f99d51f943d5dd7df94b), alongside openspec/change-proposals/v823-contract-inputs.json\
    \ (sha256:0e977a81cd79919e544dd2eab261d5c08ed95fe4070b49ad473583b1f714fa11) and openspec/change-proposals/v823-capstone-inputs.json\
    \ (sha256:a8010a15507cc738ae64de99c8d0f93ed5512af073cb63183bb8fb6cb560d8ac).\nV822 proved on exposed V776 TEST100 that\
    \ pure binary Gibbs raw_energy ([0, 4, 5, 6]) reaches AUROC=0.7204 and Brier=0.2120, beating probability_length (+8.50pp\
    \ AUROC, Brier gain +0.02363, CI95 [+0.00285, +0.04373]) and combined_donor (+12.11pp AUROC, Brier gain +0.02712, CI95\
    \ [+0.00690, +0.04723]), while 57-col adaptive_spline had 43/50 (86 percent) updates rejected by CAL50 in Exp9731.\n\n\
    WHY V824 CLOSES EXP9738 PERMANENTLY:\nExp9738 got only 49 QA source_ids (cohort_authority_ready_score=0) for two exact\
    \ reasons:\n1. All 2,515 RAGTruth train source_ids were already exposed in prior experiments, leaving 450 ID-disjoint\
    \ test-split source_ids (150 QA + 150 Data2txt + 150 Summary) — so QA-only had a hard ceiling of 150 < 300.\n2. Matching\
    \ 5-word shingles against 836,559 prompt shingles collided on common English phrases (\"what is the difference between\"\
    , \"on one side of the\"), falsely rejecting 93/150 QA items.\nDirect pre-planning measurement on disk across ALL 39 exposed\
    \ files from Exp9738 plus all 2,515 exposed RAGTruth train sources verified that using ALL THREE ID-disjoint RAGTruth\
    \ test-split tasks (QA, Data2txt, Summary) with prose-body 12-word shingle exclusion (extracting prose values without\
    \ JSON key boilerplate, still catching real CNN/DailyMail duplicate passages) yields EXACTLY 307 >= 300 clean unexposed\
    \ source_ids (143 QA, 84 Data2txt, 80 Summary), all <= 1024 Qwen3.8-27B tokens, each with 3 good open-weight human-annotated\
    \ sibling responses (llama-2-7b-chat, llama-2-13b-chat, llama-2-70b-chat, mistral-7B-instruct) and balanced 40.8 percent\
    \ hallucination rate (376/921).\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting\
    \ instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score\
    \ and every other *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks\
    \ include every existing test that imports a changed module. If there is nothing to check, or a check did not run, the\
    \ gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository\
    \ health run. Run it after the gating checks, with a time limit. The artifact field health_run is required: record what\
    \ ran, and every failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock\
    \ timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass or fail, and\
    \ new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts\
    \ and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in\
    \ every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/ragtruth_cohort_v823.py\
    \ and ragtruth_cohort_runner_v823.py (READ-ONLY — do NOT edit or import from tests!)\n- results/experiment_9738_v823_ragtruth_cohort_authority.json\
    \ and its inventory_reference (39 exposed files + 2,515 exposed source_ids)\n- data/ragtruth/source_info.jsonl and data/ragtruth/response.jsonl\
    \ (pinned human-annotated RAGTruth corpus)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9750: Seal\
    \ an exact 300-question / 900-answer completely unexposed, ID-disjoint and 12-word-prose-body-shingle-disjoint RAGTruth\
    \ test-split cohort stratified across QA, Data2txt, and Summary (all <=1024 Qwen3.8-27B tokens via CPU vocab_only=True\
    \ tokenizer) into blind static/online roles and three balanced 100-qid shards (shard_a, shard_b, shard_c), and pre-register\
    \ pure binary Gibbs raw_energy ([0, 4, 5, 6]) as primary. Deliver results/experiment_9750_v824_ragtruth_cohort_authority.json.\n\
    1. NON-MUTATION RULE: Do NOT modify any pre-existing Python file. Create ONLY new V824-owned files:\n   - python/carnot/reporting/ragtruth_cohort_v824.py\n\
    \   - python/carnot/reporting/ragtruth_cohort_runner_v824.py\n   - scripts/experiments/experiment_9750_v824_ragtruth_cohort_authority.py\n\
    \   - tests/python/test_ragtruth_cohort_v824_9750.py\n2. Build the complete exposure inventory from all exposed files\
    \ (Exp7994, Exp3669, Exp8084, Exp9097, data/realistic_factual_corpus_v1..v3, and all 2,515 exposed RAGTruth train source_ids)\
    \ using normalized prose-body 12-word shingles (excluding JSON schema keys in Data2txt dicts while preserving all review/passage/article/question\
    \ prose). Assert ZERO direct source_id overlap AND ZERO 12-word prose-body shingle overlap.\n3. Filter RAGTruth test-split\
    \ candidates across ALL THREE task_types (QA, Data2txt, Summary) requiring: (a) 0 exposure overlap, (b) >= 3 good-quality\
    \ open-weight siblings in deterministic order [llama-2-7b-chat, llama-2-13b-chat, llama-2-70b-chat, mistral-7B-instruct],\
    \ and (c) max(token_len(prompt + \"\n\n\" + response)) <= 1024 using frozen unsloth/Qwen3.8-27B-GGUF embedded CPU tokenizer\
    \ (vocab_only=True, generated_tokens=0).\n4. BLIND SELECTION & STRATIFIED ROLE SEALING (strictly BEFORE reading any response\
    \ labels!):\n   - Deterministically select exact 300 source_ids from the >=300 eligible pool via SHA256(\"v824-ragtruth-select|\"\
    \ + source_id) stratified across QA / Data2txt / Summary (preserving near-proportional task representation, e.g., 140\
    \ QA, 80 Data2txt, 80 Summary = 300 qids, 900 answers).\n   - Seal blind static roles (TRAIN150 / CAL50 / TEST100, stratified\
    \ by task_type) and online roles (TRAIN100 / ten 5-qid blocks / CAL50 / TEST100, sharing the exact same blind TEST100\
    \ and CAL50 qids).\n   - Emit THREE balanced 100-qid / 300-answer collection shard rosters: shard_a_roster_reference (qids\
    \ 0:100), shard_b_roster_reference (qids 100:200), shard_c_roster_reference (qids 200:300), containing ONLY text/metadata\
    \ and ZERO labels.\n   - Store ground-truth human hallucination labels (len(labels) > 0) ONLY inside separate evaluator_label_reference\
    \ (sha256-sealed, never read by collection or training tasks).\n5. Pre-register the exact V824 static and online protocol\
    \ in preregistered_protocol: primary arm = pure binary Gibbs raw_energy ([0, 4, 5, 6], anchored by 2512.15605 ARM-EBM\
    \ and 2602.18671 Spilled Energy), matched controls = probability_length and raw_energy_donor, secondary = combined, combined_donor,\
    \ prevalence, and 1D-KAN TSL (2503.01195), plus per-task_type (QA/Data2txt/Summary) descriptive slices.\n6. Enforce gate_policy\
    \ = current_milestone_only_v1 with 100.0 percent owned statement coverage, zero pre-existing importers, ruff, strict mypy,\
    \ spec coverage, monotonic phase_timings_s, and 180s non-blocking health_run.\nMODEL_SPECS: [unsloth/Qwen3.8-27B-GGUF\
    \ Q4_K_M]. Requested inference_substrate_class: model_load_no_generation. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1.\
    \ Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after every call that can\
    \ take minutes (model load, forward pass, benchmark, or subprocess), and inside any long loop with a 60-second heartbeat\
    \ so every silence gap stays below 600 seconds. Write any file over 200 lines in chunks of at most 200 lines with a progress\
    \ message between tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9750-* and SCENARIO-REPORT-9750-* covering multi-task RAGTruth test-split selection, 12-word prose-body\
    \ shingle exclusion, blind stratified role sealing, 3-shard partitioning, and raw_energy pre-registration.\n3. Implement\
    \ the four V824-owned files in <=200-line chunks with local test fixtures and zero wall-clock assertions. Add unit tests\
    \ verifying zero label presence in public/shard rosters, exact 12-word prose shingle exclusion catching duplicate passages\
    \ while passing distinct prose, exact 300/900 counts, and exact 100/100/100 shard disjoint union.\n4. Execute scripts/experiments/experiment_9750_v824_ragtruth_cohort_authority.py\
    \ to load the CPU vocab_only tokenizer, verify >=300 eligible sources, seal roles and labels, and publish hashed rosters.\n\
    5. Run all gating checks (owned pytest 100.0 percent coverage, zero pre-existing importers, ruff check/format, strict\
    \ mypy, spec coverage) followed by the 180s non-blocking health_run.\n6. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py\
    \ --strict, publish atomically, and reconcile specs/ops.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9750), milestone\
    \ (2026.12.824), task_id (exp9750-ragtruth-cohort-authority), run_date, duration_s, phase_timings_s, task_classification\
    \ (synthesis_only), random_seed, reproducibility_checksum, MODEL_SPECS, inference_substrate (cpu_gguf_tokenizer_vocab_only_v824),\
    \ inference_substrate_class (model_load_no_generation), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy:\
    \ current_milestone_only_v1.\n- health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n\
    - honest_verdict: complete_positive_v824_ragtruth_cohort or complete_null_v824_ragtruth_cohort.\n- verdict_class: positive\
    \ | null | disqualified | blocked | partial.\n- cohort_authority_ready_score: integer 0/1.\n- independent_cohort_verified:\
    \ boolean (true iff 0 overlap with exposed source_ids and 12-word prose shingles and roles sealed before label access).\n\
    - question_count (300), response_count (900), task_type_counts, max_total_tokens (<=1024), excluded_source_count, eligible_candidate_count,\
    \ public_roster_reference, shard_a_roster_reference, shard_b_roster_reference, shard_c_roster_reference, evaluator_label_reference,\
    \ preregistered_protocol, rows, per_unit_rows, gate_check_summary, owned_statement_coverage, current_work_receipts.\n\n\
    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9750_v824_ragtruth_cohort_authority.py\
    \ --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9751-ragtruth-logits-a
  title: 'Exp9751: Collect deterministic L_pad=1024 frozen Qwen3.8-27B logits for unexposed RAGTruth Shard A (qids 0:100,
    300 answers) under Exp9748 verified runtime'
  phase: 2
  track: inference
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 35
  per_unit_rows: true
  milestone: 2026.12.824
  deliverable: results/experiment_9751_v824_ragtruth_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9748-runtime-determinism
    artifact_field: runtime_determinism_ready_score
    op: ==
    value: 1
  - upstream: exp9748-runtime-determinism
    artifact_field: pad1024_ready_score
    op: ==
    value: 1
  - upstream: exp9750-ragtruth-cohort-authority
    artifact_field: cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9739-ragtruth-logits-a
    verdict: blocked_gate_check_failed
    addressed_by: In V823, Exp9739 gate-blocked on Exp9736 (dual-GPU ~4 percent single-pass race) and Exp9738 (QA-only 49/300).
      V824 resolves both via Exp9748 (flash_attn=True + consensus_3of7) and Exp9750 (307 >= 300 3-task RAGTruth test cohort)
      and right-sizes Shard A to 100 qids / 300 answers.
    retire_if_same_verdict: true
  - experiment_id: exp9714-logits-a
    verdict: blocked_gate_check_failed
    addressed_by: In V821, Exp9714 (results/experiment_9714_logits_a.json, sha256:ca800e8c0b741de28abe987c828300d596d24876c783cbea41335ae70841b494)
      gate-blocked solely behind exp9712-logit-runtime.logit_runtime_ready_score==0 (35/36 passed; only 2-unit cuBLAS-vs-CPU
      raw-LSE r>=0.99 failed on 7-token Unit 0). Exp9724 closes that single residual via 4-config ablation + all-6-pilot-unit
      isolated CPU alignment (N=449 tokens), unblocking Exp9726.
    retire_if_same_verdict: true
  - experiment_id: exp9702-logits-a
    verdict: blocked_gate_check_failed
    addressed_by: In V820, exp9702-logits-a (results/experiment_9702_logits_a.json, sha256:93aea99d0dde216b8424d737570e3381b165810a7efd31d4c4396d39fc567511)
      gate-blocked because Exp9700 returned logit_runtime_ready_score=0 on 3/83 sporadic CUDA Graph/fused-cache glitches.
      Exp9712 disables CUDA Graphs/GDN fusion with a 5-rung 20-repeat determinism canary and truly isolated CPU reference
      before unlocking Exp9714.
    retire_if_same_verdict: true
  - experiment_id: exp9690-logits-a
    verdict: blocked_gate_check_failed
    addressed_by: In V819, exp9690-logits-a was gate-blocked behind exp9689-logit-runtime (logit_runtime_ready_score=0 due
      to unpadded cross-bucket rows). V820 Exp9700 qualifies fixed-length right-padded (L_pad=256) single-pass cuda_cublas_fp32
      forwards (bit-exact 0.00000 across all cutoffs, ~0.65s/answer), unlocking exp9702-logits-a to collect shard A (qids
      0:100) cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9677-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V818, exp9677-logits-a was pre-emptively skipped behind Exp9674 (diagnosis_ready_score=0 on cross-bucket
      raw_parity) and Exp9676 (blocked_gate_check_failed). In V819, Exp9687 resolves Exp9674's cross-bucket GEMM kernel-dispatch
      conflation via separated same-length causal prefix invariance + cross-bucket metric invariance and real compiled FP32
      cuBLAS runtime flags, unlocking Exp9689 and this task under gate_policy=current_milestone_only_v1.
    retire_if_same_verdict: true
  - experiment_id: exp9664-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V817, pre-emptively skipped behind Exp9663/Exp9661. In V818, Exp9674 qualifies single-pass unchunked
      n_batch=1024 qwen35 runtime and Exp9676 qualifies all three shard budgets, unblocking shard collection.
    retire_if_same_verdict: true
  - experiment_id: exp9651-logits-a
    verdict: blocked_gate_check_failed
    addressed_by: In V816, this task was pre-emptively gate-blocked solely because Exp9647 (sha256:b9f9760478c51e0b663245accaa88c15311ba0168c96b6d49f48023b9ec7ee79)
      modified historical_contract_inputs.py and timed out on direct_importers (1800.08s, contract_ready_score=0), cascade-blocking
      Exp9648-Exp9658. In V817, Exp9660 keeps historical_contract_inputs.py read-only (mirroring V815 Exp9633's 26.7s pass),
      unlocking Exp9661 qwen35 chunk-parity diagnosis and downstream frozen Qwen3.8-27B collection and evaluation.
    retire_if_same_verdict: true
  - experiment_id: exp9638-logits-a
    verdict: blocked_gate_check_failed
    addressed_by: In V815, exp9638-logits-a (sha256:a857d614ae0703067538b8292b762472a079bc6bd586a6e1e531a2e5c2218162) failed
      conductor pre-gate solely because Exp9637 returned logit_runtime_ready_score=0 on qwen35 serial-vs-chunk128 parity.
      In V816, Exp9648 isolates the qwen35 cause and Exp9650 qualifies qualified_runtime_config before exp9651-logits-a runs.
    retire_if_same_verdict: true
  - experiment_id: exp9624-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V814, exp9624-logits-a cascade-skipped behind Exp9619's pre-unblock .git/index.lock pre-test timeout.
      In V815, the stale lock is cleared and Phase 1 (Exp9633-Exp9635) runs natively under VALIDATION GATE POLICY (current_milestone_only_v1),
      unblocking Phase 2-4 execution cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9610-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9610-logits-a cascade-skipped after ungated exp9605-contract
      retired on 3x 1200s sequential (-n 0) smart-subset pre-test timeouts caused by uncommitted V811-V812 test files. V814
      unblocks exp9619-contract via pre-activation checkpoint commit, lean <200-line v812_contract thin wrappers, and <180s
      owned tests so all downstream V814 gates evaluate against fresh V814 artifacts.
    retire_if_same_verdict: true
  - experiment_id: exp9596-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9596-logits-a cascade-skipped behind exp9591-contract and exp9595-logit-runtime. V813 unblocks Phase 1 and Exp9609
      first.
    retire_if_same_verdict: true
  - experiment_id: exp9582-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V811, Exp9582 cascade-skipped behind Exp9579 after Exp9577 timed out on unsplit owned_tests and 8-worker
      coverage-traced reporting shards. V812 unblocks Phase 1 via Exp9591-Exp9593 (split owned/contract shards, non-owning
      --no-cov, max_workers=12).
    retire_if_same_verdict: true
  - experiment_id: exp9568-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V810, exp9568-logits-a cascade-skipped solely because upstream exp9567-logit-runtime was blocked by exp9564/exp9565.
      Exp9578-Exp9579 remediate and qualify the full three-lane union to unblock Exp9581-Exp9582.
    retire_if_same_verdict: true
  - experiment_id: exp9554-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V809, exp9554-logits-a cascade-skipped solely because upstream exp9553-logit-runtime pre-gate blocked
      on exp9551-forward-qualification. Exp9564-Exp9565 remediate and qualify the full union to unblock Exp9567-Exp9568.
    retire_if_same_verdict: true
  - experiment_id: exp9540-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V808, exp9540-logits-a cascade-skipped solely because exp9535-contract disqualified on 3 uncovered Attempt-1
      CLI lines and Attempt-2 tail-straggler timeout despite passing 29/29 shards. Exp9549 enforces a <15s pre-flight 100%
      CLI coverage gate, splits v808_contract into two 15-node shards, and schedules parallel shards LPT-first to unblock
      exp9554-logits-a.
    retire_if_same_verdict: true
  - experiment_id: exp9526-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V807, exp9526-logits-a cascade-skipped solely because exp9521-contract disqualified on direct_consumers_v790
      (test_victris_ensemble_selfplay_9286.py:269 still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris
      files (9258, 9272, 9286) into serial_no_trace (29 shards total), unblocking Exp9536-Exp9537 and the Phase 2-4 human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9512-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V806, exp9512-logits-a cascade-skipped after exp9507-contract disqualified solely on 2 Victris shards
      run under 8-worker contention + coverage tracing. Exp9521 runs the 4 Victris shards serially without coverage tracing
      so all 23 consumer shards pass and unblock Phase 2-4.
    retire_if_same_verdict: true
  - experiment_id: exp9498-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V805, exp9498-logits-a skipped on retired upstream after Exp9493 disqualified on the _YAML_CACHE memory-leak
      (+541..+957MB) and mutable-cache bug across 8 historical consumer shards and Exp9494 was refused at pre-gate. In V806,
      Exp9507 repairs both defects first, unblocking Exp9508, Exp9509, and the complete frozen Qwen3.8-27B human-panel pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9484-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V804, exp9484-logits-a pre-emptively gate-skipped (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) after ungated upstream Exp9479 hit the 1200s
      sequential (-n 0) smart-subset pre-test cap (36 uncommitted V789-V793 test files from HEAD ca5b54da3a). V805 preserves
      V804 byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, lands read-only root memoization in Exp9493,
      closes the 4 Exp9326 residuals in Exp9494, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy
      Control ICML 2026 Spotlight reference-policy likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame
      refinement, 2605.27482 E2-LoRA ICML 2026 principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding
      payoff-guided verification allocation, 2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann
      Attention Ising-coupling lead, 2608.27072 Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and
      ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9470-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V803, exp9470-logits-a was pre-emptively skipped (blocked_upstream_retired, experiments_completed=0,
      results/operational_retro_2026_11_803.json sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc)
      because upstream Exp9465 never executed behind the 1200s uncommitted smart-subset pre-test wall (HEAD ca5b54da3a). V804
      preserves V803 byte-for-byte, flags operator pre-test checkpoint relief before activation, isolates V793-V803 with read-only
      root memoization in Exp9479, closes the 4 Exp9326 residuals in Exp9480, and integrates V804 findings (2611.25981 Safe
      Subgame Resolving four-term safety certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise
      conformal risk control, CompCRC additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence
      + OpenReview 2026 KAN risk regimes, 2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507
      Specification-Guided Decoding, 2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty,
      GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9456-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V802, exp9456-logits-a never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9442-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V801, exp9442-logits-a never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9428-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V800, exp9428-logits-a never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9414-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V799, exp9414-logits-a never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9400-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V798, exp9400-logits-a never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9386-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V797, exp9386-logits-a never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9372-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V796, exp9372-logits-a never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9358-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V795, exp9358-logits-a never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9344-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V794, exp9344-logits-a never executed (experiments_completed=0) because the 39-file uncommitted sequential
      (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added test_v793_validation_remediation_9326.py,
      and generation 793 was not yet isolated in historical_contract_inputs.py. V795 preserves V794 bytes, isolates generation
      793 plus read-only root memoization in Exp9353, closes the 4 Exp9326 residuals in Exp9354, and integrates V795 arXiv
      findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404, 2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9330-logits-a
    verdict: blocked_upstream_retired
    addressed_by: exp9330-logits-a pre-emptively gate-blocked in V793 solely because Exp9326 disqualified on 4 residual mechanical
      defects (after passing 12/13 Exp9271 shards). V794 Exp9340 closes all 4 residuals and unblocks Exp9341 -> exp9344-logits-a.
    retire_if_same_verdict: true
  - experiment_id: exp9302-logits-a
    verdict: blocked_upstream_retired
    addressed_by: Exp9302 skipped in V791; V792 Exp9311 cleared 14/14 consumer shards and V793 fixes contract parity so Exp9325-Exp9329
      unblock shard A.
    retire_if_same_verdict: true
  - experiment_id: exp9288-logits-a
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Shard A never executed in V790.
    retire_if_same_verdict: true
  - experiment_id: exp9274-logits-a
    verdict: blocked_upstream_retired
    addressed_by: exp9274-logits-a skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes
      those defects so Exp9283-Exp9287 unblock shard A.
    retire_if_same_verdict: true
  - experiment_id: exp9260-logits-a
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. exp9260-logits-a skipped in V788.
    retire_if_same_verdict: true
  - experiment_id: exp9246-logits-a
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9288 collects all 100 lexical qids 0:100 (300 answers) using frozen Qwen3.8-27B
      teacher-forced forwards after Exp9283-Exp9287 pass.
    retire_if_same_verdict: true
  - experiment_id: exp9232-logits-a
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9232 skipped in V786.
    retire_if_same_verdict: true
  - experiment_id: exp9213-logits-a
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9213 skipped in V784.
    retire_if_same_verdict: true
  - experiment_id: exp9199-logits-a
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9288 executes only after Exp9283 source_ready_score==1 and Exp9287 logit_runtime_ready_score==1
      and shard_feasible_score==1.
    retire_if_same_verdict: true
  - experiment_id: exp9184-logits-a
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. V790 remediates all five Exp9271 shard defects and qualifies full validation before
      shard A collection.
    retire_if_same_verdict: true
  - experiment_id: exp9170-logits-a
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9288 collects all 100 lexical qids 0:100 (300 answers) using frozen Qwen3.8-27B
      teacher-forced forwards.
    retire_if_same_verdict: true
  - experiment_id: exp9156-logits-a
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9288 uses measured shard budgets from Exp9287 with per-qid checkpointing.
    retire_if_same_verdict: true
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nExp9748 qualified a 0-mismatch bit-exact deterministic frozen\
    \ unsloth/Qwen3.8-27B-GGUF (Q4_K_M) runtime at L_pad=1024 (either single_pass flash_attn=True or consensus_3of7 bit-exact\
    \ consensus), and Exp9750 sealed 300 completely unexposed RAGTruth test-split source_ids (900 responses across QA, Data2txt,\
    \ Summary, all <=1024 tokens) into three balanced 100-qid / 300-answer shards.\nThis shard collects Shard A (qids 0:100,\
    \ 100 qids, 300 answers) at L_pad=1024 with ZERO label access, per-qid checkpointing, 5-qid end-of-shard determinism spot-check,\
    \ and full consensus_telemetry.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting\
    \ instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score\
    \ and every other *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks\
    \ include every existing test that imports a changed module. If there is nothing to check, or a check did not run, the\
    \ gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository\
    \ health run. Run it after the gating checks, with a time limit. The artifact field health_run is required: record what\
    \ ran, and every failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock\
    \ timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass or fail, and\
    \ new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts\
    \ and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in\
    \ every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/inference/logits_shard_v822.py\
    \ and python/carnot/reporting/logits_shard_runner_v822.py (READ-ONLY reference pattern)\n- python/carnot/reporting/runtime_determinism_9748.py\
    \ (Exp9748 qualified runtime/consensus helper)\n- results/experiment_9748_v824_runtime_determinism.json (qualified_runtime_config_pad1024\
    \ and execution_mode)\n- results/experiment_9750_v824_ragtruth_cohort_authority.json (shard_a_roster_reference)\n- openspec/capabilities/research-reporting/spec.md\n\
    \nTASK:\n\nExp9751: Collect deterministic L_pad=1024 frozen unsloth/Qwen3.8-27B-GGUF teacher-forced logits for Shard A\
    \ (qids 0:100, 100 qids / 300 answers) using Exp9748's exact qualified_runtime_config_pad1024 (single_pass or consensus_3of7),\
    \ with per-qid checkpointing, designated raw vector archival, and a 5-qid end-of-shard determinism spot-check. Deliver\
    \ results/experiment_9751_v824_ragtruth_logits_a.json.\n1. NON-MUTATION RULE: Do NOT modify pre-existing files. Create\
    \ ONLY new V824-owned files for Shard A (reusing a clean shared V824 shard library if created by Shard A, without modifying\
    \ older milestones):\n   - python/carnot/reporting/ragtruth_logits_a_v824.py\n   - scripts/experiments/experiment_9751_v824_ragtruth_logits_a.py\n\
    \   - tests/python/test_ragtruth_logits_a_v824_9751.py\n2. Authenticate Exp9748 (runtime_determinism_ready_score==1, pad1024_ready_score==1)\
    \ and Exp9750 (cohort_authority_ready_score==1) and load ONLY shard_a_roster_reference (ZERO label access).\n3. Run under\
    \ exclusive GpuLease on Exp9748's verified device using Exp9748's exact execution_mode (single_pass or consensus_3of7),\
    \ env vars, llama_kwargs, and L_pad=1024 right-padding. Extract the exact Exp9126 7 answer-level features (mean/max/std\
    \ nll, mean entropy, mean marginal_energy, mean/max spill) plus token length and SHA256 of answer logit slices, persisting\
    \ per-qid checkpoints atomically after every qid.\n4. Save designated raw answer logit vectors for cold recompute in Exp9754\
    \ (first 10 qids of the shard = 30 answers) and run a 5-qid end-of-shard bit-exact determinism spot-check (requiring max_abs_diff\
    \ == 0.000000).\n5. Record full consensus_telemetry (mean_passes_per_call, max_passes_per_call, single_pass_glitches_caught,\
    \ total_raw_forwards), gpu_telemetry, and monotonic phase_timings_s. Stop live GPU collection by 3300s if needed; NEVER\
    \ emit blocked_* after live GPU forwards (emit complete_positive_v824_ragtruth_logits_a or complete_null_v824_ragtruth_logits_a).\n\
    6. Enforce gate_policy = current_milestone_only_v1 with 100.0 percent owned statement coverage, ruff, strict mypy, spec\
    \ coverage, and 180s non-blocking health_run.\nMODEL_SPECS: [unsloth/Qwen3.8-27B-GGUF Q4_K_M]. Requested inference_substrate_class:\
    \ model_load_no_generation. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`)\
    \ at each phase boundary, before and after every call that can take minutes (model load, forward pass, benchmark, or subprocess),\
    \ and inside any long loop with a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over\
    \ 200 lines in chunks of at most 200 lines with a progress message between tool calls. Never write one huge file in one\
    \ tool call.\n2. Update openspec/capabilities/research-reporting/spec.md with REQ-REPORT-9751-* and SCENARIO-REPORT-9751-*.\n\
    3. Implement the V824 Shard A module, script, and unit tests in <=200-line chunks with local fixtures and zero wall-clock\
    \ assertions.\n4. Run live GPU collection over all 100 qids / 300 answers, printing a flushed progress line after every\
    \ 5 qids (and at least every 60 seconds), followed by the 5-qid end-of-shard determinism spot-check.\n5. Run gating checks\
    \ (owned pytest 100.0 percent coverage, ruff check/format, strict mypy, spec coverage) followed by the 180s non-blocking\
    \ health_run.\n6. Offload per-answer feature tables to hashed sidecars (<10 MB primary JSON), run scripts/adversarial_verify.py\
    \ and scripts/verdict_row_consistency_lint.py --strict, publish atomically, and reconcile specs/ops.\n\nREQUIRED ARTIFACT\
    \ FIELDS:\n- experiment_id (9751), milestone (2026.12.824), task_id (exp9751-ragtruth-logits-a), run_date, duration_s,\
    \ phase_timings_s, task_classification (compute_bound), random_seed, reproducibility_checksum, MODEL_SPECS, inference_substrate,\
    \ inference_substrate_class (model_load_no_generation), generated_tokens (0), verifier_is_oracle (false), concurrent_model_count\
    \ (1), runner_identity, gpu_telemetry.\n- gate_policy: current_milestone_only_v1.\n- health_run: object with ran, passed,\
    \ failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v824_ragtruth_logits_a or complete_null_v824_ragtruth_logits_a.\n\
    - verdict_class: positive | null | disqualified | blocked | partial.\n- logits_a_ready_score: integer 0/1.\n- qualified_runtime_config_pad1024,\
    \ execution_mode, consensus_telemetry, qid_count (100), response_count (300), spot_check_max_abs_diff (0.0), features_reference,\
    \ raw_vectors_reference, rows, per_unit_rows, gate_check_summary, owned_statement_coverage, current_work_receipts.\n\n\
    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9751_v824_ragtruth_logits_a.py\
    \ --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9752-ragtruth-logits-b
  title: 'Exp9752: Collect deterministic L_pad=1024 frozen Qwen3.8-27B logits for unexposed RAGTruth Shard B (qids 100:200,
    300 answers) under Exp9748 verified runtime'
  phase: 2
  track: inference
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 35
  per_unit_rows: true
  milestone: 2026.12.824
  deliverable: results/experiment_9752_v824_ragtruth_logits_b.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9748-runtime-determinism
    artifact_field: runtime_determinism_ready_score
    op: ==
    value: 1
  - upstream: exp9748-runtime-determinism
    artifact_field: pad1024_ready_score
    op: ==
    value: 1
  - upstream: exp9750-ragtruth-cohort-authority
    artifact_field: cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9740-ragtruth-logits-b
    verdict: blocked_gate_check_failed
    addressed_by: In V823, Exp9740 gate-blocked on Exp9736 and Exp9738. V824 resolves both via Exp9748 (flash_attn=True +
      consensus_3of7) and Exp9750 (307 >= 300 3-task RAGTruth test cohort) and right-sizes Shard B to 100 qids / 300 answers.
    retire_if_same_verdict: true
  - experiment_id: exp9715-logits-b
    verdict: blocked_gate_check_failed
    addressed_by: In V821, Exp9715 (results/experiment_9715_logits_b.json, sha256:17f817c7fa12dc81a4fd1ddfb0980e6575e84cb0964a8bf27037c790846665a0)
      gate-blocked behind exp9712-logit-runtime.logit_runtime_ready_score==0. Exp9724 resolves Exp9712's single CPU-alignment
      residual, unblocking Exp9727.
    retire_if_same_verdict: true
  - experiment_id: exp9703-logits-b
    verdict: blocked_gate_check_failed
    addressed_by: In V820, exp9703-logits-b (results/experiment_9703_logits_b.json, sha256:b99855bbf102425cdca41d3055e0d2376fd6bdf2ac998979fb3bd227cef3e7c4)
      gate-blocked because Exp9700 returned logit_runtime_ready_score=0 on 3/83 sporadic CUDA Graph/fused-cache glitches.
      Exp9712 resolves determinism via a 5-rung 20-repeat canary and isolated CPU reference before unlocking Exp9715.
    retire_if_same_verdict: true
  - experiment_id: exp9691-logits-b
    verdict: blocked_gate_check_failed
    addressed_by: In V819, exp9691-logits-b was gate-blocked behind exp9689-logit-runtime (logit_runtime_ready_score=0 due
      to unpadded cross-bucket rows). V820 Exp9700 qualifies fixed-length right-padded (L_pad=256) single-pass cuda_cublas_fp32
      forwards (bit-exact 0.00000 across all cutoffs, ~0.65s/answer), unlocking exp9703-logits-b to collect shard B (qids
      100:200) cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9678-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V818, exp9678-logits-b was pre-emptively skipped behind Exp9674 (diagnosis_ready_score=0 on cross-bucket
      raw_parity) and Exp9676 (blocked_gate_check_failed). In V819, Exp9687 resolves Exp9674's cross-bucket GEMM kernel-dispatch
      conflation via separated same-length causal prefix invariance + cross-bucket metric invariance and real compiled FP32
      cuBLAS runtime flags, unlocking Exp9689 and this task under gate_policy=current_milestone_only_v1.
    retire_if_same_verdict: true
  - experiment_id: exp9665-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V817, pre-emptively skipped behind Exp9663/Exp9661. In V818, Exp9674 qualifies single-pass unchunked
      n_batch=1024 qwen35 runtime and Exp9676 qualifies all three shard budgets, unblocking shard collection.
    retire_if_same_verdict: true
  - experiment_id: exp9652-logits-b
    verdict: blocked_gate_check_failed
    addressed_by: In V816, this task was pre-emptively gate-blocked solely because Exp9647 (sha256:b9f9760478c51e0b663245accaa88c15311ba0168c96b6d49f48023b9ec7ee79)
      modified historical_contract_inputs.py and timed out on direct_importers (1800.08s, contract_ready_score=0), cascade-blocking
      Exp9648-Exp9658. In V817, Exp9660 keeps historical_contract_inputs.py read-only (mirroring V815 Exp9633's 26.7s pass),
      unlocking Exp9661 qwen35 chunk-parity diagnosis and downstream frozen Qwen3.8-27B collection and evaluation.
    retire_if_same_verdict: true
  - experiment_id: exp9639-logits-b
    verdict: blocked_gate_check_failed
    addressed_by: In V815, exp9639-logits-b (sha256:2d93c8f2e6db772356baa87da39299d46a57f1d5cfa1b491bf4b42e8172e9bb2) failed
      conductor pre-gate solely because Exp9637 returned logit_runtime_ready_score=0 on qwen35 serial-vs-chunk128 parity.
      In V816, Exp9648 isolates the qwen35 cause and Exp9650 qualifies qualified_runtime_config before exp9652-logits-b runs.
    retire_if_same_verdict: true
  - experiment_id: exp9625-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V814, exp9625-logits-b cascade-skipped behind Exp9619's pre-unblock .git/index.lock pre-test timeout.
      In V815, the stale lock is cleared and Phase 1 (Exp9633-Exp9635) runs natively under VALIDATION GATE POLICY (current_milestone_only_v1),
      unblocking Phase 2-4 execution cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9611-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9611-logits-b cascade-skipped after ungated exp9605-contract
      retired on 3x 1200s sequential (-n 0) smart-subset pre-test timeouts caused by uncommitted V811-V812 test files. V814
      unblocks exp9619-contract via pre-activation checkpoint commit, lean <200-line v812_contract thin wrappers, and <180s
      owned tests so all downstream V814 gates evaluate against fresh V814 artifacts.
    retire_if_same_verdict: true
  - experiment_id: exp9597-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9597-logits-b cascade-skipped behind exp9591-contract and exp9595-logit-runtime. V813 unblocks Phase 1 and Exp9609
      first.
    retire_if_same_verdict: true
  - experiment_id: exp9583-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V811, Exp9583 cascade-skipped behind Exp9579 after Exp9577 timed out on unsplit owned_tests and 8-worker
      coverage-traced reporting shards. V812 unblocks Phase 1 via Exp9591-Exp9593 (split owned/contract shards, non-owning
      --no-cov, max_workers=12).
    retire_if_same_verdict: true
  - experiment_id: exp9569-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V810, exp9569-logits-b cascade-skipped solely because upstream exp9567-logit-runtime was blocked by exp9564/exp9565.
      Exp9578-Exp9579 remediate and qualify the full three-lane union to unblock Exp9581-Exp9583.
    retire_if_same_verdict: true
  - experiment_id: exp9555-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V809, exp9555-logits-b cascade-skipped solely because upstream exp9553-logit-runtime pre-gate blocked
      on exp9551-forward-qualification. Exp9564-Exp9565 remediate and qualify the full union to unblock Exp9567-Exp9569.
    retire_if_same_verdict: true
  - experiment_id: exp9541-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V808, exp9541-logits-b cascade-skipped solely because exp9535-contract disqualified on 3 uncovered Attempt-1
      CLI lines and Attempt-2 tail-straggler timeout despite passing 29/29 shards. Exp9549 enforces a <15s pre-flight 100%
      CLI coverage gate, splits v808_contract into two 15-node shards, and schedules parallel shards LPT-first to unblock
      exp9555-logits-b.
    retire_if_same_verdict: true
  - experiment_id: exp9527-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V807, exp9527-logits-b cascade-skipped solely because exp9521-contract disqualified on direct_consumers_v790
      (test_victris_ensemble_selfplay_9286.py:269 still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris
      files (9258, 9272, 9286) into serial_no_trace (29 shards total), unblocking Exp9536-Exp9537 and the Phase 2-4 human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9513-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V806, exp9513-logits-b cascade-skipped after exp9507-contract disqualified solely on 2 Victris shards
      run under 8-worker contention + coverage tracing. Exp9521 runs the 4 Victris shards serially without coverage tracing
      so all 23 consumer shards pass and unblock Phase 2-4.
    retire_if_same_verdict: true
  - experiment_id: exp9499-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V805, exp9499-logits-b skipped on retired upstream after Exp9493 disqualified on the _YAML_CACHE memory-leak
      (+541..+957MB) and mutable-cache bug across 8 historical consumer shards and Exp9494 was refused at pre-gate. In V806,
      Exp9507 repairs both defects first, unblocking Exp9508, Exp9509, and the complete frozen Qwen3.8-27B human-panel pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9485-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V804, exp9485-logits-b pre-emptively gate-skipped (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) after ungated upstream Exp9479 hit the 1200s
      sequential (-n 0) smart-subset pre-test cap (36 uncommitted V789-V793 test files from HEAD ca5b54da3a). V805 preserves
      V804 byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, lands read-only root memoization in Exp9493,
      closes the 4 Exp9326 residuals in Exp9494, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy
      Control ICML 2026 Spotlight reference-policy likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame
      refinement, 2605.27482 E2-LoRA ICML 2026 principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding
      payoff-guided verification allocation, 2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann
      Attention Ising-coupling lead, 2608.27072 Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and
      ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9471-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V803, exp9471-logits-b was pre-emptively skipped (blocked_upstream_retired, experiments_completed=0,
      results/operational_retro_2026_11_803.json sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc)
      because upstream Exp9465 never executed behind the 1200s uncommitted smart-subset pre-test wall (HEAD ca5b54da3a). V804
      preserves V803 byte-for-byte, flags operator pre-test checkpoint relief before activation, isolates V793-V803 with read-only
      root memoization in Exp9479, closes the 4 Exp9326 residuals in Exp9480, and integrates V804 findings (2611.25981 Safe
      Subgame Resolving four-term safety certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise
      conformal risk control, CompCRC additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence
      + OpenReview 2026 KAN risk regimes, 2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507
      Specification-Guided Decoding, 2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty,
      GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9457-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V802, exp9457-logits-b never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9443-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V801, exp9443-logits-b never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9429-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V800, exp9429-logits-b never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9415-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V799, exp9415-logits-b never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9401-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V798, exp9401-logits-b never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9387-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V797, exp9387-logits-b never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9373-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V796, exp9373-logits-b never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9359-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V795, exp9359-logits-b never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9345-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V794, exp9345-logits-b never executed (experiments_completed=0) because the 39-file uncommitted sequential
      (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added test_v793_validation_remediation_9326.py,
      and generation 793 was not yet isolated in historical_contract_inputs.py. V795 preserves V794 bytes, isolates generation
      793 plus read-only root memoization in Exp9353, closes the 4 Exp9326 residuals in Exp9354, and integrates V795 arXiv
      findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404, 2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9331-logits-b
    verdict: blocked_upstream_retired
    addressed_by: exp9331-logits-b pre-emptively gate-blocked in V793 solely because Exp9326 disqualified on 4 residual mechanical
      defects (after passing 12/13 Exp9271 shards). V794 Exp9340 closes all 4 residuals and unblocks Exp9341 -> exp9345-logits-b.
    retire_if_same_verdict: true
  - experiment_id: exp9303-logits-b
    verdict: blocked_upstream_retired
    addressed_by: Exp9303 skipped in V791; V792 Exp9311 cleared 14/14 consumer shards and V793 fixes contract parity so Exp9325-Exp9329
      unblock shard B.
    retire_if_same_verdict: true
  - experiment_id: exp9289-logits-b
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Shard B never executed in V790.
    retire_if_same_verdict: true
  - experiment_id: exp9275-logits-b
    verdict: blocked_upstream_retired
    addressed_by: exp9275-logits-b skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes
      those defects so Exp9283-Exp9287 unblock shard B.
    retire_if_same_verdict: true
  - experiment_id: exp9261-logits-b
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. exp9261-logits-b skipped in V788.
    retire_if_same_verdict: true
  - experiment_id: exp9247-logits-b
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9289 collects all 100 lexical qids 100:200 (300 answers) using frozen Qwen3.8-27B
      teacher-forced forwards after Exp9283-Exp9287 pass.
    retire_if_same_verdict: true
  - experiment_id: exp9233-logits-b
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9233 skipped in V786.
    retire_if_same_verdict: true
  - experiment_id: exp9214-logits-b
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9214 skipped in V784.
    retire_if_same_verdict: true
  - experiment_id: exp9200-logits-b
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9289 executes only after Exp9283 source_ready_score==1 and Exp9287 logit_runtime_ready_score==1
      and shard_feasible_score==1.
    retire_if_same_verdict: true
  - experiment_id: exp9185-logits-b
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. V790 remediates all five Exp9271 shard defects and qualifies full validation before
      shard B collection.
    retire_if_same_verdict: true
  - experiment_id: exp9171-logits-b
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9289 collects all 100 lexical qids 100:200 (300 answers) using frozen Qwen3.8-27B
      teacher-forced forwards.
    retire_if_same_verdict: true
  - experiment_id: exp9157-logits-b
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9289 uses measured shard budgets from Exp9287 with per-qid checkpointing.
    retire_if_same_verdict: true
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nExp9748 qualified a 0-mismatch bit-exact deterministic frozen\
    \ unsloth/Qwen3.8-27B-GGUF (Q4_K_M) runtime at L_pad=1024 (either single_pass flash_attn=True or consensus_3of7 bit-exact\
    \ consensus), and Exp9750 sealed 300 completely unexposed RAGTruth test-split source_ids (900 responses across QA, Data2txt,\
    \ Summary, all <=1024 tokens) into three balanced 100-qid / 300-answer shards.\nThis shard collects Shard B (qids 100:200,\
    \ 100 qids, 300 answers) at L_pad=1024 with ZERO label access, per-qid checkpointing, 5-qid end-of-shard determinism spot-check,\
    \ and full consensus_telemetry.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting\
    \ instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score\
    \ and every other *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks\
    \ include every existing test that imports a changed module. If there is nothing to check, or a check did not run, the\
    \ gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository\
    \ health run. Run it after the gating checks, with a time limit. The artifact field health_run is required: record what\
    \ ran, and every failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock\
    \ timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass or fail, and\
    \ new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts\
    \ and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in\
    \ every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/inference/logits_shard_v822.py\
    \ and python/carnot/reporting/logits_shard_runner_v822.py (READ-ONLY reference pattern)\n- python/carnot/reporting/runtime_determinism_9748.py\
    \ (Exp9748 qualified runtime/consensus helper)\n- results/experiment_9748_v824_runtime_determinism.json (qualified_runtime_config_pad1024\
    \ and execution_mode)\n- results/experiment_9750_v824_ragtruth_cohort_authority.json (shard_b_roster_reference)\n- openspec/capabilities/research-reporting/spec.md\n\
    \nTASK:\n\nExp9752: Collect deterministic L_pad=1024 frozen unsloth/Qwen3.8-27B-GGUF teacher-forced logits for Shard B\
    \ (qids 100:200, 100 qids / 300 answers) using Exp9748's exact qualified_runtime_config_pad1024 (single_pass or consensus_3of7),\
    \ with per-qid checkpointing, designated raw vector archival, and a 5-qid end-of-shard determinism spot-check. Deliver\
    \ results/experiment_9752_v824_ragtruth_logits_b.json.\n1. NON-MUTATION RULE: Do NOT modify pre-existing files. Create\
    \ ONLY new V824-owned files for Shard B (reusing a clean shared V824 shard library if created by Shard A, without modifying\
    \ older milestones):\n   - python/carnot/reporting/ragtruth_logits_b_v824.py\n   - scripts/experiments/experiment_9752_v824_ragtruth_logits_b.py\n\
    \   - tests/python/test_ragtruth_logits_b_v824_9752.py\n2. Authenticate Exp9748 (runtime_determinism_ready_score==1, pad1024_ready_score==1)\
    \ and Exp9750 (cohort_authority_ready_score==1) and load ONLY shard_b_roster_reference (ZERO label access).\n3. Run under\
    \ exclusive GpuLease on Exp9748's verified device using Exp9748's exact execution_mode (single_pass or consensus_3of7),\
    \ env vars, llama_kwargs, and L_pad=1024 right-padding. Extract the exact Exp9126 7 answer-level features (mean/max/std\
    \ nll, mean entropy, mean marginal_energy, mean/max spill) plus token length and SHA256 of answer logit slices, persisting\
    \ per-qid checkpoints atomically after every qid.\n4. Save designated raw answer logit vectors for cold recompute in Exp9754\
    \ (first 10 qids of the shard = 30 answers) and run a 5-qid end-of-shard bit-exact determinism spot-check (requiring max_abs_diff\
    \ == 0.000000).\n5. Record full consensus_telemetry (mean_passes_per_call, max_passes_per_call, single_pass_glitches_caught,\
    \ total_raw_forwards), gpu_telemetry, and monotonic phase_timings_s. Stop live GPU collection by 3300s if needed; NEVER\
    \ emit blocked_* after live GPU forwards (emit complete_positive_v824_ragtruth_logits_b or complete_null_v824_ragtruth_logits_b).\n\
    6. Enforce gate_policy = current_milestone_only_v1 with 100.0 percent owned statement coverage, ruff, strict mypy, spec\
    \ coverage, and 180s non-blocking health_run.\nMODEL_SPECS: [unsloth/Qwen3.8-27B-GGUF Q4_K_M]. Requested inference_substrate_class:\
    \ model_load_no_generation. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`)\
    \ at each phase boundary, before and after every call that can take minutes (model load, forward pass, benchmark, or subprocess),\
    \ and inside any long loop with a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over\
    \ 200 lines in chunks of at most 200 lines with a progress message between tool calls. Never write one huge file in one\
    \ tool call.\n2. Update openspec/capabilities/research-reporting/spec.md with REQ-REPORT-9752-* and SCENARIO-REPORT-9752-*.\n\
    3. Implement the V824 Shard B module, script, and unit tests in <=200-line chunks with local fixtures and zero wall-clock\
    \ assertions.\n4. Run live GPU collection over all 100 qids / 300 answers, printing a flushed progress line after every\
    \ 5 qids (and at least every 60 seconds), followed by the 5-qid end-of-shard determinism spot-check.\n5. Run gating checks\
    \ (owned pytest 100.0 percent coverage, ruff check/format, strict mypy, spec coverage) followed by the 180s non-blocking\
    \ health_run.\n6. Offload per-answer feature tables to hashed sidecars (<10 MB primary JSON), run scripts/adversarial_verify.py\
    \ and scripts/verdict_row_consistency_lint.py --strict, publish atomically, and reconcile specs/ops.\n\nREQUIRED ARTIFACT\
    \ FIELDS:\n- experiment_id (9752), milestone (2026.12.824), task_id (exp9752-ragtruth-logits-b), run_date, duration_s,\
    \ phase_timings_s, task_classification (compute_bound), random_seed, reproducibility_checksum, MODEL_SPECS, inference_substrate,\
    \ inference_substrate_class (model_load_no_generation), generated_tokens (0), verifier_is_oracle (false), concurrent_model_count\
    \ (1), runner_identity, gpu_telemetry.\n- gate_policy: current_milestone_only_v1.\n- health_run: object with ran, passed,\
    \ failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v824_ragtruth_logits_b or complete_null_v824_ragtruth_logits_b.\n\
    - verdict_class: positive | null | disqualified | blocked | partial.\n- logits_b_ready_score: integer 0/1.\n- qualified_runtime_config_pad1024,\
    \ execution_mode, consensus_telemetry, qid_count (100), response_count (300), spot_check_max_abs_diff (0.0), features_reference,\
    \ raw_vectors_reference, rows, per_unit_rows, gate_check_summary, owned_statement_coverage, current_work_receipts.\n\n\
    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9752_v824_ragtruth_logits_b.py\
    \ --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9753-ragtruth-logits-c
  title: 'Exp9753: Collect deterministic L_pad=1024 frozen Qwen3.8-27B logits for unexposed RAGTruth Shard C (qids 200:300,
    300 answers) under Exp9748 verified runtime'
  phase: 2
  track: inference
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 35
  per_unit_rows: true
  milestone: 2026.12.824
  deliverable: results/experiment_9753_v824_ragtruth_logits_c.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9748-runtime-determinism
    artifact_field: runtime_determinism_ready_score
    op: ==
    value: 1
  - upstream: exp9748-runtime-determinism
    artifact_field: pad1024_ready_score
    op: ==
    value: 1
  - upstream: exp9750-ragtruth-cohort-authority
    artifact_field: cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9716-logits-c
    verdict: blocked_gate_check_failed
    addressed_by: In V821, Exp9716 gate-blocked on Exp9712 CPU-alignment; V824 introduces Shard C (100 qids / 300 answers)
      on the unexposed 3-task RAGTruth cohort under Exp9748's 0-mismatch runtime so each L_pad=1024 shard stays comfortably
      inside the 3300s cap even under consensus_3of7.
    retire_if_same_verdict: true
  - experiment_id: exp9704-logits-c
    verdict: blocked_gate_check_failed
    addressed_by: In V820, exp9704-logits-c (results/experiment_9704_logits_c.json, sha256:839d2ac7ee74cb67370c39278daa69b0400b4ee02d65d5e14df3ec3969f74ff3)
      gate-blocked because Exp9700 returned logit_runtime_ready_score=0 on 3/83 sporadic CUDA Graph/fused-cache glitches.
      Exp9712 resolves determinism via a 5-rung 20-repeat canary and isolated CPU reference before unlocking Exp9716.
    retire_if_same_verdict: true
  - experiment_id: exp9692-logits-c
    verdict: blocked_gate_check_failed
    addressed_by: In V819, exp9692-logits-c was gate-blocked behind exp9689-logit-runtime (logit_runtime_ready_score=0 due
      to unpadded cross-bucket rows). V820 Exp9700 qualifies fixed-length right-padded (L_pad=256) single-pass cuda_cublas_fp32
      forwards (bit-exact 0.00000 across all cutoffs, ~0.65s/answer), unlocking exp9704-logits-c to collect shard C (qids
      200:300) cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9679-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V818, exp9679-logits-c was pre-emptively skipped behind Exp9674 (diagnosis_ready_score=0 on cross-bucket
      raw_parity) and Exp9676 (blocked_gate_check_failed). In V819, Exp9687 resolves Exp9674's cross-bucket GEMM kernel-dispatch
      conflation via separated same-length causal prefix invariance + cross-bucket metric invariance and real compiled FP32
      cuBLAS runtime flags, unlocking Exp9689 and this task under gate_policy=current_milestone_only_v1.
    retire_if_same_verdict: true
  - experiment_id: exp9666-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V817, pre-emptively skipped behind Exp9663/Exp9661. In V818, Exp9674 qualifies single-pass unchunked
      n_batch=1024 qwen35 runtime and Exp9676 qualifies all three shard budgets, unblocking shard collection.
    retire_if_same_verdict: true
  - experiment_id: exp9653-logits-c
    verdict: blocked_gate_check_failed
    addressed_by: In V816, this task was pre-emptively gate-blocked solely because Exp9647 (sha256:b9f9760478c51e0b663245accaa88c15311ba0168c96b6d49f48023b9ec7ee79)
      modified historical_contract_inputs.py and timed out on direct_importers (1800.08s, contract_ready_score=0), cascade-blocking
      Exp9648-Exp9658. In V817, Exp9660 keeps historical_contract_inputs.py read-only (mirroring V815 Exp9633's 26.7s pass),
      unlocking Exp9661 qwen35 chunk-parity diagnosis and downstream frozen Qwen3.8-27B collection and evaluation.
    retire_if_same_verdict: true
  - experiment_id: exp9640-logits-c
    verdict: blocked_gate_check_failed
    addressed_by: In V815, exp9640-logits-c (sha256:677f1aaff70be599d66aef061007ff6f6b2f86b6b0c3a6fdde44ef97e4cd3a24) failed
      conductor pre-gate solely because Exp9637 returned logit_runtime_ready_score=0 on qwen35 serial-vs-chunk128 parity.
      In V816, Exp9648 isolates the qwen35 cause and Exp9650 qualifies qualified_runtime_config before exp9653-logits-c runs.
    retire_if_same_verdict: true
  - experiment_id: exp9626-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V814, exp9626-logits-c cascade-skipped behind Exp9619's pre-unblock .git/index.lock pre-test timeout.
      In V815, the stale lock is cleared and Phase 1 (Exp9633-Exp9635) runs natively under VALIDATION GATE POLICY (current_milestone_only_v1),
      unblocking Phase 2-4 execution cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9612-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9612-logits-c cascade-skipped after ungated exp9605-contract
      retired on 3x 1200s sequential (-n 0) smart-subset pre-test timeouts caused by uncommitted V811-V812 test files. V814
      unblocks exp9619-contract via pre-activation checkpoint commit, lean <200-line v812_contract thin wrappers, and <180s
      owned tests so all downstream V814 gates evaluate against fresh V814 artifacts.
    retire_if_same_verdict: true
  - experiment_id: exp9598-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9598-logits-c cascade-skipped behind exp9591-contract and exp9595-logit-runtime. V813 unblocks Phase 1 and Exp9609
      first.
    retire_if_same_verdict: true
  - experiment_id: exp9584-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V811, Exp9584 cascade-skipped behind Exp9579 after Exp9577 timed out on unsplit owned_tests and 8-worker
      coverage-traced reporting shards. V812 unblocks Phase 1 via Exp9591-Exp9593 (split owned/contract shards, non-owning
      --no-cov, max_workers=12).
    retire_if_same_verdict: true
  - experiment_id: exp9570-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V810, exp9570-logits-c cascade-skipped solely because upstream exp9567-logit-runtime was blocked by exp9564/exp9565.
      Exp9578-Exp9579 remediate and qualify the full three-lane union to unblock Exp9581-Exp9584.
    retire_if_same_verdict: true
  - experiment_id: exp9556-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V809, exp9556-logits-c cascade-skipped solely because upstream exp9553-logit-runtime pre-gate blocked
      on exp9551-forward-qualification. Exp9564-Exp9565 remediate and qualify the full union to unblock Exp9567-Exp9570.
    retire_if_same_verdict: true
  - experiment_id: exp9542-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V808, exp9542-logits-c cascade-skipped solely because exp9535-contract disqualified on 3 uncovered Attempt-1
      CLI lines and Attempt-2 tail-straggler timeout despite passing 29/29 shards. Exp9549 enforces a <15s pre-flight 100%
      CLI coverage gate, splits v808_contract into two 15-node shards, and schedules parallel shards LPT-first to unblock
      exp9556-logits-c.
    retire_if_same_verdict: true
  - experiment_id: exp9528-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V807, exp9528-logits-c cascade-skipped solely because exp9521-contract disqualified on direct_consumers_v790
      (test_victris_ensemble_selfplay_9286.py:269 still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris
      files (9258, 9272, 9286) into serial_no_trace (29 shards total), unblocking Exp9536-Exp9537 and the Phase 2-4 human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9514-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V806, exp9514-logits-c cascade-skipped after exp9507-contract disqualified solely on 2 Victris shards
      run under 8-worker contention + coverage tracing. Exp9521 runs the 4 Victris shards serially without coverage tracing
      so all 23 consumer shards pass and unblock Phase 2-4.
    retire_if_same_verdict: true
  - experiment_id: exp9500-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V805, exp9500-logits-c skipped on retired upstream after Exp9493 disqualified on the _YAML_CACHE memory-leak
      (+541..+957MB) and mutable-cache bug across 8 historical consumer shards and Exp9494 was refused at pre-gate. In V806,
      Exp9507 repairs both defects first, unblocking Exp9508, Exp9509, and the complete frozen Qwen3.8-27B human-panel pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9486-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V804, exp9486-logits-c pre-emptively gate-skipped (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) after ungated upstream Exp9479 hit the 1200s
      sequential (-n 0) smart-subset pre-test cap (36 uncommitted V789-V793 test files from HEAD ca5b54da3a). V805 preserves
      V804 byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, lands read-only root memoization in Exp9493,
      closes the 4 Exp9326 residuals in Exp9494, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy
      Control ICML 2026 Spotlight reference-policy likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame
      refinement, 2605.27482 E2-LoRA ICML 2026 principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding
      payoff-guided verification allocation, 2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann
      Attention Ising-coupling lead, 2608.27072 Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and
      ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9472-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V803, exp9472-logits-c was pre-emptively skipped (blocked_upstream_retired, experiments_completed=0,
      results/operational_retro_2026_11_803.json sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc)
      because upstream Exp9465 never executed behind the 1200s uncommitted smart-subset pre-test wall (HEAD ca5b54da3a). V804
      preserves V803 byte-for-byte, flags operator pre-test checkpoint relief before activation, isolates V793-V803 with read-only
      root memoization in Exp9479, closes the 4 Exp9326 residuals in Exp9480, and integrates V804 findings (2611.25981 Safe
      Subgame Resolving four-term safety certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise
      conformal risk control, CompCRC additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence
      + OpenReview 2026 KAN risk regimes, 2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507
      Specification-Guided Decoding, 2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty,
      GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9458-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V802, exp9458-logits-c never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9444-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V801, exp9444-logits-c never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9430-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V800, exp9430-logits-c never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9416-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V799, exp9416-logits-c never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9402-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V798, exp9402-logits-c never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9388-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V797, exp9388-logits-c never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9374-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V796, exp9374-logits-c never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9360-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V795, exp9360-logits-c never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9346-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V794, exp9346-logits-c never executed (experiments_completed=0) because the 39-file uncommitted sequential
      (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added test_v793_validation_remediation_9326.py,
      and generation 793 was not yet isolated in historical_contract_inputs.py. V795 preserves V794 bytes, isolates generation
      793 plus read-only root memoization in Exp9353, closes the 4 Exp9326 residuals in Exp9354, and integrates V795 arXiv
      findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404, 2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9332-logits-c
    verdict: blocked_upstream_retired
    addressed_by: exp9332-logits-c pre-emptively gate-blocked in V793 solely because Exp9326 disqualified on 4 residual mechanical
      defects (after passing 12/13 Exp9271 shards). V794 Exp9340 closes all 4 residuals and unblocks Exp9341 -> exp9346-logits-c.
    retire_if_same_verdict: true
  - experiment_id: exp9304-logits-c
    verdict: blocked_upstream_retired
    addressed_by: Exp9304 skipped in V791; V792 Exp9311 cleared 14/14 consumer shards and V793 fixes contract parity so Exp9325-Exp9329
      unblock shard C.
    retire_if_same_verdict: true
  - experiment_id: exp9290-logits-c
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Shard C never executed in V790.
    retire_if_same_verdict: true
  - experiment_id: exp9276-logits-c
    verdict: blocked_upstream_retired
    addressed_by: exp9276-logits-c skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes
      those defects so Exp9283-Exp9287 unblock shard C.
    retire_if_same_verdict: true
  - experiment_id: exp9262-logits-c
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. exp9262-logits-c skipped in V788.
    retire_if_same_verdict: true
  - experiment_id: exp9248-logits-c
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9290 collects all 100 lexical qids 200:300 (300 answers) using frozen Qwen3.8-27B
      teacher-forced forwards after Exp9283-Exp9287 pass.
    retire_if_same_verdict: true
  - experiment_id: exp9234-logits-c
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9234 skipped in V786.
    retire_if_same_verdict: true
  - experiment_id: exp9215-logits-c
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9215 skipped in V784.
    retire_if_same_verdict: true
  - experiment_id: exp9201-logits-c
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9290 executes only after Exp9283 source_ready_score==1 and Exp9287 logit_runtime_ready_score==1
      and shard_feasible_score==1.
    retire_if_same_verdict: true
  - experiment_id: exp9186-logits-c
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. V790 remediates all five Exp9271 shard defects and qualifies full validation before
      shard C collection.
    retire_if_same_verdict: true
  - experiment_id: exp9172-logits-c
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9290 collects all 100 lexical qids 200:300 (300 answers) using frozen Qwen3.8-27B
      teacher-forced forwards.
    retire_if_same_verdict: true
  - experiment_id: exp9158-logits-c
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9290 uses measured shard budgets from Exp9287 with per-qid checkpointing.
    retire_if_same_verdict: true
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nExp9748 qualified a 0-mismatch bit-exact deterministic frozen\
    \ unsloth/Qwen3.8-27B-GGUF (Q4_K_M) runtime at L_pad=1024 (either single_pass flash_attn=True or consensus_3of7 bit-exact\
    \ consensus), and Exp9750 sealed 300 completely unexposed RAGTruth test-split source_ids (900 responses across QA, Data2txt,\
    \ Summary, all <=1024 tokens) into three balanced 100-qid / 300-answer shards.\nThis shard collects Shard C (qids 200:300,\
    \ 100 qids, 300 answers) at L_pad=1024 with ZERO label access, per-qid checkpointing, 5-qid end-of-shard determinism spot-check,\
    \ and full consensus_telemetry.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting\
    \ instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score\
    \ and every other *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks\
    \ include every existing test that imports a changed module. If there is nothing to check, or a check did not run, the\
    \ gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository\
    \ health run. Run it after the gating checks, with a time limit. The artifact field health_run is required: record what\
    \ ran, and every failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock\
    \ timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass or fail, and\
    \ new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts\
    \ and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in\
    \ every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/inference/logits_shard_v822.py\
    \ and python/carnot/reporting/logits_shard_runner_v822.py (READ-ONLY reference pattern)\n- python/carnot/reporting/runtime_determinism_9748.py\
    \ (Exp9748 qualified runtime/consensus helper)\n- results/experiment_9748_v824_runtime_determinism.json (qualified_runtime_config_pad1024\
    \ and execution_mode)\n- results/experiment_9750_v824_ragtruth_cohort_authority.json (shard_c_roster_reference)\n- openspec/capabilities/research-reporting/spec.md\n\
    \nTASK:\n\nExp9753: Collect deterministic L_pad=1024 frozen unsloth/Qwen3.8-27B-GGUF teacher-forced logits for Shard C\
    \ (qids 200:300, 100 qids / 300 answers) using Exp9748's exact qualified_runtime_config_pad1024 (single_pass or consensus_3of7),\
    \ with per-qid checkpointing, designated raw vector archival, and a 5-qid end-of-shard determinism spot-check. Deliver\
    \ results/experiment_9753_v824_ragtruth_logits_c.json.\n1. NON-MUTATION RULE: Do NOT modify pre-existing files. Create\
    \ ONLY new V824-owned files for Shard C (reusing a clean shared V824 shard library if created by Shard A, without modifying\
    \ older milestones):\n   - python/carnot/reporting/ragtruth_logits_c_v824.py\n   - scripts/experiments/experiment_9753_v824_ragtruth_logits_c.py\n\
    \   - tests/python/test_ragtruth_logits_c_v824_9753.py\n2. Authenticate Exp9748 (runtime_determinism_ready_score==1, pad1024_ready_score==1)\
    \ and Exp9750 (cohort_authority_ready_score==1) and load ONLY shard_c_roster_reference (ZERO label access).\n3. Run under\
    \ exclusive GpuLease on Exp9748's verified device using Exp9748's exact execution_mode (single_pass or consensus_3of7),\
    \ env vars, llama_kwargs, and L_pad=1024 right-padding. Extract the exact Exp9126 7 answer-level features (mean/max/std\
    \ nll, mean entropy, mean marginal_energy, mean/max spill) plus token length and SHA256 of answer logit slices, persisting\
    \ per-qid checkpoints atomically after every qid.\n4. Save designated raw answer logit vectors for cold recompute in Exp9754\
    \ (first 10 qids of the shard = 30 answers) and run a 5-qid end-of-shard bit-exact determinism spot-check (requiring max_abs_diff\
    \ == 0.000000).\n5. Record full consensus_telemetry (mean_passes_per_call, max_passes_per_call, single_pass_glitches_caught,\
    \ total_raw_forwards), gpu_telemetry, and monotonic phase_timings_s. Stop live GPU collection by 3300s if needed; NEVER\
    \ emit blocked_* after live GPU forwards (emit complete_positive_v824_ragtruth_logits_c or complete_null_v824_ragtruth_logits_c).\n\
    6. Enforce gate_policy = current_milestone_only_v1 with 100.0 percent owned statement coverage, ruff, strict mypy, spec\
    \ coverage, and 180s non-blocking health_run.\nMODEL_SPECS: [unsloth/Qwen3.8-27B-GGUF Q4_K_M]. Requested inference_substrate_class:\
    \ model_load_no_generation. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`)\
    \ at each phase boundary, before and after every call that can take minutes (model load, forward pass, benchmark, or subprocess),\
    \ and inside any long loop with a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over\
    \ 200 lines in chunks of at most 200 lines with a progress message between tool calls. Never write one huge file in one\
    \ tool call.\n2. Update openspec/capabilities/research-reporting/spec.md with REQ-REPORT-9753-* and SCENARIO-REPORT-9753-*.\n\
    3. Implement the V824 Shard C module, script, and unit tests in <=200-line chunks with local fixtures and zero wall-clock\
    \ assertions.\n4. Run live GPU collection over all 100 qids / 300 answers, printing a flushed progress line after every\
    \ 5 qids (and at least every 60 seconds), followed by the 5-qid end-of-shard determinism spot-check.\n5. Run gating checks\
    \ (owned pytest 100.0 percent coverage, ruff check/format, strict mypy, spec coverage) followed by the 180s non-blocking\
    \ health_run.\n6. Offload per-answer feature tables to hashed sidecars (<10 MB primary JSON), run scripts/adversarial_verify.py\
    \ and scripts/verdict_row_consistency_lint.py --strict, publish atomically, and reconcile specs/ops.\n\nREQUIRED ARTIFACT\
    \ FIELDS:\n- experiment_id (9753), milestone (2026.12.824), task_id (exp9753-ragtruth-logits-c), run_date, duration_s,\
    \ phase_timings_s, task_classification (compute_bound), random_seed, reproducibility_checksum, MODEL_SPECS, inference_substrate,\
    \ inference_substrate_class (model_load_no_generation), generated_tokens (0), verifier_is_oracle (false), concurrent_model_count\
    \ (1), runner_identity, gpu_telemetry.\n- gate_policy: current_milestone_only_v1.\n- health_run: object with ran, passed,\
    \ failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v824_ragtruth_logits_c or complete_null_v824_ragtruth_logits_c.\n\
    - verdict_class: positive | null | disqualified | blocked | partial.\n- logits_c_ready_score: integer 0/1.\n- qualified_runtime_config_pad1024,\
    \ execution_mode, consensus_telemetry, qid_count (100), response_count (300), spot_check_max_abs_diff (0.0), features_reference,\
    \ raw_vectors_reference, rows, per_unit_rows, gate_check_summary, owned_statement_coverage, current_work_receipts.\n\n\
    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9753_v824_ragtruth_logits_c.py\
    \ --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9754-ragtruth-admission
  title: 'Exp9754: Admit the exact 300-qid / 900-answer unexposed 3-task RAGTruth cohort from Shards A/B/C with cold raw-vector
    recompute and static/online feature views'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.824
  deliverable: results/experiment_9754_v824_ragtruth_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9751-ragtruth-logits-a
    artifact_field: logits_a_ready_score
    op: ==
    value: 1
  - upstream: exp9752-ragtruth-logits-b
    artifact_field: logits_b_ready_score
    op: ==
    value: 1
  - upstream: exp9753-ragtruth-logits-c
    artifact_field: logits_c_ready_score
    op: ==
    value: 1
  - upstream: exp9750-ragtruth-cohort-authority
    artifact_field: cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9741-ragtruth-admission
    verdict: complete_blocked_conductor_skip
    addressed_by: In V823, Exp9741 was pre-emptively skipped when Exp9739/Exp9740 gate-blocked on Exp9736/Exp9738. V824 closes
      both prerequisites in Exp9748 and Exp9750 and admits all three balanced 100-qid shards (Exp9751-Exp9753).
    retire_if_same_verdict: true
  - experiment_id: exp9717-logit-admission
    verdict: blocked_gate_check_failed
    addressed_by: In V821, Exp9717 was pre-emptively gate-blocked after Exp9714-Exp9716 blocked on Exp9712. Exp9724 closes
      Exp9712's single CPU-alignment residual, unlocking Exp9726-Exp9729.
    retire_if_same_verdict: true
  - experiment_id: exp9705-logit-admission
    verdict: blocked_gate_check_failed
    addressed_by: In V820, exp9705-logit-admission pre-emptively skipped behind exp9702/exp9703/exp9704 after Exp9700 returned
      logit_runtime_ready_score=0. Exp9712 fixes the sporadic L_pad=256 CUDA Graph/fused-cache glitch to unlock Exp9714-Exp9716
      and Exp9717.
    retire_if_same_verdict: true
  - experiment_id: exp9693-logit-admission
    verdict: blocked_gate_check_failed
    addressed_by: In V819, exp9693-logit-admission was cascade-blocked behind exp9689-logit-runtime. V820 Exp9700 qualifies
      fixed-length right-padded (L_pad=256) single-pass forwards, unlocking Exp9702-Exp9704 and exact 900-answer admission
      in Exp9705.
    retire_if_same_verdict: true
  - experiment_id: exp9680-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V818, exp9680-logit-admission was pre-emptively skipped behind Exp9674 (diagnosis_ready_score=0 on cross-bucket
      raw_parity) and Exp9676 (blocked_gate_check_failed). In V819, Exp9687 resolves Exp9674's cross-bucket GEMM kernel-dispatch
      conflation via separated same-length causal prefix invariance + cross-bucket metric invariance and real compiled FP32
      cuBLAS runtime flags, unlocking Exp9689 and this task under gate_policy=current_milestone_only_v1.
    retire_if_same_verdict: true
  - experiment_id: exp9667-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V817, pre-emptively skipped behind Exp9664-Exp9666/Exp9661. Unblocked in V818 once Exp9674/Exp9676 qualify
      single-pass n_batch=1024 qwen35 runtime and Shards A/B/C complete.
    retire_if_same_verdict: true
  - experiment_id: exp9654-logit-admission
    verdict: blocked_gate_check_failed
    addressed_by: In V816, this task was pre-emptively gate-blocked solely because Exp9647 (sha256:b9f9760478c51e0b663245accaa88c15311ba0168c96b6d49f48023b9ec7ee79)
      modified historical_contract_inputs.py and timed out on direct_importers (1800.08s, contract_ready_score=0), cascade-blocking
      Exp9648-Exp9658. In V817, Exp9660 keeps historical_contract_inputs.py read-only (mirroring V815 Exp9633's 26.7s pass),
      unlocking Exp9661 qwen35 chunk-parity diagnosis and downstream frozen Qwen3.8-27B collection and evaluation.
    retire_if_same_verdict: true
  - experiment_id: exp9641-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V815, exp9641-logit-admission cascade-skipped after Exp9637 returned logit_runtime_ready_score=0 on qwen35
      serial-vs-chunk128 parity. V816 fixes runtime qualification via Exp9648+Exp9650 so Exp9651-Exp9653 collect all 900 answers
      for Exp9654.
    retire_if_same_verdict: true
  - experiment_id: exp9627-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V814, exp9627-logit-admission cascade-skipped behind Exp9619's pre-unblock .git/index.lock pre-test timeout.
      In V815, the stale lock is cleared and Phase 1 (Exp9633-Exp9635) runs natively under VALIDATION GATE POLICY (current_milestone_only_v1),
      unblocking Phase 2-4 execution cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9613-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9613-logit-admission cascade-skipped after ungated exp9605-contract
      retired on 3x 1200s sequential (-n 0) smart-subset pre-test timeouts caused by uncommitted V811-V812 test files. V814
      unblocks exp9619-contract via pre-activation checkpoint commit, lean <200-line v812_contract thin wrappers, and <180s
      owned tests so all downstream V814 gates evaluate against fresh V814 artifacts.
    retire_if_same_verdict: true
  - experiment_id: exp9599-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9599-logit-admission cascade-skipped behind exp9596-logits-a, exp9597-logits-b, and exp9598-logits-c. V813 unblocks
      Phase 1-2 first.
    retire_if_same_verdict: true
  - experiment_id: exp9585-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V811, Exp9585 cascade-skipped behind Exp9579 after Exp9577 timed out on unsplit owned_tests and 8-worker
      coverage-traced reporting shards. V812 unblocks Phase 1 via Exp9591-Exp9593 (split owned/contract shards, non-owning
      --no-cov, max_workers=12).
    retire_if_same_verdict: true
  - experiment_id: exp9571-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V810, exp9571-logit-admission cascade-skipped solely because upstream shards exp9568-exp9570 were blocked
      by exp9564/exp9565. Exp9578-Exp9579 remediate and qualify the full union to unblock Exp9581-Exp9585.
    retire_if_same_verdict: true
  - experiment_id: exp9557-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V809, exp9557-logit-admission cascade-skipped solely because upstream logit shards exp9554-exp9556 were
      blocked by exp9551. Exp9564-Exp9565 remediate and qualify the full union to unblock Exp9567-Exp9571.
    retire_if_same_verdict: true
  - experiment_id: exp9543-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V808, exp9543-logit-admission cascade-skipped solely because exp9535-contract disqualified on 3 uncovered
      Attempt-1 CLI lines and Attempt-2 tail-straggler timeout despite passing 29/29 shards. Exp9549 enforces a <15s pre-flight
      100% CLI coverage gate, splits v808_contract into two 15-node shards, and schedules parallel shards LPT-first to unblock
      exp9557-logit-admission.
    retire_if_same_verdict: true
  - experiment_id: exp9529-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V807, exp9529-logit-admission cascade-skipped solely because exp9521-contract disqualified on direct_consumers_v790
      (test_victris_ensemble_selfplay_9286.py:269 still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris
      files (9258, 9272, 9286) into serial_no_trace (29 shards total), unblocking Exp9536-Exp9537 and the Phase 2-4 human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9515-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V806, exp9515-logit-admission cascade-skipped after exp9507-contract disqualified solely on 2 Victris
      shards run under 8-worker contention + coverage tracing. Exp9521 runs the 4 Victris shards serially without coverage
      tracing so all 23 consumer shards pass and unblock Phase 2-4.
    retire_if_same_verdict: true
  - experiment_id: exp9501-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V805, exp9501-logit-admission skipped on retired upstream after Exp9493 disqualified on the _YAML_CACHE
      memory-leak (+541..+957MB) and mutable-cache bug across 8 historical consumer shards and Exp9494 was refused at pre-gate.
      In V806, Exp9507 repairs both defects first, unblocking Exp9508, Exp9509, and the complete frozen Qwen3.8-27B human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9487-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V804, exp9487-logit-admission pre-emptively gate-skipped (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) after ungated upstream Exp9479 hit the 1200s
      sequential (-n 0) smart-subset pre-test cap (36 uncommitted V789-V793 test files from HEAD ca5b54da3a). V805 preserves
      V804 byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, lands read-only root memoization in Exp9493,
      closes the 4 Exp9326 residuals in Exp9494, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy
      Control ICML 2026 Spotlight reference-policy likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame
      refinement, 2605.27482 E2-LoRA ICML 2026 principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding
      payoff-guided verification allocation, 2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann
      Attention Ising-coupling lead, 2608.27072 Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and
      ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9473-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V803, exp9473-logit-admission was pre-emptively skipped (blocked_upstream_retired, experiments_completed=0,
      results/operational_retro_2026_11_803.json sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc)
      because upstream Exp9465 never executed behind the 1200s uncommitted smart-subset pre-test wall (HEAD ca5b54da3a). V804
      preserves V803 byte-for-byte, flags operator pre-test checkpoint relief before activation, isolates V793-V803 with read-only
      root memoization in Exp9479, closes the 4 Exp9326 residuals in Exp9480, and integrates V804 findings (2611.25981 Safe
      Subgame Resolving four-term safety certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise
      conformal risk control, CompCRC additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence
      + OpenReview 2026 KAN risk regimes, 2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507
      Specification-Guided Decoding, 2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty,
      GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9459-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V802, exp9459-logit-admission never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9445-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V801, exp9445-logit-admission never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9431-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V800, exp9431-logit-admission never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9417-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V799, exp9417-logit-admission never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9403-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V798, exp9403-logit-admission never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9389-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V797, exp9389-logit-admission never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9375-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V796, exp9375-logit-admission never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9361-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V795, exp9361-logit-admission never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9347-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V794, exp9347-logit-admission never executed (experiments_completed=0) because the 39-file uncommitted
      sequential (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added
      test_v793_validation_remediation_9326.py, and generation 793 was not yet isolated in historical_contract_inputs.py.
      V795 preserves V794 bytes, isolates generation 793 plus read-only root memoization in Exp9353, closes the 4 Exp9326
      residuals in Exp9354, and integrates V795 arXiv findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404,
      2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9333-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: exp9333-logit-admission pre-emptively gate-blocked in V793 solely because Exp9326 disqualified on 4 residual
      mechanical defects (after passing 12/13 Exp9271 shards). V794 Exp9340 closes all 4 residuals and unblocks Exp9341 ->
      exp9347-logit-admission.
    retire_if_same_verdict: true
  - experiment_id: exp9305-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: Exp9305 skipped in V791; V792 Exp9311 cleared 14/14 consumer shards and V793 fixes contract parity so Exp9325-Exp9332
      unblock exact 900-answer admission.
    retire_if_same_verdict: true
  - experiment_id: exp9291-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Cohort admission never executed in V790.
    retire_if_same_verdict: true
  - experiment_id: exp9277-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: Exp9277 skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes those defects
      so Exp9288-Exp9290 feed Exp9291.
    retire_if_same_verdict: true
  - experiment_id: exp9263-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9263 skipped in V788.
    retire_if_same_verdict: true
  - experiment_id: exp9235-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9235 skipped in V786.
    retire_if_same_verdict: true
  - experiment_id: exp9216-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9216 skipped in V784.
    retire_if_same_verdict: true
  - experiment_id: exp9202-logit-admission
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9291 gates on all three V790 shard readiness scores.
    retire_if_same_verdict: true
  - experiment_id: exp9187-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9291 admits exactly 900 answers / 300 qids without dropping or substituting rows.
    retire_if_same_verdict: true
  - experiment_id: exp9173-logit-admission
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9291 retains separate static TRAIN150 and online TRAIN100 views plus token-entropy
      sequences for CES.
    retire_if_same_verdict: true
  - experiment_id: exp9159-logit-admission
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9291 cold-recomputes raw-vector statistics and verifies exact model custody hashes.
    retire_if_same_verdict: true
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nExp9751, Exp9752, and Exp9753 collected deterministic L_pad=1024\
    \ frozen unsloth/Qwen3.8-27B-GGUF logits for all 300 unexposed RAGTruth test-split source_ids (900 responses across QA,\
    \ Data2txt, Summary) under Exp9748's 0-mismatch runtime. Exp9754 unifies and admits the exact 300-qid / 900-answer cohort,\
    \ cold-recomputes designated raw vectors from all three shards, verifies zero missing/duplicate rows and zero label leakage,\
    \ and emits separate static and online feature views.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy\
    \ overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts,\
    \ including contract_ready_score and every other *_ready_score, depend only on checks of the code that this milestone\
    \ creates or changes. Those checks include every existing test that imports a changed module. If there is nothing to check,\
    \ or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\
    \ suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact field health_run\
    \ is required: record what ran, and every failure and timeout. A health run result never changes a gate, a verdict, or\
    \ a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never\
    \ part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a\
    \ gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/logit_admission_v822.py\
    \ and logit_admission_runner_v822.py (READ-ONLY reference)\n- results/experiment_9750_v824_ragtruth_cohort_authority.json\n\
    - results/experiment_9751_v824_ragtruth_logits_a.json, results/experiment_9752_v824_ragtruth_logits_b.json, results/experiment_9753_v824_ragtruth_logits_c.json\n\
    - openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9754: Admit the exact 300-qid / 900-answer unexposed\
    \ RAGTruth cohort from Shards A/B/C (Exp9751-Exp9753), cold-recompute all 90 designated raw answer vectors (30 per shard),\
    \ verify exact role/task_type/hash integrity with zero label access, and publish unified static and online feature tables.\
    \ Deliver results/experiment_9754_v824_ragtruth_admission.json.\n1. NON-MUTATION RULE: Do NOT modify any pre-existing\
    \ file. Create ONLY new V824-owned files:\n   - python/carnot/reporting/ragtruth_admission_v824.py\n   - scripts/experiments/experiment_9754_v824_ragtruth_admission.py\n\
    \   - tests/python/test_ragtruth_admission_v824_9754.py\n2. Authenticate Exp9750 (cohort_authority_ready_score==1, independent_cohort_verified==True)\
    \ and Exp9751/Exp9752/Exp9753 (logits_a/b/c_ready_score==1, spot_check_max_abs_diff==0.0, matching qualified_runtime_config_pad1024\
    \ and execution_mode).\n3. Verify exact 300 unique qids / 900 unique answers matching Exp9750's public_roster_reference\
    \ (exact task_type distribution across QA/Data2txt/Summary, zero NaN/Inf, zero label fields).\n4. Cold-recompute Exp9126's\
    \ 7 answer features from all 90 archived raw answer logit vectors across Shards A/B/C and assert max_abs_recompute_diff\
    \ <= 1e-6.\n5. Publish hashed static_features_reference (TRAIN150/CAL50/TEST100) and online_features_reference (TRAIN100/10x5\
    \ streams/CAL50/TEST100) without opening Exp9750's evaluator_label_reference.\n6. Enforce gate_policy = current_milestone_only_v1\
    \ with 100.0 percent owned statement coverage, zero pre-existing importers, ruff, strict mypy, spec coverage, monotonic\
    \ phase_timings_s, <10 MB primary JSON, and 180s non-blocking health_run.\nMODEL_SPECS: []. Requested inference_substrate_class:\
    \ no_model_load. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`)\
    \ at each phase boundary, before and after every call that can take minutes (model load, forward pass, benchmark, or subprocess),\
    \ and inside any long loop with a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over\
    \ 200 lines in chunks of at most 200 lines with a progress message between tool calls. Never write one huge file in one\
    \ tool call.\n2. Update openspec/capabilities/research-reporting/spec.md with REQ-REPORT-9754-* and SCENARIO-REPORT-9754-*.\n\
    3. Implement the V824 admission module, script, and tests in <=200-line chunks with local fixtures and zero wall-clock\
    \ assertions.\n4. Run admission, cold-recompute verification, and hashed static/online feature view publication.\n5. Run\
    \ gating checks (owned pytest 100.0 percent coverage, zero pre-existing importers, ruff check/format, strict mypy, spec\
    \ coverage) followed by the 180s non-blocking health_run.\n6. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py\
    \ --strict, publish atomically, and reconcile specs/ops.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9754), milestone\
    \ (2026.12.824), task_id (exp9754-ragtruth-admission), run_date, duration_s, phase_timings_s, task_classification (synthesis_only),\
    \ random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_deterministic_admission_v824), inference_substrate_class\
    \ (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n- health_run:\
    \ object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v824_ragtruth_admission\
    \ or complete_null_v824_ragtruth_admission.\n- verdict_class: positive | null | disqualified | blocked | partial.\n- admission_ready_score:\
    \ integer 0/1.\n- admitted_question_count (300), admitted_response_count (900), task_type_counts, independent_cohort_verified\
    \ (true), max_abs_recompute_diff, static_features_reference, online_features_reference, consensus_summary, rows, per_unit_rows,\
    \ gate_check_summary, owned_statement_coverage, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_9754_v824_ragtruth_admission.py --date {date}\nDo NOT push. Do NOT\
    \ modify scripts/research_conductor.py."
- id: exp9755-prospective-static-energy
  title: 'Exp9755: Fit and seal 7 prospective calibrated binary-energy arms (primary raw_energy [0,4,5,6] + controls + 1D-KAN
    TSL 2503.01195) on unexposed RAGTruth TRAIN150/CAL50'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.824
  deliverable: results/experiment_9755_v824_prospective_static_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9754-ragtruth-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9747-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9742-prospective-static-energy
    verdict: complete_blocked_conductor_skip
    addressed_by: In V823, Exp9742 was skipped upstream of Exp9741. V824 unblocks admission via Exp9748 and Exp9750-Exp9754
      so blind TRAIN150/CAL50 prospective raw_energy fitting runs cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9718-static-energy
    verdict: blocked_gate_check_failed
    addressed_by: In V821, Exp9718 was pre-emptively gate-blocked behind Exp9717/Exp9712. Exp9724 resolves Exp9712's single
      CPU-alignment residual, unlocking Exp9726-Exp9730.
    retire_if_same_verdict: true
  - experiment_id: exp9706-static-energy
    verdict: blocked_gate_check_failed
    addressed_by: In V820, exp9706-static-energy pre-emptively skipped behind exp9705-logit-admission after Exp9700 returned
      logit_runtime_ready_score=0. Exp9712 resolves L_pad=256 CUDA determinism to unlock Exp9714-Exp9717 and Exp9718.
    retire_if_same_verdict: true
  - experiment_id: exp9694-static-energy
    verdict: blocked_gate_check_failed
    addressed_by: In V819, exp9694-static-energy was cascade-blocked behind exp9689-logit-runtime. V820 Exp9700 qualifies
      fixed-length right-padded (L_pad=256) single-pass forwards, unlocking Exp9705 admission and Exp9706 five-arm static
      calibrated binary-energy fitting.
    retire_if_same_verdict: true
  - experiment_id: exp9681-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V818, exp9681-static-energy was pre-emptively skipped behind Exp9674 (diagnosis_ready_score=0 on cross-bucket
      raw_parity) and Exp9676 (blocked_gate_check_failed). In V819, Exp9687 resolves Exp9674's cross-bucket GEMM kernel-dispatch
      conflation via separated same-length causal prefix invariance + cross-bucket metric invariance and real compiled FP32
      cuBLAS runtime flags, unlocking Exp9689 and this task under gate_policy=current_milestone_only_v1.
    retire_if_same_verdict: true
  - experiment_id: exp9668-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V817, pre-emptively skipped behind Exp9667/Exp9661. Unblocked in V818 once Exp9674-Exp9680 admit the
      900-answer single-pass cohort.
    retire_if_same_verdict: true
  - experiment_id: exp9655-static-energy
    verdict: blocked_gate_check_failed
    addressed_by: In V816, this task was pre-emptively gate-blocked solely because Exp9647 (sha256:b9f9760478c51e0b663245accaa88c15311ba0168c96b6d49f48023b9ec7ee79)
      modified historical_contract_inputs.py and timed out on direct_importers (1800.08s, contract_ready_score=0), cascade-blocking
      Exp9648-Exp9658. In V817, Exp9660 keeps historical_contract_inputs.py read-only (mirroring V815 Exp9633's 26.7s pass),
      unlocking Exp9661 qwen35 chunk-parity diagnosis and downstream frozen Qwen3.8-27B collection and evaluation.
    retire_if_same_verdict: true
  - experiment_id: exp9642-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V815, exp9642-static-energy cascade-skipped behind Exp9637's qwen35 parity block. V816 unblocks runtime
      qualification via Exp9648+Exp9650 and full cohort admission in Exp9654 before Exp9655 runs.
    retire_if_same_verdict: true
  - experiment_id: exp9628-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V814, exp9628-static-energy cascade-skipped behind Exp9619's pre-unblock .git/index.lock pre-test timeout.
      In V815, the stale lock is cleared and Phase 1 (Exp9633-Exp9635) runs natively under VALIDATION GATE POLICY (current_milestone_only_v1),
      unblocking Phase 2-4 execution cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9614-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9614-static-energy cascade-skipped after ungated exp9605-contract
      retired on 3x 1200s sequential (-n 0) smart-subset pre-test timeouts caused by uncommitted V811-V812 test files. V814
      unblocks exp9619-contract via pre-activation checkpoint commit, lean <200-line v812_contract thin wrappers, and <180s
      owned tests so all downstream V814 gates evaluate against fresh V814 artifacts.
    retire_if_same_verdict: true
  - experiment_id: exp9600-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9600-static-energy cascade-skipped behind exp9599-logit-admission and exp9591-contract. V813 unblocks Phase 1-2 first.
    retire_if_same_verdict: true
  - experiment_id: exp9586-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V811, Exp9586 cascade-skipped behind Exp9579 after Exp9577 timed out on unsplit owned_tests and 8-worker
      coverage-traced reporting shards. V812 unblocks Phase 1 via Exp9591-Exp9593 (split owned/contract shards, non-owning
      --no-cov, max_workers=12).
    retire_if_same_verdict: true
  - experiment_id: exp9572-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V810, exp9572-static-energy cascade-skipped solely because upstream exp9571-logit-admission was blocked
      by exp9564/exp9565. Exp9578-Exp9579 remediate and qualify the full union to unblock Exp9581-Exp9586.
    retire_if_same_verdict: true
  - experiment_id: exp9558-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V809, exp9558-static-energy cascade-skipped solely because upstream exp9557-logit-admission was blocked
      by exp9551. Exp9564-Exp9565 remediate and qualify the full union to unblock Exp9567-Exp9572.
    retire_if_same_verdict: true
  - experiment_id: exp9544-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V808, exp9544-static-energy cascade-skipped solely because exp9535-contract disqualified on 3 uncovered
      Attempt-1 CLI lines and Attempt-2 tail-straggler timeout despite passing 29/29 shards. Exp9549 enforces a <15s pre-flight
      100% CLI coverage gate, splits v808_contract into two 15-node shards, and schedules parallel shards LPT-first to unblock
      exp9558-static-energy.
    retire_if_same_verdict: true
  - experiment_id: exp9530-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V807, exp9530-static-energy cascade-skipped solely because exp9521-contract disqualified on direct_consumers_v790
      (test_victris_ensemble_selfplay_9286.py:269 still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris
      files (9258, 9272, 9286) into serial_no_trace (29 shards total), unblocking Exp9536-Exp9537 and the Phase 2-4 human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9516-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V806, exp9516-static-energy cascade-skipped after exp9507-contract disqualified solely on 2 Victris shards
      run under 8-worker contention + coverage tracing. Exp9521 runs the 4 Victris shards serially without coverage tracing
      so all 23 consumer shards pass and unblock Phase 2-4.
    retire_if_same_verdict: true
  - experiment_id: exp9502-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V805, exp9502-static-energy skipped on retired upstream after Exp9493 disqualified on the _YAML_CACHE
      memory-leak (+541..+957MB) and mutable-cache bug across 8 historical consumer shards and Exp9494 was refused at pre-gate.
      In V806, Exp9507 repairs both defects first, unblocking Exp9508, Exp9509, and the complete frozen Qwen3.8-27B human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9488-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V804, exp9488-static-energy pre-emptively gate-skipped (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) after ungated upstream Exp9479 hit the 1200s
      sequential (-n 0) smart-subset pre-test cap (36 uncommitted V789-V793 test files from HEAD ca5b54da3a). V805 preserves
      V804 byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, lands read-only root memoization in Exp9493,
      closes the 4 Exp9326 residuals in Exp9494, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy
      Control ICML 2026 Spotlight reference-policy likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame
      refinement, 2605.27482 E2-LoRA ICML 2026 principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding
      payoff-guided verification allocation, 2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann
      Attention Ising-coupling lead, 2608.27072 Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and
      ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9474-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V803, exp9474-static-energy was pre-emptively skipped (blocked_upstream_retired, experiments_completed=0,
      results/operational_retro_2026_11_803.json sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc)
      because upstream Exp9465 never executed behind the 1200s uncommitted smart-subset pre-test wall (HEAD ca5b54da3a). V804
      preserves V803 byte-for-byte, flags operator pre-test checkpoint relief before activation, isolates V793-V803 with read-only
      root memoization in Exp9479, closes the 4 Exp9326 residuals in Exp9480, and integrates V804 findings (2611.25981 Safe
      Subgame Resolving four-term safety certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise
      conformal risk control, CompCRC additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence
      + OpenReview 2026 KAN risk regimes, 2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507
      Specification-Guided Decoding, 2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty,
      GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9460-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V802, exp9460-static-energy never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9446-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V801, exp9446-static-energy never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9432-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V800, exp9432-static-energy never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9418-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V799, exp9418-static-energy never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9404-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V798, exp9404-static-energy never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9390-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V797, exp9390-static-energy never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9376-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V796, exp9376-static-energy never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9362-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V795, exp9362-static-energy never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9348-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V794, exp9348-static-energy never executed (experiments_completed=0) because the 39-file uncommitted
      sequential (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added
      test_v793_validation_remediation_9326.py, and generation 793 was not yet isolated in historical_contract_inputs.py.
      V795 preserves V794 bytes, isolates generation 793 plus read-only root memoization in Exp9353, closes the 4 Exp9326
      residuals in Exp9354, and integrates V795 arXiv findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404,
      2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9334-static-energy
    verdict: blocked_upstream_retired
    addressed_by: exp9334-static-energy pre-emptively gate-blocked in V793 solely because Exp9326 disqualified on 4 residual
      mechanical defects (after passing 12/13 Exp9271 shards). V794 Exp9340 closes all 4 residuals and unblocks Exp9341 ->
      exp9348-static-energy.
    retire_if_same_verdict: true
  - experiment_id: exp9292-static-energy
    verdict: blocked_upstream_retired
    addressed_by: Exp9292 skipped in V790 and V791/V792 truncated before Phase 3; V793 emits all 14 matching tasks so Exp9325-Exp9333
      unblock static energy fitting.
    retire_if_same_verdict: true
  - experiment_id: exp9278-static-energy
    verdict: blocked_upstream_retired
    addressed_by: Exp9278 skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes those defects
      so Exp9291 feeds Exp9292.
    retire_if_same_verdict: true
  - experiment_id: exp9264-static-energy
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9264 skipped in V788.
    retire_if_same_verdict: true
  - experiment_id: exp9236-static-energy
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9236 skipped in V786.
    retire_if_same_verdict: true
  - experiment_id: exp9217-static-energy
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9217 skipped in V784.
    retire_if_same_verdict: true
  - experiment_id: exp9203-static-energy
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9292 gates on Exp9291 admission_ready_score==1 and Exp9283 static_methods_ready_score==1.
    retire_if_same_verdict: true
  - experiment_id: exp9188-static-energy
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9292 fits the five frozen Exp9126 binary Gibbs energy arms on TRAIN150/CAL50/TEST100.
    retire_if_same_verdict: true
  - experiment_id: exp9174-static-energy
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9292 seals all TEST probabilities, logits and typed decisions before evaluator
      access.
    retire_if_same_verdict: true
  - experiment_id: exp9160-static-energy
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9292 runs on CPU without LLM calls once admitted features exist.
    retire_if_same_verdict: true
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nIn V822 (Exp9730/Exp9732) on exposed V776 TEST100, pure binary\
    \ Gibbs raw_energy ([0, 4, 5, 6] — anchored theoretically by ARM-EBM 2512.15605 and Spilled Energy ICLR 2026 2602.18671)\
    \ achieved AUROC=0.7204 and Brier=0.2120, beating probability_length (+8.50pp AUROC, Brier gain +0.02363, CI95 [+0.00285,\
    \ +0.04373]) and combined_donor (+12.11pp AUROC, Brier gain +0.02712, CI95 [+0.00690, +0.04723]).\nExp9755 fulfills the\
    \ Energy-Based Calibrated-Decision Training Floor on the completely unexposed 300-qid / 900-answer RAGTruth cohort (Exp9754)\
    \ by fitting and sealing 7 calibrated arms on TRAIN150/CAL50 strictly BEFORE opening TEST100 labels, with pre-registered\
    \ primary arm = raw_energy.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting\
    \ instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score\
    \ and every other *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks\
    \ include every existing test that imports a changed module. If there is nothing to check, or a check did not run, the\
    \ gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository\
    \ health run. Run it after the gating checks, with a time limit. The artifact field health_run is required: record what\
    \ ran, and every failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock\
    \ timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass or fail, and\
    \ new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts\
    \ and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in\
    \ every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/static_energy_v822.py\
    \ and static_energy_runner_v822.py (READ-ONLY reference)\n- python/carnot/reporting/logit_methods_9126.py (ridge=0.01\
    \ L-BFGS-B, temperature grid, typed decisions)\n- results/experiment_9750_v824_ragtruth_cohort_authority.json and results/experiment_9754_v824_ragtruth_admission.json\n\
    - openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9755: Fit and seal 7 calibrated binary-energy and control\
    \ arms on TRAIN150/CAL50 of the unexposed RAGTruth cohort (pre-registered primary raw_energy [0,4,5,6], raw_energy_donor,\
    \ probability_length, combined, combined_donor, prevalence, and secondary 1D-KAN Temperature-Scaled Loss 2503.01195),\
    \ emitting SHA256-sealed TEST100 predictions strictly BEFORE opening TEST100 labels. Deliver results/experiment_9755_v824_prospective_static_energy.json.\n\
    1. NON-MUTATION RULE: Do NOT modify pre-existing files. Create ONLY new V824-owned files:\n   - python/carnot/reporting/prospective_static_v824.py\n\
    \   - scripts/experiments/experiment_9755_v824_prospective_static_energy.py\n   - tests/python/test_prospective_static_v824_9755.py\n\
    2. BLIND PROTOCOL: Read ONLY TRAIN150 and CAL50 labels from Exp9750's evaluator_label_reference; NEVER read or inspect\
    \ TEST100 labels in Exp9755 (enforce mechanically in code and unit tests!).\n3. Fit the 7 pre-registered arms identically\
    \ to Exp9126 (ridge=0.01 L-BFGS-B + CAL50 temperature scaling + typed accept/abstain/reject thresholds):\n   - primary:\
    \ raw_energy ([0, 4, 5, 6] — marginal_energy + spill features, zero probability/entropy)\n   - matched controls: raw_energy_donor\
    \ (donor-permuted labels on TRAIN150, record donor_changed_label_count > 0), probability_length (nll + entropy + token\
    \ length, zero energy)\n   - secondary arms: combined (all 7 features), combined_donor, prevalence (constant base rate),\
    \ and kan_tsl_energy (1D-KAN B-spline with Temperature-Scaled Loss per arXiv:2503.01195 on raw_energy)\n4. Emit predictions\
    \ for all 300 TEST100 answers (100 qids) across all 7 arms and SHA256-seal static_prediction_reference into prediction_seal.\n\
    5. Enforce gate_policy = current_milestone_only_v1 with 100.0 percent owned statement coverage, zero pre-existing importers,\
    \ ruff, strict mypy, spec coverage, monotonic phase_timings_s, <10 MB primary JSON, and 180s non-blocking health_run.\n\
    MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit\
    \ a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after every call that can take\
    \ minutes (model load, forward pass, benchmark, or subprocess), and inside any long loop with a 60-second heartbeat so\
    \ every silence gap stays below 600 seconds. Write any file over 200 lines in chunks of at most 200 lines with a progress\
    \ message between tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9755-* and SCENARIO-REPORT-9755-*.\n3. Implement the V824 prospective static module, script, and tests\
    \ in <=200-line chunks with local fixtures and zero wall-clock assertions. Include unit tests proving TEST100 labels are\
    \ never accessed and prediction_seal reproduces bit-exact on cold replay.\n4. Fit all 7 arms on TRAIN150/CAL50, generate\
    \ blind TEST100 predictions, and seal fitted_heads_reference and static_prediction_reference.\n5. Run gating checks (owned\
    \ pytest 100.0 percent coverage, zero pre-existing importers, ruff check/format, strict mypy, spec coverage) followed\
    \ by the 180s non-blocking health_run.\n6. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py\
    \ --strict, publish atomically, and reconcile specs/ops.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9755), milestone\
    \ (2026.12.824), task_id (exp9755-prospective-static-energy), run_date, duration_s, phase_timings_s, task_classification\
    \ (synthesis_only), random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_deterministic_static_fit_v824),\
    \ inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v824_prospective_static\
    \ or complete_null_v824_prospective_static.\n- verdict_class: positive | null | disqualified | blocked | partial.\n- static_predictions_ready_score:\
    \ integer 0/1.\n- primary_arm (raw_energy), fitted_heads_reference, static_prediction_reference, prediction_seal, donor_changed_label_count,\
    \ train_cal_summary, rows, per_unit_rows, gate_check_summary, owned_statement_coverage, current_work_receipts.\n\nRun\
    \ command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9755_v824_prospective_static_energy.py\
    \ --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9756-lowdim-delayed-learning
  title: 'Exp9756: Measure FR-11 low-dim continuous self-learning (adaptive_raw_energy & energy_scale_bias) vs 57-col baselines
    on unexposed RAGTruth with E2E-020 crash recovery and V824 conformal shadows'
  phase: 3
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 25
  per_unit_rows: true
  milestone: 2026.12.824
  deliverable: results/experiment_9756_v824_lowdim_delayed_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9754-ragtruth-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9747-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9743-lowdim-delayed-learning
    verdict: complete_blocked_conductor_skip
    addressed_by: In V823, Exp9743 was skipped upstream of Exp9741. V824 unblocks admission via Exp9748 and Exp9750-Exp9754
      and adds non-interfering 2609.30811/2602.20151/2512.09850/2603.24704 shadows.
    retire_if_same_verdict: true
  - experiment_id: exp9719-delayed-learning
    verdict: blocked_gate_check_failed
    addressed_by: In V821, Exp9719 was pre-emptively gate-blocked behind Exp9717/Exp9712. Exp9724 resolves Exp9712's single
      CPU-alignment residual, unlocking Exp9726-Exp9731.
    retire_if_same_verdict: true
  - experiment_id: exp9707-delayed-learning
    verdict: blocked_gate_check_failed
    addressed_by: In V820, exp9707-delayed-learning pre-emptively skipped behind exp9705-logit-admission after Exp9700 returned
      logit_runtime_ready_score=0. Exp9712 resolves L_pad=256 CUDA determinism to unlock Exp9714-Exp9717 and Exp9719.
    retire_if_same_verdict: true
  - experiment_id: exp9695-delayed-learning
    verdict: blocked_gate_check_failed
    addressed_by: In V819, exp9695-delayed-learning was cascade-blocked behind exp9689-logit-runtime. V820 Exp9700 qualifies
      fixed-length right-padded (L_pad=256) single-pass forwards, unlocking Exp9705 admission and Exp9707 continuous delayed
      self-learning with Continual Calibration (2604.23987), Ledger (2609.06921), and Verify-to-Amplify (2603.03538) shadows.
    retire_if_same_verdict: true
  - experiment_id: exp9682-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V818, exp9682-delayed-learning was pre-emptively skipped behind Exp9674 (diagnosis_ready_score=0 on cross-bucket
      raw_parity) and Exp9676 (blocked_gate_check_failed). In V819, Exp9687 resolves Exp9674's cross-bucket GEMM kernel-dispatch
      conflation via separated same-length causal prefix invariance + cross-bucket metric invariance and real compiled FP32
      cuBLAS runtime flags, unlocking Exp9689 and this task under gate_policy=current_milestone_only_v1.
    retire_if_same_verdict: true
  - experiment_id: exp9669-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V817, pre-emptively skipped behind Exp9667/Exp9661. Unblocked in V818 once Exp9674-Exp9680 admit the
      900-answer single-pass cohort; adds non-interfering ORCA (2604.01170), Delayed Verification Instability (2606.27409),
      and Conformal Error Attribution shadows.
    retire_if_same_verdict: true
  - experiment_id: exp9656-delayed-learning
    verdict: blocked_gate_check_failed
    addressed_by: In V816, this task was pre-emptively gate-blocked solely because Exp9647 (sha256:b9f9760478c51e0b663245accaa88c15311ba0168c96b6d49f48023b9ec7ee79)
      modified historical_contract_inputs.py and timed out on direct_importers (1800.08s, contract_ready_score=0), cascade-blocking
      Exp9648-Exp9658. In V817, Exp9660 keeps historical_contract_inputs.py read-only (mirroring V815 Exp9633's 26.7s pass),
      unlocking Exp9661 qwen35 chunk-parity diagnosis and downstream frozen Qwen3.8-27B collection and evaluation.
    retire_if_same_verdict: true
  - experiment_id: exp9643-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V815, exp9643-delayed-learning cascade-skipped behind Exp9637's qwen35 parity block. V816 unblocks runtime
      qualification via Exp9648+Exp9650 and cohort admission in Exp9654 before Exp9656 runs.
    retire_if_same_verdict: true
  - experiment_id: exp9629-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V814, exp9629-delayed-learning cascade-skipped behind Exp9619's pre-unblock .git/index.lock pre-test
      timeout. In V815, the stale lock is cleared and Phase 1 (Exp9633-Exp9635) runs natively under VALIDATION GATE POLICY
      (current_milestone_only_v1), unblocking Phase 2-4 execution cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9615-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9615-delayed-learning cascade-skipped after ungated exp9605-contract
      retired on 3x 1200s sequential (-n 0) smart-subset pre-test timeouts caused by uncommitted V811-V812 test files. V814
      unblocks exp9619-contract via pre-activation checkpoint commit, lean <200-line v812_contract thin wrappers, and <180s
      owned tests so all downstream V814 gates evaluate against fresh V814 artifacts.
    retire_if_same_verdict: true
  - experiment_id: exp9601-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9601-delayed-learning cascade-skipped behind exp9599-logit-admission and exp9591-contract. V813 unblocks Phase 1-2
      first and adds non-interfering Stability-Compensated Threshold (2611.21384), Smoothed Small-Set Conformal (2611.27315),
      CA-OCRC (2611.17059), and Universal Delayed OCO (2610.28058) shadows.
    retire_if_same_verdict: true
  - experiment_id: exp9587-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V811, Exp9587 cascade-skipped behind Exp9585/Exp9579 after Exp9577 timed out on unsplit owned_tests and
      8-worker coverage-traced reporting shards. V812 unblocks Phase 1 via Exp9591-Exp9593 and adds non-interfering Blackwell-ACI
      (2510.15824), Adversarial Semi-Bandit OCP (2604.17984), and Conformal Regret Calibration (2611.11973) shadows.
    retire_if_same_verdict: true
  - experiment_id: exp9573-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V810, exp9573-delayed-learning cascade-skipped solely because upstream exp9571-logit-admission was blocked
      by exp9564/exp9565. Exp9578-Exp9579 remediate and qualify the full union to unblock Exp9581-Exp9587; V811 adds non-interfering
      Audit-Certified Conformal Routing (OpenReview 2026), Pooled Cost Projection (OpenReview 2026), and CRC Feasibility Bounds
      (2606.29054) shadows.
    retire_if_same_verdict: true
  - experiment_id: exp9559-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V809, exp9559-delayed-learning cascade-skipped solely because upstream exp9557-logit-admission was blocked
      by exp9551. Exp9564-Exp9565 remediate and qualify the full union to unblock Exp9567-Exp9573; V810 also adds non-interfering
      NP-OGD (2605.21107), OCPQ (2608.07139), and Helmholtz Free Energy (2602.19498) shadows.
    retire_if_same_verdict: true
  - experiment_id: exp9545-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V808, exp9545-delayed-learning cascade-skipped behind exp9535-contract's 3-line Attempt-1 CLI coverage
      miss and Attempt-2 timeout. Exp9549 fixes CLI pre-flight coverage and LPT scheduling to unblock Exp9559, which adds
      non-interfering LEDGER (2609.06921), OCEA (2610.15011), and ORCA (2604.01170) shadows alongside MKAN (2606.17886), CompCRC
      (2611.11114), and Randomized CRC (2509.21404).
    retire_if_same_verdict: true
  - experiment_id: exp9531-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V807, exp9531-delayed-learning cascade-skipped solely because exp9521-contract disqualified on direct_consumers_v790
      (test_victris_ensemble_selfplay_9286.py:269 still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris
      files (9258, 9272, 9286) into serial_no_trace (29 shards total), unblocking Exp9536-Exp9537 and the Phase 2-4 human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9517-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V806, exp9517-delayed-learning cascade-skipped after exp9507-contract disqualified solely on 2 Victris
      shards run under 8-worker contention + coverage tracing. Exp9521 runs the 4 Victris shards serially without coverage
      tracing so all 23 consumer shards pass and unblock Phase 2-4.
    retire_if_same_verdict: true
  - experiment_id: exp9503-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V805, exp9503-delayed-learning skipped on retired upstream after Exp9493 disqualified on the _YAML_CACHE
      memory-leak (+541..+957MB) and mutable-cache bug across 8 historical consumer shards and Exp9494 was refused at pre-gate.
      In V806, Exp9507 repairs both defects first, unblocking Exp9508, Exp9509, and the complete frozen Qwen3.8-27B human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9489-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V804, exp9489-delayed-learning pre-emptively gate-skipped (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) after ungated upstream Exp9479 hit the 1200s
      sequential (-n 0) smart-subset pre-test cap (36 uncommitted V789-V793 test files from HEAD ca5b54da3a). V805 preserves
      V804 byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, lands read-only root memoization in Exp9493,
      closes the 4 Exp9326 residuals in Exp9494, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy
      Control ICML 2026 Spotlight reference-policy likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame
      refinement, 2605.27482 E2-LoRA ICML 2026 principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding
      payoff-guided verification allocation, 2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann
      Attention Ising-coupling lead, 2608.27072 Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and
      ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9475-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V803, exp9475-delayed-learning was pre-emptively skipped (blocked_upstream_retired, experiments_completed=0,
      results/operational_retro_2026_11_803.json sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc)
      because upstream Exp9465 never executed behind the 1200s uncommitted smart-subset pre-test wall (HEAD ca5b54da3a). V804
      preserves V803 byte-for-byte, flags operator pre-test checkpoint relief before activation, isolates V793-V803 with read-only
      root memoization in Exp9479, closes the 4 Exp9326 residuals in Exp9480, and integrates V804 findings (2611.25981 Safe
      Subgame Resolving four-term safety certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise
      conformal risk control, CompCRC additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence
      + OpenReview 2026 KAN risk regimes, 2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507
      Specification-Guided Decoding, 2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty,
      GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9461-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V802, exp9461-delayed-learning never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9447-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V801, exp9447-delayed-learning never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9433-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V800, exp9433-delayed-learning never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9419-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V799, exp9419-delayed-learning never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9405-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V798, exp9405-delayed-learning never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9391-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V797, exp9391-delayed-learning never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9377-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V796, exp9377-delayed-learning never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9363-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V795, exp9363-delayed-learning never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9349-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V794, exp9349-delayed-learning never executed (experiments_completed=0) because the 39-file uncommitted
      sequential (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added
      test_v793_validation_remediation_9326.py, and generation 793 was not yet isolated in historical_contract_inputs.py.
      V795 preserves V794 bytes, isolates generation 793 plus read-only root memoization in Exp9353, closes the 4 Exp9326
      residuals in Exp9354, and integrates V795 arXiv findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404,
      2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9335-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: exp9335-delayed-learning pre-emptively gate-blocked in V793 solely because Exp9326 disqualified on 4 residual
      mechanical defects (after passing 12/13 Exp9271 shards). V794 Exp9340 closes all 4 residuals and unblocks Exp9341 ->
      exp9349-delayed-learning.
    retire_if_same_verdict: true
  - experiment_id: exp9293-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: Exp9293 skipped in V790 and V791/V792 truncated before Phase 3; V793 emits all 14 matching tasks and adds
      non-interfering SCoRE e-value selective-risk (arXiv:2603.24704) and continual-calibration coverage-collapse/corrupted-feedback
      (arXiv:2604.23987, 2605.20515) shadow telemetry.
    retire_if_same_verdict: true
  - experiment_id: exp9279-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: Exp9279 skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes those defects
      so Exp9291 feeds Exp9293, adding non-interfering arXiv:2611.23427 stability-versus-plasticity update telemetry alongside
      Exp9225, Exp9244, and arXiv:2610.10829 shadows.
    retire_if_same_verdict: true
  - experiment_id: exp9265-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9265 skipped in V788.
    retire_if_same_verdict: true
  - experiment_id: exp9237-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9237 skipped in V786.
    retire_if_same_verdict: true
  - experiment_id: exp9218-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9218 skipped in V784.
    retire_if_same_verdict: true
  - experiment_id: exp9204-delayed-learning
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9293 gates on Exp9291 admission_ready_score==1 and Exp9283 online_methods_ready_score==1.
    retire_if_same_verdict: true
  - experiment_id: exp9189-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9293 runs the six frozen Exp9132 continuous-learning arms with real E2E-020 hard-exit
      recovery.
    retire_if_same_verdict: true
  - experiment_id: exp9175-delayed-learning
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9293 seals raw pre-sigmoid logits before and after every update plus shadow streams
      from Exp9225 and Exp9244.
    retire_if_same_verdict: true
  - experiment_id: exp9161-delayed-learning
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9293 preserves exact TRAIN100 initialization, CAL50 guard and untouched TEST100
      retention.
    retire_if_same_verdict: true
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nIn V822 (Exp9731), 57-column adaptive_spline had 43/50 (86 percent)\
    \ updates rejected by CAL50 on 5-question streams (learning_signal_score=0), while low-dimensional temperature_only_spline\
    \ passed 50/50.\nExp9756 advances FR-11 continuous self-learning on the completely unexposed 300-qid / 900-answer RAGTruth\
    \ cohort (Exp9754) by testing low-dimensional adaptive_raw_energy (5 parameters: 4 raw_energy weights + intercept) and\
    \ energy_scale_bias (2 parameters: scale + bias) against frozen_raw_energy, donor_raw_energy, and the 6 unchanged Exp9132\
    \ 57-column baselines, with genuine E2E-020 crash-recovery verification plus non-interfering V824 conformal shadows (2609.30811\
    \ Counterfactual IPW OCP, 2602.20151 Non-Monotonic CRC, 2512.09850 Conformal Bandits, 2603.24704 SCoRE, plus carried V823\
    \ 2604.17984/2605.20515/2605.20270/2602.13110 shadows).\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This\
    \ policy overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and\
    \ verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code that this\
    \ milestone creates or changes. Those checks include every existing test that imports a changed module. If there is nothing\
    \ to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards,\
    \ repository-wide suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact\
    \ field health_run is required: record what ran, and every failure and timeout. A health run result never changes a gate,\
    \ a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement.\
    \ It is never part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget\
    \ remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/delayed_learning_v822.py,\
    \ delayed_learning_worker_v822.py, delayed_learning_shadows_v822.py, delayed_learning_runner_v822.py (READ-ONLY reference)\n\
    - results/experiment_9750_v824_ragtruth_cohort_authority.json and results/experiment_9754_v824_ragtruth_admission.json\n\
    - openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9756: Measure FR-11 continuous small-energy self-learning\
    \ on the unexposed RAGTruth cohort by comparing low-dimensional adaptive_raw_energy (5 params) and energy_scale_bias (2\
    \ params) against frozen_raw_energy, donor_raw_energy, and the 6 Exp9132 57-col baselines across 10 delayed 5-qid streams\
    \ with real E2E-020 crash recovery and non-interfering V824/V823 conformal shadows. Deliver results/experiment_9756_v824_lowdim_delayed_learning.json.\n\
    1. NON-MUTATION RULE: Do NOT modify pre-existing files. Create ONLY new V824-owned files:\n   - python/carnot/reporting/lowdim_delayed_learning_v824.py\n\
    \   - python/carnot/reporting/lowdim_delayed_shadows_v824.py\n   - scripts/experiments/experiment_9756_v824_lowdim_delayed_learning.py\n\
    \   - tests/python/test_lowdim_delayed_learning_v824_9756.py\n2. CAUSAL & BLIND PROTOCOL: Initialize on TRAIN100. For\
    \ each of the 10 streaming blocks (5 qids = 15 answers each), emit and seal predictions for ALL 3 siblings BEFORE releasing\
    \ that block's ground-truth labels. Gate each candidate update strictly on CAL50 (never TEST100!). TEST100 labels are\
    \ NEVER accessed in Exp9756; TEST100 predictions are sealed for Exp9757.\n3. Run all 10 arms (4 low-dim: adaptive_raw_energy,\
    \ energy_scale_bias, frozen_raw_energy, donor_raw_energy; plus 6 unchanged Exp9132 57-col baselines) and record exact\
    \ per-block guard_acceptance_rates, parameter norms, and per-qid prediction rows.\n4. E2E-020 REAL CRASH RECOVERY: Persist\
    \ durable SQLite/atomic-JSON checkpoints after every block, simulate a mid-stream crash at block 5 in a fresh subprocess,\
    \ resume from disk, and prove recovery_exact=True (bit-exact identical final parameters and predictions vs uninterrupted\
    \ run).\n5. Compute non-interfering descriptive shadow traces for 2609.30811 (Counterfactual IPW OCP), 2602.20151 (Non-Monotonic\
    \ CRC), 2512.09850 (Conformal Bandits), 2603.24704 (SCoRE), and carried V823 shadows (2604.17984, 2605.20515, 2605.20270,\
    \ 2602.13110). Shadows NEVER alter any arm's updates or promotion.\n6. Enforce gate_policy = current_milestone_only_v1\
    \ with 100.0 percent owned statement coverage, zero pre-existing importers, ruff, strict mypy, spec coverage, monotonic\
    \ phase_timings_s, <10 MB primary JSON, and 180s non-blocking health_run.\nMODEL_SPECS: []. Requested inference_substrate_class:\
    \ no_model_load. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`)\
    \ at each phase boundary, before and after every call that can take minutes (model load, forward pass, benchmark, or subprocess),\
    \ and inside any long loop with a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over\
    \ 200 lines in chunks of at most 200 lines with a progress message between tool calls. Never write one huge file in one\
    \ tool call.\n2. Update openspec/capabilities/research-reporting/spec.md with REQ-REPORT-9756-* and SCENARIO-REPORT-9756-*.\n\
    3. Implement the four V824-owned files in <=200-line chunks with local fixtures and zero wall-clock assertions. Include\
    \ unit tests proving predict-before-release ordering, zero TEST100 label access, shadow non-interference, and E2E-020\
    \ crash-recovery exactness.\n4. Run all 10 arms across all 10 blocks, execute the real fresh-subprocess crash-recovery\
    \ check, seal predictions, and compute V824/V823 shadow summaries.\n5. Run gating checks (owned pytest 100.0 percent coverage,\
    \ zero pre-existing importers, ruff check/format, strict mypy, spec coverage) followed by the 180s non-blocking health_run.\n\
    6. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict, publish atomically, and reconcile\
    \ specs/ops.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9756), milestone (2026.12.824), task_id (exp9756-lowdim-delayed-learning),\
    \ run_date, duration_s, phase_timings_s, task_classification (synthesis_only), random_seed, reproducibility_checksum,\
    \ MODEL_SPECS ([]), inference_substrate (cpu_deterministic_delayed_learning_v824), inference_substrate_class (no_model_load),\
    \ generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n- health_run: object with\
    \ ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v824_lowdim_learning\
    \ or complete_null_v824_lowdim_learning.\n- verdict_class: positive | null | disqualified | blocked | partial.\n- online_predictions_ready_score:\
    \ integer 0/1.\n- guard_acceptance_rates, recovery_exact, online_prediction_seal, data_reference, shadow_summary, rows,\
    \ per_unit_rows, gate_check_summary, owned_statement_coverage, current_work_receipts.\n\nRun command: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9756_v824_lowdim_delayed_learning.py --date\
    \ {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9757-prospective-decision-audit
  title: 'Exp9757: One-shot sealed audit of prospective raw_energy (GAP-ORACLE-DISTINCT), per-task_type QA/Data2txt/Summary
    slices, low-dim self-learning, and V824 conformal shadows'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.824
  deliverable: results/experiment_9757_v824_prospective_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9754-ragtruth-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9755-prospective-static-energy
    artifact_field: static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp9756-lowdim-delayed-learning
    artifact_field: online_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9744-prospective-decision-audit
    verdict: complete_blocked_conductor_skip
    addressed_by: In V823, Exp9744 was skipped upstream of Exp9741-Exp9743. V824 unblocks the full prospective RAGTruth chain
      and adds per-task_type (QA/Data2txt/Summary) audit slices plus 2602.18671/2606.08158/2605.03971 reference leads.
    retire_if_same_verdict: true
  - experiment_id: exp9720-decision-audit
    verdict: blocked_gate_check_failed
    addressed_by: In V821, Exp9720 was pre-emptively gate-blocked behind Exp9717/Exp9712. Exp9724 resolves Exp9712's single
      CPU-alignment residual, unlocking Exp9726-Exp9732.
    retire_if_same_verdict: true
  - experiment_id: exp9708-decision-audit
    verdict: blocked_gate_check_failed
    addressed_by: In V820, exp9708-decision-audit pre-emptively skipped behind exp9705-logit-admission after Exp9700 returned
      logit_runtime_ready_score=0. Exp9712 resolves L_pad=256 CUDA determinism to unlock Exp9714-Exp9719 and Exp9720.
    retire_if_same_verdict: true
  - experiment_id: exp9696-decision-audit
    verdict: blocked_gate_check_failed
    addressed_by: In V819, exp9696-decision-audit was cascade-blocked behind exp9689-logit-runtime. V820 Exp9700 qualifies
      fixed-length right-padded (L_pad=256) single-pass forwards, unlocking Exp9705 admission and Exp9708 multi-lens decision
      audit.
    retire_if_same_verdict: true
  - experiment_id: exp9683-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V818, exp9683-decision-audit was pre-emptively skipped behind Exp9674 (diagnosis_ready_score=0 on cross-bucket
      raw_parity) and Exp9676 (blocked_gate_check_failed). In V819, Exp9687 resolves Exp9674's cross-bucket GEMM kernel-dispatch
      conflation via separated same-length causal prefix invariance + cross-bucket metric invariance and real compiled FP32
      cuBLAS runtime flags, unlocking Exp9689 and this task under gate_policy=current_milestone_only_v1.
    retire_if_same_verdict: true
  - experiment_id: exp9670-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V817, pre-emptively skipped behind Exp9667/Exp9661. Unblocked in V818 once Exp9674-Exp9680 admit the
      900-answer single-pass cohort; adds non-interfering ORCA (2604.01170), Delayed Verification Instability (2606.27409),
      Thermodynamic Signatures (2606.19404), and OSCAR/Specification-Guided/CRANE leads.
    retire_if_same_verdict: true
  - experiment_id: exp9657-decision-audit
    verdict: blocked_gate_check_failed
    addressed_by: In V816, this task was pre-emptively gate-blocked solely because Exp9647 (sha256:b9f9760478c51e0b663245accaa88c15311ba0168c96b6d49f48023b9ec7ee79)
      modified historical_contract_inputs.py and timed out on direct_importers (1800.08s, contract_ready_score=0), cascade-blocking
      Exp9648-Exp9658. In V817, Exp9660 keeps historical_contract_inputs.py read-only (mirroring V815 Exp9633's 26.7s pass),
      unlocking Exp9661 qwen35 chunk-parity diagnosis and downstream frozen Qwen3.8-27B collection and evaluation.
    retire_if_same_verdict: true
  - experiment_id: exp9644-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V815, exp9644-decision-audit cascade-skipped behind Exp9637's qwen35 parity block. V816 unblocks runtime
      qualification via Exp9648+Exp9650 and cohort admission in Exp9654 before Exp9657 runs.
    retire_if_same_verdict: true
  - experiment_id: exp9630-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V814, exp9630-decision-audit cascade-skipped behind Exp9619's pre-unblock .git/index.lock pre-test timeout.
      In V815, the stale lock is cleared and Phase 1 (Exp9633-Exp9635) runs natively under VALIDATION GATE POLICY (current_milestone_only_v1),
      unblocking Phase 2-4 execution cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9616-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9616-decision-audit cascade-skipped after ungated exp9605-contract
      retired on 3x 1200s sequential (-n 0) smart-subset pre-test timeouts caused by uncommitted V811-V812 test files. V814
      unblocks exp9619-contract via pre-activation checkpoint commit, lean <200-line v812_contract thin wrappers, and <180s
      owned tests so all downstream V814 gates evaluate against fresh V814 artifacts.
    retire_if_same_verdict: true
  - experiment_id: exp9602-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9602-decision-audit cascade-skipped behind exp9599-logit-admission. V813 unblocks Phase 1-2 first and adds non-interfering
      2611.21384, 2611.27315, 2611.21379, 2611.17059, 2610.28058 slices plus deferred post-panel EBT Reading Difficulty (2606.23382),
      Conformal Selective Acting (2605.20270), and Constrained Decoding Taxonomy (2610.35328) leads.
    retire_if_same_verdict: true
  - experiment_id: exp9588-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V811, Exp9588 cascade-skipped behind Exp9585/Exp9579 after Exp9577 timed out on unsplit owned_tests and
      8-worker coverage-traced reporting shards. V812 unblocks Phase 1 via Exp9591-Exp9593 and adds non-interfering Conformal
      Regret Calibration (2611.11973), Blackwell-ACI (2510.15824), Semi-Bandit OCP (2604.17984) audit slices and V812 deferred
      leads.
    retire_if_same_verdict: true
  - experiment_id: exp9574-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V810, exp9574-decision-audit cascade-skipped solely because upstream exp9571-logit-admission was blocked
      by exp9564/exp9565. Exp9578-Exp9579 remediate and qualify the full union to unblock Exp9581-Exp9588; V811 adds non-interfering
      Pooled Cost Projection (OpenReview 2026), Audit-Certified Conformal Routing (OpenReview 2026), and CRC Feasibility (2606.29054)
      slices plus deferred Classical Energies (2611.17309), Retrieval-Warmed EBR (2606.26476), and EBCN (2605.00960) leads.
    retire_if_same_verdict: true
  - experiment_id: exp9560-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V809, exp9560-decision-audit cascade-skipped solely because upstream exp9557-logit-admission was blocked
      by exp9551. Exp9564-Exp9565 remediate and qualify the full union to unblock Exp9567-Exp9574; V810 also adds non-interfering
      Helmholtz Free Energy (2602.19498), NP-OGD (2605.21107), and OCPQ (2608.07139) slices plus Metacognitive EBM (2610.00399)
      and EBM-CoT (2511.07124) deferred leads.
    retire_if_same_verdict: true
  - experiment_id: exp9546-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V808, exp9546-decision-audit cascade-skipped behind exp9535-contract's 3-line Attempt-1 CLI coverage
      miss and Attempt-2 timeout. Exp9549 unblocks Exp9560, which adds non-interfering LEDGER (2609.06921), OCEA (2610.15011),
      OpenReview CAVEAT hypothesis-space-inadequacy triage, and ORCA (2604.01170) slices plus deferred Query-Key Ensembles
      and Energy-Based Reasoners (2611.08977) notes.
    retire_if_same_verdict: true
  - experiment_id: exp9532-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V807, exp9532-decision-audit cascade-skipped solely because exp9521-contract disqualified on direct_consumers_v790
      (test_victris_ensemble_selfplay_9286.py:269 still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris
      files (9258, 9272, 9286) into serial_no_trace (29 shards total), unblocking Exp9536-Exp9537 and the Phase 2-4 human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9518-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V806, exp9518-decision-audit cascade-skipped after exp9507-contract disqualified solely on 2 Victris
      shards run under 8-worker contention + coverage tracing. Exp9521 runs the 4 Victris shards serially without coverage
      tracing so all 23 consumer shards pass and unblock Phase 2-4.
    retire_if_same_verdict: true
  - experiment_id: exp9504-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V805, exp9504-decision-audit skipped on retired upstream after Exp9493 disqualified on the _YAML_CACHE
      memory-leak (+541..+957MB) and mutable-cache bug across 8 historical consumer shards and Exp9494 was refused at pre-gate.
      In V806, Exp9507 repairs both defects first, unblocking Exp9508, Exp9509, and the complete frozen Qwen3.8-27B human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9490-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V804, exp9490-decision-audit pre-emptively gate-skipped (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) after ungated upstream Exp9479 hit the 1200s
      sequential (-n 0) smart-subset pre-test cap (36 uncommitted V789-V793 test files from HEAD ca5b54da3a). V805 preserves
      V804 byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, lands read-only root memoization in Exp9493,
      closes the 4 Exp9326 residuals in Exp9494, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy
      Control ICML 2026 Spotlight reference-policy likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame
      refinement, 2605.27482 E2-LoRA ICML 2026 principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding
      payoff-guided verification allocation, 2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann
      Attention Ising-coupling lead, 2608.27072 Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and
      ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9476-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V803, exp9476-decision-audit was pre-emptively skipped (blocked_upstream_retired, experiments_completed=0,
      results/operational_retro_2026_11_803.json sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc)
      because upstream Exp9465 never executed behind the 1200s uncommitted smart-subset pre-test wall (HEAD ca5b54da3a). V804
      preserves V803 byte-for-byte, flags operator pre-test checkpoint relief before activation, isolates V793-V803 with read-only
      root memoization in Exp9479, closes the 4 Exp9326 residuals in Exp9480, and integrates V804 findings (2611.25981 Safe
      Subgame Resolving four-term safety certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise
      conformal risk control, CompCRC additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence
      + OpenReview 2026 KAN risk regimes, 2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507
      Specification-Guided Decoding, 2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty,
      GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9462-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V802, exp9462-decision-audit never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9448-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V801, exp9448-decision-audit never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9434-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V800, exp9434-decision-audit never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9420-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V799, exp9420-decision-audit never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9406-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V798, exp9406-decision-audit never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9392-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V797, exp9392-decision-audit never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9378-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V796, exp9378-decision-audit never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9364-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V795, exp9364-decision-audit never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9350-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V794, exp9350-decision-audit never executed (experiments_completed=0) because the 39-file uncommitted
      sequential (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added
      test_v793_validation_remediation_9326.py, and generation 793 was not yet isolated in historical_contract_inputs.py.
      V795 preserves V794 bytes, isolates generation 793 plus read-only root memoization in Exp9353, closes the 4 Exp9326
      residuals in Exp9354, and integrates V795 arXiv findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404,
      2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9336-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: exp9336-decision-audit pre-emptively gate-blocked in V793 solely because Exp9326 disqualified on 4 residual
      mechanical defects (after passing 12/13 Exp9271 shards). V794 Exp9340 closes all 4 residuals and unblocks Exp9341 ->
      exp9350-decision-audit.
    retire_if_same_verdict: true
  - experiment_id: exp9294-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: Exp9294 skipped in V790 and V791/V792 truncated before Phase 3; V793 emits all 14 matching tasks and adds
      descriptive CRC pre-deployment feasibility/phase-diagram bounds (arXiv:2606.29054) and SCoRE e-value selective-risk
      diagnostics (arXiv:2603.24704).
    retire_if_same_verdict: true
  - experiment_id: exp9280-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: Exp9280 skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes those defects
      so Exp9291-Exp9293 feed Exp9294.
    retire_if_same_verdict: true
  - experiment_id: exp9266-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9266 skipped in V788.
    retire_if_same_verdict: true
  - experiment_id: exp9238-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9238 skipped in V786.
    retire_if_same_verdict: true
  - experiment_id: exp9219-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9219 skipped in V784.
    retire_if_same_verdict: true
  - experiment_id: exp9205-decision-audit
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9294 gates on Exp9291 admission_ready_score==1 and audits static and online branches
      independently.
    retire_if_same_verdict: true
  - experiment_id: exp9190-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9294 evaluates all original two static, seven learning, and three CES bounds without
      altering primary thresholds.
    retire_if_same_verdict: true
  - experiment_id: exp9176-decision-audit
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9294 keeps exact Brier moments, gauge controls and label-ambiguity envelopes descriptive
      only.
    retire_if_same_verdict: true
  - experiment_id: exp9162-energy-audit
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9294 recomputes static TEST bounds from per-unit rows under seed 777121.
    retire_if_same_verdict: true
  - experiment_id: exp9163-learning-audit
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9294 recomputes whole-stream learning bounds under seed 778135.
    retire_if_same_verdict: true
  - experiment_id: exp6980-spilled-energy-requalification
    verdict: complete_null_spilled_energy_requalification_retired
    addressed_by: Retain prior failure. Exp9294 scores frozen whole-answer Qwen3.8-27B forward logits on authenticated human
      responses with matched probability+length and donor controls.
    retire_if_same_verdict: true
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nExp9755 sealed prospective blind TEST100 predictions for all 7\
    \ static arms (primary raw_energy [0,4,5,6] vs probability_length, raw_energy_donor, combined, combined_donor, prevalence,\
    \ and kan_tsl_energy 2503.01195) on the completely unexposed 300-qid / 900-answer RAGTruth test-split cohort (Exp9750/Exp9754),\
    \ and Exp9756 sealed low-dimensional vs 57-col delayed-learning TEST100 predictions with real E2E-020 crash recovery.\n\
    Exp9757 performs the strict ONE-SHOT sealed audit opening Exp9750's TEST100 labels ONLY AFTER authenticating Exp9755's\
    \ prediction_seal and Exp9756's online_prediction_seal, directly testing Carnot's north star GAP-ORACLE-DISTINCT on an\
    \ unexposed human-labeled multi-task corpus.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides\
    \ any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including\
    \ contract_ready_score and every other *_ready_score, depend only on checks of the code that this milestone creates or\
    \ changes. Those checks include every existing test that imports a changed module. If there is nothing to check, or a\
    \ check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\
    \ suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact field health_run\
    \ is required: record what ran, and every failure and timeout. A health run result never changes a gate, a verdict, or\
    \ a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never\
    \ part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a\
    \ gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/decision_audit_v822.py\
    \ and decision_audit_runner_v822.py (READ-ONLY reference)\n- results/experiment_9750_v824_ragtruth_cohort_authority.json\n\
    - results/experiment_9754_v824_ragtruth_admission.json\n- results/experiment_9755_v824_prospective_static_energy.json\n\
    - results/experiment_9756_v824_lowdim_delayed_learning.json\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\
    \nExp9757: Authenticate Exp9755/Exp9756 prediction seals, open Exp9750's unexposed TEST100 labels once, test pre-registered\
    \ primary raw_energy against probability_length and raw_energy_donor (10,000 paired TEST100 qid bootstrap draws, tail\
    \ 0.05/2), audit per-task_type (QA/Data2txt/Summary) slices, audit low-dim vs 57-col continuous self-learning, and record\
    \ V824 conformal shadows and deferred reference leads. Deliver results/experiment_9757_v824_prospective_decision_audit.json.\n\
    1. NON-MUTATION RULE: Do NOT modify pre-existing files. Create ONLY new V824-owned files:\n   - python/carnot/reporting/prospective_audit_v824.py\n\
    \   - scripts/experiments/experiment_9757_v824_prospective_decision_audit.py\n   - tests/python/test_prospective_audit_v824_9757.py\n\
    2. SEAL AUTHENTICATION FIRST: Verify SHA256 of Exp9755's prediction_seal and Exp9756's online_prediction_seal before loading\
    \ Exp9750's evaluator_label_reference. Fail closed if any seal mismatches.\n3. STATIC PROSPECTIVE BOUNDS (10,000 paired\
    \ qid-level bootstrap draws on TEST100 = 100 qids / 300 answers, seed=8249757, two-sided Bonferroni tail 0.05/2):\n  \
    \ - Evaluate AUROC, Brier (with Murphy reliability/resolution/uncertainty decomposition), half-coverage error, and accepted\
    \ error across all 7 arms.\n   - Set prospective_energy_increment_score=1 iff primary raw_energy beats BOTH probability_length\
    \ AND raw_energy_donor on Brier (CI95 lower bound > 0) without raising accepted error above control.\n   - Set independent_generalization_score=1\
    \ iff prospective_energy_increment_score==1 AND independent_cohort_verified==True AND seal authentication passed AND all\
    \ current gating checks pass.\n   - Emit per-task_type descriptive slices (QA, Data2txt, Summary) plus secondary kan_tsl_energy\
    \ (2503.01195) comparison without altering the primary gate.\n4. CONTINUOUS SELF-LEARNING AUDIT: Evaluate low-dim adaptive_raw_energy\
    \ and energy_scale_bias against frozen_raw_energy, donor_raw_energy, and the 6 Exp9132 57-col baselines on TEST100 and\
    \ CAL50 acceptance rates. Set lowdim_learning_signal_score=1 iff a low-dim arm passes CAL50 acceptance and beats both\
    \ frozen_raw_energy and donor_raw_energy with CI95 excluding 0; report legacy_learning_signal_score for 57-col baselines\
    \ honestly.\n5. Emit per-qid per_unit_rows (100 TEST100 qids, 300 answer rows in hashed sidecar) so every aggregate metric\
    \ can be independently rechecked, plus non-interfering V824/V823 shadow slices (2609.30811, 2602.20151, 2512.09850, 2603.24704,\
    \ 2604.17984, 2605.20515, 2605.20270, 2602.13110) and deferred reference leads (2602.18671 Spilled Energy ICLR 2026, 2606.08158\
    \ CCHD, 2605.03971 LaaB ACL 2026, 2604.15945 RAGognizer, 2507.07731 Energy-Guided Decoding).\n6. Enforce gate_policy =\
    \ current_milestone_only_v1 with 100.0 percent owned statement coverage, zero pre-existing importers, ruff, strict mypy,\
    \ spec coverage, monotonic phase_timings_s, <10 MB primary JSON, and 180s non-blocking health_run.\nMODEL_SPECS: []. Requested\
    \ inference_substrate_class: no_model_load. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line\
    \ (`print(..., flush=True)`) at each phase boundary, before and after every call that can take minutes (model load, forward\
    \ pass, benchmark, or subprocess), and inside any long loop with a 60-second heartbeat so every silence gap stays below\
    \ 600 seconds. Write any file over 200 lines in chunks of at most 200 lines with a progress message between tool calls.\
    \ Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md with REQ-REPORT-9757-*\
    \ and SCENARIO-REPORT-9757-*.\n3. Implement the three V824-owned files in <=200-line chunks with local fixtures and zero\
    \ wall-clock assertions. Unit-test fail-closed seal mismatch, paired qid bootstrap determinism, Murphy Brier decomposition,\
    \ and per-task_type slicing.\n4. Authenticate seals, open TEST100 labels, compute all static, learning, per-task_type,\
    \ and shadow audits, and verify row-to-aggregate consistency.\n5. Run gating checks (owned pytest 100.0 percent coverage,\
    \ zero pre-existing importers, ruff check/format, strict mypy, spec coverage) followed by the 180s non-blocking health_run.\n\
    6. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict, publish atomically, and reconcile\
    \ specs/ops.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9757), milestone (2026.12.824), task_id (exp9757-prospective-decision-audit),\
    \ run_date, duration_s, phase_timings_s, task_classification (synthesis_only), random_seed, reproducibility_checksum,\
    \ MODEL_SPECS ([]), inference_substrate (cpu_deterministic_audit_v824), inference_substrate_class (no_model_load), generated_tokens\
    \ (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n- health_run: object with ran, passed,\
    \ failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v824_decision_audit or complete_null_v824_decision_audit.\n\
    - verdict_class: positive | null | disqualified | blocked | partial.\n- audit_complete_score: integer 0/1.\n- prospective_energy_increment_score:\
    \ integer 0/1.\n- independent_generalization_score: integer 0/1.\n- lowdim_learning_signal_score: integer 0/1.\n- legacy_learning_signal_score:\
    \ integer 0/1.\n- static_bounds, learning_bounds, task_type_slices, brier_components, v824_audit_slices, deferred_reference_leads,\
    \ rows, per_unit_rows, gate_check_summary, owned_statement_coverage, current_work_receipts.\n\nRun command: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9757_v824_prospective_decision_audit.py --date\
    \ {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9758-complete-cost
  title: 'Exp9758: Repair V822 Exp9733 complete-service cost on Exp9748 0-mismatch runtime (0.0 cross-process drift, zero
    SUBSTRATE_CLASS_MISMATCH) + optional RAGTruth cost & V824 HW map'
  phase: 4
  track: infrastructure
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 35
  per_unit_rows: true
  milestone: 2026.12.824
  deliverable: results/experiment_9758_v824_complete_cost.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9748-runtime-determinism
    artifact_field: runtime_determinism_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9745-complete-cost
    verdict: blocked_gate_check_failed
    addressed_by: In V823, Exp9745 gate-blocked on Exp9736. V824 qualifies Exp9748's 0-mismatch runtime (flash_attn=True single-pass
      or consensus_3of7) so Exp9758 repairs V822 Exp9733 cleanly with 0.0 cross-process drift and zero SUBSTRATE_CLASS_MISMATCH
      flags.
    retire_if_same_verdict: true
  - experiment_id: exp9733-complete-cost
    verdict: complete_blocked_complete_cost
    addressed_by: In V822, Exp9733 (sha256:d937fb81677e7a613195605d1edaf3ef169def9f4ad10271f5c5a61bffdf089d) failed 32/1980
      warm_uncached GPU0 forwards (every failure in 1 of 3 processes) and tripped SUBSTRATE_CLASS_MISMATCH by emitting complete_blocked_complete_cost
      after live GPU execution. Exp9745 runs on Exp9736's 0/200-verified deterministic runtime with 3/3 cross-process bit-exact
      checks and never emits blocked_* after live GPU runs.
    retire_if_same_verdict: true
  - experiment_id: exp9721-complete-cost
    verdict: blocked_gate_check_failed
    addressed_by: In V821, Exp9721 (results/experiment_9721_complete_cost.json, sha256:d83348943097263577befafa0f05e5393466cc6d1edc3e1525fbdc5e51d1a160)
      gate-blocked behind exp9712-logit-runtime.logit_runtime_ready_score==0. Exp9724 resolves Exp9712's single CPU-alignment
      residual, unblocking Exp9733.
    retire_if_same_verdict: true
  - experiment_id: exp9709-complete-cost
    verdict: blocked_gate_check_failed
    addressed_by: In V820, exp9709-complete-cost (results/experiment_9709_complete_cost.json, sha256:f107abf25cca016a29e9e147f1721807a53ab4ef6ac6ad1df4ec5168484da1e3)
      gate-blocked because Exp9700 returned logit_runtime_ready_score=0 on 3/83 sporadic CUDA Graph/fused-cache glitches.
      Exp9712 resolves determinism via a 5-rung 20-repeat canary and isolated CPU reference before unlocking Exp9721.
    retire_if_same_verdict: true
  - experiment_id: exp9697-complete-cost
    verdict: blocked_gate_check_failed
    addressed_by: In V819, exp9697-complete-cost was gate-blocked behind exp9689-logit-runtime. V820 Exp9700 qualifies fixed-length
      right-padded (L_pad=256) single-pass forwards (~0.65s/answer), unlocking Exp9709 complete raw-text and durable adaptation
      timing.
    retire_if_same_verdict: true
  - experiment_id: exp9684-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V818, exp9684-complete-cost was pre-emptively skipped behind Exp9674 (diagnosis_ready_score=0 on cross-bucket
      raw_parity) and Exp9676 (blocked_gate_check_failed). In V819, Exp9687 resolves Exp9674's cross-bucket GEMM kernel-dispatch
      conflation via separated same-length causal prefix invariance + cross-bucket metric invariance and real compiled FP32
      cuBLAS runtime flags, unlocking Exp9689 and this task under gate_policy=current_milestone_only_v1.
    retire_if_same_verdict: true
  - experiment_id: exp9671-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V817, pre-emptively skipped behind Exp9663/Exp9661. Unblocked in V818 once Exp9674/Exp9676 qualify single-pass
      unchunked n_batch=1024 qwen35 runtime.
    retire_if_same_verdict: true
  - experiment_id: exp9658-complete-cost
    verdict: blocked_gate_check_failed
    addressed_by: In V816, this task was pre-emptively gate-blocked solely because Exp9647 (sha256:b9f9760478c51e0b663245accaa88c15311ba0168c96b6d49f48023b9ec7ee79)
      modified historical_contract_inputs.py and timed out on direct_importers (1800.08s, contract_ready_score=0), cascade-blocking
      Exp9648-Exp9658. In V817, Exp9660 keeps historical_contract_inputs.py read-only (mirroring V815 Exp9633's 26.7s pass),
      unlocking Exp9661 qwen35 chunk-parity diagnosis and downstream frozen Qwen3.8-27B collection and evaluation.
    retire_if_same_verdict: true
  - experiment_id: exp9645-complete-cost
    verdict: blocked_gate_check_failed
    addressed_by: In V815, exp9645-complete-cost (sha256:9b2b56e3d5ee3ec9134ee40017dc72e8ad7b0c4d1e2dd45bd735fe6e391fa3f4)
      failed conductor pre-gate solely because Exp9637 returned logit_runtime_ready_score=0 on qwen35 serial-vs-chunk128 parity.
      V816 resolves runtime qualification via Exp9648+Exp9650 before Exp9658 runs.
    retire_if_same_verdict: true
  - experiment_id: exp9631-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V814, exp9631-complete-cost cascade-skipped behind Exp9619's pre-unblock .git/index.lock pre-test timeout.
      In V815, the stale lock is cleared and Phase 1 (Exp9633-Exp9635) runs natively under VALIDATION GATE POLICY (current_milestone_only_v1),
      unblocking Phase 2-4 execution cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9617-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9617-complete-cost cascade-skipped after ungated exp9605-contract
      retired on 3x 1200s sequential (-n 0) smart-subset pre-test timeouts caused by uncommitted V811-V812 test files. V814
      unblocks exp9619-contract via pre-activation checkpoint commit, lean <200-line v812_contract thin wrappers, and <180s
      owned tests so all downstream V814 gates evaluate against fresh V814 artifacts.
    retire_if_same_verdict: true
  - experiment_id: exp9603-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9603-complete-cost cascade-skipped behind exp9595-logit-runtime. V813 unblocks Phase 1-2 first and adds non-interfering
      Stability-Compensated (2611.21384) and False-Abstention (2611.21379) escalation accounting plus KAN-SAs (2512.00055),
      BiKA (2602.23455), Quantum Ising Otto (2611.08025), 1M p-bit Multi-FPGA (2606.25313), and Parallel Inertia PIM (2604.17109)
      hardware leads.
    retire_if_same_verdict: true
  - experiment_id: exp9589-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V811, Exp9589 cascade-skipped behind Exp9581/Exp9579 after Exp9577 timed out on unsplit owned_tests and
      8-worker coverage-traced reporting shards. V812 unblocks Phase 1 via Exp9591-Exp9593 and adds Semi-Bandit OCP (2604.17984)/Blackwell-ACI
      (2510.15824) escalation cost accounting and V812 FPGA/Rust/JAX hardware leads.
    retire_if_same_verdict: true
  - experiment_id: exp9575-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V810, exp9575-complete-cost cascade-skipped solely because upstream exp9567-logit-runtime was blocked
      by exp9564/exp9565. Exp9578-Exp9579 remediate and qualify the full union to unblock Exp9581-Exp9589; V811 adds Pooled
      Cost Projection (OpenReview 2026) escalation-cost accounting and FuncCode (2609.26067) / multi-FPGA 6,400-spin / Versal
      20ns Ising / discopt external leads.
    retire_if_same_verdict: true
  - experiment_id: exp9561-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V809, exp9561-complete-cost cascade-skipped solely because upstream exp9553-logit-runtime was blocked
      by exp9551. Exp9564-Exp9565 remediate and qualify the full union to unblock Exp9567-Exp9575; V810 also adds OCPQ (2608.07139)
      query-escalation cost accounting and QuantKAN (2606.03345) / Hardware-Oriented KAN Complexity (2604.03345) / Analogue
      RNPU KAN (2602.07518) external leads.
    retire_if_same_verdict: true
  - experiment_id: exp9547-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V808, exp9547-complete-cost cascade-skipped behind exp9535-contract's 3-line Attempt-1 CLI coverage miss
      and Attempt-2 timeout. Exp9549 unblocks Exp9561, which retains complete raw-text and durable adaptation timing plus
      CompCRC/OCEA two-stage escalation amortized cost and 2512.18921 division-free FPGA KAN / AndresCdo/kan-rust / stergiosba/kanx
      external operation-mapping leads.
    retire_if_same_verdict: true
  - experiment_id: exp9533-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V807, exp9533-complete-cost cascade-skipped solely because exp9521-contract disqualified on direct_consumers_v790
      (test_victris_ensemble_selfplay_9286.py:269 still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris
      files (9258, 9272, 9286) into serial_no_trace (29 shards total), unblocking Exp9536-Exp9537 and the Phase 2-4 human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9519-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V806, exp9519-complete-cost cascade-skipped after exp9507-contract disqualified solely on 2 Victris shards
      run under 8-worker contention + coverage tracing. Exp9521 runs the 4 Victris shards serially without coverage tracing
      so all 23 consumer shards pass and unblock Phase 2-4.
    retire_if_same_verdict: true
  - experiment_id: exp9505-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V805, exp9505-complete-cost skipped on retired upstream after Exp9493 disqualified on the _YAML_CACHE
      memory-leak (+541..+957MB) and mutable-cache bug across 8 historical consumer shards and Exp9494 was refused at pre-gate.
      In V806, Exp9507 repairs both defects first, unblocking Exp9508, Exp9509, and the complete frozen Qwen3.8-27B human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9491-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V804, exp9491-complete-cost pre-emptively gate-skipped (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) after ungated upstream Exp9479 hit the 1200s
      sequential (-n 0) smart-subset pre-test cap (36 uncommitted V789-V793 test files from HEAD ca5b54da3a). V805 preserves
      V804 byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, lands read-only root memoization in Exp9493,
      closes the 4 Exp9326 residuals in Exp9494, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy
      Control ICML 2026 Spotlight reference-policy likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame
      refinement, 2605.27482 E2-LoRA ICML 2026 principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding
      payoff-guided verification allocation, 2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann
      Attention Ising-coupling lead, 2608.27072 Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and
      ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9477-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V803, exp9477-complete-cost was pre-emptively skipped (blocked_upstream_retired, experiments_completed=0,
      results/operational_retro_2026_11_803.json sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc)
      because upstream Exp9465 never executed behind the 1200s uncommitted smart-subset pre-test wall (HEAD ca5b54da3a). V804
      preserves V803 byte-for-byte, flags operator pre-test checkpoint relief before activation, isolates V793-V803 with read-only
      root memoization in Exp9479, closes the 4 Exp9326 residuals in Exp9480, and integrates V804 findings (2611.25981 Safe
      Subgame Resolving four-term safety certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise
      conformal risk control, CompCRC additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence
      + OpenReview 2026 KAN risk regimes, 2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507
      Specification-Guided Decoding, 2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty,
      GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9463-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V802, exp9463-complete-cost never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9449-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V801, exp9449-complete-cost never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9435-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V800, exp9435-complete-cost never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9421-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V799, exp9421-complete-cost never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9407-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V798, exp9407-complete-cost never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9393-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V797, exp9393-complete-cost never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9379-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V796, exp9379-complete-cost never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9365-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V795, exp9365-complete-cost never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9351-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V794, exp9351-complete-cost never executed (experiments_completed=0) because the 39-file uncommitted
      sequential (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added
      test_v793_validation_remediation_9326.py, and generation 793 was not yet isolated in historical_contract_inputs.py.
      V795 preserves V794 bytes, isolates generation 793 plus read-only root memoization in Exp9353, closes the 4 Exp9326
      residuals in Exp9354, and integrates V795 arXiv findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404,
      2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9337-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: exp9337-complete-cost pre-emptively gate-blocked in V793 solely because Exp9326 disqualified on 4 residual
      mechanical defects (after passing 12/13 Exp9271 shards). V794 Exp9340 closes all 4 residuals and unblocks Exp9341 ->
      exp9351-complete-cost.
    retire_if_same_verdict: true
  - experiment_id: exp9295-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: Exp9295 skipped in V790 and V791/V792 truncated before Phase 4; V793 emits all 14 matching tasks and records
      V793 hardware leads (arXiv:2608.00859 SparseKAN, 2512.18921 FPGA KAN, 2508.17440 k-local Ising/KAN, AndresCdo/kan-rust,
      FhG-IISB/foundax, Magic-Man-us/RustPhysicsEngine) as future operation-mapping leads.
    retire_if_same_verdict: true
  - experiment_id: exp9281-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: Exp9281 skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes those defects
      so Exp9287 unblocks Exp9295.
    retire_if_same_verdict: true
  - experiment_id: exp9267-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9267 skipped in V788.
    retire_if_same_verdict: true
  - experiment_id: exp9239-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9239 skipped in V786.
    retire_if_same_verdict: true
  - experiment_id: exp9220-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9220 skipped in V784.
    retire_if_same_verdict: true
  - experiment_id: exp9206-complete-cost
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9295 gates on Exp9287 logit_runtime_ready_score==1.
    retire_if_same_verdict: true
  - experiment_id: exp9191-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9295 times cold/warm raw-text forwards, durable updates, guards and recovery with
      honest Amdahl operation mapping.
    retire_if_same_verdict: true
  - experiment_id: exp9177-complete-cost
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9295 preserves KV260 k_max<=5, PolarFire CPU, and GateMate JTAG limits without
      repeated identical board probes.
    retire_if_same_verdict: true
  - experiment_id: exp9164-complete-cost
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9295 maps measured component fractions against CPU, GPU and future KAN/Ising/thermodynamic/FPGA/TSU
      kernels.
    retire_if_same_verdict: true
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nIn V822, Exp9733 (sha256:d937fb81677e7a613195605d1edaf3ef169def9f4ad10271f5c5a61bffdf089d)\
    \ was the sole failed/flagged task: 32/1980 (1.62 percent) warm_uncached forwards glitched in 1 of 3 processes due to\
    \ llama.cpp 0.3.33's ~4 percent qwen35 CUDA kernel race, and emitting complete_blocked_complete_cost after live GPU execution\
    \ tripped SUBSTRATE_CLASS_MISMATCH.\nExp9758 closes Exp9733 cleanly on Exp9748's verified 0-mismatch config (either single_pass\
    \ flash_attn=True or consensus_3of7 with full honest retry/latency accounting) across 3 fresh independent processes (proving\
    \ max_cross_process_prob_diff == 0.0 across all 3,963 V822 cost rows with zero SUBSTRATE_CLASS_MISMATCH flags), optionally\
    \ measures L_pad=1024 RAGTruth static/low-dim-adaptation service costs, computes Amdahl ceilings 1/(1-f), and records\
    \ V824 external hardware/solver leads.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides\
    \ any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including\
    \ contract_ready_score and every other *_ready_score, depend only on checks of the code that this milestone creates or\
    \ changes. Those checks include every existing test that imports a changed module. If there is nothing to check, or a\
    \ check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\
    \ suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact field health_run\
    \ is required: record what ran, and every failure and timeout. A health run result never changes a gate, a verdict, or\
    \ a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never\
    \ part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a\
    \ gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/complete_cost_v822.py,\
    \ complete_cost_worker_v822.py, complete_cost_runner_v822.py (READ-ONLY reference — do NOT edit!)\n- results/experiment_9748_v824_runtime_determinism.json\
    \ (qualified_runtime_config_pad256, qualified_runtime_config_pad1024, execution_mode)\n- results/experiment_9730_v822_static_energy.json\
    \ and results/experiment_9731_v822_delayed_learning.json\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\
    \nExp9758: Repair V822 Exp9733's complete raw-text service cost across 3 fresh processes on Exp9748's 0-mismatch config\
    \ (single_pass or consensus_3of7) with zero cross-process drift and zero SUBSTRATE_CLASS_MISMATCH flags, optionally time\
    \ L_pad=1024 RAGTruth static and low-dim adaptation service costs, and record Amdahl ceilings and V824 external hardware/solver\
    \ leads. Deliver results/experiment_9758_v824_complete_cost.json.\n1. NON-MUTATION RULE: Do NOT modify pre-existing files.\
    \ Create ONLY new V824-owned files:\n   - python/carnot/reporting/complete_cost_v824.py\n   - python/carnot/reporting/complete_cost_worker_v824.py\n\
    \   - python/carnot/reporting/complete_cost_runner_v824.py\n   - scripts/experiments/experiment_9758_v824_complete_cost.py\n\
    \   - tests/python/test_complete_cost_v824_9758.py\n2. Execute the V822 complete-cost protocol on Exp9748's verified L_pad=256\
    \ config (single_pass or consensus_3of7) across 3 fresh independent subprocesses under exclusive GpuLease, recording per-row\
    \ raw-text wall time, consensus_telemetry (raw forwards per call, retries caught), head-only vs full raw-text split, and\
    \ max_cross_process_prob_diff across all 3,963 rows (requiring exact 0.000000 drift). Keep total live measurement strictly\
    \ within 3300s (bound warm_uncached panel sample size honestly if consensus_3of7 runs ~3.1x slower, OR run full 3x660\
    \ if within budget — report exact intended vs completed counts with zero hidden truncation!).\n3. Measure durable adaptation\
    \ cost (low-dim 5-param / 2-param update + SQLite/atomic checkpoint fsync vs 57-col spline update) plus V824 conformal\
    \ guard overhead (2609.30811 Counterfactual IPW, 2602.20151 Non-Monotonic CRC, 2512.09850 Conformal Bandits, 2603.24704\
    \ SCoRE). If Exp9755/Exp9756 succeeded, optionally measure L_pad=1024 RAGTruth static and low-dim adaptation end-to-end\
    \ service cost.\n4. Compute exact Amdahl ceilings 1/(1-f) separating frozen-LLM logit cost from small-head / Ising / KAN\
    \ / conformal cost, and record V824 verified external hardware/solver leads (2604.17109 Parallel Inertia PIM, 2512.24558\
    \ Multi-FPGA Sparse NQS Boltzmann, AndresCdo/kan-rust, srigas/jaxKAN, NRGPT, OpenReview ICLR 2026 Concept-Level EBM, Extropic\
    \ Summer 2026 Torx/Thermalizers/Z1/July 2026 $75M CHIPS LOI/THRML, Logical Intelligence Kona) with ZERO local FPGA/ASIC/TSU\
    \ speedup claims.\n5. VERDICT DISCIPLINE: NEVER emit blocked_* after live GPU forwards. Emit complete_positive_v824_complete_cost\
    \ (verdict_class=positive) iff service_cost_ready_score==1 and adaptation_cost_ready_score==1; otherwise emit complete_null_v824_complete_cost\
    \ (verdict_class=null).\n6. Enforce gate_policy = current_milestone_only_v1 with 100.0 percent owned statement coverage,\
    \ zero pre-existing importers, ruff, strict mypy, spec coverage, monotonic phase_timings_s, <10 MB primary JSON, and 180s\
    \ non-blocking health_run.\nMODEL_SPECS: [unsloth/Qwen3.8-27B-GGUF Q4_K_M]. Requested inference_substrate_class: model_load_no_generation.\
    \ generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary,\
    \ before and after every call that can take minutes (model load, forward pass, benchmark, or subprocess), and inside any\
    \ long loop with a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over 200 lines in\
    \ chunks of at most 200 lines with a progress message between tool calls. Never write one huge file in one tool call.\n\
    2. Update openspec/capabilities/research-reporting/spec.md with REQ-REPORT-9758-* and SCENARIO-REPORT-9758-*.\n3. Implement\
    \ the five V824-owned files in <=200-line chunks with local fixtures and zero wall-clock assertions.\n4. Execute the 3-process\
    \ live GPU service-cost benchmark, durable adaptation + V824 guard overhead benchmark, and Amdahl / external hardware\
    \ mapping, printing flushed progress every 50 rows and at every phase boundary.\n5. Run gating checks (owned pytest 100.0\
    \ percent coverage, zero pre-existing importers, ruff check/format, strict mypy, spec coverage) followed by the 180s non-blocking\
    \ health_run.\n6. Offload row tables to hashed sidecars (<10 MB primary JSON), run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py\
    \ --strict, publish atomically, and reconcile specs/ops.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9758), milestone\
    \ (2026.12.824), task_id (exp9758-complete-cost), run_date, duration_s, phase_timings_s, task_classification (compute_bound),\
    \ random_seed, reproducibility_checksum, MODEL_SPECS, inference_substrate, inference_substrate_class (model_load_no_generation),\
    \ generated_tokens (0), verifier_is_oracle (false), concurrent_model_count (1), runner_identity, gpu_telemetry.\n- gate_policy:\
    \ current_milestone_only_v1.\n- health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n\
    - honest_verdict: complete_positive_v824_complete_cost or complete_null_v824_complete_cost.\n- verdict_class: positive\
    \ | null | disqualified | blocked | partial.\n- service_cost_ready_score: integer 0/1.\n- adaptation_cost_ready_score:\
    \ integer 0/1.\n- cost_inventory_ready_score: integer 0/1.\n- execution_mode, consensus_telemetry, max_cross_process_prob_diff,\
    \ cost_rows_reference, adaptation_cost_rows, amdahl_target_requirements, hardware_operation_rows, v824_monitoring_cost_and_hardware_leads,\
    \ rows, per_unit_rows, gate_check_summary, owned_statement_coverage, current_work_receipts.\n\nRun command: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9758_v824_complete_cost.py --date {date}\nDo\
    \ NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9759-capstone
  title: 'Exp9759: Reconcile thirteen V824 outcomes under current_milestone_only_v1, preserve V789-V823 lineage with read-only
    historical_contract_inputs.py, and freeze V825 boundaries'
  phase: 4
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.824
  deliverable: results/experiment_9759_v824_capstone.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prior_failures:
  - experiment_id: exp9632-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: In V814, Exp9632 (sha256:97f2711b1e7db51ed7eacc322f99e4b0a989747e8a8ff7602dde9a9f8065b52c) succeeded cleanly
      (reconciliation_ready_score=1, gate_policy=current_milestone_only_v1) and honestly recorded complete_blocked_declared_gate
      because Exp9619 had pre-test-skipped before the 2026-11-30 .git/index.lock unblock. In V815, Exp9633-Exp9635 run natively
      under current_milestone_only_v1 on the unblocked checkout and Exp9646 reconciles all 14 V815 outcomes with max_turns=50
      and preserved V789-V814 lineage.
    retire_if_same_verdict: true
  - experiment_id: exp9618-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9618-capstone never launched across all 3 attempts because
      the five uncommitted V811-V812 test files timed out the 1200s sequential (-n 0) smart-subset pre-test. V814 clears the
      pre-test wall via pre-activation checkpoint hygiene, keeps test_v814_capstone_9632.py <180s sequential (-n 0), preserves
      V789-V813 lineage byte-for-byte (explicitly recording V813 experiments_completed=0 and timing_integrity_mismatch=true),
      and keeps primary JSON strictly <10 MB via hashed compact sidecars.
    retire_if_same_verdict: true
  - experiment_id: exp9604-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9604-capstone never launched across 3 attempts solely because the 1200s sequential (-n 0) smart-subset pre-test timed
      out on the five uncommitted V811-V812 test files left after Exp9591 Attempt 1. V813 clears the pre-test wall via pre-activation
      checkpoint hygiene and <180s owned tests, reconciles all fourteen V813 outcomes unconditionally, and preserves V789-V812
      lineage with <10 MB hashed sidecars.
    retire_if_same_verdict: true
  - experiment_id: exp9590-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: In V811, Exp9590 (results/experiment_9590_v811_capstone.json, sha256:983292e69f6df2ad1c631bb98c8cd771d6ff8d7e7e2494cc66601e9a7a8a098b,
      6,968,703 bytes) passed reconciliation_ready_score=1, preserved V789-V810 lineage, enforced <10 MB compact sidecars,
      and declared blocked over upstream V811 gates. Exp9604 unconditionally reconciles all 14 V812 outcomes (exp9591-exp9604),
      preserves V789-V811 lineage byte-for-byte, keeps primary JSON strictly < 10 MB (target < 7 MB) via hashed sidecars,
      and recomputes stable historical FoVer G1-G4 via publication_gate.py.
    retire_if_same_verdict: true
  - experiment_id: exp9576-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: In V810, exp9576-capstone (sha256:33d0755394001b832d0fa99872b9b008e092de318d47aeb37d929d443434ac63, 6,783,601
      bytes) passed reconciliation_ready_score=1 with <10 MB compact sidecars while declaring verdict_class=blocked because
      exp9564 returned union_remediation_ready_score=0. Exp9590 reconciles all 14 V811 outcomes (exp9577-exp9590), preserves
      V789-V810 byte-for-byte, and enforces <10 MB sidecar compactness.
    retire_if_same_verdict: true
  - experiment_id: exp9562-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: In V809, exp9562-capstone (sha256:55efd197c9398a1f7c064a52d17b646fd38e4469b4488e1ada3326c3546a0f45, 6,699,693
      bytes) passed reconciliation_ready_score=1 with <10 MB compact sidecars while declaring verdict_class=blocked because
      exp9551 returned forward_validation_ready_score=0. Exp9576 reconciles all 14 V810 outcomes (exp9563-exp9576), preserves
      V789-V809 byte-for-byte, and enforces <10 MB sidecar compactness.
    retire_if_same_verdict: true
  - experiment_id: exp9548-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: In V808, Exp9548 (results/experiment_9548_v808_capstone.json, sha256:008f350863049e6b1fd1f227d87827f4cb71dff482ad2cd175f035401fb4cbd4,
      6,412,788 bytes) passed reconciliation_ready_score=1 and proved compact sidecar offload keeps capstone primary JSON
      well below 10 MB (down from 10.11 MB in V807), reporting verdict_class=blocked solely because Exp9535 disqualified on
      3 Attempt-1 CLI lines and Attempt-2 timeout. Exp9562 reconciles all 14 V809 outcomes (exp9549-exp9562), preserves V789-V808
      byte-for-byte, and enforces <10 MB compact sidecar offload.
    retire_if_same_verdict: true
  - experiment_id: exp9534-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: In V807, Exp9534 (results/experiment_9534_v807_capstone.json, sha256:661fecbc14f388b24187aa4474b00b17d4f4c10d0b74c090ee88f8b1e1202d3a,
      10,112,203 bytes) reconciled cleanly (reconciliation_ready_score=1) with verdict_class=blocked because Exp9521 disqualified
      solely on direct_consumers_v790 (test_victris_ensemble_selfplay_9286.py:269 still in parallel_coverage) and Exp9522-Exp9523/Exp9525-Exp9533
      stayed blocked. Exp9535 extracts all three legacy Victris files into serial_no_trace (29 shards total), and Exp9548
      additionally offloads bulky historical retirement/outcome tables into hashed sidecars so primary JSON stays well below
      the 10,485,760-byte compact_guard ceiling.
    retire_if_same_verdict: true
  - experiment_id: exp9520-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: In V806, Exp9520 (sha256:8986396a2daf912ba76a0903921647f00d4919210c1ce19cd23ef93a9a684938) passed reconciliation_ready_score=1
      and honestly reported complete_blocked_declared_gate because Exp9507 disqualified on 2 Victris shards under parallel
      coverage contention. Exp9521 fixes that exact contention defect so Exp9534 reconciles the full V807 run.
    retire_if_same_verdict: true
  - experiment_id: exp9506-capstone
    verdict: complete_positive_v805_reconciliation_only
    addressed_by: Exp9506 (results/experiment_9506_v805_capstone.json sha256:ea5678552a306a3652c5cdaa02a3238cc673ff4ee76b3535325877cd2c9b0c42)
      reconciled V805 (3 executed, 1 pre-gate block, 10 scheduler skips) cleanly; Exp9520 reconciles V806 (exp9507-exp9520)
      including V805 historical lineage and stable G1-G4 publication gates.
    retire_if_same_verdict: true
  - experiment_id: exp9492-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V804, exp9492-capstone never executed (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap. V805 preserves V804
      byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, isolates V793-V804 with read-only root memoization
      in Exp9493, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy Control ICML 2026 Spotlight reference-policy
      likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame refinement, 2605.27482 E2-LoRA ICML 2026
      principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding payoff-guided verification allocation,
      2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann Attention Ising-coupling lead, 2608.27072
      Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9478-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V803, exp9478-capstone never executed (experiments_completed=0, results/operational_retro_2026_11_803.json
      sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9465 could
      launch. V804 preserves V803 byte-for-byte (queue sha256:445d20a4e770358f7747804ee907c04dbd513d433c6556f7dd59501eeac69646,
      design sha256:996f4b71cf1eb619800afa09344c773e475945de6889944e47debc25683efd32), flags the operator pre-test checkpoint
      prerequisite before activation, isolates V793-V803 with read-only root memoization in Exp9479, closes the 4 Exp9326
      residuals in Exp9480, and integrates V804 arXiv/conference findings (2611.25981 Safe Subgame Resolving four-term safety
      certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise conformal risk control, CompCRC
      additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence + OpenReview 2026 KAN risk regimes,
      2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507 Specification-Guided Decoding,
      2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty, GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9464-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V802, exp9464-capstone never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9450-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V801, exp9450-capstone never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9436-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V800, exp9436-capstone never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9422-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V799, exp9422-capstone never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9408-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V798, exp9408-capstone never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9394-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V797, exp9394-capstone never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9380-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V796, exp9380-capstone never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9366-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V795, exp9366-capstone never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9352-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V794, exp9352-capstone never executed (experiments_completed=0) because the 39-file uncommitted sequential
      (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added test_v793_validation_remediation_9326.py,
      and generation 793 was not yet isolated in historical_contract_inputs.py. V795 preserves V794 bytes, isolates generation
      793 plus read-only root memoization in Exp9353, closes the 4 Exp9326 residuals in Exp9354, and integrates V795 arXiv
      findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404, 2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9338-capstone
    verdict: skipped_pretests_failing
    addressed_by: Exp9338 skipped in V793 on conductor pre-tests after Exp9326 left reporting files mid-state. V794 closes
      all four Exp9326 residuals in Exp9340 and reconciles all 14 V794 outcomes cleanly in Exp9352.
    retire_if_same_verdict: true
  - experiment_id: exp9296-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Exp9296 reconciled V790 outcomes; V791 and V792 truncated before their capstones. Exp9338 unconditionally
      reconciles all 14 NEW V793 outcomes (Exp9325-Exp9338) while preserving V790 Exp9296, V791 Exp9297/9300, and V792 Exp9311/9314
      as immutable facts.
    retire_if_same_verdict: true
  - experiment_id: exp9282-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Unconditional reconciliation of fourteen NEW V790 outcomes (exp9283-exp9296), preserving V789 authenticated
      record (Exp9269 passed contract_ready_score=1, Exp9270 passed 775,834-file lossless corpus walk corpus_scan_ready_score=1,
      Exp9271 ran all 1,226 nodes and exposed five exact shard defects, Exp9272 passed Victris EPO trainer victris_trainer_ready_score=1,
      Exp9282 passed reconciliation_ready_score=1) and V790 new Exp9284 remediation + Exp9286 Victris ensemble self-play RSI.
    retire_if_same_verdict: true
  - experiment_id: exp9268-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9296 reconciles all fourteen V790 outcomes unconditionally without inventing verdicts
      for absent primaries.
    retire_if_same_verdict: true
  - experiment_id: exp9240-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9296 keeps missing_file, missing_field and observed zero distinct.
    retire_if_same_verdict: true
  - experiment_id: exp9221-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9296 preserves retired Exp9181/Exp9182 status and evaluates fresh V790 outcomes
      only.
    retire_if_same_verdict: true
  - experiment_id: exp9207-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9296 emits stable G1-G4 publication gate status via scripts/publication_gate.py
      --json.
    retire_if_same_verdict: true
  - experiment_id: exp9193-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9296 separates administrative completeness from scientific outcome and sets current_science_paper_ready=false
      for exposed development.
    retire_if_same_verdict: true
  - experiment_id: exp9179-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9296 reconciles all fourteen V790 outcomes compactly (<10 MB primary JSON).
    retire_if_same_verdict: true
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nExp9759 unconditionally reconciles all 13 V824 (2026.12.824) outcomes\
    \ (Exp9747-Exp9759), preserves V789-V823 lineage without modifying historical_contract_inputs.py, recomputes stable historical\
    \ G1-G4 via scripts/publication_gate.py --json, emits monotonic phase_timings_s, enforces <10 MB primary JSON via hashed\
    \ sidecars, and freezes honest continuation boundaries for V825.\nCRITICAL VERDICT CLASS RULE: Never emit verdict_class=partial\
    \ when any upstream task failed or was blocked externally; use positive when reconciliation itself succeeds completely\
    \ (even if upstream tasks returned null/blocked), or disqualified if capstone gating checks fail.\n\nVALIDATION GATE POLICY\
    \ (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task, in a prior milestone,\
    \ or in a reused module.\n1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend\
    \ only on checks of the code that this milestone creates or changes. Those checks include every existing test that imports\
    \ a changed module. If there is nothing to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct\
    \ consumer shards, historical shards, repository-wide suites) are a repository health run. Run it after the gating checks,\
    \ with a time limit. The artifact field health_run is required: record what ran, and every failure and timeout. A health\
    \ run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration)\
    \ is a reported measurement. It is never part of pass or fail, and new tests do not assert it. Exception: the external\
    \ Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum\
    \ duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v823_capstone_evidence.py and python/carnot/reporting/v823_capstone.py\
    \ (READ-ONLY reference)\n- openspec/change-proposals/v823-capstone-inputs.json\n- python/carnot/reporting/historical_contract_inputs.py\
    \ (READ-ONLY — DO NOT MODIFY THIS FILE!)\n- scripts/publication_gate.py\n- openspec/capabilities/research-reporting/spec.md\n\
    \nTASK:\n\nExp9759: Unconditionally reconcile all 13 V824 outcomes (Exp9747-Exp9759) under gate_policy = current_milestone_only_v1,\
    \ preserve V789-V823 lineage without modifying historical_contract_inputs.py, recompute stable historical G1-G4, and freeze\
    \ honest continuation boundaries. Deliver results/experiment_9759_v824_capstone.json.\n1. NON-MUTATION RULE: Do NOT modify\
    \ python/carnot/reporting/historical_contract_inputs.py or any pre-existing shared Python file. Create ONLY new V824-owned\
    \ files:\n   - python/carnot/reporting/v824_capstone_evidence.py\n   - python/carnot/reporting/v824_capstone.py\n   -\
    \ scripts/experiments/experiment_9759_v824_capstone.py\n   - tests/python/test_v824_capstone_9759.py\n   - openspec/change-proposals/v824-capstone-inputs.json\n\
    \   Keep private invocation scratch beside any explicit --output path so parallel xdist runs never hit cross-filesystem\
    \ atomic rename errors.\n2. Authenticate all 12 upstream V824 outcomes (Exp9747-Exp9758) plus preserved V823 capstone\
    \ (Exp9746, sha256:90d68e513d2ebe8907e9132d351de5d23aae36a09c2a1dcd12a78affb0aa0d87) and V823 preserved design/queue,\
    \ recording exact per-task verdicts, verdict_class, SHA256s, and scientific summaries across:\n   - runtime_determinism_summary\
    \ (Exp9748: single_pass vs consensus_3of7, glitch counts, CPU alignment, L_pad=1024)\n   - independent_ragtruth_science_summary\
    \ (Exp9750-Exp9757: 300-qid 3-task unexposed cohort, prospective raw_energy vs controls, per-task_type slices, GAP-ORACLE-DISTINCT\
    \ status)\n   - lowdim_learning_summary (Exp9756-Exp9757: adaptive_raw_energy & energy_scale_bias vs 57-col baselines,\
    \ CAL50 acceptance, E2E-020 recovery)\n   - victris_summary (Exp9749: v25_exp9749 Counterfactual IPW / Non-Monotonic CRC\
    \ / Conformal Bandits, 25-gen Elo, 1000 ms budget, honest offline boundary)\n   - cost_summary (Exp9758: Exp9733 repair,\
    \ 0.0 cross-process drift, consensus overhead, Amdahl ceilings, external HW leads)\n3. Recompute stable historical G1-G4\
    \ via scripts/publication_gate.py --json (never emit deprecated publication_blocker_count), keeping current_science_paper_ready\
    \ strictly separate from historical FoVer G1-G4.\n4. Enforce gate_policy = current_milestone_only_v1: 100.0 percent owned\
    \ statement coverage, zero pre-existing importers, ruff check/format, strict mypy, check_spec_coverage.py, cold replay,\
    \ monotonic phase_timings_s, <10 MB primary JSON via hashed sidecars, and 180s non-blocking health_run.\nMODEL_SPECS:\
    \ []. Requested inference_substrate_class: no_model_load. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed\
    \ progress line (`print(..., flush=True)`) at each phase boundary, before and after every call that can take minutes (model\
    \ load, forward pass, benchmark, or subprocess), and inside any long loop with a 60-second heartbeat so every silence\
    \ gap stays below 600 seconds. Write any file over 200 lines in chunks of at most 200 lines with a progress message between\
    \ tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9759-* and SCENARIO-REPORT-9759-*.\n3. Verify historical_contract_inputs.py is unmodified. Implement\
    \ the five V824-owned files in <=200-line chunks with local fixtures and zero wall-clock assertions.\n4. Authenticate\
    \ all 12 upstream V824 artifacts + V823 lineage, run scripts/publication_gate.py --json, and assemble the 13-row outcome_rows\
    \ reconciliation.\n5. Run gating checks (owned pytest 100.0 percent coverage, zero pre-existing importers, ruff check/format,\
    \ strict mypy, spec coverage, cold replay) followed by the 180s non-blocking health_run.\n6. Offload bulky tables to hashed\
    \ sidecars (<10 MB primary JSON), run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict,\
    \ publish atomically, and reconcile openspec/, _bmad/traceability.md, ops/status.md, and ops/changelog.md.\n\nREQUIRED\
    \ ARTIFACT FIELDS:\n- experiment_id (9759), milestone (2026.12.824), task_id (exp9759-capstone), run_date, duration_s,\
    \ phase_timings_s, task_classification (synthesis_only), random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate\
    \ (cpu_deterministic_capstone_v824), inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle\
    \ (false).\n- gate_policy: current_milestone_only_v1.\n- health_run: object with ran, passed, failed, timeouts, wall_time_s,\
    \ affects_gate=false.\n- honest_verdict: complete_positive_v824_reconciliation or complete_disqualified_v824_reconciliation.\n\
    - verdict_class: positive | disqualified | blocked | null | partial.\n- reconciliation_ready_score: integer 0/1.\n- publication_gates\
    \ (G1-G4 + unmet_gates), current_science_paper_ready, outcome_rows (13 rows), runtime_determinism_summary, independent_ragtruth_science_summary,\
    \ lowdim_learning_summary, victris_summary, cost_summary, continuation_decisions, rows, per_unit_rows, gate_check_summary,\
    \ owned_statement_coverage, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python\
    \ -u scripts/experiments/experiment_9759_v824_capstone.py --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
```
