# Carnot Research Roadmap v826: Qwen3.8-27B L_pad=512 FP32/Default Flash-Attn Dual-Pass Qualification & Native Service Cost, Retained Unexposed HaluEval/general Localized Context-Contrastive Energy Verification (TEST300), Cross-Domain Shifted Continuous Self-Learning, and Victris v27 Adversarial-Abstention/Model-Shift/Stream-OCP Guard

**Milestone:** 2026.12.826
**Created:** 2026-12-04 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.12.825, complete (`experiments_completed=5` in `results/operational_retro_2026_12_825.json`, `sha256:17b2d297e749ca8d4d9b1930124f291672fdb4107cb72c51a9af8cc8b73f1372`, `62.0 min` total, zero adversarial flags). V825 passed its read-only contract (`Exp9760`), Victris `v26_exp9762` (`Exp9762`), sealed unopened 900-item unexposed `HaluEval/general` cohort authority (`Exp9763`), and capstone reconciliation (`Exp9772`). `Exp9761` passed all bit-exact GPU determinism and dual-pass isolation checks at `L_pad=512` (`0/200` canary, `0.0` 3-process/pad/dual-pass parity, pooled `N=892` CPU `r=0.9982..0.9996`), failing only two scale-unadjusted single-row CPU checks while leaving `GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1` untested at `L_pad=512`.
**Execution contract:** Exactly **12 tasks, Exp9773 through Exp9784**, in the order below, across **four phases**. The full embedded YAML contract below equals `research-roadmap-next.yaml` byte for byte, including prompts, gates, and model metadata.

The [V825 preserved queue](research-roadmap-v825-queue-preserved-20261204.yaml) (`sha256:8f4bb60f9ba0b8b74de466ed95f8001fcb61e2ee829fe147c31ee033f0f0ac59`) and [V825 preserved design](research-roadmap-v825-preserved-20261204.md) (`sha256:3733de0d7b765781580e310b2b53a9efce918a3441b647977f0e252ea064d5a7`) are saved byte for byte alongside `openspec/change-proposals/v825-contract-inputs.json` (`sha256:620b4ed5f768941aef85af51addb47622a40952b7dc1eaada0f3739728c2a73e`), `openspec/change-proposals/v825-capstone-inputs.json` (`sha256:c6ab4b8ed146d0960c3e8d4631a4ee9c32d24dc9e7fc76a042d072ca550d4de6`), `results/operational_retro_2026_12_825.json`, and all executed V825 artifacts (`Exp9760`–`Exp9763`, `Exp9772`). The active queue (`research-roadmap.yaml`), conductor (`scripts/research_conductor.py`), completion archive, and exclusion manifest stay unchanged.

## What V825 proved and why V826 advances the north star

| Experiment / Milestone | Observed outcome | What it does not establish |
|---|---|---|
| V825 Contract (`Exp9760`) & Capstone (`Exp9772`) | **BOTH PASSED (`contract_ready_score=1`, `v824_lineage_retained_score=1`, `reconciliation_ready_score=1`, zero flags):** kept `historical_contract_inputs.py` read-only, ran AST importer checks, and reconciled all 13 V825 outcomes under `current_milestone_only_v1`. | Does not qualify V826's 12-task contract or retain `Exp9763` directly for V826 shards. |
| Sealed Unexposed `HaluEval/general` Cohort (`Exp9763`) | **PASSED (`cohort_authority_ready_score=1`, `verdict_class=positive`, `905.9s`, zero flags):** sealed 900 completely unexposed, ID-disjoint and 12-word-prose-disjoint `HaluEval/general` items (`max_total_tokens=398 <= 512`, `TRAIN450/CAL150/TEST300`, `seed=9763`). Because `Exp9764`–`Exp9770` never ran, `evaluator_labels.json` stays strictly unopened. | No forward passes or detector efficacy measured yet; V826 `Exp9773` retains `Exp9763` directly (`v825_cohort_retained_score=1`), saving 15 minutes of duplicate sealing. |
| `L_pad=512` Dual-Pass Runtime (`Exp9761`) | **BIT-EXACT GPU DETERMINISM (`0/200` canary, `12/12` pad invariance `0.0`, `36/36` 3-process parity `0.0`, `48/48` dual-pass isolation `0.0`, `oom_count=0`, `0.600s/fwd`, pooled `N=892` CPU `r=0.9982..0.9996`); `pad512_runtime_ready_score=0`:** failed only two scale-unadjusted single-row CPU checks (7-token `unit=0 conditional` `me_r=0.93589` vs `0.95` and higher-NLL `unit=2 unconditional` `dNLL=0.05484` vs `0.05`, `rel_dNLL=3.01%`) while leaving `GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1` untested at `L_pad=512`. | Blocked `Exp9764`–`Exp9771`; V826 `Exp9774` resolves this directly via FP32-vs-default ablation, scale-aware CPU checks, and direct `Exp9763` feature MAE bounds. |
| Victris `v26_exp9762` (`Exp9762`) | **PASSED (`victris_v26_ready_score=1`, `verdict_class=null` offline, `max_tick_ms=1.087`, 26 generations):** qualified `DASC` (`2606.15953`), Simultaneous Coverage-Efficiency (`2607.26577`), and Phase-Transition stability (`2611.21542`) under the external 1000 ms reply gate. | Offline only (`arena_sim` absent); does not yet include Adversarial-Injection Mistake-Abstention (`2611.28579`), Model-Shift Conformal Audit (`2610.28937`), or Streaming Residual-Quantile OCP (`2610.27740`). |

## Three biggest gaps between current state and PRD

1. **FR-12 / North Star (`GAP-ORACLE-DISTINCT`): executing the sealed unexposed `HaluEval/general` `TEST300` audit of `localized_contrastive_energy` vs fair matched controls.** `Exp9763` already sealed 900 completely unexposed, single-domain human-labeled `HaluEval/general` queries and responses (`TRAIN450/CAL150/TEST300`, `max_total_tokens=398`, labels strictly unopened). V826 retains `Exp9763` directly in `Exp9773`, clears the two-row CPU parity gate in `Exp9774`, collects all 1,800 dual-pass `L_pad=512` GPU1 forwards (`Exp9776`–`Exp9779`), fits 8 prospective calibrated arms on `TRAIN450/CAL150` (`Exp9780`), and audits `TEST300` once (`Exp9782`, `N=300`, 10,000 paired bootstrap draws, `seed=9763`).
2. **FR-06 / FR-11: autonomous continuous self-learning under genuine distribution shift and adversarial streams.** `Exp9781` initializes from V824's cross-domain RAGTruth prior (`40.8%` base rate) and adapts across 15 delayed-label length-shifted `HaluEval/general` blocks (`STREAM450`) with local helper isolation, real fresh-subprocess E2E-020 exit-73 crash recovery, and V826/V825 conformal shadows (`2611.28579`, `2610.28937`, `2610.27740`, `2606.15953`, `2606.15964`, `2607.26577`, `2611.21542`). In parallel, `Exp9775` advances Victris to `v27_exp9775` with Adversarial-Injection Mistake-Abstention (`2611.28579`), Inference-Time Model-Shift Conformal Audit (`2610.28937`), Streaming Residual-Quantile OCP (`2610.27740`), and 27-generation Conformal Elo under the external 1000 ms reply gate only.
3. **FR-05 / FR-08 / NFR-01: qualifying `L_pad=512` FP32-vs-default dual-pass parity and closing `service_cost_ready_score=1` cleanly on native `flash_attn=True` heads.** `Exp9774` tests `GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1` with `flash_attn=True` at `L_pad=512` (with automatic fallback to `gpu1_fa_default_nographs_nb512`), preserves every `0.000000` GPU determinism check, enforces scale-aware CPU alignment plus direct MAE bounds on the 16 `localized_contrastive_energy` and 14 `probability_length_rich` features, and audits FP32-vs-default score shift per `2610.28937`. `Exp9783` then closes V824 `Exp9758`'s cross-kernel mismatch by running 3 fresh GPU1 processes across 100 sealed `TEST300` dual-pass queries against V826's own native heads (`0.0` drift, `100%` match within `1e-6`, `service_cost_ready_score=1`), measuring adaptation + V826 guard overhead, computing Amdahl ceilings, and mapping external hardware leads.

The November 7 north star stays the oracle-distinct verifier. ARC stays opportunistic and is not scheduled in V826. Generator weights stay frozen.

## Research recorded before experiment design

The V826 scan in [research-references.md](../../research-references.md) checks all primary arXiv topics and all six secondary channels on 2026-12-04 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| *Tight Mistake-Abstention Tradeoffs for Sequential Prediction under Adversarial Injections* ([`arXiv:2611.28579`](https://arxiv.org/abs/2611.28579), Nov 2026) | Active adversarial-injection abstention guard in `Exp9775` (`v27_exp9775`), non-interfering shadow in `Exp9781`–`Exp9782`, overhead slice in `Exp9783` | External 1000 ms reply gate only in `Exp9775`; shadow only in `Exp9781`–`Exp9783` |
| *Auditing Conformal Prediction for Language Models Under Inference-Time Model Shift* ([`arXiv:2610.28937`](https://arxiv.org/abs/2610.28937), Doula et al., NeurIPS 2026) | FP32-vs-default runtime-shift audit in `Exp9774`, native-head parity rationale in `Exp9783`, active shift auditor in `Exp9775`, shadow in `Exp9781`–`Exp9782` | Descriptive audit in `Exp9774`; offline qualification in `Exp9775` |
| *Practical Advantages of Online Conformal Prediction for Data Streams* ([`arXiv:2610.27740`](https://arxiv.org/abs/2610.27740), Chretien et al., Oct 2026) | Streaming residual-quantile OCP tracker in `Exp9775`, non-interfering shadow in `Exp9781`–`Exp9782`, overhead slice in `Exp9783` | Never alters primary static bounds |
| *Benchmarking KAN Variants vs MLPs on Structured Datasets* ([`arXiv:2611.02856`](https://arxiv.org/abs/2611.02856), Nov 2026), *KAN-TSL* (`2503.01195`), & *SVGP-KAN* (`2512.05306`) | Secondary KAN calibration arms and KAN-vs-linear complexity telemetry in `Exp9780` and `Exp9783` | Secondary arms only; never alters primary `localized_contrastive_energy` bounds |
| *ARM-EBM Bijection* (`2512.15605`), *Spilled Energy* (`2602.18671`, ICLR 2026), & *An Energy-Based Perspective on Machine Learning* (`2611.14383`) | Theoretical anchor for pre-registered `localized_contrastive_energy` vs fair `probability_length_rich` in `Exp9776`–`Exp9782` | Frozen `Qwen3.8-27B` logits only; zero generator weight updates |
| *CPC FPGA* (`2610.31339`), *KANELÉ* (`2512.12850`, FPGA '26 Best Paper), *KAN HW Complexity* (`2604.03345`), *Analogue KAN* (`2602.07518`), *Boltzmann Attention* (`2606.12478`), `VlaDexa/burn-efficient-kan`, `srigas/jaxKAN`, `stergiosba/kanx`, `remigenet/KAMoE`/`TKAN`, Extropic `Z1`/`TSU`/`THRML`/`Torx`, Logical Intelligence `Kona`/`Aleph` | External hardware and solver operation-mapping leads in `Exp9783` | External leads only; zero local FPGA, analogue, or TSU speedup claims |
| OpenReview *Differentiable Conformal Training* (`2604.20098`, ICML 2026), *DC-EBM*, *Energy-DAG*, *Energy-Weighted Conformal*; arXiv `2606.19404` & `2508.14496`; HF Papers Conformal Factuality / `MACI` / `CLIFT` | Deferred post-cohort reference leads in `Exp9782` | Reference leads only; zero changes to sealed `Exp9763` protocol |

## Architecture

```mermaid
flowchart TD
  O["Authenticated V780-V825 lineage (including Exp9763 sealed unopened HaluEval/general cohort & Exp9748/Exp9761 receipts)"]
  P["Validation Gate Policy (current_milestone_only_v1) + Non-Mutation Rule: historical_contract_inputs.py read-only; AST importer gate; non-blocking health_run"]
  C["Exp9773: V826 12-task contract, read-only historical_contract_inputs.py, V780-V825 isolation, retain Exp9763 unopened cohort"]
  D["Exp9774: L_pad=512 flash_attn=True FP32-vs-default dual-pass qualification (0/200 canary, 0.0 parity/isolation, scale-aware CPU + Exp9763 feature MAE)"]
  V["Exp9775: Victris v27 Adversarial-Injection Abstention (2611.28579), Model-Shift Audit (2610.28937), Streaming OCP (2610.27740), 27-Gen Elo"]
  A["Exp9776: HaluEval/general Shard A (retained Exp9763 items 0:300, 600 dual-pass L_pad=512 forwards)"]
  B["Exp9777: HaluEval/general Shard B (retained Exp9763 items 300:600, 600 dual-pass L_pad=512 forwards)"]
  G["Exp9778: HaluEval/general Shard C (retained Exp9763 items 600:900, 600 dual-pass L_pad=512 forwards)"]
  M["Exp9779: Unexposed 900-item admission + 90-pair cold recompute (diff<=1e-12) + static/online views"]
  S["Exp9780: Prospective static localized_contrastive_energy + fair probability_length_rich + 6 controls/secondary arms (KAN-TSL, SVGP-KAN)"]
  L["Exp9781: Cross-domain shifted self-learning (V824 RAGTruth prior -> HaluEval/general STREAM450) + E2E-020 exit-73 recovery + V826/V825 shadows"]
  E["Exp9782: One-shot sealed TEST300 audit (N=300, 10k bootstrap, seed=9763, GAP-ORACLE-DISTINCT) + shifted learning audit + length-tertile slices"]
  K["Exp9783: Native flash_attn=True L_pad=512 complete-service cost (3 processes, 0.0 drift, 100% native head parity) + V826 guard overhead & HW map"]
  Z["Exp9784: Unconditional 12-outcome V826 capstone reconciliation preserving V789-V825 lineage"]
  P --> C --> D
  O --> C
  D --> A --> M
  D --> B --> M
  D --> G --> M
  C --> A
  C --> B
  C --> G
  C --> M
  M --> S --> E
  M --> L --> E
  C -. "static & online method authorities" .-> S
  C -. "online method authority" .-> L
  D --> K
  S --> K
  L --> K
  E --> Z
  K --> Z
  V --> Z
  C --> Z
```

Labels stay strictly outside model inputs. `Exp9763` sealed `TRAIN450/CAL150/TEST300` roles strictly before label inspection, and `TEST300` labels remain unopened until `Exp9782` authenticates `Exp9780`'s `prediction_seal_reference` and `Exp9781`'s `online_prediction_seal_reference`. All five model tasks run teacher-forced forward passes and generate zero tokens.

## Phase 1 — Read-Only V826 Contract (Retaining Exp9763), L_pad=512 FP32/Default Dual-Pass Qualification, and Victris v27 (Exp9773–Exp9775)

`Exp9773` qualifies the 12-task V826 (`2026.12.826`) contract, isolates V780–V825 data-driven inside `v826-contract-inputs.json` without modifying `historical_contract_inputs.py`, retains all V825 executed receipts plus `Exp9763`'s sealed unopened `HaluEval/general` cohort (`v825_cohort_retained_score=1`), uses AST import inspection, and emits monotonic `phase_timings_s`.

`Exp9774` closes `Exp9761`'s two-row CPU parity gap via a 2-rung `L_pad=512` GPU1 ablation (`gpu1_fa_fp32_nographs_nb512` with `GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1` first; `gpu1_fa_default_nographs_nb512` fallback), preserves all `0.000000` GPU determinism checks (`0/200` canary, `36/36` 3-process parity, `12/12` pad invariance, `48/48` dual-pass isolation), applies scale-aware CPU alignment (`pooled r>=0.995..0.999`, `relative_dNLL<=0.05`, `dNLL<=0.06`, `T<20` `me/sp r>=0.90` and `T>=20` `>=0.95`) plus direct MAE bounds on the `Exp9763` features, and logs a `2610.28937` FP32-vs-default runtime-shift audit.

`Exp9775` advances FR-11 continuous self-learning in Victris from `v26_exp9762` to `v27_exp9775` without modifying older Victris modules, integrating Adversarial-Injection Mistake-Abstention (`2611.28579`), Inference-Time Model-Shift Conformal Audit (`2610.28937`), Streaming Residual-Quantile OCP (`2610.27740`), and 27-generation Conformal Elo under the external 1000 ms reply budget gate only.

## Phase 2 — Retained HaluEval/general 3-Shard Dual-Pass Logits and Admission (Exp9776–Exp9779)

`Exp9776`, `Exp9777`, and `Exp9778` collect Shards A (`0:300`), B (`300:600`), and C (`600:900`) from retained `Exp9763` — 300 dual-pass items (600 `L_pad=512` GPU1 forwards) each — under `Exp9774`'s verified runtime with per-item checkpoints, 30 raw logit-pair archives per shard, and 5-item end-of-shard determinism spot-checks. `Exp9779` admits all 900 items, cold-recomputes all 90 archived raw logit pairs (`max_abs_recompute_diff <= 1e-12`), and publishes unified static and online feature views without opening labels.

## Phase 3 — Prospective Localized Contrastive Energy, Cross-Domain Shifted Continuous Self-Learning, and Sealed TEST300 Audit (Exp9780–Exp9782)

`Exp9780` fulfills the `Energy-Based Calibrated-Decision Training Floor` on unexposed `HaluEval/general` by fitting and sealing 8 calibrated arms on `TRAIN450/CAL150` strictly before opening `TEST300` labels: pre-registered primary `localized_contrastive_energy`, fair matched `probability_length_rich`, `energy_donor`, `legacy_raw_energy`, `combined_rich`, `prevalence`, `kan_tsl_energy` (`2503.01195`), and `svgp_kan_energy` (`2512.05306`) with `2611.02856` KAN-vs-linear complexity telemetry.

`Exp9781` tests FR-11 continuous self-learning under genuine cross-domain shift (V824 RAGTruth prior -> 15 delayed-label length-shifted `HaluEval/general` blocks `STREAM450`) with local cohort helper isolation (never importing `Exp9780`), comparing `adaptive_localized_energy`, `energy_scale_bias`, and `promptshift_weighted_energy` against `frozen_ragtruth_prior`, `donor_label_energy`, and legacy `Exp9132` 57-col baselines, with real fresh-subprocess E2E-020 crash recovery (exit code 73) plus non-interfering V826/V825 conformal shadows.

`Exp9782` authenticates `Exp9780` and `Exp9781` prediction seals before opening retained `Exp9763`'s `TEST300` labels once (`N=300` independent queries, 10,000 paired bootstrap draws, `seed=9763`, `tail=0.025`), testing whether `localized_contrastive_energy` beats both `probability_length_rich` and `energy_donor` (`independent_generalization_score=1`), auditing cross-domain continuous self-learning at fixed block 14 (`shifted_learning_signal_score=1`), reporting length-tertile slices and all 300 per-unit rows, and logging V826 shadows and deferred reference leads.

## Phase 4 — Native Flash-Attn Complete Service Cost, Hardware Operation Limits, and Reconciliation (Exp9783–Exp9784)

`Exp9783` closes V824 `Exp9758`'s sole cross-kernel mismatch by running 3 fresh GPU1 processes across the first 100 sealed `TEST300` dual-pass `L_pad=512` items (600 live forwards) against V826's own `flash_attn=True`-native heads (`Exp9780`/`Exp9781`), proving both `0.000000` cross-process drift and `100%` exact expected-probability match within `1e-6` (`service_cost_ready_score=1`) with zero `SUBSTRATE_CLASS_MISMATCH` flags, measuring durable adaptation + V826/V825 guard overhead, computing Amdahl ceilings `1/(1-f)`, and mapping V826 verified external hardware/solver leads.

`Exp9784` unconditionally reconciles all 12 V826 outcomes (`Exp9773`–`Exp9784`), recomputes stable historical G1–G4 via `scripts/publication_gate.py --json`, preserves V789–V825 lineage without modifying `historical_contract_inputs.py`, emits monotonic `phase_timings_s`, enforces `<10 MB` primary JSON via hashed sidecars, and freezes honest continuation boundaries for V827.

## Complete cost and hardware requirements

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 24-thread / 125 GiB host: current-milestone gating checks first under `current_milestone_only_v1` with `historical_contract_inputs.py` read-only and AST import inspection, then time-limited non-blocking `health_run`; isolated `CUDA_VISIBLE_DEVICES=""` CPU alignment in `Exp9774`; small-head fitting, 10,000-draw bootstrap, and real E2E-020 exit-73 recovery. |
| Private disk | At least 6 GiB free for 90 archived raw dual-pass logit pairs, hashed sidecars, per-item checkpoints, and logs. |
| Dual RTX 3090 24 GB (GPU1 qualified) | Verify CUDA offload under exclusive `GpuLease`. `Exp9774`, `Exp9776`–`Exp9778`, and `Exp9783` run on GPU1 (`CUDA_VISIBLE_DEVICES=1`) with `Exp9774`'s verified `flash_attn=True` `single_pass` runtime at `L_pad=512`. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`, `architecture=qwen35`); pin GGUF, embedded tokenizer, and `libggml-*.so` hashes; `generated_tokens=0` across all 5 model tasks (`Exp9774`, `Exp9776`–`Exp9778`, `Exp9783`). |
| Victris `arena-sim` wheel | Optional local wheel; absent wheel qualifies `Exp9775` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`). |
| KV260 / PolarFire / GateMate / Wishlist | Preserve existing KV260 `k_max<=5`, PolarFire Linux CPU, and unchanged GateMate JTAG blocker. `2610.31339` CPC FPGA, `2512.12850` KANELÉ, `2604.03345`, `2602.07518` Analogue KAN, `2606.12478`, Extropic `Z1`/`TSU`/`THRML`/`Torx`, Logical Intelligence `Kona`/`Aleph`, NPU, and larger FPGAs stay external leads with zero local speedup claims. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at each phase boundary, before and after minute-scale calls, and inside long loops (60s heartbeat) so every silence gap stays below 600 seconds. Files over 200 lines must be written in chunks of at most 200 lines with progress messages between calls. Each task stops measurement by 3300 seconds, reserving 1200 seconds for verification and 300 seconds for publication within the 4800-second hard cap. Every task obeys `gate_policy = current_milestone_only_v1`, keeps `historical_contract_inputs.py` unmodified, uses AST import inspection, emits monotonic `phase_timings_s` and `runner_identity` (plus `gpu_telemetry` and `concurrent_model_count=1` on GPU tasks per V825 retro), and records required field `health_run`.

`Exp9773` and `Exp9774` use Claude Opus (`max_turns=100`) for read-only contract isolation and `L_pad=512` FP32-vs-default dual-pass runtime determinism qualification. Formulaic 3-shard dual-pass forward collection and admission (`Exp9776`–`Exp9779`) use Codex `gpt-6.1-sol`. Victris v27, prospective localized contrastive energy, cross-domain shifted continuous self-learning, sealed `TEST300` audit, native complete-service cost, and capstone reconciliation (`Exp9775`, `Exp9780`–`Exp9784`, each `max_turns=50`) use Claude Sonnet. All five model tasks declare `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) with `model_load_no_generation` (`generated_tokens=0`); all seven CPU tasks declare `no_model_load` and `MODEL_SPECS: []`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp9773`, `Exp9775`, and `Exp9784` have no structured upstream gate; `Exp9776`, `Exp9777`, and `Exp9778` share independent gates.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp9773-contract | None; authenticate own inputs |
| exp9774-pad512-runtime-determinism | exp9773-contract.contract_ready_score; exp9773-contract.v825_lineage_retained_score |
| exp9775-victris-adversarial-shift-stream | None; authenticate own inputs |
| exp9776-halueval-logits-a | exp9774-pad512-runtime-determinism.pad512_runtime_ready_score; exp9774-pad512-runtime-determinism.dual_pass_isolation_ready_score; exp9773-contract.v825_cohort_retained_score |
| exp9777-halueval-logits-b | exp9774-pad512-runtime-determinism.pad512_runtime_ready_score; exp9774-pad512-runtime-determinism.dual_pass_isolation_ready_score; exp9773-contract.v825_cohort_retained_score |
| exp9778-halueval-logits-c | exp9774-pad512-runtime-determinism.pad512_runtime_ready_score; exp9774-pad512-runtime-determinism.dual_pass_isolation_ready_score; exp9773-contract.v825_cohort_retained_score |
| exp9779-halueval-admission | exp9776-halueval-logits-a.logits_a_ready_score; exp9777-halueval-logits-b.logits_b_ready_score; exp9778-halueval-logits-c.logits_c_ready_score; exp9773-contract.v825_cohort_retained_score |
| exp9780-prospective-contrastive-energy | exp9779-halueval-admission.admission_ready_score; exp9773-contract.static_methods_ready_score |
| exp9781-shifted-stream-self-learning | exp9779-halueval-admission.admission_ready_score; exp9773-contract.online_methods_ready_score |
| exp9782-prospective-decision-audit | exp9779-halueval-admission.admission_ready_score; exp9780-prospective-contrastive-energy.static_predictions_ready_score; exp9781-shifted-stream-self-learning.online_predictions_ready_score |
| exp9783-complete-cost | exp9774-pad512-runtime-determinism.pad512_runtime_ready_score; exp9780-prospective-contrastive-energy.static_predictions_ready_score; exp9781-shifted-stream-self-learning.online_predictions_ready_score |
| exp9784-capstone | None; authenticate own inputs |

## Task contract

Exactly 12 tasks, Exp9773 through Exp9784, in this exact order. Each path is a distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp9773-contract | results/experiment_9773_v826_contract.json |
| 2 | 1 | exp9774-pad512-runtime-determinism | results/experiment_9774_v826_pad512_runtime_determinism.json |
| 3 | 1 | exp9775-victris-adversarial-shift-stream | results/experiment_9775_v826_victris_adversarial_shift_stream.json |
| 4 | 2 | exp9776-halueval-logits-a | results/experiment_9776_v826_halueval_logits_a.json |
| 5 | 2 | exp9777-halueval-logits-b | results/experiment_9777_v826_halueval_logits_b.json |
| 6 | 2 | exp9778-halueval-logits-c | results/experiment_9778_v826_halueval_logits_c.json |
| 7 | 2 | exp9779-halueval-admission | results/experiment_9779_v826_halueval_admission.json |
| 8 | 3 | exp9780-prospective-contrastive-energy | results/experiment_9780_v826_prospective_contrastive_energy.json |
| 9 | 3 | exp9781-shifted-stream-self-learning | results/experiment_9781_v826_shifted_stream_self_learning.json |
| 10 | 3 | exp9782-prospective-decision-audit | results/experiment_9782_v826_prospective_decision_audit.json |
| 11 | 4 | exp9783-complete-cost | results/experiment_9783_v826_complete_cost.json |
| 12 | 4 | exp9784-capstone | results/experiment_9784_v826_capstone.json |

## Planning verification

Verify exact object and table parity between the embedded YAML contract below and `research-roadmap-next.yaml`, prompt brace encoding, backward gate field existence, four-field `prior_failures` compliance, operation-accurate model metadata, `gate_policy = current_milestone_only_v1` compliance, and all roadmap linters (`exclusion_manifest_lint.py`, `harness_fit_lint.py`, `overdue_priority_lint.py`, `audit_roadmap_gates.py`). Planning does not activate the queue or execute any proposed experiment.

## Full machine-readable contract

```yaml
milestone: 2026.12.826
milestone_title: Qwen3.8-27B L_pad=512 FP32/Default Flash-Attn Dual-Pass Qualification & Native Service Cost, Retained Unexposed
  HaluEval/general Localized Context-Contrastive Energy Verification (TEST300), Cross-Domain Shifted Continuous Self-Learning,
  and Victris v27 Adversarial-Abstention/Model-Shift/Stream-OCP Guard
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp9773-contract
  title: 'Exp9773: Qualify 12-task V826 contract with read-only historical_contract_inputs.py (V780-V825 data-driven isolation),
    retain Exp9763 sealed HaluEval/general cohort and V825 receipts, and emit monotonic phase_timings_s under current_milestone_only_v1'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.826
  deliverable: results/experiment_9773_v826_contract.json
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nV825 (2026.12.825) completed 5 compute-bound tasks cleanly in\
    \ 62.0 min with zero adversarial flags (results/operational_retro_2026_12_825.json, sha256:17b2d297e749ca8d4d9b1930124f291672fdb4107cb72c51a9af8cc8b73f1372):\n\
    - Exp9760 (sha256:31c4293ed1fd1f0ccd6e8d7d26d829cb803cfe2c59acbab2fbaa5e1297bfa4a5, 837.7s): PASSED (contract_ready_score=1,\
    \ v824_lineage_retained_score=1, 8/8 gating checks, read-only historical_contract_inputs.py, AST importer inspection).\n\
    - Exp9762 (sha256:0534ec96d8f79518f31a180829f84c31e4a8b34bdbaf58a98c63a3ea630baa42, 44.7s): PASSED (victris_v26_ready_score=1,\
    \ verdict_class=null offline, within_1000ms_budget=true, max_tick_ms=1.087, 26 generations).\n- Exp9763 (sha256:73010f146c68a226ad63a199a4f3bf627fde7ad975b9b58f827439e7f3bd93da,\
    \ 905.9s): PASSED (cohort_authority_ready_score=1, verdict_class=positive, 900 unexposed HaluEval/general queries and\
    \ responses, source_id_overlap_count=0, prose_shingle_overlap_count=0, max_total_tokens=398, roles_sealed_before_label_access=true,\
    \ seed=9763). Because Exp9764-Exp9770 were gate-blocked and never ran, evaluator_labels.json (sha256:0c85c57c8007e674ce0b3c2206063903240594a5d067b295026595037cda0889)\
    \ remains strictly unopened.\n- Exp9772 (sha256:7bf0a79adc9fe64381b017fb4335ac0e0a3507f7e0c9801753f0639611891c55, 617.6s):\
    \ PASSED (reconciliation_ready_score=1, verdict_class=positive, zero flags).\n- Exp9761 (sha256:242abe7d051e6235445c7a101a7d08d4d3b9d6482b29e0fb638a4176b4a025d9,\
    \ 1314.7s): Returned pad512_runtime_ready_score=0, dual_pass_isolation_ready_score=1, verdict_class=null. Every GPU determinism,\
    \ isolation, and memory check passed with 0.000000 error (0/200 canary glitches, 12/12 pad invariance, 36/36 3-process\
    \ parity, 48/48 dual-pass isolation, peak_used_mb=16746, oom_count=0, mean_forward_s=0.600s, isolated CPU backend_counts=[1],\
    \ pooled N=892 CPU correlations nll=0.99957, entropy=0.99927, marginal_energy=0.99846, spill=0.99816). Only two per-row\
    \ CPU checks failed: 7-token unit=0 conditional (marginal_energy r=0.93589 vs 0.95 while top1=1.0 and dNLL=0.00757) and\
    \ higher-NLL unit=2 unconditional (dNLL=0.05484 vs 0.05 while mean_nll=1.820 so relative_dNLL=0.0301 and all 4 correlations>=0.9987).\
    \ Exp9761 never tested GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1 with flash_attn=True at L_pad=512.\n\nV825 is preserved byte-for-byte\
    \ in openspec/change-proposals/research-roadmap-v825-preserved-20261204.md (sha256:3733de0d7b765781580e310b2b53a9efce918a3441b647977f0e252ea064d5a7)\
    \ and openspec/change-proposals/research-roadmap-v825-queue-preserved-20261204.yaml (sha256:8f4bb60f9ba0b8b74de466ed95f8001fcb61e2ee829fe147c31ee033f0f0ac59),\
    \ alongside openspec/change-proposals/v825-contract-inputs.json (sha256:620b4ed5f768941aef85af51addb47622a40952b7dc1eaada0f3739728c2a73e)\
    \ and openspec/change-proposals/v825-capstone-inputs.json (sha256:c6ab4b8ed146d0960c3e8d4631a4ee9c32d24dc9e7fc76a042d072ca550d4de6).\n\
    \nRetained Exp9763 authenticated HaluEval/general cohort pins (TEST300 labels strictly unopened):\n- Authority artifact:\
    \ results/experiment_9763_v825_halueval_general_cohort_authority.json (sha256:73010f146c68a226ad63a199a4f3bf627fde7ad975b9b58f827439e7f3bd93da)\n\
    - Public roster (900 items, no labels): results/raw/experiment_9763_v825_halueval_general_cohort_authority/public_roster.json\
    \ (sha256:ec46a1e32787d9c4c35fd0218159ec831aeb929a4c385e5889a3eb596e78d7f1)\n- Shard A (items 0:300): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_a.json\
    \ (sha256:f2acbd5f92e89fd07ab54d711cca38d3d0680f586fb18f1eceb269780751aaef)\n- Shard B (items 300:600): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_b.json\
    \ (sha256:51ec92c2d690d00adb3962940e973b5d23c72fc50cfca031304b4739e469269c)\n- Shard C (items 600:900): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_c.json\
    \ (sha256:a1121f3ffd52ee4a8e7f35d12364ab045c01390d2d5fffb1046726381bd5a4e8)\n- Protocol & role seal: results/raw/experiment_9763_v825_halueval_general_cohort_authority/seal.json\
    \ (sha256:ffb96064725ce2e067a40165a4c42ebdbca0667acb6d547d3ed6e06f098dba3e)\n- Evaluator labels (OPEN ONLY IN Exp9782):\
    \ results/raw/experiment_9763_v825_halueval_general_cohort_authority/evaluator_labels.json (sha256:0c85c57c8007e674ce0b3c2206063903240594a5d067b295026595037cda0889)\n\
    \nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,\
    \ in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and every other\
    \ *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks include every\
    \ existing test that imports a changed module. If there is nothing to check, or a check did not run, the gate fails.\n\
    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.\
    \ Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every\
    \ failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency,\
    \ test duration, shard duration) is a reported measurement. It is never part of pass or fail, and new tests do not assert\
    \ it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication\
    \ checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports\
    \ a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v825_contract_evidence.py and python/carnot/reporting/v825_contract.py\
    \ (READ-ONLY proven read-only pattern with AST import inventory and monotonic phase_timings_s)\n- openspec/change-proposals/v825-contract-inputs.json\n\
    - python/carnot/reporting/historical_contract_inputs.py (READ-ONLY — DO NOT MODIFY THIS FILE!)\n- openspec/change-proposals/research-roadmap-vNEXT.md\
    \ and research-roadmap.yaml (activated V826 queue)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9773:\
    \ Qualify the 12-task V826 (2026.12.826) execution contract, retain all passed V815/V819/V822/V823/V824/V825 receipts\
    \ INCLUDING Exp9763's authenticated unopened HaluEval/general cohort (v825_cohort_retained_score=1), isolate V780-V825\
    \ data-driven in v826-contract-inputs.json WITHOUT modifying historical_contract_inputs.py, and emit explicit monotonic\
    \ phase_timings_s under gate_policy = current_milestone_only_v1. Deliver results/experiment_9773_v826_contract.json.\n\
    1. CRITICAL NON-MUTATION RULE: Do NOT modify python/carnot/reporting/historical_contract_inputs.py or any pre-existing\
    \ shared Python module. Create ONLY new V826-owned files:\n   - python/carnot/reporting/v826_contract_evidence.py\n  \
    \ - python/carnot/reporting/v826_contract.py\n   - scripts/experiments/experiment_9773_v826_contract.py\n   - tests/python/test_v826_contract_9773.py\n\
    \   - openspec/change-proposals/v826-contract-inputs.json\n   Define local test fixtures in tests/python/test_v826_contract_9773.py\
    \ and use Python AST import inspection (not filename-substring scanning) so zero older zero-external-importer checks are\
    \ violated.\n2. Isolate V780-V825 byte-for-byte in openspec/change-proposals/v826-contract-inputs.json, read history.CAPSTONES[815]\
    \ read-only, and authenticate V825 preserved design/queue, v825-contract-inputs.json, v825-capstone-inputs.json, operational_retro_2026_12_825.json,\
    \ and executed V825 artifacts (Exp9760-Exp9763, Exp9772) plus V824/V823/V822 receipts.\n3. Directly retain Exp9763 (v825_cohort_retained_score=1):\
    \ authenticate Exp9763 JSON plus public_roster.json, shard_a.json, shard_b.json, shard_c.json, seal.json, and evaluator_labels.json\
    \ by exact SHA256 WITHOUT reading TEST300 label values, and verify that Exp9764-Exp9770 produced zero label-opening audit\
    \ artifacts.\n4. Authenticate exact 12-task V826 parity between openspec/change-proposals/research-roadmap-vNEXT.md and\
    \ the activated V826 YAML (Exp9773-Exp9784), plus immutable upstream authorities (Exp9097, Exp9126, Exp9132, Exp9633-Exp9635,\
    \ Exp9687, V822 Exp9723-Exp9734, V823 Exp9735-Exp9738/Exp9746, V824 Exp9747-Exp9759, V825 Exp9760-Exp9763/Exp9772).\n\
    5. Record explicit monotonic phase_timings_s (authority_inspection_s, gating_checks_s, cold_replay_s, health_run_s, publication_s),\
    \ runner_identity, and task_classification=synthesis_only.\n6. Enforce gate_policy = current_milestone_only_v1: gate strictly\
    \ on V826-owned tests + direct importers (0 pre-existing), scoped ruff check/format, strict mypy, check_spec_coverage.py,\
    \ 100.0 percent owned statement coverage (zero exclusions), cold replay, and <10 MB primary JSON. Run older historical\
    \ shards afterward in a 600s non-blocking health_run (affects_gate=false).\nMODEL_SPECS: []. Requested inference_substrate_class:\
    \ no_model_load. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`)\
    \ at each phase boundary, before and after every call that can take minutes (model load, forward pass, benchmark, or subprocess),\
    \ and inside any long loop with a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over\
    \ 200 lines in chunks of at most 200 lines with a progress message between tool calls. Never write one huge file in one\
    \ tool call.\n2. Update openspec/capabilities/research-reporting/spec.md with REQ-REPORT-9773-* and SCENARIO-REPORT-9773-*\
    \ covering gate_policy = current_milestone_only_v1, read-only historical_contract_inputs.py, V825 preservation/retention,\
    \ Exp9763 unopened-cohort retention, AST importer checks, and monotonic phase_timings_s.\n3. Verify historical_contract_inputs.py\
    \ is unmodified. Implement the five V826-owned files in <=200-line chunks with zero wall-clock test assertions. Add unit\
    \ tests verifying OWNED excludes historical_contract_inputs.py, modified_modules() isolates later tasks' new files, V780-V825\
    \ authenticate data-driven, v825_cohort_retained_score authenticates all 7 Exp9763 pins without opening TEST300 labels,\
    \ and phase_timings_s is non-negative and monotonic.\n4. Run all gating checks first (owned pytest with 100.0 percent\
    \ statement coverage, zero pre-existing importers AST check, ruff check/format, strict mypy, spec coverage, cold replay).\n\
    5. Run the 600s time-limited non-blocking health_run over older historical/consumer shards and record exact ran/passed/failed/timeouts\
    \ lists and elapsed seconds in health_run.\n6. Offload bulky tables to hashed sidecars so results/experiment_9773_v826_contract.json\
    \ stays < 10,485,760 bytes. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict, publish\
    \ atomically, and reconcile openspec/, _bmad/traceability.md, ops/status.md, and ops/changelog.md.\n\nREQUIRED ARTIFACT\
    \ FIELDS:\n- experiment_id (9773), milestone (2026.12.826), task_id (exp9773-contract), run_date, duration_s, phase_timings_s,\
    \ runner_identity, task_classification (synthesis_only), random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate\
    \ (cpu_deterministic_contract_v826), inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle\
    \ (false).\n- gate_policy: current_milestone_only_v1.\n- health_run: object with ran, passed, failed, timeouts, wall_time_s,\
    \ affects_gate=false.\n- honest_verdict: complete_positive_v826_contract or complete_disqualified_v826_contract.\n- verdict_class:\
    \ positive | disqualified | blocked | null | partial.\n- contract_ready_score: integer 0/1.\n- replay_authority_ready_score:\
    \ integer 0/1.\n- v825_lineage_retained_score: integer 0/1 (1 iff V825 preserved design/queue, Exp9760-Exp9763, Exp9772,\
    \ and operational_retro_2026_12_825.json authenticate).\n- v825_cohort_retained_score: integer 0/1 (1 iff Exp9763 authority\
    \ + public_roster + shard_a/b/c + seal + unopened evaluator_labels authenticate by SHA256).\n- v824_lineage_retained_score:\
    \ integer 0/1.\n- v823_lineage_retained_score: integer 0/1.\n- v822_lineage_retained_score: integer 0/1.\n- source_ready_score:\
    \ integer 0/1.\n- static_methods_ready_score: integer 0/1.\n- online_methods_ready_score: integer 0/1.\n- gating_checks,\
    \ owned_statement_coverage, rows, per_unit_rows, gate_check_summary, preconditions_checked, sample_size_budget, field_principles,\
    \ current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9773_v826_contract.py\
    \ --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9774-pad512-runtime-determinism
  title: 'Exp9774: Qualify GPU1 flash_attn=True L_pad=512 dual-pass Qwen3.8-27B runtime via FP32-vs-default ablation (0/200
    canary, 0.0 3-process/dual-pass parity, scale-aware CPU alignment, and Exp9763 feature MAE bounds)'
  phase: 1
  track: inference
  priority: high
  requires_gpu: true
  max_turns: 100
  estimated_wall_time_min: 25
  per_unit_rows: true
  milestone: 2026.12.826
  deliverable: results/experiment_9774_v826_pad512_runtime_determinism.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: &id001
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  model: opus
  agent_type: claude
  gated_on:
  - upstream: exp9773-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  - upstream: exp9773-contract
    artifact_field: v825_lineage_retained_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9761-pad512-runtime-determinism
    verdict: complete_null_v825_pad512_runtime
    addressed_by: 'In V825, Exp9761 (sha256:242abe7d051e6235445c7a101a7d08d4d3b9d6482b29e0fb638a4176b4a025d9, 1314.7s, zero
      flags) passed ALL bit-exact GPU checks at L_pad=512 (0/200 canary glitches, 12/12 pad invariance 0.0, 36/36 3-process
      parity 0.0, 48/48 dual-pass isolation 0.0, oom_count=0, isolated CPU backend_counts=[1], pooled N=892 CPU correlations
      nll=0.99957, entropy=0.99927, marginal_energy=0.99846, spill=0.99816). It failed pad512_runtime_ready_score=0 solely
      on two scale-unadjusted single-row CPU checks: 7-token unit=0 conditional (marginal_energy r=0.93589 vs 0.95 while top1=1.0,
      dNLL=0.00757) and higher-NLL unit=2 unconditional (dNLL=0.05484 vs 0.05 while mean_nll=1.820 -> relative_dNLL=0.0301
      and all 4 r>=0.9987), while never testing GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1 with flash_attn=True at L_pad=512. Exp9774
      runs a 2-rung GPU1 ablation (Rung 1 gpu1_fa_fp32_nographs_nb512 with GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1; Rung 2 gpu1_fa_default_nographs_nb512
      fallback), keeps all 0.000000 GPU determinism checks unchanged, adds scale-aware per-row CPU parity (relative_dNLL<=0.05,
      dNLL<=0.06, short T<20 me/sp r>=0.90 alongside T>=20 r>=0.95 and strict pooled r>=0.995..0.999), and enforces direct
      MAE bounds on the actual Exp9763 localized_contrastive_energy and probability_length_rich features plus a 2610.28937
      FP32-vs-default shift audit.'
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nIn V825, Exp9761 (sha256:242abe7d051e6235445c7a101a7d08d4d3b9d6482b29e0fb638a4176b4a025d9,\
    \ 1314.7s) proved that GPU1 flash_attn=True single_pass at L_pad=512 has ZERO glitches across 200 canary repeats (0/200),\
    \ 12/12 pad-invariance pairs (0.0), 36/36 3-process comparisons (0.0), and 48/48 dual-pass conditional/unconditional isolation\
    \ checks (0.0), with peak_used_mb=16746, oom_count=0, mean_forward_s=0.600s, and pooled N=892 isolated CPU correlations\
    \ nll=0.99957, entropy=0.99927, marginal_energy=0.99846, spill=0.99816.\nForensic inspection of Exp9761's saved raw .npy\
    \ tensors isolated the exact reason pad512_runtime_ready_score read 0:\n1. 7-token unit=0 conditional scored marginal_energy\
    \ r=0.93589 vs 0.95 (while top1=1.0000, dNLL=0.00757, nll r=0.99999, entropy r=0.99919, spill r=0.96313).\n2. Unconditional\
    \ unit=2 scored dNLL=0.05484 vs 0.05 (while mean_nll=1.820, giving relative_dNLL=0.0301 — lower than conditional unit=1\
    \ at 0.0453 — and all four correlations 0.99873..0.99931).\n3. Exp9761 ran without GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1,\
    \ so FP32 cuBLAS compute under flash_attn=True at L_pad=512 was never tested. Meanwhile, arXiv:2610.28937 (NeurIPS 2026)\
    \ highlights auditing inference-time model/kernel shifts directly on downstream scores.\n\nVALIDATION GATE POLICY (operator\
    \ decision 2026-11-30). This policy overrides any conflicting instruction in this task, in a prior milestone, or in a\
    \ reused module.\n1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on\
    \ checks of the code that this milestone creates or changes. Those checks include every existing test that imports a changed\
    \ module. If there is nothing to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer\
    \ shards, historical shards, repository-wide suites) are a repository health run. Run it after the gating checks, with\
    \ a time limit. The artifact field health_run is required: record what ran, and every failure and timeout. A health run\
    \ result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration)\
    \ is a reported measurement. It is never part of pass or fail, and new tests do not assert it. Exception: the external\
    \ Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum\
    \ duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/pad512_runtime_9761.py, pad512_runtime_worker_9761.py, pad512_runtime_runner_9761.py\
    \ (READ-ONLY — do NOT modify!)\n- results/experiment_9761_v825_pad512_runtime_determinism.json and results/experiment_9748_v824_runtime_determinism.json\n\
    - python/carnot/reporting/halueval_general_cohort_9763.py (for exact Exp9763 feature definitions)\n- openspec/capabilities/research-reporting/spec.md\n\
    \nTASK:\n\nExp9774: Qualify GPU1 flash_attn=True single_pass Qwen3.8-27B runtime at L_pad=512 via a 2-rung FP32-vs-default\
    \ ablation (Rung 1 gpu1_fa_fp32_nographs_nb512 with GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1; Rung 2 gpu1_fa_default_nographs_nb512\
    \ fallback), keeping all bit-exact 0.000000 GPU determinism and dual-pass isolation checks intact, applying scale-aware\
    \ CPU alignment plus direct Exp9763 feature MAE bounds, and logging a 2610.28937 FP32-vs-default runtime-shift diagnostic.\
    \ Deliver results/experiment_9774_v826_pad512_runtime_determinism.json.\n1. CRITICAL NON-MUTATION RULE: Do NOT modify\
    \ any pre-existing file in python/carnot/. Create ONLY new V826-owned files:\n   - python/carnot/reporting/pad512_runtime_9774.py\n\
    \   - python/carnot/reporting/pad512_runtime_worker_9774.py\n   - python/carnot/reporting/pad512_runtime_runner_9774.py\n\
    \   - scripts/experiments/experiment_9774_v826_pad512_runtime_determinism.py\n   - tests/python/test_pad512_runtime_9774.py\n\
    \   Use AST import inspection for zero pre-existing importers and define local test fixtures.\n2. Run under exclusive\
    \ GpuLease on GPU1 (CUDA_VISIBLE_DEVICES=1) with frozen unsloth/Qwen3.8-27B-GGUF (Q4_K_M, generated_tokens=0, pad_length=512,\
    \ n_batch=512, n_ubatch=512, n_ctx=2048, flash_attn=True, GGML_CUDA_DISABLE_GRAPHS=1, CUBLAS_WORKSPACE_CONFIG=:4096:8).\
    \ Pin GGUF, embedded tokenizer, and libggml-*.so hashes.\n3. 2-Rung Qualification Protocol:\n   - Rung 1 (gpu1_fa_fp32_nographs_nb512):\
    \ adds GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1. Run the 200-repeat canary (must achieve 0/200 glitches vs majority SHA256),\
    \ 3-process bit-exact parity across all 6 pilot units x 2 modes (36/36 max_abs_logit_error == 0.0), pad-token invariance\
    \ (12/12 == 0.0), dual-pass conditional/unconditional isolation (AB, BA, fresh-process: 48/48 == 0.0), and VRAM envelope\
    \ (oom_count == 0).\n   - Rung 2 (gpu1_fa_default_nographs_nb512): run full qualification ONLY if Rung 1 has >=1 glitch\
    \ or fails CPU/feature parity; otherwise run a 6-unit dual-pass comparison pass on Rung 2 to quantify FP32-vs-default\
    \ score shift per arXiv:2610.28937.\n4. Truly isolated CPU reference (CUDA_VISIBLE_DEVICES=\"\", n_gpu_layers=0, assert\
    \ backend_counts==[1], cuda_compute_buffer_occurrences==0) across all 6 pilot units x 2 modes (12 rows, N=892 answer tokens).\
    \ Enforce ALL THREE CPU-alignment tiers on the selected rung:\n   - Pooled across all 12 rows (N=892 tokens): nll r >=\
    \ 0.999, entropy r >= 0.998, marginal_energy r >= 0.995, spill r >= 0.995, pooled mean_abs_delta_nll <= 0.045, pooled\
    \ top1 >= 0.97.\n   - Per-row across all 12 rows: top1 >= 0.95, nll r >= 0.99, entropy r >= 0.99, mean_abs_delta_nll <=\
    \ 0.06 AND relative_delta_nll (mean_abs_delta_nll / mean_cpu_nll) <= 0.05; marginal_energy r >= 0.95 and spill r >= 0.95\
    \ for T >= 20, and >= 0.90 for short T < 20 sequences.\n   - Answer-level Exp9763 feature parity across all 6 pilot units\
    \ (GPU vs isolated CPU MAE): mean_nll <= 0.02, mean_entropy <= 0.03, mean_delta_nll_ctx <= 0.02, mean_M <= 0.15, p95_M\
    \ <= 0.20, mean_E_tok <= 0.15, mean_delta_M_ctx <= 0.15, mean_delta_E_tok_ctx <= 0.15, mean_abs_D <= 0.20.\n5. Record\
    \ monotonic phase_timings_s (setup_s, model_load_s, inference_s, validation_s, artifact_write_s), gpu_telemetry (timestamped\
    \ GPU1 samples or explicit unavailable state), concurrent_model_count=1, and runner_identity per V825 retro. NEVER emit\
    \ a blocked_* honest_verdict after live GPU forwards; use complete_positive_v826_pad512_runtime or complete_null_v826_pad512_runtime.\n\
    MODEL_SPECS: unsloth/Qwen3.8-27B-GGUF (Q4_K_M). Requested inference_substrate_class: model_load_no_generation. generated_tokens=0.\n\
    \nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after\
    \ every call that can take minutes (model load, forward pass, benchmark, or subprocess), and inside any long loop with\
    \ a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over 200 lines in chunks of at most\
    \ 200 lines with a progress message between tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9774-* and SCENARIO-REPORT-9774-* covering 2-rung FP32-vs-default L_pad=512 qualification, 0/200 canary,\
    \ 0.0 dual-pass isolation, scale-aware CPU alignment, Exp9763 feature parity MAE bounds, and 2610.28937 shift telemetry.\n\
    3. Implement the five V826-owned files in <=200-line chunks with zero wall-clock test assertions. Add unit tests covering\
    \ majority-hash canary detection, 0.0 dual-pass isolation, Rung 1->Rung 2 selection, scale-aware CPU alignment (including\
    \ short T<20 vs T>=20 and relative_delta_nll), feature MAE calculation, and isolated CPU stderr parsing.\n4. Run gating\
    \ checks (owned pytest with 100.0 percent statement coverage, zero pre-existing importers AST check, ruff check/format,\
    \ strict mypy, spec coverage).\n5. Execute live GPU1 + isolated CPU qualification under GpuLease with flushed progress\
    \ lines at every rung and every 25 canary repeats. Stop measurement by 3300s.\n6. Run cold replay, scripts/adversarial_verify.py,\
    \ scripts/verdict_row_consistency_lint.py --strict, and a bounded 180s non-blocking health_run. Publish results/experiment_9774_v826_pad512_runtime_determinism.json\
    \ atomically and reconcile docs.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9774), milestone (2026.12.826), task_id\
    \ (exp9774-pad512-runtime-determinism), run_date, duration_s, phase_timings_s, runner_identity, concurrent_model_count\
    \ (1), gpu_telemetry, task_classification (compute_bound), random_seed, reproducibility_checksum, MODEL_SPECS, inference_substrate\
    \ (live_gpu_qwen38_27b_pad512_determinism), inference_substrate_class (model_load_no_generation), requested_inference_substrate_class\
    \ (model_load_no_generation), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v826_pad512_runtime\
    \ or complete_null_v826_pad512_runtime.\n- verdict_class: positive | null | disqualified | blocked | partial.\n- pad512_runtime_ready_score:\
    \ integer 0/1.\n- dual_pass_isolation_ready_score: integer 0/1.\n- execution_mode (single_pass), selected_rung_id, qualified_runtime_config_pad512,\
    \ stress_canary_rows, cross_process_rows, pad_invariance_rows, dual_pass_isolation_rows, cpu_only_isolation_receipts,\
    \ cpu_alignment_summary, feature_parity_summary, model_shift_audit_2610_28937, vram_summary, shard_budget_summary, rows,\
    \ per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9774_v826_pad512_runtime_determinism.py\
    \ --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9775-victris-adversarial-shift-stream
  title: 'Exp9775: Advance Victris FR-11 continuous self-learning to v27 with Adversarial-Injection Mistake-Abstention (2611.28579),
    Inference-Time Model-Shift Conformal Audit (2610.28937), Streaming Residual-Quantile OCP (2610.27740), and 27-Gen Elo'
  phase: 1
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.826
  deliverable: results/experiment_9775_v826_victris_adversarial_shift_stream.json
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nExp9762 (results/experiment_9762_v825_victris_dasc_efficiency_phase.json,\
    \ sha256:0534ec96d8f79518f31a180829f84c31e4a8b34bdbaf58a98c63a3ea630baa42, 44.7s) passed offline qualification cleanly\
    \ (victris_v26_ready_score=1, within_1000ms_budget=true, max_tick_ms=1.087, verdict_class=null offline when arena_sim\
    \ is absent, zero flags).\nThe V826 arXiv scan identified three fresh 2026 continuous-learning and conformal-verification\
    \ methods not yet integrated into Victris:\n1. Tight Mistake-Abstention Tradeoffs for Sequential Prediction under Adversarial\
    \ Injections (arXiv:2611.28579, Nov 2026): monitors clean + adversarial-injection streams and enforces tight mistake-abstention\
    \ tradeoffs.\n2. Auditing Conformal Prediction for Language Models Under Inference-Time Model Shift (arXiv:2610.28937,\
    \ Doula et al., NeurIPS 2026): detects non-exchangeability score shifts induced by runtime/policy/quantization changes\
    \ and inflates abstention margins.\n3. Practical Advantages of Online Conformal Prediction for Data Streams (arXiv:2610.27740,\
    \ Chretien et al., Oct 2026): sequential least-squares plus online gradient residual-quantile tracking under streaming\
    \ drift.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in\
    \ this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and every\
    \ other *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks include\
    \ every existing test that imports a changed module. If there is nothing to check, or a check did not run, the gate fails.\n\
    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.\
    \ Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every\
    \ failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency,\
    \ test duration, shard duration) is a reported measurement. It is never part of pass or fail, and new tests do not assert\
    \ it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication\
    \ checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports\
    \ a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/victris/dasc_efficiency_phase_9762.py (READ-ONLY\
    \ — do NOT modify!)\n- results/experiment_9762_v825_victris_dasc_efficiency_phase.json\n- openspec/capabilities/victris-energy-bot/spec.md\n\
    \nTASK:\n\nExp9775: Advance Victris FR-11 continuous self-learning from v26_exp9762 to v27_exp9775 without modifying any\
    \ pre-existing Victris file, integrating Adversarial-Injection Mistake-Abstention (2611.28579), Inference-Time Model-Shift\
    \ Conformal Audit (2610.28937), Streaming Residual-Quantile OCP (2610.27740), and 27-generation Conformal Elo under the\
    \ external Victris 1000 ms reply budget gate only. Deliver results/experiment_9775_v826_victris_adversarial_shift_stream.json.\n\
    1. CRITICAL NON-MUTATION RULE: Do NOT modify any pre-existing Victris or reporting file. Create ONLY new V826-owned files:\n\
    \   - python/carnot/victris/adversarial_shift_stream_9775.py\n   - scripts/experiments/experiment_9775_v826_victris_adversarial_shift_stream.py\n\
    \   - tests/python/test_victris_adversarial_shift_stream_9775.py\n   Use AST import inspection (zero pre-existing importers)\
    \ and local test fixtures.\n2. Authenticate Exp9762 (sha256:0534ec96d8f79518f31a180829f84c31e4a8b34bdbaf58a98c63a3ea630baa42)\
    \ and preserve the 26-generation archive lineage (v1_exp9258..v26_exp9762) plus new generation v27_exp9775 (27 generations\
    \ total).\n3. Implement and mathematically qualify on CPU:\n   - AdversarialInjectionAbstentionGuard (2611.28579): tracks\
    \ empirical mistake rate and abstention rate under simulated clean + adversarial-injection regimes, verifying mistake-bound\
    \ compliance without degenerate 100% abstention.\n   - ModelShiftConformalAuditor (2610.28937): computes non-exchangeability\
    \ score shift (KS / Wasserstein / quantile drift) between reference and shifted score streams and adjusts conformal margin\
    \ conservatively.\n   - StreamingResidualQuantileOCP (2610.27740): online least-squares + gradient residual-quantile tracker\
    \ compared against fixed-window conformal baseline on drifting streams.\n   - 27-generation Bradley-Terry / Conformal\
    \ Elo audit over synthetic self-play traces (explicitly labeled offline synthetic Elo, NOT arena strength when arena_sim\
    \ is absent).\n4. Enforce ONLY the external Victris 1000 ms reply budget gate (within_1000ms_budget == true, max_tick_ms\
    \ < 1000.0). Report all other timings purely as measurements with zero internal wall-clock assertions.\n5. When arena_sim\
    \ is absent, emit verdict_class=\"null\", arena_sim_installed=false, arena_strength_established=false, heldout_matches_played=0,\
    \ victris_v27_ready_score=1, honest_verdict=\"complete_null_victris_v27_adversarial_shift_stream\".\nMODEL_SPECS: [].\
    \ Requested inference_substrate_class: no_model_load. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress\
    \ line (`print(..., flush=True)`) at each phase boundary, before and after every call that can take minutes (model load,\
    \ forward pass, benchmark, or subprocess), and inside any long loop with a 60-second heartbeat so every silence gap stays\
    \ below 600 seconds. Write any file over 200 lines in chunks of at most 200 lines with a progress message between tool\
    \ calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/victris-energy-bot/spec.md with\
    \ REQ-VICTRIS-9775-* and SCENARIO-VICTRIS-9775-* covering 2611.28579, 2610.28937, 2610.27740, 27-generation Elo, and external\
    \ 1000 ms reply budget compliance.\n3. Implement the three V826-owned files in <=200-line chunks with zero internal wall-clock\
    \ assertions.\n4. Run gating checks (owned pytest with 100.0 percent statement coverage, zero pre-existing importers AST\
    \ check, ruff check/format, strict mypy, spec coverage, cold replay).\n5. Run scripts/adversarial_verify.py, scripts/verdict_row_consistency_lint.py\
    \ --strict, and a bounded 120s non-blocking health_run.\n6. Publish results/experiment_9775_v826_victris_adversarial_shift_stream.json\
    \ atomically and reconcile docs.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9775), milestone (2026.12.826), task_id\
    \ (exp9775-victris-adversarial-shift-stream), run_date, duration_s, phase_timings_s, runner_identity, task_classification\
    \ (synthesis_only), random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_victris_v27_offline),\
    \ inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_null_victris_v27_adversarial_shift_stream\
    \ or complete_positive_victris_v27_adversarial_shift_stream or complete_disqualified_victris_v27_adversarial_shift_stream.\n\
    - verdict_class: null | positive | disqualified | blocked | partial.\n- victris_v27_ready_score: integer 0/1.\n- archive_versions\
    \ (27 entries v1_exp9258..v27_exp9775), arena_sim_installed, arena_strength_established, heldout_matches_played, within_1000ms_budget,\
    \ max_tick_ms, adversarial_injection_guard_2611_28579, model_shift_audit_2610_28937, streaming_residual_ocp_2610_27740,\
    \ conformal_elo_summary, rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget,\
    \ current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9775_v826_victris_adversarial_shift_stream.py\
    \ --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9776-halueval-logits-a
  title: 'Exp9776: Collect deterministic dual-pass (conditional + unconditional) L_pad=512 frozen Qwen3.8-27B logits for retained
    Exp9763 HaluEval/general Shard A (items 0:300, 600 forwards) under Exp9774 verified runtime'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.826
  deliverable: results/experiment_9776_v826_halueval_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9774-pad512-runtime-determinism
    artifact_field: pad512_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9774-pad512-runtime-determinism
    artifact_field: dual_pass_isolation_ready_score
    op: ==
    value: 1
  - upstream: exp9773-contract
    artifact_field: v825_cohort_retained_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9764-halueval-logits-a
    verdict: blocked_gate_check_failed
    addressed_by: In V825, exp9764-halueval-logits-a was gate-blocked solely because Exp9761 returned pad512_runtime_ready_score=0
      on two scale-unadjusted single-row CPU checks despite 0/200 canary glitches and 0.0 dual-pass isolation. V826 Exp9774
      closes that exact runtime blocker via FP32-vs-default ablation + scale-aware CPU/feature parity, and Exp9773 retains
      Exp9763's already-authenticated unopened HaluEval/general shards directly.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nExp9774 qualified the deterministic GPU1 flash_attn=True single_pass\
    \ L_pad=512 Qwen3.8-27B runtime with 0.0 dual-pass isolation and verified Exp9763 feature parity. Exp9773 retained Exp9763's\
    \ authenticated unopened HaluEval/general cohort (900 items, max_total_tokens=398 <= 512).\nRetained Exp9763 authenticated\
    \ HaluEval/general cohort pins (TEST300 labels strictly unopened):\n- Authority artifact: results/experiment_9763_v825_halueval_general_cohort_authority.json\
    \ (sha256:73010f146c68a226ad63a199a4f3bf627fde7ad975b9b58f827439e7f3bd93da)\n- Public roster (900 items, no labels): results/raw/experiment_9763_v825_halueval_general_cohort_authority/public_roster.json\
    \ (sha256:ec46a1e32787d9c4c35fd0218159ec831aeb929a4c385e5889a3eb596e78d7f1)\n- Shard A (items 0:300): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_a.json\
    \ (sha256:f2acbd5f92e89fd07ab54d711cca38d3d0680f586fb18f1eceb269780751aaef)\n- Shard B (items 300:600): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_b.json\
    \ (sha256:51ec92c2d690d00adb3962940e973b5d23c72fc50cfca031304b4739e469269c)\n- Shard C (items 600:900): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_c.json\
    \ (sha256:a1121f3ffd52ee4a8e7f35d12364ab045c01390d2d5fffb1046726381bd5a4e8)\n- Protocol & role seal: results/raw/experiment_9763_v825_halueval_general_cohort_authority/seal.json\
    \ (sha256:ffb96064725ce2e067a40165a4c42ebdbca0667acb6d547d3ed6e06f098dba3e)\n- Evaluator labels (OPEN ONLY IN Exp9782):\
    \ results/raw/experiment_9763_v825_halueval_general_cohort_authority/evaluator_labels.json (sha256:0c85c57c8007e674ce0b3c2206063903240594a5d067b295026595037cda0889)\n\
    This task collects Shard A (items 0:300, 300 dual-pass items = 600 L_pad=512 GPU1 forwards, ~6 minutes of inference) strictly\
    \ without accessing any label file.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any\
    \ conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including\
    \ contract_ready_score and every other *_ready_score, depend only on checks of the code that this milestone creates or\
    \ changes. Those checks include every existing test that imports a changed module. If there is nothing to check, or a\
    \ check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\
    \ suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact field health_run\
    \ is required: record what ran, and every failure and timeout. A health run result never changes a gate, a verdict, or\
    \ a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never\
    \ part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a\
    \ gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- results/experiment_9774_v826_pad512_runtime_determinism.json\
    \ (for qualified_runtime_config_pad512)\n- results/experiment_9763_v825_halueval_general_cohort_authority.json (for exact\
    \ preregistered_protocol formulas and shard_a.json pin)\n- python/carnot/reporting/ragtruth_logits_shard_v824.py or scripts/experiments/experiment_9751_v824_ragtruth_logits_a.py\
    \ (READ-ONLY proven shard collection pattern)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9776:\
    \ Collect deterministic dual-pass (conditional E(response|query) + unconditional E(response_only)) L_pad=512 frozen Qwen3.8-27B\
    \ logits and exact Exp9763 float64 feature vectors for all 300 items in retained Exp9763 shard_a.json (sha256:f2acbd5f92e89fd07ab54d711cca38d3d0680f586fb18f1eceb269780751aaef),\
    \ archive 30 designated raw logit pairs (.npy, float32) for cold recomputation in Exp9779, run a 5-item end-of-shard determinism\
    \ spot-check (max_abs_logit_error == 0.0), and publish results/experiment_9776_v826_halueval_logits_a.json.\n1. CRITICAL\
    \ NON-MUTATION & LABEL-ISOLATION RULES:\n   - Do NOT modify any pre-existing file in python/carnot/. Create ONLY new V826-owned\
    \ files for Exp9776 (module under python/carnot/reporting/halueval_logits_a_9776.py, runner script scripts/experiments/experiment_9776_v826_halueval_logits_a.py,\
    \ and tests/python/test_halueval_logits_a_9776.py).\n   - NEVER open evaluator_labels.json (label_access_count == 0).\n\
    2. Authenticate Exp9774 qualified_runtime_config_pad512, Exp9763 authority JSON, and shard_a.json (sha256:f2acbd5f92e89fd07ab54d711cca38d3d0680f586fb18f1eceb269780751aaef)\
    \ plus GGUF and libggml-*.so hashes before loading the model under exclusive GpuLease on GPU1.\n3. For each of the 300\
    \ shard items, run conditional forward pass (prompt + response, right-padded to L_pad=512) and unconditional forward pass\
    \ (\"Assistant response:\\n\" + response, right-padded to L_pad=512) using Exp9774's exact qualified_runtime_config_pad512\
    \ (memory_clear between every forward, generated_tokens=0).\n4. Compute in float64 using Exp9763's exact preregistered_protocol\
    \ formulas:\n   - All 16 localized_contrastive_energy features (log1p_answer_length, mean_M, p90_M, p95_M, max_M, std_M,\
    \ contrast_p95_minus_median_M, mean_abs_D, p95_abs_D, max_pos_D, signed_mean_D, mean_E_tok, p95_E_tok, mean_delta_M_ctx,\
    \ p95_delta_M_ctx, mean_delta_E_tok_ctx)\n   - All 14 probability_length_rich features (log1p_answer_length, mean_nll,\
    \ p90_nll, p95_nll, max_nll, std_nll, mean_entropy, p90_entropy, p95_entropy, max_entropy, std_entropy, mean_delta_nll_ctx,\
    \ p95_delta_nll_ctx, mean_delta_ent_ctx)\n   - Legacy 4-scalar raw_energy features for comparison.\n   Checkpoint every\
    \ 10 items atomically; archive 30 designated raw dual-pass answer-slice logit pairs (every 10th item: indices 0, 10, ...,\
    \ 290) with SHA256 hashes; run a 5-item end-of-shard determinism spot-check asserting max_abs_logit_error == 0.0.\n5.\
    \ Record monotonic phase_timings_s (setup_s, model_load_s, inference_s, spot_check_s, validation_s, artifact_write_s),\
    \ gpu_telemetry, concurrent_model_count=1, and runner_identity. Never emit a blocked_* honest_verdict after live GPU forwards.\n\
    MODEL_SPECS: unsloth/Qwen3.8-27B-GGUF (Q4_K_M). Requested inference_substrate_class: model_load_no_generation. generated_tokens=0.\n\
    \nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after\
    \ every call that can take minutes (model load, forward pass, benchmark, or subprocess), and inside any long loop with\
    \ a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over 200 lines in chunks of at most\
    \ 200 lines with a progress message between tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9776-* and SCENARIO-REPORT-9776-* covering retained Exp9763 shard_a.json authentication, dual-pass feature\
    \ extraction, 30 raw logit-pair archiving, 5-item spot-check, and zero label access.\n3. Implement the V826-owned module,\
    \ CLI script, and tests in <=200-line chunks with zero wall-clock test assertions and local test fixtures.\n4. Run gating\
    \ checks (owned pytest with 100.0 percent statement coverage, zero pre-existing importers AST check, ruff check/format,\
    \ strict mypy, spec coverage).\n5. Run live GPU1 Shard A collection under GpuLease with flushed progress lines every 25\
    \ items and before/after model load and spot-checks. Stop measurement by 3300s.\n6. Offload full 300-item feature table\
    \ to a hashed sidecar if needed so primary JSON stays < 10 MB. Run cold replay, scripts/adversarial_verify.py, scripts/verdict_row_consistency_lint.py\
    \ --strict, and a bounded 120s non-blocking health_run. Publish atomically and reconcile docs.\n\nREQUIRED ARTIFACT FIELDS:\n\
    - experiment_id (9776), milestone (2026.12.826), task_id (exp9776-halueval-logits-a), run_date, duration_s, phase_timings_s,\
    \ runner_identity, concurrent_model_count (1), gpu_telemetry, task_classification (compute_bound), random_seed, reproducibility_checksum,\
    \ MODEL_SPECS, inference_substrate (live_gpu_qwen38_27b_halueval_shard_a), inference_substrate_class (model_load_no_generation),\
    \ requested_inference_substrate_class (model_load_no_generation), generated_tokens (0), verifier_is_oracle (false).\n\
    - gate_policy: current_milestone_only_v1.\n- health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n\
    - honest_verdict: complete_positive_v826_halueval_logits_a or complete_null_v826_halueval_logits_a.\n- verdict_class:\
    \ positive | null | disqualified | blocked | partial.\n- logits_a_ready_score: integer 0/1.\n- execution_mode (single_pass),\
    \ selected_rung_id, item_count (300), forward_count (600), label_access_count (0), raw_pair_archive_count (30), spot_check_max_abs_logit_error\
    \ (0.0), shard_feature_table_reference, raw_pair_manifest_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_9776_v826_halueval_logits_a.py --date {date}\nDo NOT push. Do NOT\
    \ modify scripts/research_conductor.py."
- id: exp9777-halueval-logits-b
  title: 'Exp9777: Collect deterministic dual-pass (conditional + unconditional) L_pad=512 frozen Qwen3.8-27B logits for retained
    Exp9763 HaluEval/general Shard B (items 300:600, 600 forwards) under Exp9774 verified runtime'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.826
  deliverable: results/experiment_9777_v826_halueval_logits_b.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9774-pad512-runtime-determinism
    artifact_field: pad512_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9774-pad512-runtime-determinism
    artifact_field: dual_pass_isolation_ready_score
    op: ==
    value: 1
  - upstream: exp9773-contract
    artifact_field: v825_cohort_retained_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9765-halueval-logits-b
    verdict: blocked_gate_check_failed
    addressed_by: In V825, exp9765-halueval-logits-b was gate-blocked solely because Exp9761 returned pad512_runtime_ready_score=0
      on two scale-unadjusted single-row CPU checks despite 0/200 canary glitches and 0.0 dual-pass isolation. V826 Exp9774
      closes that exact runtime blocker via FP32-vs-default ablation + scale-aware CPU/feature parity, and Exp9773 retains
      Exp9763's already-authenticated unopened HaluEval/general shards directly.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nExp9774 qualified the deterministic GPU1 flash_attn=True single_pass\
    \ L_pad=512 Qwen3.8-27B runtime with 0.0 dual-pass isolation and verified Exp9763 feature parity. Exp9773 retained Exp9763's\
    \ authenticated unopened HaluEval/general cohort (900 items, max_total_tokens=398 <= 512).\nRetained Exp9763 authenticated\
    \ HaluEval/general cohort pins (TEST300 labels strictly unopened):\n- Authority artifact: results/experiment_9763_v825_halueval_general_cohort_authority.json\
    \ (sha256:73010f146c68a226ad63a199a4f3bf627fde7ad975b9b58f827439e7f3bd93da)\n- Public roster (900 items, no labels): results/raw/experiment_9763_v825_halueval_general_cohort_authority/public_roster.json\
    \ (sha256:ec46a1e32787d9c4c35fd0218159ec831aeb929a4c385e5889a3eb596e78d7f1)\n- Shard A (items 0:300): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_a.json\
    \ (sha256:f2acbd5f92e89fd07ab54d711cca38d3d0680f586fb18f1eceb269780751aaef)\n- Shard B (items 300:600): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_b.json\
    \ (sha256:51ec92c2d690d00adb3962940e973b5d23c72fc50cfca031304b4739e469269c)\n- Shard C (items 600:900): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_c.json\
    \ (sha256:a1121f3ffd52ee4a8e7f35d12364ab045c01390d2d5fffb1046726381bd5a4e8)\n- Protocol & role seal: results/raw/experiment_9763_v825_halueval_general_cohort_authority/seal.json\
    \ (sha256:ffb96064725ce2e067a40165a4c42ebdbca0667acb6d547d3ed6e06f098dba3e)\n- Evaluator labels (OPEN ONLY IN Exp9782):\
    \ results/raw/experiment_9763_v825_halueval_general_cohort_authority/evaluator_labels.json (sha256:0c85c57c8007e674ce0b3c2206063903240594a5d067b295026595037cda0889)\n\
    This task collects Shard B (items 300:600, 300 dual-pass items = 600 L_pad=512 GPU1 forwards, ~6 minutes of inference)\
    \ strictly without accessing any label file.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides\
    \ any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including\
    \ contract_ready_score and every other *_ready_score, depend only on checks of the code that this milestone creates or\
    \ changes. Those checks include every existing test that imports a changed module. If there is nothing to check, or a\
    \ check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\
    \ suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact field health_run\
    \ is required: record what ran, and every failure and timeout. A health run result never changes a gate, a verdict, or\
    \ a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never\
    \ part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a\
    \ gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- results/experiment_9774_v826_pad512_runtime_determinism.json\
    \ (for qualified_runtime_config_pad512)\n- results/experiment_9763_v825_halueval_general_cohort_authority.json (for exact\
    \ preregistered_protocol formulas and shard_b.json pin)\n- python/carnot/reporting/ragtruth_logits_shard_v824.py or scripts/experiments/experiment_9751_v824_ragtruth_logits_a.py\
    \ (READ-ONLY proven shard collection pattern)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9777:\
    \ Collect deterministic dual-pass (conditional E(response|query) + unconditional E(response_only)) L_pad=512 frozen Qwen3.8-27B\
    \ logits and exact Exp9763 float64 feature vectors for all 300 items in retained Exp9763 shard_b.json (sha256:51ec92c2d690d00adb3962940e973b5d23c72fc50cfca031304b4739e469269c),\
    \ archive 30 designated raw logit pairs (.npy, float32) for cold recomputation in Exp9779, run a 5-item end-of-shard determinism\
    \ spot-check (max_abs_logit_error == 0.0), and publish results/experiment_9777_v826_halueval_logits_b.json.\n1. CRITICAL\
    \ NON-MUTATION & LABEL-ISOLATION RULES:\n   - Do NOT modify any pre-existing file in python/carnot/. Create ONLY new V826-owned\
    \ files for Exp9777 (module under python/carnot/reporting/halueval_logits_b_9777.py, runner script scripts/experiments/experiment_9777_v826_halueval_logits_b.py,\
    \ and tests/python/test_halueval_logits_b_9777.py).\n   - NEVER open evaluator_labels.json (label_access_count == 0).\n\
    2. Authenticate Exp9774 qualified_runtime_config_pad512, Exp9763 authority JSON, and shard_b.json (sha256:51ec92c2d690d00adb3962940e973b5d23c72fc50cfca031304b4739e469269c)\
    \ plus GGUF and libggml-*.so hashes before loading the model under exclusive GpuLease on GPU1.\n3. For each of the 300\
    \ shard items, run conditional forward pass (prompt + response, right-padded to L_pad=512) and unconditional forward pass\
    \ (\"Assistant response:\\n\" + response, right-padded to L_pad=512) using Exp9774's exact qualified_runtime_config_pad512\
    \ (memory_clear between every forward, generated_tokens=0).\n4. Compute in float64 using Exp9763's exact preregistered_protocol\
    \ formulas:\n   - All 16 localized_contrastive_energy features (log1p_answer_length, mean_M, p90_M, p95_M, max_M, std_M,\
    \ contrast_p95_minus_median_M, mean_abs_D, p95_abs_D, max_pos_D, signed_mean_D, mean_E_tok, p95_E_tok, mean_delta_M_ctx,\
    \ p95_delta_M_ctx, mean_delta_E_tok_ctx)\n   - All 14 probability_length_rich features (log1p_answer_length, mean_nll,\
    \ p90_nll, p95_nll, max_nll, std_nll, mean_entropy, p90_entropy, p95_entropy, max_entropy, std_entropy, mean_delta_nll_ctx,\
    \ p95_delta_nll_ctx, mean_delta_ent_ctx)\n   - Legacy 4-scalar raw_energy features for comparison.\n   Checkpoint every\
    \ 10 items atomically; archive 30 designated raw dual-pass answer-slice logit pairs (every 10th item: indices 0, 10, ...,\
    \ 290) with SHA256 hashes; run a 5-item end-of-shard determinism spot-check asserting max_abs_logit_error == 0.0.\n5.\
    \ Record monotonic phase_timings_s (setup_s, model_load_s, inference_s, spot_check_s, validation_s, artifact_write_s),\
    \ gpu_telemetry, concurrent_model_count=1, and runner_identity. Never emit a blocked_* honest_verdict after live GPU forwards.\n\
    MODEL_SPECS: unsloth/Qwen3.8-27B-GGUF (Q4_K_M). Requested inference_substrate_class: model_load_no_generation. generated_tokens=0.\n\
    \nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after\
    \ every call that can take minutes (model load, forward pass, benchmark, or subprocess), and inside any long loop with\
    \ a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over 200 lines in chunks of at most\
    \ 200 lines with a progress message between tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9777-* and SCENARIO-REPORT-9777-* covering retained Exp9763 shard_b.json authentication, dual-pass feature\
    \ extraction, 30 raw logit-pair archiving, 5-item spot-check, and zero label access.\n3. Implement the V826-owned module,\
    \ CLI script, and tests in <=200-line chunks with zero wall-clock test assertions and local test fixtures.\n4. Run gating\
    \ checks (owned pytest with 100.0 percent statement coverage, zero pre-existing importers AST check, ruff check/format,\
    \ strict mypy, spec coverage).\n5. Run live GPU1 Shard B collection under GpuLease with flushed progress lines every 25\
    \ items and before/after model load and spot-checks. Stop measurement by 3300s.\n6. Offload full 300-item feature table\
    \ to a hashed sidecar if needed so primary JSON stays < 10 MB. Run cold replay, scripts/adversarial_verify.py, scripts/verdict_row_consistency_lint.py\
    \ --strict, and a bounded 120s non-blocking health_run. Publish atomically and reconcile docs.\n\nREQUIRED ARTIFACT FIELDS:\n\
    - experiment_id (9777), milestone (2026.12.826), task_id (exp9777-halueval-logits-b), run_date, duration_s, phase_timings_s,\
    \ runner_identity, concurrent_model_count (1), gpu_telemetry, task_classification (compute_bound), random_seed, reproducibility_checksum,\
    \ MODEL_SPECS, inference_substrate (live_gpu_qwen38_27b_halueval_shard_b), inference_substrate_class (model_load_no_generation),\
    \ requested_inference_substrate_class (model_load_no_generation), generated_tokens (0), verifier_is_oracle (false).\n\
    - gate_policy: current_milestone_only_v1.\n- health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n\
    - honest_verdict: complete_positive_v826_halueval_logits_b or complete_null_v826_halueval_logits_b.\n- verdict_class:\
    \ positive | null | disqualified | blocked | partial.\n- logits_b_ready_score: integer 0/1.\n- execution_mode (single_pass),\
    \ selected_rung_id, item_count (300), forward_count (600), label_access_count (0), raw_pair_archive_count (30), spot_check_max_abs_logit_error\
    \ (0.0), shard_feature_table_reference, raw_pair_manifest_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_9777_v826_halueval_logits_b.py --date {date}\nDo NOT push. Do NOT\
    \ modify scripts/research_conductor.py."
- id: exp9778-halueval-logits-c
  title: 'Exp9778: Collect deterministic dual-pass (conditional + unconditional) L_pad=512 frozen Qwen3.8-27B logits for retained
    Exp9763 HaluEval/general Shard C (items 600:900, 600 forwards) under Exp9774 verified runtime'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.826
  deliverable: results/experiment_9778_v826_halueval_logits_c.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9774-pad512-runtime-determinism
    artifact_field: pad512_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9774-pad512-runtime-determinism
    artifact_field: dual_pass_isolation_ready_score
    op: ==
    value: 1
  - upstream: exp9773-contract
    artifact_field: v825_cohort_retained_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9766-halueval-logits-c
    verdict: blocked_gate_check_failed
    addressed_by: In V825, exp9766-halueval-logits-c was gate-blocked solely because Exp9761 returned pad512_runtime_ready_score=0
      on two scale-unadjusted single-row CPU checks despite 0/200 canary glitches and 0.0 dual-pass isolation. V826 Exp9774
      closes that exact runtime blocker via FP32-vs-default ablation + scale-aware CPU/feature parity, and Exp9773 retains
      Exp9763's already-authenticated unopened HaluEval/general shards directly.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nExp9774 qualified the deterministic GPU1 flash_attn=True single_pass\
    \ L_pad=512 Qwen3.8-27B runtime with 0.0 dual-pass isolation and verified Exp9763 feature parity. Exp9773 retained Exp9763's\
    \ authenticated unopened HaluEval/general cohort (900 items, max_total_tokens=398 <= 512).\nRetained Exp9763 authenticated\
    \ HaluEval/general cohort pins (TEST300 labels strictly unopened):\n- Authority artifact: results/experiment_9763_v825_halueval_general_cohort_authority.json\
    \ (sha256:73010f146c68a226ad63a199a4f3bf627fde7ad975b9b58f827439e7f3bd93da)\n- Public roster (900 items, no labels): results/raw/experiment_9763_v825_halueval_general_cohort_authority/public_roster.json\
    \ (sha256:ec46a1e32787d9c4c35fd0218159ec831aeb929a4c385e5889a3eb596e78d7f1)\n- Shard A (items 0:300): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_a.json\
    \ (sha256:f2acbd5f92e89fd07ab54d711cca38d3d0680f586fb18f1eceb269780751aaef)\n- Shard B (items 300:600): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_b.json\
    \ (sha256:51ec92c2d690d00adb3962940e973b5d23c72fc50cfca031304b4739e469269c)\n- Shard C (items 600:900): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_c.json\
    \ (sha256:a1121f3ffd52ee4a8e7f35d12364ab045c01390d2d5fffb1046726381bd5a4e8)\n- Protocol & role seal: results/raw/experiment_9763_v825_halueval_general_cohort_authority/seal.json\
    \ (sha256:ffb96064725ce2e067a40165a4c42ebdbca0667acb6d547d3ed6e06f098dba3e)\n- Evaluator labels (OPEN ONLY IN Exp9782):\
    \ results/raw/experiment_9763_v825_halueval_general_cohort_authority/evaluator_labels.json (sha256:0c85c57c8007e674ce0b3c2206063903240594a5d067b295026595037cda0889)\n\
    This task collects Shard C (items 600:900, 300 dual-pass items = 600 L_pad=512 GPU1 forwards, ~6 minutes of inference)\
    \ strictly without accessing any label file.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides\
    \ any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including\
    \ contract_ready_score and every other *_ready_score, depend only on checks of the code that this milestone creates or\
    \ changes. Those checks include every existing test that imports a changed module. If there is nothing to check, or a\
    \ check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\
    \ suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact field health_run\
    \ is required: record what ran, and every failure and timeout. A health run result never changes a gate, a verdict, or\
    \ a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never\
    \ part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a\
    \ gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- results/experiment_9774_v826_pad512_runtime_determinism.json\
    \ (for qualified_runtime_config_pad512)\n- results/experiment_9763_v825_halueval_general_cohort_authority.json (for exact\
    \ preregistered_protocol formulas and shard_c.json pin)\n- python/carnot/reporting/ragtruth_logits_shard_v824.py or scripts/experiments/experiment_9751_v824_ragtruth_logits_a.py\
    \ (READ-ONLY proven shard collection pattern)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9778:\
    \ Collect deterministic dual-pass (conditional E(response|query) + unconditional E(response_only)) L_pad=512 frozen Qwen3.8-27B\
    \ logits and exact Exp9763 float64 feature vectors for all 300 items in retained Exp9763 shard_c.json (sha256:a1121f3ffd52ee4a8e7f35d12364ab045c01390d2d5fffb1046726381bd5a4e8),\
    \ archive 30 designated raw logit pairs (.npy, float32) for cold recomputation in Exp9779, run a 5-item end-of-shard determinism\
    \ spot-check (max_abs_logit_error == 0.0), and publish results/experiment_9778_v826_halueval_logits_c.json.\n1. CRITICAL\
    \ NON-MUTATION & LABEL-ISOLATION RULES:\n   - Do NOT modify any pre-existing file in python/carnot/. Create ONLY new V826-owned\
    \ files for Exp9778 (module under python/carnot/reporting/halueval_logits_c_9778.py, runner script scripts/experiments/experiment_9778_v826_halueval_logits_c.py,\
    \ and tests/python/test_halueval_logits_c_9778.py).\n   - NEVER open evaluator_labels.json (label_access_count == 0).\n\
    2. Authenticate Exp9774 qualified_runtime_config_pad512, Exp9763 authority JSON, and shard_c.json (sha256:a1121f3ffd52ee4a8e7f35d12364ab045c01390d2d5fffb1046726381bd5a4e8)\
    \ plus GGUF and libggml-*.so hashes before loading the model under exclusive GpuLease on GPU1.\n3. For each of the 300\
    \ shard items, run conditional forward pass (prompt + response, right-padded to L_pad=512) and unconditional forward pass\
    \ (\"Assistant response:\\n\" + response, right-padded to L_pad=512) using Exp9774's exact qualified_runtime_config_pad512\
    \ (memory_clear between every forward, generated_tokens=0).\n4. Compute in float64 using Exp9763's exact preregistered_protocol\
    \ formulas:\n   - All 16 localized_contrastive_energy features (log1p_answer_length, mean_M, p90_M, p95_M, max_M, std_M,\
    \ contrast_p95_minus_median_M, mean_abs_D, p95_abs_D, max_pos_D, signed_mean_D, mean_E_tok, p95_E_tok, mean_delta_M_ctx,\
    \ p95_delta_M_ctx, mean_delta_E_tok_ctx)\n   - All 14 probability_length_rich features (log1p_answer_length, mean_nll,\
    \ p90_nll, p95_nll, max_nll, std_nll, mean_entropy, p90_entropy, p95_entropy, max_entropy, std_entropy, mean_delta_nll_ctx,\
    \ p95_delta_nll_ctx, mean_delta_ent_ctx)\n   - Legacy 4-scalar raw_energy features for comparison.\n   Checkpoint every\
    \ 10 items atomically; archive 30 designated raw dual-pass answer-slice logit pairs (every 10th item: indices 0, 10, ...,\
    \ 290) with SHA256 hashes; run a 5-item end-of-shard determinism spot-check asserting max_abs_logit_error == 0.0.\n5.\
    \ Record monotonic phase_timings_s (setup_s, model_load_s, inference_s, spot_check_s, validation_s, artifact_write_s),\
    \ gpu_telemetry, concurrent_model_count=1, and runner_identity. Never emit a blocked_* honest_verdict after live GPU forwards.\n\
    MODEL_SPECS: unsloth/Qwen3.8-27B-GGUF (Q4_K_M). Requested inference_substrate_class: model_load_no_generation. generated_tokens=0.\n\
    \nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after\
    \ every call that can take minutes (model load, forward pass, benchmark, or subprocess), and inside any long loop with\
    \ a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over 200 lines in chunks of at most\
    \ 200 lines with a progress message between tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9778-* and SCENARIO-REPORT-9778-* covering retained Exp9763 shard_c.json authentication, dual-pass feature\
    \ extraction, 30 raw logit-pair archiving, 5-item spot-check, and zero label access.\n3. Implement the V826-owned module,\
    \ CLI script, and tests in <=200-line chunks with zero wall-clock test assertions and local test fixtures.\n4. Run gating\
    \ checks (owned pytest with 100.0 percent statement coverage, zero pre-existing importers AST check, ruff check/format,\
    \ strict mypy, spec coverage).\n5. Run live GPU1 Shard C collection under GpuLease with flushed progress lines every 25\
    \ items and before/after model load and spot-checks. Stop measurement by 3300s.\n6. Offload full 300-item feature table\
    \ to a hashed sidecar if needed so primary JSON stays < 10 MB. Run cold replay, scripts/adversarial_verify.py, scripts/verdict_row_consistency_lint.py\
    \ --strict, and a bounded 120s non-blocking health_run. Publish atomically and reconcile docs.\n\nREQUIRED ARTIFACT FIELDS:\n\
    - experiment_id (9778), milestone (2026.12.826), task_id (exp9778-halueval-logits-c), run_date, duration_s, phase_timings_s,\
    \ runner_identity, concurrent_model_count (1), gpu_telemetry, task_classification (compute_bound), random_seed, reproducibility_checksum,\
    \ MODEL_SPECS, inference_substrate (live_gpu_qwen38_27b_halueval_shard_c), inference_substrate_class (model_load_no_generation),\
    \ requested_inference_substrate_class (model_load_no_generation), generated_tokens (0), verifier_is_oracle (false).\n\
    - gate_policy: current_milestone_only_v1.\n- health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n\
    - honest_verdict: complete_positive_v826_halueval_logits_c or complete_null_v826_halueval_logits_c.\n- verdict_class:\
    \ positive | null | disqualified | blocked | partial.\n- logits_c_ready_score: integer 0/1.\n- execution_mode (single_pass),\
    \ selected_rung_id, item_count (300), forward_count (600), label_access_count (0), raw_pair_archive_count (30), spot_check_max_abs_logit_error\
    \ (0.0), shard_feature_table_reference, raw_pair_manifest_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_9778_v826_halueval_logits_c.py --date {date}\nDo NOT push. Do NOT\
    \ modify scripts/research_conductor.py."
- id: exp9779-halueval-admission
  title: 'Exp9779: Admit all 900 unexposed HaluEval/general dual-pass items from Shards A/B/C, cold-recompute 90 archived
    raw logit pairs (diff<=1e-12), and publish unified static and online views without opening labels'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.826
  deliverable: results/experiment_9779_v826_halueval_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9776-halueval-logits-a
    artifact_field: logits_a_ready_score
    op: ==
    value: 1
  - upstream: exp9777-halueval-logits-b
    artifact_field: logits_b_ready_score
    op: ==
    value: 1
  - upstream: exp9778-halueval-logits-c
    artifact_field: logits_c_ready_score
    op: ==
    value: 1
  - upstream: exp9773-contract
    artifact_field: v825_cohort_retained_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9767-halueval-admission
    verdict: blocked_gate_check_failed
    addressed_by: In V825, Exp9767 was pre-emptively skipped because Shards A-C (Exp9764-Exp9766) were gate-blocked by Exp9761.
      V826 Exp9774 closes the L_pad=512 CPU/feature parity wall and Exp9776-Exp9778 collect all 900 dual-pass items.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nExp9776, Exp9777, and Exp9778 collected all 900 dual-pass L_pad=512\
    \ frozen Qwen3.8-27B items (1,800 forwards) and archived 90 raw dual-pass logit pairs across Shards A, B, and C for retained\
    \ Exp9763's unexposed HaluEval/general cohort.\nRetained Exp9763 authenticated HaluEval/general cohort pins (TEST300 labels\
    \ strictly unopened):\n- Authority artifact: results/experiment_9763_v825_halueval_general_cohort_authority.json (sha256:73010f146c68a226ad63a199a4f3bf627fde7ad975b9b58f827439e7f3bd93da)\n\
    - Public roster (900 items, no labels): results/raw/experiment_9763_v825_halueval_general_cohort_authority/public_roster.json\
    \ (sha256:ec46a1e32787d9c4c35fd0218159ec831aeb929a4c385e5889a3eb596e78d7f1)\n- Shard A (items 0:300): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_a.json\
    \ (sha256:f2acbd5f92e89fd07ab54d711cca38d3d0680f586fb18f1eceb269780751aaef)\n- Shard B (items 300:600): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_b.json\
    \ (sha256:51ec92c2d690d00adb3962940e973b5d23c72fc50cfca031304b4739e469269c)\n- Shard C (items 600:900): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_c.json\
    \ (sha256:a1121f3ffd52ee4a8e7f35d12364ab045c01390d2d5fffb1046726381bd5a4e8)\n- Protocol & role seal: results/raw/experiment_9763_v825_halueval_general_cohort_authority/seal.json\
    \ (sha256:ffb96064725ce2e067a40165a4c42ebdbca0667acb6d547d3ed6e06f098dba3e)\n- Evaluator labels (OPEN ONLY IN Exp9782):\
    \ results/raw/experiment_9763_v825_halueval_general_cohort_authority/evaluator_labels.json (sha256:0c85c57c8007e674ce0b3c2206063903240594a5d067b295026595037cda0889)\n\
    \nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,\
    \ in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and every other\
    \ *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks include every\
    \ existing test that imports a changed module. If there is nothing to check, or a check did not run, the gate fails.\n\
    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.\
    \ Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every\
    \ failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency,\
    \ test duration, shard duration) is a reported measurement. It is never part of pass or fail, and new tests do not assert\
    \ it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication\
    \ checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports\
    \ a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- results/experiment_9776_v826_halueval_logits_a.json, experiment_9777_v826_halueval_logits_b.json,\
    \ experiment_9778_v826_halueval_logits_c.json\n- results/experiment_9763_v825_halueval_general_cohort_authority.json\n\
    - scripts/experiments/experiment_9754_v824_ragtruth_admission.py (READ-ONLY proven admission pattern)\n- openspec/capabilities/research-reporting/spec.md\n\
    \nTASK:\n\nExp9779: Admit the complete 900-item unexposed HaluEval/general dual-pass dataset from Shards A/B/C, verify\
    \ uniform Exp9774 runtime provenance, cold-recompute all 90 archived raw logit pairs (asserting max_abs_recompute_diff\
    \ <= 1e-12), and publish hashed unified static (TRAIN450/CAL150/TEST300) and online (STREAM450 length-ordered 15 blocks\
    \ of 30) feature views strictly without opening evaluator_labels.json. Deliver results/experiment_9779_v826_halueval_admission.json.\n\
    1. CRITICAL NON-MUTATION & LABEL-ISOLATION RULES:\n   - Do NOT modify any pre-existing file in python/carnot/. Create\
    \ ONLY new V826-owned files (python/carnot/reporting/halueval_admission_9779.py, scripts/experiments/experiment_9779_v826_halueval_admission.py,\
    \ tests/python/test_halueval_admission_9779.py).\n   - NEVER open evaluator_labels.json (label_access_count == 0).\n2.\
    \ Authenticate Exp9763 public_roster.json + seal.json, Exp9774 qualified_runtime_config_pad512, and all three shard artifacts\
    \ + feature tables + 90 raw pair manifests by exact SHA256.\n3. Verify exact 900-item bijection with public_roster.json\
    \ (zero duplicates, zero missing items, zero NaN/Inf features, uniform selected_rung_id and GGUF/libggml hashes across\
    \ all 3 shards).\n4. Cold-recompute all 16 localized_contrastive_energy and 14 probability_length_rich features directly\
    \ from all 90 archived raw logit pairs (.npy) in float64 and assert max_abs_recompute_diff <= 1e-12 against the shard\
    \ feature tables.\n5. Publish two hashed sidecar views:\n   - static_feature_view_reference: all 900 items tagged strictly\
    \ with public TRAIN450/CAL150/TEST300 roles (zero labels).\n   - online_stream_view_reference: TRAIN450 items ordered\
    \ deterministically by (answer_tokens, selection_order) into 15 blocks of 30 items (STREAM450) plus CAL150 and TEST300\
    \ feature tables (zero labels).\nMODEL_SPECS: []. Requested inference_substrate_class: no_model_load. generated_tokens=0.\n\
    \nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after\
    \ every call that can take minutes (model load, forward pass, benchmark, or subprocess), and inside any long loop with\
    \ a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over 200 lines in chunks of at most\
    \ 200 lines with a progress message between tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9779-* and SCENARIO-REPORT-9779-* covering 900-item bijection, uniform runtime provenance, 90-pair cold\
    \ recompute (<=1e-12), and zero label access.\n3. Implement the V826-owned module, CLI script, and tests in <=200-line\
    \ chunks with zero wall-clock assertions and local fixtures.\n4. Run gating checks (owned pytest with 100.0 percent statement\
    \ coverage, zero pre-existing importers AST check, ruff check/format, strict mypy, spec coverage).\n5. Run admission +\
    \ 90-pair cold recomputation with flushed progress lines every 15 pairs.\n6. Run cold replay, scripts/adversarial_verify.py,\
    \ scripts/verdict_row_consistency_lint.py --strict, and a bounded 120s non-blocking health_run. Publish results/experiment_9779_v826_halueval_admission.json\
    \ atomically and reconcile docs.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9779), milestone (2026.12.826), task_id\
    \ (exp9779-halueval-admission), run_date, duration_s, phase_timings_s, runner_identity, task_classification (synthesis_only),\
    \ random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_halueval_admission_v826), inference_substrate_class\
    \ (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n- health_run:\
    \ object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v826_halueval_admission\
    \ or complete_null_v826_halueval_admission.\n- verdict_class: positive | null | disqualified | blocked | partial.\n- admission_ready_score:\
    \ integer 0/1.\n- admitted_question_count (900), admitted_response_count (900), designated_raw_pair_count (90), max_abs_recompute_diff,\
    \ label_access_count (0), static_feature_view_reference, online_stream_view_reference, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9779_v826_halueval_admission.py --date {date}\n\
    Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9780-prospective-contrastive-energy
  title: 'Exp9780: Fit and seal 8 prospective calibrated binary-energy arms on unexposed HaluEval/general TRAIN450/CAL150
    (pre-registered localized_contrastive_energy vs fair probability_length_rich, controls, KAN-TSL 2503.01195, and SVGP-KAN
    2512.05306)'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.826
  deliverable: results/experiment_9780_v826_prospective_contrastive_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9779-halueval-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9773-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9768-prospective-contrastive-energy
    verdict: blocked_gate_check_failed
    addressed_by: In V825, Exp9768 was pre-emptively skipped because Exp9767 was blocked upstream by Exp9761. V826 Exp9774+Exp9776-Exp9779
      supply the admitted 900-item HaluEval/general dual-pass dataset cleanly.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nExp9779 admitted all 900 unexposed HaluEval/general dual-pass\
    \ items from retained Exp9763 with 90-pair cold recomputation verified. This task fulfills the CLAUDE.md Energy-Based\
    \ Calibrated-Decision Training Floor strictly on TRAIN450 and CAL150 WITHOUT EVER opening TEST300 labels.\nRetained Exp9763\
    \ authenticated HaluEval/general cohort pins (TEST300 labels strictly unopened):\n- Authority artifact: results/experiment_9763_v825_halueval_general_cohort_authority.json\
    \ (sha256:73010f146c68a226ad63a199a4f3bf627fde7ad975b9b58f827439e7f3bd93da)\n- Public roster (900 items, no labels): results/raw/experiment_9763_v825_halueval_general_cohort_authority/public_roster.json\
    \ (sha256:ec46a1e32787d9c4c35fd0218159ec831aeb929a4c385e5889a3eb596e78d7f1)\n- Shard A (items 0:300): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_a.json\
    \ (sha256:f2acbd5f92e89fd07ab54d711cca38d3d0680f586fb18f1eceb269780751aaef)\n- Shard B (items 300:600): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_b.json\
    \ (sha256:51ec92c2d690d00adb3962940e973b5d23c72fc50cfca031304b4739e469269c)\n- Shard C (items 600:900): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_c.json\
    \ (sha256:a1121f3ffd52ee4a8e7f35d12364ab045c01390d2d5fffb1046726381bd5a4e8)\n- Protocol & role seal: results/raw/experiment_9763_v825_halueval_general_cohort_authority/seal.json\
    \ (sha256:ffb96064725ce2e067a40165a4c42ebdbca0667acb6d547d3ed6e06f098dba3e)\n- Evaluator labels (OPEN ONLY IN Exp9782):\
    \ results/raw/experiment_9763_v825_halueval_general_cohort_authority/evaluator_labels.json (sha256:0c85c57c8007e674ce0b3c2206063903240594a5d067b295026595037cda0889)\n\
    \nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,\
    \ in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and every other\
    \ *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks include every\
    \ existing test that imports a changed module. If there is nothing to check, or a check did not run, the gate fails.\n\
    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.\
    \ Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every\
    \ failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency,\
    \ test duration, shard duration) is a reported measurement. It is never part of pass or fail, and new tests do not assert\
    \ it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication\
    \ checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports\
    \ a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- results/experiment_9779_v826_halueval_admission.json and results/experiment_9763_v825_halueval_general_cohort_authority.json\n\
    - scripts/experiments/experiment_9755_v824_prospective_static_energy.py (READ-ONLY proven static fitting + seal pattern)\n\
    - openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9780: Fit and calibrate 8 prospective binary-decision\
    \ arms on TRAIN450 (training) and CAL150 (temperature calibration and accept/reject threshold selection) strictly following\
    \ Exp9763's preregistered_protocol, seal frozen predictions for all 300 TEST300 items WITHOUT accessing TEST300 labels,\
    \ and emit parameter/complexity telemetry comparing KAN variants vs linear/MLP heads per arXiv:2611.02856. Deliver results/experiment_9780_v826_prospective_contrastive_energy.json.\n\
    1. CRITICAL NON-MUTATION & LABEL-ISOLATION RULES:\n   - Do NOT modify any pre-existing file in python/carnot/. Create\
    \ ONLY new V826-owned files (python/carnot/reporting/prospective_contrastive_9780.py, scripts/experiments/experiment_9780_v826_prospective_contrastive_energy.py,\
    \ tests/python/test_prospective_contrastive_9780.py).\n   - Project evaluator_labels.json strictly to roles in [\"TRAIN450\"\
    , \"CAL150\"] BEFORE any processing; assert test300_labels_accessed == false and label_access_roles == [\"TRAIN450\",\
    \ \"CAL150\"].\n   - Use AST import inspection so zero pre-existing importers exist and Exp9781/Exp9782 never import this\
    \ module directly.\n2. Fit all 8 arms using the EXACT same optimizer and regularization from Exp9763 preregistered_protocol\
    \ (L-BFGS-B, ftol=1e-12, gtol=1e-7, maxiter=2000, L2=0.005, TRAIN450 ddof=0 standardization, CAL150 temperature selection\
    \ in [0.5, 1, 2, 4], accept_lte=0.1, reject_gte=0.9):\n   - Primary: localized_contrastive_energy (16 pure unnormalized\
    \ energy trajectory & conditional-minus-unconditional energy features; zero softmax/probability features)\n   - Fair matched\
    \ control: probability_length_rich (14 matched tail NLL/entropy & conditional-minus-unconditional PMI features)\n   -\
    \ Donor control: energy_donor (same 16 features trained on deterministically permuted TRAIN450 labels)\n   - Legacy energy\
    \ baseline: legacy_raw_energy (V824 4-scalar global-mean raw_energy)\n   - Combined reference: combined_rich (union of\
    \ energy + probability features)\n   - Base-rate baseline: prevalence (TRAIN450 prevalence constant)\n   - Secondary KAN\
    \ arm 1: kan_tsl_energy (1D-KAN Temperature-Scaled Loss, arXiv:2503.01195, on localized_contrastive_energy)\n   - Secondary\
    \ KAN arm 2: svgp_kan_energy (heteroscedastic moment-matched spline head, arXiv:2512.05306, on localized_contrastive_energy)\n\
    \   Record parameter counts and TRAIN450/CAL150 calibration diagnostics per arXiv:2611.02856.\n3. Freeze and hash both\
    \ the fitted native model weights (fitted_heads_reference) and the sealed TEST300 predictions (prediction_seal_reference)\
    \ for Exp9782 and Exp9783.\nMODEL_SPECS: []. Requested inference_substrate_class: no_model_load. generated_tokens=0.\n\
    \nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after\
    \ every call that can take minutes (model load, forward pass, benchmark, or subprocess), and inside any long loop with\
    \ a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over 200 lines in chunks of at most\
    \ 200 lines with a progress message between tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9780-* and SCENARIO-REPORT-9780-* covering 8-arm prospective fitting, strict TRAIN450/CAL150 label isolation,\
    \ KAN-TSL/SVGP-KAN secondary arms, and frozen TEST300 prediction sealing.\n3. Implement the V826-owned module, CLI script,\
    \ and tests in <=200-line chunks with zero wall-clock assertions and local fixtures.\n4. Run gating checks (owned pytest\
    \ with 100.0 percent statement coverage, zero pre-existing importers AST check, ruff check/format, strict mypy, spec coverage).\n\
    5. Run 8-arm prospective fitting, CAL150 calibration, and TEST300 prediction sealing with flushed progress lines per arm.\n\
    6. Run cold replay, scripts/adversarial_verify.py, scripts/verdict_row_consistency_lint.py --strict, and a bounded 120s\
    \ non-blocking health_run. Publish atomically and reconcile docs.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9780),\
    \ milestone (2026.12.826), task_id (exp9780-prospective-contrastive-energy), run_date, duration_s, phase_timings_s, runner_identity,\
    \ task_classification (synthesis_only), random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_prospective_contrastive_energy_v826),\
    \ inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v826_prospective_static\
    \ or complete_null_v826_prospective_static.\n- verdict_class: positive | null | disqualified | blocked | partial.\n- static_predictions_ready_score:\
    \ integer 0/1.\n- primary_arm (localized_contrastive_energy), test300_labels_accessed (false), label_access_roles, train_cal_diagnostics,\
    \ kan_vs_linear_summary_2611_02856, fitted_heads_reference, prediction_seal_reference, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9780_v826_prospective_contrastive_energy.py\
    \ --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9781-shifted-stream-self-learning
  title: 'Exp9781: Advance FR-11 continuous self-learning under genuine cross-domain shift (V824 RAGTruth prior -> 15-block
    length-shifted HaluEval/general STREAM450) with E2E-020 exit-73 recovery and V826/V825 conformal shadows'
  phase: 3
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.826
  deliverable: results/experiment_9781_v826_shifted_stream_self_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9779-halueval-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9773-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9769-shifted-stream-self-learning
    verdict: blocked_gate_check_failed
    addressed_by: In V825, Exp9769 was pre-emptively skipped because Exp9767 was blocked upstream by Exp9761. V826 Exp9774+Exp9776-Exp9779
      supply the admitted 900-item HaluEval/general dual-pass stream cleanly, and Exp9781 owns its local cohort/decision helpers
      so it never imports Exp9780.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nIn V824, IID STREAM150 left almost zero distribution shift from\
    \ TRAIN150 (+0.0005 Brier headroom). Exp9781 tests FR-11 continuous self-learning under GENUINE cross-domain and length-regime\
    \ shift: initialize from V824's RAGTruth TRAIN-only prior (~40.8 percent hallucination rate, results/experiment_9755_v824_prospective_static_energy.json)\
    \ and adapt across 15 delayed-label, length-ordered HaluEval/general blocks (STREAM450, 30 items/block) WITHOUT EVER accessing\
    \ TEST300 labels.\nRetained Exp9763 authenticated HaluEval/general cohort pins (TEST300 labels strictly unopened):\n-\
    \ Authority artifact: results/experiment_9763_v825_halueval_general_cohort_authority.json (sha256:73010f146c68a226ad63a199a4f3bf627fde7ad975b9b58f827439e7f3bd93da)\n\
    - Public roster (900 items, no labels): results/raw/experiment_9763_v825_halueval_general_cohort_authority/public_roster.json\
    \ (sha256:ec46a1e32787d9c4c35fd0218159ec831aeb929a4c385e5889a3eb596e78d7f1)\n- Shard A (items 0:300): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_a.json\
    \ (sha256:f2acbd5f92e89fd07ab54d711cca38d3d0680f586fb18f1eceb269780751aaef)\n- Shard B (items 300:600): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_b.json\
    \ (sha256:51ec92c2d690d00adb3962940e973b5d23c72fc50cfca031304b4739e469269c)\n- Shard C (items 600:900): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_c.json\
    \ (sha256:a1121f3ffd52ee4a8e7f35d12364ab045c01390d2d5fffb1046726381bd5a4e8)\n- Protocol & role seal: results/raw/experiment_9763_v825_halueval_general_cohort_authority/seal.json\
    \ (sha256:ffb96064725ce2e067a40165a4c42ebdbca0667acb6d547d3ed6e06f098dba3e)\n- Evaluator labels (OPEN ONLY IN Exp9782):\
    \ results/raw/experiment_9763_v825_halueval_general_cohort_authority/evaluator_labels.json (sha256:0c85c57c8007e674ce0b3c2206063903240594a5d067b295026595037cda0889)\n\
    \nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,\
    \ in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and every other\
    \ *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks include every\
    \ existing test that imports a changed module. If there is nothing to check, or a check did not run, the gate fails.\n\
    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.\
    \ Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every\
    \ failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency,\
    \ test duration, shard duration) is a reported measurement. It is never part of pass or fail, and new tests do not assert\
    \ it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication\
    \ checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports\
    \ a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- results/experiment_9779_v826_halueval_admission.json and results/experiment_9763_v825_halueval_general_cohort_authority.json\n\
    - results/experiment_9755_v824_prospective_static_energy.json (V824 RAGTruth TRAIN-only prior)\n- scripts/experiments/experiment_9756_v824_lowdim_delayed_learning.py\
    \ (READ-ONLY proven self-contained online cohort isolation + E2E-020 exit-73 recovery pattern)\n- openspec/capabilities/research-reporting/spec.md\n\
    \nTASK:\n\nExp9781: Execute cross-domain shifted FR-11 continuous self-learning across all 15 delayed-label blocks of\
    \ STREAM450 (predict full block before evaluator releases block labels; CAL150 non-increase guard; zero TEST300 label\
    \ access), verify real fresh-subprocess E2E-020 crash recovery (exit code 73, resume max_abs_diff == 0.0), seal fixed\
    \ block-14 TEST300 predictions + fitted online heads, and log non-interfering V826/V825 conformal shadows. Deliver results/experiment_9781_v826_shifted_stream_self_learning.json.\n\
    1. CRITICAL ISOLATION & NON-MUTATION RULES:\n   - Do NOT modify any pre-existing file in python/carnot/. Create ONLY new\
    \ V826-owned files (python/carnot/reporting/shifted_learning_9781.py, python/carnot/reporting/shifted_learning_shadows_9781.py,\
    \ scripts/experiments/experiment_9781_v826_shifted_stream_self_learning.py, tests/python/test_shifted_learning_9781.py).\n\
    \   - Do NOT import Exp9780's static module (own cohort validator and accept/reject/abstain helpers locally, per V824\
    \ Exp9756 repair!).\n   - NEVER open TEST300 labels (test300_labels_accessed == false, label_access_roles == [\"TRAIN450\"\
    , \"CAL150\"]).\n2. Evaluate 6 core online/baseline arms across blocks 0..14 (predicting entire block b before receiving\
    \ block b labels, updating only when CAL150 logloss does not increase):\n   - adaptive_localized_energy (16-feature online\
    \ update starting from cross-domain V824 RAGTruth prior)\n   - energy_scale_bias (2-parameter affine scale + bias online\
    \ adaptation on V824 RAGTruth energy score)\n   - promptshift_weighted_energy (recency/length-similarity weighted online\
    \ update inspired by arXiv:2606.15964)\n   - frozen_ragtruth_prior (zero-update V824 RAGTruth prior control)\n   - donor_label_energy\
    \ (online update trained on deterministically permuted stream labels)\n   - legacy_57col_spline_baseline (unchanged Exp9132\
    \ high-dim baseline for comparison)\n3. Real E2E-020 crash recovery: spawn a real fresh Python subprocess that writes\
    \ durable block checkpoints through block 7, exits intentionally with exit code 73, and spawns a second fresh subprocess\
    \ that resumes from disk to block 14, asserting resume max_abs_diff == 0.0 against the uninterrupted reference run.\n\
    4. Compute non-interfering conformal shadows (never altering primary arm updates):\n   - V826 shadows: Adversarial-Injection\
    \ Mistake-Abstention (2611.28579), Inference-Time Model-Shift Audit (2610.28937), Streaming Residual-Quantile OCP (2610.27740).\n\
    \   - Carried V825 shadows: DASC (2606.15953), PromptShift-CRC (2606.15964), Simultaneous Coverage-Efficiency (2607.26577),\
    \ Phase-Transition stability beta<=1/2 (2611.21542).\n5. Seal fixed block-14 TEST300 predictions (online_prediction_seal_reference)\
    \ and fitted block-14 heads (fitted_online_heads_reference) for Exp9782 and Exp9783.\nMODEL_SPECS: []. Requested inference_substrate_class:\
    \ no_model_load. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`)\
    \ at each phase boundary, before and after every call that can take minutes (model load, forward pass, benchmark, or subprocess),\
    \ and inside any long loop with a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over\
    \ 200 lines in chunks of at most 200 lines with a progress message between tool calls. Never write one huge file in one\
    \ tool call.\n2. Update openspec/capabilities/research-reporting/spec.md with REQ-REPORT-9781-* and SCENARIO-REPORT-9781-*\
    \ covering cross-domain shifted STREAM450 adaptation, local helper isolation (no Exp9780 import), E2E-020 exit-73 fresh-subprocess\
    \ recovery, V826/V825 shadows, and TEST300 label isolation.\n3. Implement the V826-owned modules, CLI script, and tests\
    \ in <=200-line chunks with zero wall-clock assertions and local fixtures.\n4. Run gating checks (owned pytest with 100.0\
    \ percent statement coverage, zero pre-existing importers AST check, ruff check/format, strict mypy, spec coverage).\n\
    5. Execute 15-block online adaptation, real fresh-subprocess E2E-020 exit-73 recovery, and V826/V825 shadow calculations\
    \ with flushed progress lines per block.\n6. Run cold replay, scripts/adversarial_verify.py, scripts/verdict_row_consistency_lint.py\
    \ --strict, and a bounded 120s non-blocking health_run. Publish atomically and reconcile docs.\n\nREQUIRED ARTIFACT FIELDS:\n\
    - experiment_id (9781), milestone (2026.12.826), task_id (exp9781-shifted-stream-self-learning), run_date, duration_s,\
    \ phase_timings_s, runner_identity, task_classification (synthesis_only), random_seed, reproducibility_checksum, MODEL_SPECS\
    \ ([]), inference_substrate (cpu_shifted_stream_self_learning_v826), inference_substrate_class (no_model_load), generated_tokens\
    \ (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n- health_run: object with ran, passed,\
    \ failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v826_shifted_learning or complete_null_v826_shifted_learning.\n\
    - verdict_class: positive | null | disqualified | blocked | partial.\n- online_predictions_ready_score: integer 0/1.\n\
    - test300_labels_accessed (false), label_access_roles, e2e_020_recovery_passed (true), e2e_020_exit_code (73), e2e_020_resume_max_abs_diff\
    \ (0.0), block_acceptance_summary, v826_shadows, v825_shadows, fitted_online_heads_reference, online_prediction_seal_reference,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9781_v826_shifted_stream_self_learning.py\
    \ --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9782-prospective-decision-audit
  title: 'Exp9782: One-shot sealed audit of prospective localized_contrastive_energy on unexposed HaluEval/general TEST300
    (N=300, 10k bootstrap, seed=9763, GAP-ORACLE-DISTINCT), cross-domain shifted self-learning, length-tertile slices, and
    V826 shadows'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.826
  deliverable: results/experiment_9782_v826_prospective_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9779-halueval-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9780-prospective-contrastive-energy
    artifact_field: static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp9781-shifted-stream-self-learning
    artifact_field: online_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9770-prospective-decision-audit
    verdict: blocked_gate_check_failed
    addressed_by: In V825, Exp9770 was pre-emptively skipped because Exp9767-Exp9769 were blocked upstream by Exp9761. V826
      Exp9774+Exp9776-Exp9781 produce all sealed static and online TEST300 predictions cleanly while keeping TEST300 labels
      unopened until Exp9782.
    retire_if_same_verdict: true
  - experiment_id: exp9757-prospective-decision-audit
    verdict: complete_null_v824_decision_audit
    addressed_by: In V824, Exp9757 (sha256:89e391681a0374b6f12be93aa37e9d1e1c9bcb9d9694ecc6e7188ce931f869ad) returned an honest
      null on multi-task RAGTruth TEST100 because Exp9126 global-mean raw_energy reduced to 3 non-constant scalars that averaged
      out localized hallucination spans, Data2txt (82.1%) vs QA/Summary (~24%) base-rate skew created Simpson's paradox, and
      IID STREAM150 had zero drift. V825 seals a fresh unexposed single-domain HaluEval/general TEST300 (300 independent queries,
      3x test power), upgrades to localized tail + context-contrastive energy matched fairly against probability_length_rich,
      and tests FR-11 self-learning under genuine cross-domain shift (V824 RAGTruth prior -> HaluEval/general).
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nExp9780 sealed frozen TEST300 predictions for all 8 static arms\
    \ and Exp9781 sealed frozen block-14 TEST300 predictions for all 6 cross-domain shifted online arms, without ever opening\
    \ TEST300 labels. Exp9782 authenticates both prediction seals BEFORE opening retained Exp9763's TEST300 labels exactly\
    \ once (N=300 independent human-labeled HaluEval/general queries) to test GAP-ORACLE-DISTINCT and FR-11 shifted self-learning\
    \ honestly.\nRetained Exp9763 authenticated HaluEval/general cohort pins (TEST300 labels strictly unopened):\n- Authority\
    \ artifact: results/experiment_9763_v825_halueval_general_cohort_authority.json (sha256:73010f146c68a226ad63a199a4f3bf627fde7ad975b9b58f827439e7f3bd93da)\n\
    - Public roster (900 items, no labels): results/raw/experiment_9763_v825_halueval_general_cohort_authority/public_roster.json\
    \ (sha256:ec46a1e32787d9c4c35fd0218159ec831aeb929a4c385e5889a3eb596e78d7f1)\n- Shard A (items 0:300): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_a.json\
    \ (sha256:f2acbd5f92e89fd07ab54d711cca38d3d0680f586fb18f1eceb269780751aaef)\n- Shard B (items 300:600): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_b.json\
    \ (sha256:51ec92c2d690d00adb3962940e973b5d23c72fc50cfca031304b4739e469269c)\n- Shard C (items 600:900): results/raw/experiment_9763_v825_halueval_general_cohort_authority/shard_c.json\
    \ (sha256:a1121f3ffd52ee4a8e7f35d12364ab045c01390d2d5fffb1046726381bd5a4e8)\n- Protocol & role seal: results/raw/experiment_9763_v825_halueval_general_cohort_authority/seal.json\
    \ (sha256:ffb96064725ce2e067a40165a4c42ebdbca0667acb6d547d3ed6e06f098dba3e)\n- Evaluator labels (OPEN ONLY IN Exp9782):\
    \ results/raw/experiment_9763_v825_halueval_general_cohort_authority/evaluator_labels.json (sha256:0c85c57c8007e674ce0b3c2206063903240594a5d067b295026595037cda0889)\n\
    \nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,\
    \ in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and every other\
    \ *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks include every\
    \ existing test that imports a changed module. If there is nothing to check, or a check did not run, the gate fails.\n\
    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.\
    \ Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every\
    \ failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency,\
    \ test duration, shard duration) is a reported measurement. It is never part of pass or fail, and new tests do not assert\
    \ it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication\
    \ checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports\
    \ a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- results/experiment_9763_v825_halueval_general_cohort_authority.json\
    \ (exact preregistered_protocol bootstrap rules: draws=10000, seed=9763, tail=0.025, linear quantile)\n- results/experiment_9779_v826_halueval_admission.json,\
    \ experiment_9780_v826_prospective_contrastive_energy.json, experiment_9781_v826_shifted_stream_self_learning.json\n-\
    \ scripts/experiments/experiment_9757_v824_prospective_decision_audit.py (READ-ONLY proven one-shot audit pattern)\n-\
    \ openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9782: Authenticate Exp9780 prediction_seal_reference\
    \ and Exp9781 online_prediction_seal_reference FIRST, then open retained Exp9763 evaluator_labels.json (sha256:0c85c57c8007e674ce0b3c2206063903240594a5d067b295026595037cda0889)\
    \ once for TEST300 (N=300 independent queries), run the exact pre-registered 10,000-draw paired bootstrap (seed=9763,\
    \ tail=0.025, redraw single-class draws), emit honest scientific verdicts without retuning, compute length-tertile slices\
    \ and all 300 per-unit rows, and log V826 shadows + deferred reference leads. Deliver results/experiment_9782_v826_prospective_decision_audit.json.\n\
    1. CRITICAL NON-MUTATION & ONE-SHOT RULES:\n   - Do NOT modify any pre-existing file in python/carnot/. Create ONLY new\
    \ V826-owned files (python/carnot/reporting/prospective_audit_9782.py, scripts/experiments/experiment_9782_v826_prospective_decision_audit.py,\
    \ tests/python/test_prospective_audit_9782.py).\n   - Do NOT import Exp9780 or Exp9781 Python modules (read their sealed\
    \ JSON artifacts by SHA256 only!).\n   - NEVER retune any model weight, threshold, or temperature after opening TEST300\
    \ labels.\n2. Exact Pre-Registered Static Hypothesis Test (per Exp9763 preregistered_protocol):\n   - Compare primary\
    \ localized_contrastive_energy against BOTH (a) fair matched probability_length_rich and (b) energy_donor over 10,000\
    \ shared paired bootstrap draws (seed=9763, tail=0.025, linear quantiles).\n   - prospective_energy_increment_score =\
    \ 1 iff ALL FOUR 95% lower bounds are strictly > 0 (AUROC gain vs probability_length_rich > 0, Brier gain vs probability_length_rich\
    \ > 0, AUROC gain vs energy_donor > 0, Brier gain vs energy_donor > 0) AND accepted-risk of localized_contrastive_energy\
    \ <= control accepted-risk with accepted_count > 0.\n   - independent_generalization_score = 1 iff prospective_energy_increment_score\
    \ == 1 AND localized_contrastive_energy beats prevalence with lower95 > 0 AND cohort_authority_verified == true.\n   -\
    \ Report secondary arms (legacy_raw_energy, combined_rich, prevalence, kan_tsl_energy 2503.01195, svgp_kan_energy 2512.05306)\
    \ and length-tertile subgroup slices (short/medium/long).\n3. Exact Shifted Online Self-Learning Audit (fixed block 14\
    \ on TEST300, same 10,000 shared draws):\n   - shifted_learning_signal_score = 1 iff at least one low-dim adaptive arm\
    \ (adaptive_localized_energy, energy_scale_bias, or promptshift_weighted_energy) beats BOTH frozen_ragtruth_prior AND\
    \ donor_label_energy on TEST300 Brier with lower95 > 0 and non-degraded accepted-risk.\n4. Emit all 300 per-unit rows\
    \ (per_unit_rows / rows) carrying query id, answer_tokens, length_tertile, true label, and predicted probabilities for\
    \ primary and control arms so verdict_row_consistency_lint.py --strict can independently verify every headline metric.\n\
    5. Log V826 shadows (2611.28579, 2610.28937, 2610.27740) and deferred reference leads (2604.20098 DCF, 2606.19404 Thermodynamic\
    \ Signatures, 2508.14496 Semantic Energy, 2611.14383 EBM Perspective, OpenReview DC-EBM / Energy-DAG / Energy-Weighted\
    \ Conformal, HF Conformal Factuality / MACI / CLIFT).\n6. Honest verdict discipline: if independent_generalization_score\
    \ == 1 or shifted_learning_signal_score == 1, emit verdict_class=\"positive\" with exact breakdown; if both are 0, emit\
    \ verdict_class=\"null\" (complete_null_v826_decision_audit) with transparent diagnostic breakdown.\nMODEL_SPECS: [].\
    \ Requested inference_substrate_class: no_model_load. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress\
    \ line (`print(..., flush=True)`) at each phase boundary, before and after every call that can take minutes (model load,\
    \ forward pass, benchmark, or subprocess), and inside any long loop with a 60-second heartbeat so every silence gap stays\
    \ below 600 seconds. Write any file over 200 lines in chunks of at most 200 lines with a progress message between tool\
    \ calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md with\
    \ REQ-REPORT-9782-* and SCENARIO-REPORT-9782-* covering seal-before-label-open custody, exact seed=9763 10k paired bootstrap,\
    \ GAP-ORACLE-DISTINCT gating, shifted learning gating, and 300 per-unit rows.\n3. Implement the V826-owned module, CLI\
    \ script, and tests in <=200-line chunks with zero wall-clock assertions and local fixtures.\n4. Run gating checks (owned\
    \ pytest with 100.0 percent statement coverage, zero pre-existing importers AST check, ruff check/format, strict mypy,\
    \ spec coverage).\n5. Run one-shot sealed TEST300 audit with flushed progress lines at seal verification, bootstrap completion,\
    \ and slice reporting.\n6. Run cold replay, scripts/adversarial_verify.py, scripts/verdict_row_consistency_lint.py --strict,\
    \ and a bounded 120s non-blocking health_run. Publish atomically and reconcile docs.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id\
    \ (9782), milestone (2026.12.826), task_id (exp9782-prospective-decision-audit), run_date, duration_s, phase_timings_s,\
    \ runner_identity, task_classification (synthesis_only), random_seed (9763), reproducibility_checksum, MODEL_SPECS ([]),\
    \ inference_substrate (cpu_prospective_decision_audit_v826), inference_substrate_class (no_model_load), generated_tokens\
    \ (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n- health_run: object with ran, passed,\
    \ failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v826_decision_audit or complete_null_v826_decision_audit.\n\
    - verdict_class: positive | null | disqualified | blocked | partial.\n- audit_complete_score: integer 0/1.\n- prospective_energy_increment_score:\
    \ integer 0/1.\n- independent_generalization_score: integer 0/1.\n- shifted_learning_signal_score: integer 0/1.\n- seals_authenticated_before_label_open\
    \ (true), test_sample_size (300), bootstrap_draws (10000), static_arm_metrics, paired_bootstrap_contrasts, online_arm_metrics,\
    \ online_bootstrap_contrasts, length_tertile_slices, v826_shadows_summary, deferred_reference_leads, rows, per_unit_rows,\
    \ owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\n\
    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9782_v826_prospective_decision_audit.py\
    \ --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9783-complete-cost
  title: 'Exp9783: Close complete-service cost cleanly on Exp9774 native flash_attn=True L_pad=512 runtime (3 fresh GPU1 processes,
    0.0 drift, 100% native head parity, zero SUBSTRATE_CLASS_MISMATCH) + V826 guard overhead & CPC/KANELÉ/Boltzmann-Attn/Burn-KAN
    HW map'
  phase: 4
  track: infrastructure
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 25
  per_unit_rows: true
  milestone: 2026.12.826
  deliverable: results/experiment_9783_v826_complete_cost.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9774-pad512-runtime-determinism
    artifact_field: pad512_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9780-prospective-contrastive-energy
    artifact_field: static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp9781-shifted-stream-self-learning
    artifact_field: online_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9771-complete-cost
    verdict: blocked_gate_check_failed
    addressed_by: In V825, Exp9771 was pre-emptively skipped because Exp9761 returned pad512_runtime_ready_score=0 and Exp9768-Exp9769
      were blocked upstream. V826 Exp9774+Exp9780-Exp9781 supply native flash_attn=True heads so Exp9783 closes V824 Exp9758's
      cross-kernel mismatch cleanly with 100% expected-probability parity.
    retire_if_same_verdict: true
  - experiment_id: exp9758-complete-cost
    verdict: complete_null_v824_complete_cost
    addressed_by: In V824, Exp9758 (sha256:ac48dd3cf64f9910e07ccc14b9137b15abc6d24a3e66a3040e2f9a6e2cdee281, zero adversarial
      flags) achieved max_cross_process_prob_diff=0.0 across all 3,960 rows (0/1980 glitches across 3 fresh processes), failing
      service_cost_ready_score=0 solely because it compared flash_attn=True GPU1 outputs against V822 Exp9730/Exp9731 flash_attn=False
      GPU0 frozen expected probabilities (183/1980 within 1e-6). Exp9771 measures complete end-to-end service cost across
      3 fresh processes on V825's OWN flash_attn=True L_pad=512-native heads (Exp9768/Exp9769), closing both 0.0 cross-process
      drift AND 100 percent exact expected-probability match (service_cost_ready_score=1) cleanly.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nIn V824, Exp9758 achieved 0.0 cross-process drift across 3,960\
    \ rows with zero adversarial flags, failing service_cost_ready_score=0 ONLY because flash_attn=True GPU1 probabilities\
    \ were compared against V822's legacy flash_attn=False GPU0 frozen heads (183/1980 within 1e-6). That exact cross-kernel\
    \ shift mirrors arXiv:2610.28937 (NeurIPS 2026).\nExp9783 closes service_cost_ready_score=1 cleanly by benchmarking 3\
    \ fresh GPU1 processes on the first 100 sealed TEST300 dual-pass L_pad=512 items (600 live forwards) against V826's OWN\
    \ flash_attn=True-native heads from Exp9780 and Exp9781!\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This\
    \ policy overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and\
    \ verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code that this\
    \ milestone creates or changes. Those checks include every existing test that imports a changed module. If there is nothing\
    \ to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards,\
    \ repository-wide suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact\
    \ field health_run is required: record what ran, and every failure and timeout. A health run result never changes a gate,\
    \ a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement.\
    \ It is never part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget\
    \ remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- results/experiment_9774_v826_pad512_runtime_determinism.json\
    \ (qualified_runtime_config_pad512)\n- results/experiment_9780_v826_prospective_contrastive_energy.json (fitted_heads_reference,\
    \ prediction_seal_reference)\n- results/experiment_9781_v826_shifted_stream_self_learning.json (fitted_online_heads_reference,\
    \ online_prediction_seal_reference)\n- python/carnot/reporting/complete_cost_v824.py and scripts/experiments/experiment_9758_v824_complete_cost.py\
    \ (READ-ONLY proven 3-process cost benchmark pattern)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\n\
    Exp9783: Benchmark end-to-end dual-pass L_pad=512 service cost across 3 fresh GPU1 processes on the first 100 TEST300\
    \ queries (100 items x 2 passes x 3 processes = 600 live forwards) against V826's own native flash_attn=True heads (Exp9780\
    \ static primary + Exp9781 block-14 online primary), proving max_cross_process_prob_diff == 0.0 and 100% exact expected-probability\
    \ match within 1e-6 (service_cost_ready_score=1), measuring durable adaptation and V826 conformal guard overhead, computing\
    \ Amdahl ceilings 1/(1-f), and mapping verified V826 external hardware leads. Deliver results/experiment_9783_v826_complete_cost.json.\n\
    1. CRITICAL NON-MUTATION RULE: Do NOT modify any pre-existing file in python/carnot/. Create ONLY new V826-owned files\
    \ (python/carnot/reporting/complete_cost_v826.py, complete_cost_worker_v826.py, scripts/experiments/experiment_9783_v826_complete_cost.py,\
    \ tests/python/test_complete_cost_v826_9783.py). Do NOT import Exp9780/Exp9781 modules directly — load their sealed head\
    \ and prediction JSONs by SHA256.\n2. Live 3-Process GPU1 Benchmark (under exclusive GpuLease, Exp9774 qualified_runtime_config_pad512,\
    \ generated_tokens=0):\n   - Spawn 3 fresh worker subprocesses (processes 0, 1, 2). Each loads frozen unsloth/Qwen3.8-27B-GGUF\
    \ (Q4_K_M), runs conditional + unconditional L_pad=512 forwards for the first 100 TEST300 queries, extracts exact float64\
    \ features, scores both Exp9780 static localized_contrastive_energy and Exp9781 block-14 online heads, and logs cold load\
    \ time, warm uncached service time, and cached head-only time (all timings reported only, NEVER gated).\n   - Assert max_cross_process_prob_diff\
    \ == 0.0 across all 3 processes and 100% (600/600 scored head rows) exact match within 1e-6 against Exp9780/Exp9781 sealed\
    \ TEST300 predictions!\n   - Record monotonic phase_timings_s, gpu_telemetry, concurrent_model_count=1, and runner_identity.\
    \ NEVER emit a blocked_* honest_verdict after live GPU forwards (zero SUBSTRATE_CLASS_MISMATCH).\n3. Adaptation & Guard\
    \ Overhead + Amdahl Ceiling:\n   - Measure CPU overhead of durable STREAM450 adaptation plus V826 conformal guards (2611.28579,\
    \ 2610.28937, 2610.27740) and V825 guards (2606.15953, 2606.15964, 2607.26577, 2611.21542).\n   - Compute exact Amdahl\
    \ speedup ceilings 1/(1-f) showing the fraction of end-to-end service time in LLM forward passes vs feature extraction,\
    \ energy head scoring, and conformal guards.\n4. Verified External Hardware & Solver Operation Map (zero local FPGA/TSU/analogue\
    \ speedup claims):\n   - Map verified V826 leads: 2610.31339 (CPC FPGA), 2512.12850 (KANELÉ FPGA '26 Best Paper, Duchstf/KANELE),\
    \ 2604.03345 (KAN hardware complexity RM/BOP/NABS), 2602.07518 (Analogue KAN), 2606.12478 (Boltzmann Attention Ising couplings),\
    \ 2611.02856 (KAN vs MLP), VlaDexa/burn-efficient-kan, srigas/jaxKAN, stergiosba/kanx, remigenet/KAMoE, remigenet/TKAN,\
    \ Extropic Z1/TSU/THRML/Torx, Logical Intelligence Kona/Aleph.\nMODEL_SPECS: unsloth/Qwen3.8-27B-GGUF (Q4_K_M). Requested\
    \ inference_substrate_class: model_load_no_generation. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress\
    \ line (`print(..., flush=True)`) at each phase boundary, before and after every call that can take minutes (model load,\
    \ forward pass, benchmark, or subprocess), and inside any long loop with a 60-second heartbeat so every silence gap stays\
    \ below 600 seconds. Write any file over 200 lines in chunks of at most 200 lines with a progress message between tool\
    \ calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md with\
    \ REQ-REPORT-9783-* and SCENARIO-REPORT-9783-* covering native flash_attn=True 3-process parity, 100% sealed-head match,\
    \ durable adaptation + V826 guard overhead, Amdahl ceiling, and honest external hardware boundaries.\n3. Implement the\
    \ V826-owned modules, CLI script, and tests in <=200-line chunks with zero wall-clock assertions and local fixtures.\n\
    4. Run gating checks (owned pytest with 100.0 percent statement coverage, zero pre-existing importers AST check, ruff\
    \ check/format, strict mypy, spec coverage).\n5. Run live 3-process GPU1 benchmark under GpuLease with flushed progress\
    \ lines per process and every 25 items. Stop measurement by 3300s.\n6. Run cold replay, scripts/adversarial_verify.py,\
    \ scripts/verdict_row_consistency_lint.py --strict, and a bounded 120s non-blocking health_run. Publish atomically and\
    \ reconcile docs.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9783), milestone (2026.12.826), task_id (exp9783-complete-cost),\
    \ run_date, duration_s, phase_timings_s, runner_identity, concurrent_model_count (1), gpu_telemetry, task_classification\
    \ (compute_bound), random_seed, reproducibility_checksum, MODEL_SPECS, inference_substrate (live_gpu_qwen38_27b_pad512_complete_cost),\
    \ inference_substrate_class (model_load_no_generation), requested_inference_substrate_class (model_load_no_generation),\
    \ generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n- health_run: object with\
    \ ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v826_complete_cost\
    \ or complete_null_v826_complete_cost.\n- verdict_class: positive | null | disqualified | blocked | partial.\n- service_cost_ready_score:\
    \ integer 0/1.\n- adaptation_cost_ready_score: integer 0/1.\n- cost_inventory_ready_score: integer 0/1.\n- max_cross_process_prob_diff,\
    \ exact_expected_match_rate, service_timing_summary, adaptation_guard_overhead, amdahl_ceiling_summary, external_hardware_operation_map,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9783_v826_complete_cost.py\
    \ --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9784-capstone
  title: 'Exp9784: Reconcile twelve V826 outcomes under current_milestone_only_v1, preserve V789-V825 lineage without modifying
    historical_contract_inputs.py, emit monotonic phase_timings_s, enforce <10 MB sidecar compactness, and freeze exact V827
    continuation boundaries'
  phase: 4
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.826
  deliverable: results/experiment_9784_v826_capstone.json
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nExp9784 is the unconditional capstone reconciliation for milestone\
    \ 2026.12.826 (Exp9773-Exp9784, 12 tasks). It runs regardless of upstream pass/null/blocked outcomes, authenticates every\
    \ V826 outcome honestly without upgrading nulls or blocks, recomputes historical G1-G4 via scripts/publication_gate.py\
    \ --json, preserves V789-V825 lineage without touching historical_contract_inputs.py, and freezes exact continuation boundaries\
    \ for V827.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction\
    \ in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and\
    \ every other *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks include\
    \ every existing test that imports a changed module. If there is nothing to check, or a check did not run, the gate fails.\n\
    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.\
    \ Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every\
    \ failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency,\
    \ test duration, shard duration) is a reported measurement. It is never part of pass or fail, and new tests do not assert\
    \ it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication\
    \ checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports\
    \ a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v825_capstone_9772.py and openspec/change-proposals/v825-capstone-inputs.json\
    \ (READ-ONLY proven V825 capstone pattern)\n- results/experiment_9772_v825_capstone.json\n- python/carnot/reporting/historical_contract_inputs.py\
    \ (READ-ONLY — DO NOT MODIFY!)\n- scripts/publication_gate.py\n- openspec/capabilities/research-reporting/spec.md\n\n\
    TASK:\n\nExp9784: Unconditionally reconcile all 12 V826 tasks (Exp9773-Exp9784) under gate_policy = current_milestone_only_v1,\
    \ authenticate V825 preserved design/queue and Exp9772 alongside V789-V825 lineage in openspec/change-proposals/v826-capstone-inputs.json,\
    \ run scripts/publication_gate.py --json, enforce <10 MB primary JSON via hashed sidecars, and freeze honest continuation\
    \ decisions for V827. Deliver results/experiment_9784_v826_capstone.json.\n1. CRITICAL NON-MUTATION RULE: Do NOT modify\
    \ python/carnot/reporting/historical_contract_inputs.py or any pre-existing shared Python module. Create ONLY new V826-owned\
    \ files:\n   - python/carnot/reporting/v826_capstone_9784.py\n   - scripts/experiments/experiment_9784_v826_capstone.py\n\
    \   - tests/python/test_v826_capstone_9784.py\n   - openspec/change-proposals/v826-capstone-inputs.json\n   Use AST import\
    \ inspection (zero pre-existing importers) and local test fixtures.\n2. Inspect and authenticate every V826 task outcome\
    \ (Exp9773-Exp9783) by SHA256 if present, or record disposition=\"missing\"/\"blocked\" honestly if absent or gate-blocked.\
    \ Never infer scientific success from missing, blocked, or null artifacts.\n3. Preserve V789-V825 lineage data-driven\
    \ in v826-capstone-inputs.json (authenticating V825 preserved design/queue and Exp9772 sha256:7bf0a79adc9fe64381b017fb4335ac0e0a3507f7e0c9801753f0639611891c55)\
    \ and support preserved-path rollover authentication cleanly without altering original manifest keys or bytes.\n4. Execute\
    \ scripts/publication_gate.py --json and report exact G1-G4 gates and unmet_gates (never deprecated publication_blocker_count).\
    \ Set current_science_paper_ready=true ONLY if G1..G4 pass AND Exp9782 independent_generalization_score==1 AND Exp9783\
    \ service_cost_ready_score==1.\n5. Emit monotonic phase_timings_s (authority_s, gating_s, replay_s, health_s, publication_s),\
    \ runner_identity, task_classification=synthesis_only, and a 600s time-limited non-blocking health_run (affects_gate=false).\n\
    6. Keep results/experiment_9784_v826_capstone.json strictly < 10,485,760 bytes using hashed sidecars, and freeze exact\
    \ continuation_decisions for V827 (pad512 runtime, halueval_contrastive_energy, shifted_learning, complete_cost, victris_v27).\n\
    MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit\
    \ a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after every call that can take\
    \ minutes (model load, forward pass, benchmark, or subprocess), and inside any long loop with a 60-second heartbeat so\
    \ every silence gap stays below 600 seconds. Write any file over 200 lines in chunks of at most 200 lines with a progress\
    \ message between tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9784-* and SCENARIO-REPORT-9784-* covering 12-outcome reconciliation, read-only historical_contract_inputs.py,\
    \ G1-G4 publication gate reporting, monotonic phase_timings_s, and V827 continuation boundaries.\n3. Implement the four\
    \ V826-owned files in <=200-line chunks with zero wall-clock assertions and local fixtures.\n4. Run gating checks (owned\
    \ pytest with 100.0 percent statement coverage, zero pre-existing importers AST check, ruff check/format, strict mypy,\
    \ spec coverage, cold replay).\n5. Run the 600s time-limited non-blocking health_run and record ran/passed/failed/timeouts/wall_time_s\
    \ in health_run.\n6. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict, publish results/experiment_9784_v826_capstone.json\
    \ atomically, and reconcile openspec/, _bmad/traceability.md, ops/status.md, and ops/changelog.md.\n\nREQUIRED ARTIFACT\
    \ FIELDS:\n- experiment_id (9784), milestone (2026.12.826), task_id (exp9784-capstone), run_date, duration_s, phase_timings_s,\
    \ runner_identity, task_classification (synthesis_only), random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate\
    \ (cpu_v826_capstone_reconciliation), inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle\
    \ (false).\n- gate_policy: current_milestone_only_v1.\n- health_run: object with ran, passed, failed, timeouts, wall_time_s,\
    \ affects_gate=false.\n- honest_verdict: complete_positive_v826_reconciliation or complete_disqualified_v826_reconciliation.\n\
    - verdict_class: positive | disqualified | blocked | null | partial.\n- reconciliation_ready_score: integer 0/1.\n- publication_gates\
    \ (G1-G4 from publication_gate.py --json), current_science_paper_ready, historical_lineage_count, preserved_v825_reference,\
    \ outcome_rows (12 rows), continuation_decisions, pad512_runtime_summary, halueval_science_summary, shifted_learning_summary,\
    \ cost_summary, victris_summary, rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked,\
    \ sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u\
    \ scripts/experiments/experiment_9784_v826_capstone.py --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
```
