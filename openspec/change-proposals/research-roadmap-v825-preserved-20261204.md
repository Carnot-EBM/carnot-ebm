# Carnot Research Roadmap v825: Qwen3.8-27B L_pad=512 Flash-Attn Dual-Pass Determinism & Native Complete-Service Cost, Unexposed HaluEval/general Localized Context-Contrastive Energy Verification (TEST300), Cross-Domain Shifted Continuous Self-Learning, and Victris v26 DASC/Efficiency/Phase-Transition Guard

**Milestone:** 2026.12.825
**Created:** 2026-12-03 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.12.824, complete (`experiments_completed=13` in `results/operational_retro_2026_12_824.json`, `sha256:44f7111dabe09c1e27dc8c5eb76a40f32800971093949e63efd66e0372dadd41`, `119.0 min` total, zero adversarial flags). V824 permanently solved `qwen35` CUDA determinism via GPU1 `flash_attn=True` `single_pass` (`Exp9748`, `>3,100` consecutive glitch-free forwards across `Exp9748`, `Exp9751`–`Exp9753`, and `Exp9758`), completed the 900-answer unexposed 3-task RAGTruth pipeline cleanly, and exposed three exact scientific and operational bottlenecks that V825 resolves directly.
**Execution contract:** Exactly **13 tasks, Exp9760 through Exp9772**, in the order below, across **four phases**. The full embedded YAML contract below equals `research-roadmap-next.yaml` byte for byte, including prompts, gates, and model metadata.

The [V824 preserved queue](research-roadmap-v824-queue-preserved-20261203.yaml) (`sha256:8bc49c4d831e77b2d09b5b162c9667d0aba8c12ecb44c694c2917834ec9e8122`) and [V824 preserved design](research-roadmap-v824-preserved-20261203.md) (`sha256:a66e39a86c206232d39ad8516d632259a39e380f6f1434fc487cc56a852d1a65`) are saved byte for byte alongside `openspec/change-proposals/v824-contract-inputs.json` (`sha256:3edc241dc4cfce83639d6350cd77bb7dcc45060450e899285c5d9e8ecfc4d328`), `openspec/change-proposals/v824-capstone-inputs.json` (`sha256:de3027abb531bdae48dea08f5ba765a4779326dbb6ce32fbb7c7b3af96427e2e`), `results/operational_retro_2026_12_824.json`, and all 13 V824 result artifacts (`Exp9747`–`Exp9759`). The active queue (`research-roadmap.yaml`), conductor (`scripts/research_conductor.py`), completion archive, and exclusion manifest stay unchanged.

## What V824 proved and why V825 advances the north star

| Experiment / Milestone | Observed outcome | What it does not establish |
|---|---|---|
| V824 Contract (`Exp9747`) & Capstone (`Exp9759`) | **BOTH PASSED (`contract_ready_score=1`, `v823_lineage_retained_score=1`, `reconciliation_ready_score=1`, zero flags)**: kept `historical_contract_inputs.py` read-only and reconciled all 13 V824 tasks cleanly under `current_milestone_only_v1`. | Does not qualify V825's 13-task contract or isolate V824 artifacts. |
| GPU1 `flash_attn=True` Determinism (`Exp9748`) | **PERMANENT BREAKTHROUGH (`runtime_determinism_ready_score=1`, `pad1024_ready_score=1`, `execution_mode=single_pass`)**: `0/200` glitches at `L_pad=256`, `0/30` at `L_pad=1024`, `0.0` 3-process parity, isolated CPU alignment (`N=449`, `r>=0.9980`), and `>3,100` consecutive glitch-free forwards across V824. | Did not yet qualify `L_pad=512` or verify zero state bleed between alternating conditional and unconditional passes. |
| Unexposed 3-Task RAGTruth Pipeline (`Exp9750`–`Exp9757`) | **COMPLETED CLEANLY; HONEST NULL ON `TEST100` (`independent_generalization_score=0`, `prospective_energy_increment_score=0`, `lowdim_learning_signal_score=0`)**: single-pass frozen logits reached `AUROC=0.785-0.801` vs `prevalence=0.500`, proving strong oracle-distinct signal, but 3-scalar global-mean `raw_energy` (`0.7851/0.1806`) tied `probability_length` (`0.7901/0.1776`). Forensic audit exposed (1) `no_adjacent_pair=0` constant and global-mean averaging washing out localized spans (`mean_absolute_spill` within-task `0.496-0.543`), (2) `Data2txt` `82.1%` vs `QA` `25.5%` / `Summary` `22.2%` Simpson's paradox, and (3) IID `STREAM150` leaving zero drift for online learning. | `GAP-ORACLE-DISTINCT` stays open until localized and context-contrastive energy beats fair matched controls on a truly unexposed single-domain cohort, and FR-11 learning needs genuine distribution shift. |
| Complete Service Cost (`Exp9758`) | **0.0 CROSS-PROCESS DRIFT ACROSS 3,960 ROWS (`0/1980` glitches, `0.428s/call` warm, `0.063ms/call` cached, zero flags)**: `service_cost_ready_score=0` solely because `flash_attn=True` GPU1 outputs were compared against V822's legacy `flash_attn=False` GPU0 frozen heads (`183/1980` within `1e-6`). | Native `flash_attn=True` end-to-end service cost qualification stays open until `Exp9771` tests against V825's own `flash_attn=True`-native heads. |
| Victris `v25_exp9749` (`Exp9749`) | **PASSED (`victris_v25_ready_score=1`, `verdict_class=null` offline, 25 generations)**: qualified Counterfactual IPW OCP (`2609.30811`), Non-Monotonic CRC (`2602.20151`), and Conformal Bandits (`2512.09850`) under the 1000 ms reply gate. | Offline only (`arena_sim` absent); does not yet include `DASC` (`2606.15953`), Simultaneous Coverage-Efficiency (`2607.26577`), or Phase-Transition step-size stability (`2611.21542`). |

## Three biggest gaps between current state and PRD

1. **FR-12 / North Star (`GAP-ORACLE-DISTINCT`): localized tail and context-contrastive binary Gibbs energy on a single-domain, truly unexposed human-labeled cohort (`HaluEval/general`, `TEST300`).** V824 showed that 3-scalar global-mean `raw_energy` washes out localized hallucination spans and suffers Simpson's paradox on multi-task RAGTruth. V825 (`Exp9763`–`Exp9770`) seals **900 completely unexposed, single-domain human-labeled `HaluEval/general` user queries + ChatGPT responses** (pinned parquet `sha256:d3ea13db...`, 4,507 unique items on disk, 0 repo exposure, all `<=282` words fitting `L_pad=512`, blind hash-ordered `TRAIN450/CAL150/TEST300` — **3x the independent test sample size of V824's `TEST100`**). It collects dual-pass conditional `E(response|query)` and unconditional `E(response_only)` logits and tests pre-registered **`localized_contrastive_energy`** (16 pure unnormalized energy trajectory quantiles + context-contrastive energy drops, zero probability features) against a **fair matched `probability_length_rich` control** (identical tail quantiles + conditional-minus-unconditional PMI) and **`energy_donor`** on sealed `TEST300`.
2. **FR-06 / FR-11: autonomous continuous self-learning under genuine distribution shift.** In V824, IID `STREAM150` left near-zero drift headroom (`+0.0005` Brier). `Exp9769` initializes online energy arms from **V824's cross-domain RAGTruth prior** (`40.8%` base rate) and adapts across 15 delayed-label blocks of length-shifted `HaluEval/general` (`18.0%` base rate) with real fresh-subprocess E2E-020 crash recovery (exit code 73) plus `DASC` (`2606.15953`), `PromptShift-CRC` (`2606.15964`), `2607.26577`, and `2611.21542` ($\beta \le 1/2$) shadows. In parallel, `Exp9762` advances Victris to `v26_exp9762` with `DASC`, Simultaneous Coverage-Efficiency OCP, Phase-Transition stability, and 26-generation Conformal Elo under the external 1000 ms reply gate only.
3. **FR-05 / FR-08 / NFR-01: qualifying `L_pad=512` dual-pass determinism and closing `service_cost_ready_score=1` cleanly on native `flash_attn=True` heads.** `Exp9761` qualifies `Exp9748`'s `flash_attn=True` `single_pass` runtime at `L_pad=512` with `0/200` canary glitches, `0.0` 3-process parity, `0.0` dual-pass conditional/unconditional isolation, and isolated CPU alignment. `Exp9771` then benchmarks 3 fresh processes on V825's own `flash_attn=True`-native heads (`Exp9768`/`Exp9769`), proving both `0.0` cross-process drift and `100%` exact expected-probability match (`service_cost_ready_score=1`), recording phase timers and `gpu_telemetry` per V824 retro, and mapping V825 external hardware leads (`2610.31339` CPC FPGA, `2602.07518` Analogue KAN, `2512.05306` SVGP-KAN).

The November 7 north star stays the oracle-distinct verifier. ARC stays opportunistic and is not scheduled in V825. Generator weights stay frozen.

## Research recorded before experiment design

The V825 scan in [research-references.md](../../research-references.md) checks all primary arXiv topics and all six secondary channels on 2026-12-03 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| *Drift-Aware Spectral Conformal Prediction (`DASC`)* ([`arXiv:2606.15953`](https://arxiv.org/abs/2606.15953), Jun/Nov 2026) | Streaming drift guard in `Exp9762` (`v26_exp9762`), non-interfering shadow in `Exp9769`–`Exp9770`, overhead in `Exp9771` | External 1000 ms reply gate only in `Exp9762`; shadow only in `Exp9769`–`Exp9771` |
| *PromptShift-CRC* ([`arXiv:2606.15964`](https://arxiv.org/abs/2606.15964), Jun 2026) | Recency/similarity weighted online arm & shadow in `Exp9769`–`Exp9770`, overhead in `Exp9771` | Never alters primary static bounds |
| *Simultaneous Coverage and Efficiency Guarantee in OCP* ([`arXiv:2607.26577`](https://arxiv.org/abs/2607.26577), Jul 2026) | Non-cancelling absolute-coverage and efficiency guard in `Exp9762`, shadow in `Exp9769`–`Exp9770`, overhead in `Exp9771` | Offline qualification when `arena_sim` is absent |
| *The Cost of Enforcing Long-Run Coverage: A Phase Transition in OCP* ([`arXiv:2611.21542`](https://arxiv.org/abs/2611.21542), Gui, Barber & Ma, Nov 2026) | $\beta \le 1/2$ stability guard in `Exp9762`, oscillation diagnostic in `Exp9769`–`Exp9770`, overhead in `Exp9771` | Descriptive diagnostic in `Exp9769`–`Exp9770` |
| *ARM-EBM Bijection* (`2512.15605`), *Spilled Energy* (`2602.18671`, ICLR 2026), & Context-Contrastive / PMI Energy | Primary `localized_contrastive_energy` vs fair matched `probability_length_rich` in `Exp9763`–`Exp9770` | Frozen `Qwen3.8-27B` logits only; zero generator weight updates |
| *SVGP-KAN* ([`arXiv:2512.05306`](https://arxiv.org/abs/2512.05306), Dec 2025) & *KAN-TSL* (`2503.01195`) | Secondary heteroscedastic/calibrated spline arms in `Exp9768` and external KAN leads in `Exp9771` | Secondary arms only; never alters primary bounds |
| *Continuous-State Probabilistic Computer FPGA (`CPC`)* ([`arXiv:2610.31339`](https://arxiv.org/abs/2610.31339), Oct 2026), *Physical Analogue KAN* ([`arXiv:2602.07518`](https://arxiv.org/abs/2602.07518), Feb 2026), `srigas/jaxKAN`, `avitai/artifex`, `edisanch/extropic-thrml-exploration`, Extropic `THRML`/`Z1`, Logical Intelligence `Kona`/`Aleph` | External hardware operation-mapping leads in `Exp9771` | External leads only; zero local FPGA, analogue, or TSU speedup claims |
| HF Papers *Mycelium*, *Paraphrase-Aware Conformal*, *PremiseCheck*, *CorVer*, & OpenReview *Conformal Thinking*, *CREDO*, *Conformal Regret Calibration* | Deferred post-cohort reference leads in `Exp9770` | Reference leads only; zero changes to V825 protocol |

## Architecture

```mermaid
flowchart TD
  O["Authenticated V780-V824 lineage (all 13 V824 receipts including Exp9748 flash_attn=True single_pass) & unexposed HaluEval/general parquet"]
  P["Validation Gate Policy (current_milestone_only_v1) + Non-Mutation Rule: historical_contract_inputs.py read-only; AST importer gate; non-blocking health_run"]
  C["Exp9760: V825 13-task contract, read-only historical_contract_inputs.py, V780-V824 isolation, monotonic phase_timings_s"]
  D["Exp9761: L_pad=512 flash_attn=True single_pass determinism (0/200 canary, 3-process parity, dual-pass isolation, isolated CPU alignment)"]
  V["Exp9762: Victris v26 DASC (2606.15953), Simultaneous Coverage-Efficiency (2607.26577), Phase-Transition Guard (2611.21542), 26-Gen Elo"]
  R["Exp9763: Unexposed single-domain HaluEval/general 900-item cohort (TRAIN450/CAL150/TEST300, <=512 tok) & localized_contrastive_energy seal"]
  A["Exp9764: HaluEval/general Shard A (items 0:300, 600 dual-pass L_pad=512 forwards)"]
  B["Exp9765: HaluEval/general Shard B (items 300:600, 600 dual-pass L_pad=512 forwards)"]
  G["Exp9766: HaluEval/general Shard C (items 600:900, 600 dual-pass L_pad=512 forwards)"]
  M["Exp9767: Unexposed 900-item admission + 90-pair cold recompute + static/online views"]
  S["Exp9768: Prospective static localized_contrastive_energy + fair probability_length_rich + 6 controls/secondary arms (KAN-TSL, SVGP-KAN)"]
  L["Exp9769: Cross-domain shifted self-learning (V824 RAGTruth prior -> HaluEval/general stream) + E2E-020 exit-73 recovery + V825 shadows"]
  E["Exp9770: One-shot sealed TEST300 audit (N=300 independent queries, GAP-ORACLE-DISTINCT) + shifted learning audit + length-tertile slices"]
  K["Exp9771: Native flash_attn=True L_pad=512 complete-service cost (3 processes, 0.0 drift, 100% exact head parity) + V825 guard overhead & CPC/KAN HW map"]
  Z["Exp9772: Unconditional 13-outcome V825 capstone reconciliation preserving V789-V824 lineage"]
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
  S --> K
  L --> K
  E --> Z
  K --> Z
  V --> Z
  C --> Z
```

Labels stay strictly outside model inputs. Role sealing in `Exp9763` occurs strictly before label inspection. `TEST300` labels stay unopened until `Exp9770` authenticates `Exp9768`'s `prediction_seal_reference` and `Exp9769`'s `online_prediction_seal_reference`. All six model tasks run teacher-forced forwards or CPU `vocab_only=True` tokenization and generate zero tokens.

## Phase 1 — Read-Only V825 Contract, L_pad=512 Dual-Pass Determinism Qualification, and Victris v26 (Exp9760–Exp9762)

`Exp9760` qualifies the 13-task V825 (`2026.12.825`) contract, isolates V780–V824 data-driven inside `v825-contract-inputs.json` without modifying `historical_contract_inputs.py`, retains all 13 V824 receipts, uses AST import inspection, and emits monotonic `phase_timings_s`.

`Exp9761` qualifies `Exp9748`'s proven GPU1 `flash_attn=True` `single_pass` runtime at `L_pad=512` (200-repeat canary `0/200`, 3-process bit-exact parity `0.0`, pad-token invariance `0.0`, conditional-vs-unconditional dual-pass isolation `0.0`, VRAM envelope, and isolated `CUDA_VISIBLE_DEVICES=""` CPU alignment across all 6 pilot units), recording monotonic `phase_timings_s` and explicit `gpu_telemetry`.

`Exp9762` advances FR-11 continuous self-learning in Victris from `v25_exp9749` to `v26_exp9762` without modifying older Victris modules, implementing `DASC` (`2606.15953`), Simultaneous Coverage-Efficiency OCP (`2607.26577`), Long-Run Coverage Phase-Transition step-size stability ($\beta \le 1/2$, `2611.21542`), and 26-generation Conformal Elo under the external 1000 ms reply budget gate only.

## Phase 2 — Unexposed Single-Domain HaluEval/general Cohort Authority, 3-Shard Dual-Pass Logits, and Admission (Exp9763–Exp9767)

`Exp9763` seals **900 completely unexposed, single-domain human-labeled `HaluEval/general` user queries + ChatGPT responses** (`sha256:d3ea13db...`, 0 repo exposure, 0 ID and 0 12-word prose shingle overlap, all `<=512` Qwen3.8-27B tokens verified on CPU `vocab_only=True`) into blind hash-ordered `TRAIN450 / CAL150 / TEST300` roles and three balanced 300-item shards (`shard_a`, `shard_b`, `shard_c`) strictly before label access, pre-registering `localized_contrastive_energy` against fair matched `probability_length_rich`.

`Exp9764`, `Exp9765`, and `Exp9766` collect Shards A (`0:300`), B (`300:600`), and C (`600:900`) — 300 dual-pass items (600 `L_pad=512` GPU1 forwards) each — under `Exp9761`'s verified runtime with per-item checkpoints, 30 raw logit-pair archives per shard, and 5-item end-of-shard determinism spot-checks. `Exp9767` admits all 900 items, cold-recomputes all 90 archived raw logit pairs, and publishes unified static and online feature views without opening labels.

## Phase 3 — Prospective Localized Contrastive Energy, Cross-Domain Shifted Continuous Self-Learning, and Sealed TEST300 Audit (Exp9768–Exp9770)

`Exp9768` fulfills the `Energy-Based Calibrated-Decision Training Floor` on unexposed `HaluEval/general` by fitting and sealing 8 calibrated arms on `TRAIN450`/`CAL150` strictly before opening `TEST300` labels: pre-registered primary `localized_contrastive_energy`, fair matched `probability_length_rich`, `energy_donor`, `legacy_raw_energy`, `combined_rich`, `prevalence`, `kan_tsl_energy` (`2503.01195`), and `svgp_kan_energy` (`2512.05306`).

`Exp9769` tests FR-11 continuous self-learning under genuine cross-domain shift (V824 RAGTruth prior -> 15 delayed-label length-shifted `HaluEval/general` blocks) comparing `adaptive_localized_energy`, `energy_scale_bias`, and `promptshift_weighted_energy` against `frozen_ragtruth_prior`, `donor_label_energy`, and legacy 6-arm `Exp9132` baselines, with real fresh-subprocess E2E-020 crash recovery (exit code 73) plus non-interfering `2606.15953`/`2606.15964`/`2607.26577`/`2611.21542` and carried V824 shadows.

`Exp9770` authenticates `Exp9768` and `Exp9769` prediction seals before opening `Exp9763`'s `TEST300` labels once (`N=300` independent queries, 10,000 paired bootstrap draws, tail `0.025`), testing whether `localized_contrastive_energy` beats both `probability_length_rich` and `energy_donor` (`independent_generalization_score=1`), auditing cross-domain continuous self-learning at fixed block 14 (`shifted_learning_signal_score=1`), reporting length-tertile slices and all 300 per-unit rows, and logging V825 shadows and deferred reference leads.

## Phase 4 — Native Flash-Attn Complete Service Cost, Hardware Operation Limits, and Reconciliation (Exp9771–Exp9772)

`Exp9771` closes V824 `Exp9758`'s sole cross-kernel mismatch by running 3 fresh GPU1 processes across 100 fixed `TEST300` dual-pass `L_pad=512` items (`600` live forwards) against V825's own `flash_attn=True`-native heads (`Exp9768`/`Exp9769`), proving both `0.000000` cross-process drift and `100%` exact expected-probability match (`service_cost_ready_score=1`) with zero `SUBSTRATE_CLASS_MISMATCH` flags, measuring durable adaptation + V825 conformal guard overhead, computing Amdahl ceilings `1/(1-f)`, and mapping V825 verified external hardware/solver leads (`2610.31339` CPC FPGA, `2602.07518` Analogue KAN, `2512.05306` SVGP-KAN, `2604.17109`, `2512.24558`, `srigas/jaxKAN`, `avitai/artifex`, `edisanch/extropic-thrml-exploration`, Extropic `THRML`/`Z1`, Logical Intelligence `Kona`/`Aleph`).

`Exp9772` unconditionally reconciles all 13 V825 outcomes (`Exp9760`–`Exp9772`), recomputes stable historical G1–G4 via `scripts/publication_gate.py --json`, preserves V789–V824 lineage without modifying `historical_contract_inputs.py`, emits monotonic `phase_timings_s`, enforces `<10 MB` primary JSON via hashed sidecars, and freezes honest continuation boundaries for V826.

## Complete cost and hardware requirements

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 24-thread / 125 GiB host: current-milestone gating checks first under `current_milestone_only_v1` with `historical_contract_inputs.py` read-only and AST import inspection, then time-limited non-blocking `health_run`; CPU `vocab_only=True` tokenizer in `Exp9763`; isolated `CUDA_VISIBLE_DEVICES=""` CPU alignment in `Exp9761`; small-head fitting, 10,000-draw bootstrap, and real E2E-020 exit-73 recovery. |
| Private disk | At least 6 GiB free for 90 archived raw dual-pass logit pairs, hashed sidecars, per-item checkpoints, and logs. |
| Dual RTX 3090 24 GB (GPU1 qualified) | Verify CUDA offload under exclusive `GpuLease`. `Exp9761`, `Exp9764`–`Exp9766`, and `Exp9771` run on GPU1 (`CUDA_VISIBLE_DEVICES=1`) with `Exp9748`'s verified `flash_attn=True` `single_pass` runtime at `L_pad=512`. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`, `architecture=qwen35`); pin GGUF, embedded tokenizer, and `libggml-*.so` hashes; `generated_tokens=0` across all 6 model tasks (`Exp9761`, `Exp9763`–`Exp9766`, `Exp9771`). |
| Victris `arena-sim` wheel | Optional local wheel; absent wheel qualifies `Exp9762` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`). |
| KV260 / PolarFire / GateMate / Wishlist | Preserve existing KV260 `k_max<=5`, PolarFire Linux CPU, and unchanged GateMate JTAG blocker. `2610.31339` CPC FPGA, `2602.07518` Analogue KAN, `2604.17109`, `2512.24558`, Extropic `Z1`/`THRML`, Logical Intelligence `Kona`/`Aleph`, NPU, and larger FPGAs stay external leads with zero local speedup claims. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at each phase boundary, before and after minute-scale calls, and inside long loops (60s heartbeat) so every silence gap stays below 600 seconds. Files over 200 lines must be written in chunks of at most 200 lines with progress messages between calls. Each task stops measurement by 3300 seconds, reserving 1200 seconds for verification and 300 seconds for publication within the 4800-second hard cap. Every task obeys `gate_policy = current_milestone_only_v1`, keeps `historical_contract_inputs.py` unmodified, uses AST import inspection, emits monotonic `phase_timings_s` and `runner_identity` (plus `gpu_telemetry` on GPU tasks per V824 retro), and records required field `health_run`.

`Exp9760`, `Exp9761`, and `Exp9763` use Claude Opus (`max_turns=100`) for read-only contract isolation, `L_pad=512` dual-pass runtime determinism qualification, and blind `HaluEval/general` cohort sealing. Formulaic 3-shard dual-pass forward collection and admission (`Exp9764`–`Exp9767`) use Codex `gpt-6.1-sol`. Victris v26, prospective localized contrastive energy, cross-domain shifted continuous self-learning, sealed `TEST300` audit, native complete-service cost, and capstone reconciliation (`Exp9762`, `Exp9768`–`Exp9772`, each `max_turns=50`) use Claude Sonnet. All six model tasks declare `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) with `model_load_no_generation` (`generated_tokens=0`); all seven CPU tasks declare `no_model_load` and `MODEL_SPECS: []`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp9760`, `Exp9762`, and `Exp9772` have no structured upstream gate; `Exp9764`, `Exp9765`, and `Exp9766` share independent gates.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp9760-contract | None; authenticate own inputs |
| exp9761-pad512-runtime-determinism | exp9760-contract.contract_ready_score; exp9760-contract.v824_lineage_retained_score |
| exp9762-victris-dasc-efficiency-phase | None; authenticate own inputs |
| exp9763-halueval-general-cohort-authority | exp9760-contract.contract_ready_score |
| exp9764-halueval-logits-a | exp9761-pad512-runtime-determinism.pad512_runtime_ready_score; exp9761-pad512-runtime-determinism.dual_pass_isolation_ready_score; exp9763-halueval-general-cohort-authority.cohort_authority_ready_score |
| exp9765-halueval-logits-b | exp9761-pad512-runtime-determinism.pad512_runtime_ready_score; exp9761-pad512-runtime-determinism.dual_pass_isolation_ready_score; exp9763-halueval-general-cohort-authority.cohort_authority_ready_score |
| exp9766-halueval-logits-c | exp9761-pad512-runtime-determinism.pad512_runtime_ready_score; exp9761-pad512-runtime-determinism.dual_pass_isolation_ready_score; exp9763-halueval-general-cohort-authority.cohort_authority_ready_score |
| exp9767-halueval-admission | exp9764-halueval-logits-a.logits_a_ready_score; exp9765-halueval-logits-b.logits_b_ready_score; exp9766-halueval-logits-c.logits_c_ready_score; exp9763-halueval-general-cohort-authority.cohort_authority_ready_score |
| exp9768-prospective-contrastive-energy | exp9767-halueval-admission.admission_ready_score; exp9760-contract.static_methods_ready_score |
| exp9769-shifted-stream-self-learning | exp9767-halueval-admission.admission_ready_score; exp9760-contract.online_methods_ready_score |
| exp9770-prospective-decision-audit | exp9767-halueval-admission.admission_ready_score; exp9768-prospective-contrastive-energy.static_predictions_ready_score; exp9769-shifted-stream-self-learning.online_predictions_ready_score |
| exp9771-complete-cost | exp9761-pad512-runtime-determinism.pad512_runtime_ready_score; exp9768-prospective-contrastive-energy.static_predictions_ready_score; exp9769-shifted-stream-self-learning.online_predictions_ready_score |
| exp9772-capstone | None; authenticate own inputs |

## Task contract

Exactly 13 tasks, Exp9760 through Exp9772, in this exact order. Each path is a distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp9760-contract | results/experiment_9760_v825_contract.json |
| 2 | 1 | exp9761-pad512-runtime-determinism | results/experiment_9761_v825_pad512_runtime_determinism.json |
| 3 | 1 | exp9762-victris-dasc-efficiency-phase | results/experiment_9762_v825_victris_dasc_efficiency_phase.json |
| 4 | 2 | exp9763-halueval-general-cohort-authority | results/experiment_9763_v825_halueval_general_cohort_authority.json |
| 5 | 2 | exp9764-halueval-logits-a | results/experiment_9764_v825_halueval_logits_a.json |
| 6 | 2 | exp9765-halueval-logits-b | results/experiment_9765_v825_halueval_logits_b.json |
| 7 | 2 | exp9766-halueval-logits-c | results/experiment_9766_v825_halueval_logits_c.json |
| 8 | 2 | exp9767-halueval-admission | results/experiment_9767_v825_halueval_admission.json |
| 9 | 3 | exp9768-prospective-contrastive-energy | results/experiment_9768_v825_prospective_contrastive_energy.json |
| 10 | 3 | exp9769-shifted-stream-self-learning | results/experiment_9769_v825_shifted_stream_self_learning.json |
| 11 | 3 | exp9770-prospective-decision-audit | results/experiment_9770_v825_prospective_decision_audit.json |
| 12 | 4 | exp9771-complete-cost | results/experiment_9771_v825_complete_cost.json |
| 13 | 4 | exp9772-capstone | results/experiment_9772_v825_capstone.json |

## Planning verification

Verify exact object and table parity between the embedded YAML contract below and `research-roadmap-next.yaml`, prompt brace encoding, backward gate field existence, four-field `prior_failures` compliance, operation-accurate model metadata, `gate_policy = current_milestone_only_v1` compliance, and all roadmap linters (`exclusion_manifest_lint.py`, `harness_fit_lint.py`, `overdue_priority_lint.py`, `audit_roadmap_gates.py`). Planning does not activate the queue or execute any proposed experiment.

## Full machine-readable contract

```yaml
milestone: 2026.12.825
milestone_title: Qwen3.8-27B L_pad=512 Flash-Attn Dual-Pass Determinism & Native Complete-Service Cost, Unexposed HaluEval/general
  Localized Context-Contrastive Energy Verification (TEST300), Cross-Domain Shifted Continuous Self-Learning, and Victris
  v26 DASC/Efficiency/Phase-Transition Guard
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp9760-contract
  title: 'Exp9760: Qualify 13-task V825 contract with read-only historical_contract_inputs.py (V780-V824 data-driven isolation),
    retain all 13 V824 receipts, and emit monotonic phase_timings_s under current_milestone_only_v1'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.825
  deliverable: results/experiment_9760_v825_contract.json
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nV824 (2026.12.824) completed all 13 tasks cleanly in 119.0 min\
    \ with zero adversarial flags (results/operational_retro_2026_12_824.json, sha256:44f7111dabe09c1e27dc8c5eb76a40f32800971093949e63efd66e0372dadd41):\n\
    - Exp9747 (sha256:b8bccf6be3a5556b3962c6acfb9669bd0ce7cb8c915ee9a94c10efcc1ee8c1d0, 772.0s): PASSED (contract_ready_score=1,\
    \ v823_lineage_retained_score=1, v822_lineage_retained_score=1, read-only historical_contract_inputs.py, 8/8 gating checks).\n\
    - Exp9748 (sha256:3bff26ee4d84b3745d63b86417569cac3e0fe19b407e4828fe438d02413ab172, 815.3s): PASSED (runtime_determinism_ready_score=1,\
    \ pad1024_ready_score=1, execution_mode=single_pass). GPU1 flash_attn=True with GGML_CUDA_DISABLE_GRAPHS=1 and CUBLAS_WORKSPACE_CONFIG=:4096:8\
    \ permanently eliminated the llama.cpp 0.3.33 qwen35 CUDA race (0/200 at L_pad=256, 0/30 at L_pad=1024, 0.0 3-process\
    \ parity, isolated CPU alignment N=449 r>=0.9980, and >3,100 consecutive glitch-free single-pass forwards across Exp9748,\
    \ Exp9751-Exp9753, and Exp9758).\n- Exp9749 (sha256:57564c67ed8037ffab7c2316db4fd06a7625bc43041c05db8387ea3b694fe724,\
    \ 209.4s): PASSED (victris_v25_ready_score=1, verdict_class=null offline, 25 generations).\n- Exp9750-Exp9754 (sha256:5b9a8c5319d5c38c70c1cce6e12dfd7ae1245e052f835bb158502d76465f55c0,\
    \ 564d50f8eb8fd41516c02535cb64841bac549b0588d8ea9955915ee6c057d592, 79ea190cad16a6ecb6977f69ed22b668d6198708f7b64620b053b8ed4d5f19b2,\
    \ 301e48b7926bcd5f447612b91563e75bab476877a27e3230e117772c6fde6dd0, 464b75c7742333a94811452410a9a90c803a2a5476f57557982a8a649cf83593):\
    \ ALL FIVE PASSED (300 unexposed RAGTruth test source_ids, 900 answers, max_abs_recompute_diff=0.0 on 90 raw logit tensors).\n\
    - Exp9755-Exp9757 (sha256:89c07cce2e399e42669f09492464fbe51336f28d6994147c40a55a7eda9755d8, 2ec5d528444d2458793bcbcb7f1150b6d808aa8d5492a9e8ffc25a8aca520c41,\
    \ 89e391681a0374b6f12be93aa37e9d1e1c9bcb9d9694ecc6e7188ce931f869ad): Static/online fits passed; one-shot TEST100 audit\
    \ returned honest null (independent_generalization_score=0, prospective_energy_increment_score=0, lowdim_learning_signal_score=0).\
    \ Forensic audit showed three causes: (1) Exp9126 global-mean raw_energy reduced to 3 non-constant scalars (no_adjacent_pair=0\
    \ constant; within-task mean_absolute_spill near chance 0.496-0.543 because global averaging washed out localized spans),\
    \ so raw_energy (0.7851/0.1806) tied probability_length (0.7901/0.1776); (2) Data2txt 82.1 percent vs QA 25.5 percent\
    \ and Summary 22.2 percent base-rate skew created Simpson's paradox (+10pp pooled vs within-task); and (3) IID STREAM150\
    \ had zero distribution shift from TRAIN150.\n- Exp9758 (sha256:ac48dd3cf64f9910e07ccc14b9137b15abc6d24a3e66a3040e2f9a6e2cdee281,\
    \ 1204.9s, zero flags): Achieved max_cross_process_prob_diff=0.0 across 3,960 rows (0/1980 glitches across 3 fresh processes,\
    \ warm_uncached 0.428s/call, cached_head_only 0.063ms/call), failing service_cost_ready_score=0 solely because flash_attn=True\
    \ GPU1 outputs were checked against V822 Exp9730/Exp9731 flash_attn=False GPU0 expected probabilities (183/1980 within\
    \ 1e-6).\n- Exp9759 (sha256:8653d18b2f2a2554e69c7990acadca2ab25c52cd19185bab6d113dc3c12ad9a1, 200.0s): PASSED (reconciliation_ready_score=1,\
    \ verdict_class=positive).\n\nV824 is preserved byte-for-byte in openspec/change-proposals/research-roadmap-v824-preserved-20261203.md\
    \ (sha256:a66e39a86c206232d39ad8516d632259a39e380f6f1434fc487cc56a852d1a65) and openspec/change-proposals/research-roadmap-v824-queue-preserved-20261203.yaml\
    \ (sha256:8bc49c4d831e77b2d09b5b162c9667d0aba8c12ecb44c694c2917834ec9e8122), alongside openspec/change-proposals/v824-contract-inputs.json\
    \ (sha256:3edc241dc4cfce83639d6350cd77bb7dcc45060450e899285c5d9e8ecfc4d328) and openspec/change-proposals/v824-capstone-inputs.json\
    \ (sha256:de3027abb531bdae48dea08f5ba765a4779326dbb6ce32fbb7c7b3af96427e2e).\n\nVALIDATION GATE POLICY (operator decision\
    \ 2026-11-30). This policy overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n\
    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code\
    \ that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there\
    \ is nothing to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical\
    \ shards, repository-wide suites) are a repository health run. Run it after the gating checks, with a time limit. The\
    \ artifact field health_run is required: record what ran, and every failure and timeout. A health run result never changes\
    \ a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement.\
    \ It is never part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget\
    \ remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v824_contract_evidence.py\
    \ and python/carnot/reporting/v824_contract.py (READ-ONLY proven read-only pattern with AST import inventory and monotonic\
    \ phase_timings_s)\n- openspec/change-proposals/v824-contract-inputs.json\n- python/carnot/reporting/historical_contract_inputs.py\
    \ (READ-ONLY — DO NOT MODIFY THIS FILE!)\n- openspec/change-proposals/research-roadmap-vNEXT.md and research-roadmap.yaml\
    \ (activated V825 queue)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9760: Qualify the 13-task\
    \ V825 (2026.12.825) execution contract, retain all passed V815/V819/V822/V823/V824 receipts (including Exp9747-Exp9759\
    \ and Exp9748 flash_attn=True single_pass qualification), isolate V780-V824 data-driven in v825-contract-inputs.json WITHOUT\
    \ modifying historical_contract_inputs.py, and emit explicit monotonic phase_timings_s under gate_policy = current_milestone_only_v1.\
    \ Deliver results/experiment_9760_v825_contract.json.\n1. CRITICAL NON-MUTATION RULE: Do NOT modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any pre-existing shared Python module. Create ONLY new V825-owned files:\n   - python/carnot/reporting/v825_contract_evidence.py\n\
    \   - python/carnot/reporting/v825_contract.py\n   - scripts/experiments/experiment_9760_v825_contract.py\n   - tests/python/test_v825_contract_9760.py\n\
    \   - openspec/change-proposals/v825-contract-inputs.json\n   Define local test fixtures in tests/python/test_v825_contract_9760.py\
    \ and use Python AST import inspection (not filename-substring scanning) so zero older zero-external-importer checks are\
    \ violated.\n2. Isolate V780-V824 byte-for-byte in openspec/change-proposals/v825-contract-inputs.json, read history.CAPSTONES[815]\
    \ read-only, and authenticate V824 preserved design/queue plus all 13 V824 artifacts (Exp9747-Exp9759) and results/operational_retro_2026_12_824.json,\
    \ alongside V822 and V823 receipts.\n3. Authenticate exact 13-task V825 parity between openspec/change-proposals/research-roadmap-vNEXT.md\
    \ and the activated V825 YAML (Exp9760-Exp9772), plus immutable upstream authorities (Exp9097, Exp9126, Exp9132, Exp9633-Exp9635,\
    \ Exp9687, V822 Exp9723-Exp9734, V823 Exp9735-Exp9738/Exp9746, and V824 Exp9747-Exp9759).\n4. Record explicit monotonic\
    \ phase_timings_s (authority_inspection_s, gating_checks_s, cold_replay_s, health_run_s, publication_s), runner_identity,\
    \ and task_classification=synthesis_only.\n5. Enforce gate_policy = current_milestone_only_v1: gate strictly on V825-owned\
    \ tests + direct importers (0 pre-existing), scoped ruff check/format, strict mypy, check_spec_coverage.py, 100.0 percent\
    \ owned statement coverage (zero exclusions), cold replay, and <10 MB primary JSON. Run older historical shards afterward\
    \ in a 600s non-blocking health_run (affects_gate=false).\nMODEL_SPECS: []. Requested inference_substrate_class: no_model_load.\
    \ generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary,\
    \ before and after every call that can take minutes (model load, forward pass, benchmark, or subprocess), and inside any\
    \ long loop with a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over 200 lines in\
    \ chunks of at most 200 lines with a progress message between tool calls. Never write one huge file in one tool call.\n\
    2. Update openspec/capabilities/research-reporting/spec.md with REQ-REPORT-9760-* and SCENARIO-REPORT-9760-* covering\
    \ gate_policy = current_milestone_only_v1, read-only historical_contract_inputs.py, V824 preservation/retention, AST importer\
    \ checks, and monotonic phase_timings_s.\n3. Verify historical_contract_inputs.py is unmodified. Implement the five V825-owned\
    \ files in <=200-line chunks with zero wall-clock test assertions. Add unit tests verifying OWNED excludes historical_contract_inputs.py,\
    \ modified_modules() isolates later tasks' new files, V780-V824 authenticate data-driven, v824_lineage_retained_score\
    \ authenticates all 13 V824 receipts, and phase_timings_s is non-negative and monotonic.\n4. Run all gating checks first\
    \ (owned pytest with 100.0 percent statement coverage, zero pre-existing importers AST check, ruff check/format, strict\
    \ mypy, spec coverage, cold replay).\n5. Run the 600s time-limited non-blocking health_run over older historical/consumer\
    \ shards and record exact ran/passed/failed/timeouts lists and elapsed seconds in health_run.\n6. Offload bulky tables\
    \ to hashed sidecars so results/experiment_9760_v825_contract.json stays < 10,485,760 bytes. Run scripts/adversarial_verify.py\
    \ and scripts/verdict_row_consistency_lint.py --strict, publish atomically, and reconcile openspec/, _bmad/traceability.md,\
    \ ops/status.md, and ops/changelog.md.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9760), milestone (2026.12.825),\
    \ task_id (exp9760-contract), run_date, duration_s, phase_timings_s, runner_identity, task_classification (synthesis_only),\
    \ random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_deterministic_contract_v825), inference_substrate_class\
    \ (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n- health_run:\
    \ object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v825_contract\
    \ or complete_disqualified_v825_contract.\n- verdict_class: positive | disqualified | blocked | null | partial.\n- contract_ready_score:\
    \ integer 0/1.\n- replay_authority_ready_score: integer 0/1.\n- v824_lineage_retained_score: integer 0/1 (1 iff V824 preserved\
    \ design/queue, Exp9747-Exp9759, and operational_retro_2026_12_824.json authenticate).\n- v823_lineage_retained_score:\
    \ integer 0/1.\n- v822_lineage_retained_score: integer 0/1.\n- source_ready_score: integer 0/1.\n- static_methods_ready_score:\
    \ integer 0/1.\n- online_methods_ready_score: integer 0/1.\n- gating_checks, owned_statement_coverage, rows, per_unit_rows,\
    \ gate_check_summary, preconditions_checked, sample_size_budget, field_principles, current_work_receipts.\n\nRun command:\
    \ cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9760_v825_contract.py --date\
    \ {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9761-pad512-runtime-determinism
  title: 'Exp9761: Qualify Exp9748 flash_attn=True single_pass Qwen3.8-27B runtime at L_pad=512 (200-repeat canary, 3-process
    bit-exact parity, conditional-vs-unconditional dual-pass isolation, and isolated CPU alignment)'
  phase: 1
  track: inference
  priority: high
  requires_gpu: true
  max_turns: 100
  estimated_wall_time_min: 25
  per_unit_rows: true
  milestone: 2026.12.825
  deliverable: results/experiment_9761_v825_pad512_runtime_determinism.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: &id001
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  model: opus
  agent_type: claude
  gated_on:
  - upstream: exp9760-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  - upstream: exp9760-contract
    artifact_field: v824_lineage_retained_score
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nV824 (2026.12.824) completed all 13 tasks cleanly in 119.0 min\
    \ with zero adversarial flags (results/operational_retro_2026_12_824.json, sha256:44f7111dabe09c1e27dc8c5eb76a40f32800971093949e63efd66e0372dadd41):\n\
    - Exp9747 (sha256:b8bccf6be3a5556b3962c6acfb9669bd0ce7cb8c915ee9a94c10efcc1ee8c1d0, 772.0s): PASSED (contract_ready_score=1,\
    \ v823_lineage_retained_score=1, v822_lineage_retained_score=1, read-only historical_contract_inputs.py, 8/8 gating checks).\n\
    - Exp9748 (sha256:3bff26ee4d84b3745d63b86417569cac3e0fe19b407e4828fe438d02413ab172, 815.3s): PASSED (runtime_determinism_ready_score=1,\
    \ pad1024_ready_score=1, execution_mode=single_pass). GPU1 flash_attn=True with GGML_CUDA_DISABLE_GRAPHS=1 and CUBLAS_WORKSPACE_CONFIG=:4096:8\
    \ permanently eliminated the llama.cpp 0.3.33 qwen35 CUDA race (0/200 at L_pad=256, 0/30 at L_pad=1024, 0.0 3-process\
    \ parity, isolated CPU alignment N=449 r>=0.9980, and >3,100 consecutive glitch-free single-pass forwards across Exp9748,\
    \ Exp9751-Exp9753, and Exp9758).\n- Exp9749 (sha256:57564c67ed8037ffab7c2316db4fd06a7625bc43041c05db8387ea3b694fe724,\
    \ 209.4s): PASSED (victris_v25_ready_score=1, verdict_class=null offline, 25 generations).\n- Exp9750-Exp9754 (sha256:5b9a8c5319d5c38c70c1cce6e12dfd7ae1245e052f835bb158502d76465f55c0,\
    \ 564d50f8eb8fd41516c02535cb64841bac549b0588d8ea9955915ee6c057d592, 79ea190cad16a6ecb6977f69ed22b668d6198708f7b64620b053b8ed4d5f19b2,\
    \ 301e48b7926bcd5f447612b91563e75bab476877a27e3230e117772c6fde6dd0, 464b75c7742333a94811452410a9a90c803a2a5476f57557982a8a649cf83593):\
    \ ALL FIVE PASSED (300 unexposed RAGTruth test source_ids, 900 answers, max_abs_recompute_diff=0.0 on 90 raw logit tensors).\n\
    - Exp9755-Exp9757 (sha256:89c07cce2e399e42669f09492464fbe51336f28d6994147c40a55a7eda9755d8, 2ec5d528444d2458793bcbcb7f1150b6d808aa8d5492a9e8ffc25a8aca520c41,\
    \ 89e391681a0374b6f12be93aa37e9d1e1c9bcb9d9694ecc6e7188ce931f869ad): Static/online fits passed; one-shot TEST100 audit\
    \ returned honest null (independent_generalization_score=0, prospective_energy_increment_score=0, lowdim_learning_signal_score=0).\
    \ Forensic audit showed three causes: (1) Exp9126 global-mean raw_energy reduced to 3 non-constant scalars (no_adjacent_pair=0\
    \ constant; within-task mean_absolute_spill near chance 0.496-0.543 because global averaging washed out localized spans),\
    \ so raw_energy (0.7851/0.1806) tied probability_length (0.7901/0.1776); (2) Data2txt 82.1 percent vs QA 25.5 percent\
    \ and Summary 22.2 percent base-rate skew created Simpson's paradox (+10pp pooled vs within-task); and (3) IID STREAM150\
    \ had zero distribution shift from TRAIN150.\n- Exp9758 (sha256:ac48dd3cf64f9910e07ccc14b9137b15abc6d24a3e66a3040e2f9a6e2cdee281,\
    \ 1204.9s, zero flags): Achieved max_cross_process_prob_diff=0.0 across 3,960 rows (0/1980 glitches across 3 fresh processes,\
    \ warm_uncached 0.428s/call, cached_head_only 0.063ms/call), failing service_cost_ready_score=0 solely because flash_attn=True\
    \ GPU1 outputs were checked against V822 Exp9730/Exp9731 flash_attn=False GPU0 expected probabilities (183/1980 within\
    \ 1e-6).\n- Exp9759 (sha256:8653d18b2f2a2554e69c7990acadca2ab25c52cd19185bab6d113dc3c12ad9a1, 200.0s): PASSED (reconciliation_ready_score=1,\
    \ verdict_class=positive).\n\nV824 is preserved byte-for-byte in openspec/change-proposals/research-roadmap-v824-preserved-20261203.md\
    \ (sha256:a66e39a86c206232d39ad8516d632259a39e380f6f1434fc487cc56a852d1a65) and openspec/change-proposals/research-roadmap-v824-queue-preserved-20261203.yaml\
    \ (sha256:8bc49c4d831e77b2d09b5b162c9667d0aba8c12ecb44c694c2917834ec9e8122), alongside openspec/change-proposals/v824-contract-inputs.json\
    \ (sha256:3edc241dc4cfce83639d6350cd77bb7dcc45060450e899285c5d9e8ecfc4d328) and openspec/change-proposals/v824-capstone-inputs.json\
    \ (sha256:de3027abb531bdae48dea08f5ba765a4779326dbb6ce32fbb7c7b3af96427e2e).\n\nIn V824, Exp9748 proved GPU1 flash_attn=True\
    \ single_pass (gpu1_fa_default_nographs_nb256: CUDA_VISIBLE_DEVICES=1, GGML_CUDA_DISABLE_GRAPHS=1, CUBLAS_WORKSPACE_CONFIG=:4096:8,\
    \ flash_attn=True, reset_method=memory_clear) eliminated the qwen35 CUDA race at L_pad=256 (0/200) and L_pad=1024 (0/30),\
    \ and held across 900 RAGTruth L_pad=1024 forwards (Exp9751-Exp9753) and 1,980 L_pad=256 forwards (Exp9758) with 0/3,100+\
    \ glitches.\nV825 evaluates unexposed HaluEval/general items (max 282 words, <=512 tokens) using BOTH conditional E(response|query)\
    \ and unconditional E(response_only) forwards at fixed L_pad=512. Before launching Shards A-C, Exp9761 qualifies this\
    \ exact flash_attn=True single_pass runtime at L_pad=512 (n_batch=512, n_ubatch=512, n_ctx=2048), proves zero cross-pass\
    \ state leakage between alternating conditional and unconditional forwards (dual_pass_isolation_ready_score=1), verifies\
    \ isolated CPU alignment, and records monotonic phase_timings_s plus per-task gpu_telemetry (with explicit status=unavailable\
    \ if monitoring is absent, per V824 operational retro).\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This\
    \ policy overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and\
    \ verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code that this\
    \ milestone creates or changes. Those checks include every existing test that imports a changed module. If there is nothing\
    \ to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards,\
    \ repository-wide suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact\
    \ field health_run is required: record what ran, and every failure and timeout. A health run result never changes a gate,\
    \ a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement.\
    \ It is never part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget\
    \ remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/runtime_determinism_9748.py,\
    \ runtime_determinism_worker_9748.py, and runtime_determinism_runner_9748.py (READ-ONLY — do NOT import or modify Exp9748\
    \ files in tests; copy/adapt cleanly into V825-owned modules)\n- results/experiment_9748_v824_runtime_determinism.json\
    \ (READ-ONLY exact qualified runtime config)\n- python/carnot/infra/gpu_lease.py (READ-ONLY exclusive GpuLease)\n- openspec/capabilities/research-reporting/spec.md\n\
    \nTASK:\n\nExp9761: Qualify frozen unsloth/Qwen3.8-27B-GGUF (Q4_K_M) flash_attn=True single_pass deterministic execution\
    \ at L_pad=512 on GPU1 under exclusive GpuLease, and verify bit-exact conditional-vs-unconditional dual-pass isolation\
    \ and isolated CPU alignment. Deliver results/experiment_9761_v825_pad512_runtime_determinism.json.\n1. Create ONLY new\
    \ V825-owned files (zero imports of V824 modules inside tests; use AST importer gate and local test fixtures):\n   - python/carnot/reporting/pad512_runtime_9761.py\n\
    \   - python/carnot/reporting/pad512_runtime_worker_9761.py\n   - python/carnot/reporting/pad512_runtime_runner_9761.py\n\
    \   - scripts/experiments/experiment_9761_v825_pad512_runtime_determinism.py\n   - tests/python/test_pad512_runtime_9761.py\n\
    2. Authenticate Exp9748 (sha256:3bff26ee4d84b3745d63b86417569cac3e0fe19b407e4828fe438d02413ab172) and retain its L_pad=256\
    \ and L_pad=1024 receipts. Pin exact GGUF, embedded tokenizer, and libggml-*.so hashes.\n3. Run live GPU1 (CUDA_VISIBLE_DEVICES=1,\
    \ GGML_CUDA_DISABLE_GRAPHS=1, CUBLAS_WORKSPACE_CONFIG=:4096:8, flash_attn=True, n_batch=512, n_ubatch=512, n_ctx=2048,\
    \ reset_method=memory_clear, pad_length=512, generated_tokens=0) qualification:\n   - (a) 200-repeat L_pad=512 stress\
    \ canary (majority-hash reference): require glitch_count == 0 (200/200 bit-exact SHA256).\n   - (b) 3-process bit-exact\
    \ cross-process parity on 6 pilot units at L_pad=512: require max_abs_logit_error == 0.0 across all 3 fresh processes.\n\
    \   - (c) Bit-exact pad-token invariance (pad_id_a != pad_id_b -> max_abs_logit_error == 0.0 on answer tokens) across\
    \ 6 pilot units.\n   - (d) Dual-pass conditional-vs-unconditional isolation: alternate conditional (query+response) and\
    \ unconditional (response_only) forwards in both orders (A->B vs B->A vs fresh process) across 6 pilot units; require\
    \ max_abs_logit_error == 0.0 (zero recurrent/KV state bleed across passes; dual_pass_isolation_ready_score=1).\n   - (e)\
    \ Isolated CPU alignment in a clean subprocess with CUDA_VISIBLE_DEVICES=\"\" (asserting backend_ptrs.size()==1 and zero\
    \ CUDA compute buffers) across all 6 pilot units at L_pad=512: enforce per-unit top1>=0.95, mean_abs_delta_nll<=0.05,\
    \ nll/entropy r>=0.99, per-unit marginal_energy/spill r>=0.95, and pooled marginal_energy/spill r>=0.985.\n   - (f) L_pad=512\
    \ VRAM envelope (oom_count == 0, peak_used_mb and minimum_free_mb recorded) and shard wall-time budget estimate for 300\
    \ dual-pass items (600 forwards per shard).\n4. Record explicit monotonic phase_timings_s (queue_s, model_load_s, inference_s,\
    \ validation_s, artifact_write_s), runner_identity, concurrent_model_count=1, and gpu_telemetry (measured via nvidia-smi\
    \ if available, else explicit status=\"unavailable\", never fabricated).\n5. CRITICAL VERDICT RULE: After running live\
    \ GPU forwards, NEVER emit a blocked_* honest_verdict (that trips SUBSTRATE_CLASS_MISMATCH). Emit complete_positive_v825_pad512_runtime\
    \ (verdict_class=positive) when both scores == 1, else complete_null_v825_pad512_runtime (verdict_class=null).\nMODEL_SPECS:\
    \ [unsloth/Qwen3.8-27B-GGUF Q4_K_M]. Requested inference_substrate_class: model_load_no_generation. generated_tokens=0.\n\
    \nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after\
    \ every call that can take minutes (model load, forward pass, benchmark, or subprocess), and inside any long loop with\
    \ a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over 200 lines in chunks of at most\
    \ 200 lines with a progress message between tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9761-* and SCENARIO-REPORT-9761-*.\n3. Implement the five V825-owned files in <=200-line chunks with\
    \ zero wall-clock test assertions and 100.0 percent owned statement coverage.\n4. Run live GPU1 qualification under exclusive\
    \ GpuLease, stopping measurement by 3300s if needed so validation and publication complete cleanly within 4800s.\n5. Run\
    \ gating checks (owned pytest + 100.0 percent coverage, AST zero pre-existing importers, ruff check/format, strict mypy,\
    \ spec coverage, cold replay), then a 300s non-blocking health_run.\n6. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py\
    \ --strict, publish atomically (<10 MB primary JSON via sidecars), and reconcile docs.\n\nREQUIRED ARTIFACT FIELDS:\n\
    - experiment_id (9761), milestone (2026.12.825), task_id (exp9761-pad512-runtime-determinism), run_date, duration_s, phase_timings_s,\
    \ runner_identity, concurrent_model_count (1), gpu_telemetry, task_classification (compute_bound), random_seed, reproducibility_checksum,\
    \ MODEL_SPECS, inference_substrate (live_gpu_qwen38_27b_pad512_determinism), inference_substrate_class (model_load_no_generation),\
    \ requested_inference_substrate_class (model_load_no_generation), generated_tokens (0), verifier_is_oracle (false).\n\
    - gate_policy: current_milestone_only_v1.\n- health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n\
    - honest_verdict: complete_positive_v825_pad512_runtime or complete_null_v825_pad512_runtime.\n- verdict_class: positive\
    \ | null | disqualified | blocked | partial.\n- pad512_runtime_ready_score: integer 0/1.\n- dual_pass_isolation_ready_score:\
    \ integer 0/1.\n- execution_mode (single_pass), qualified_runtime_config_pad512, stress_canary_rows, cross_process_rows,\
    \ pad_invariance_rows, dual_pass_isolation_rows, cpu_only_isolation_receipts, cpu_alignment_summary, vram_summary, shard_budget_summary,\
    \ rows, per_unit_rows, gate_check_summary, owned_statement_coverage, preconditions_checked, sample_size_budget, current_work_receipts.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9761_v825_pad512_runtime_determinism.py\
    \ --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9762-victris-dasc-efficiency-phase
  title: 'Exp9762: Advance Victris FR-11 continuous self-learning to v26 with Drift-Aware Spectral Conformal (DASC, 2606.15953),
    Simultaneous Coverage-Efficiency OCP (2607.26577), Long-Run Phase-Transition Guard (2611.21542), and 26-Gen Conformal
    Elo'
  phase: 1
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.825
  deliverable: results/experiment_9762_v825_victris_dasc_efficiency_phase.json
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nV824 (2026.12.824) completed all 13 tasks cleanly in 119.0 min\
    \ with zero adversarial flags (results/operational_retro_2026_12_824.json, sha256:44f7111dabe09c1e27dc8c5eb76a40f32800971093949e63efd66e0372dadd41):\n\
    - Exp9747 (sha256:b8bccf6be3a5556b3962c6acfb9669bd0ce7cb8c915ee9a94c10efcc1ee8c1d0, 772.0s): PASSED (contract_ready_score=1,\
    \ v823_lineage_retained_score=1, v822_lineage_retained_score=1, read-only historical_contract_inputs.py, 8/8 gating checks).\n\
    - Exp9748 (sha256:3bff26ee4d84b3745d63b86417569cac3e0fe19b407e4828fe438d02413ab172, 815.3s): PASSED (runtime_determinism_ready_score=1,\
    \ pad1024_ready_score=1, execution_mode=single_pass). GPU1 flash_attn=True with GGML_CUDA_DISABLE_GRAPHS=1 and CUBLAS_WORKSPACE_CONFIG=:4096:8\
    \ permanently eliminated the llama.cpp 0.3.33 qwen35 CUDA race (0/200 at L_pad=256, 0/30 at L_pad=1024, 0.0 3-process\
    \ parity, isolated CPU alignment N=449 r>=0.9980, and >3,100 consecutive glitch-free single-pass forwards across Exp9748,\
    \ Exp9751-Exp9753, and Exp9758).\n- Exp9749 (sha256:57564c67ed8037ffab7c2316db4fd06a7625bc43041c05db8387ea3b694fe724,\
    \ 209.4s): PASSED (victris_v25_ready_score=1, verdict_class=null offline, 25 generations).\n- Exp9750-Exp9754 (sha256:5b9a8c5319d5c38c70c1cce6e12dfd7ae1245e052f835bb158502d76465f55c0,\
    \ 564d50f8eb8fd41516c02535cb64841bac549b0588d8ea9955915ee6c057d592, 79ea190cad16a6ecb6977f69ed22b668d6198708f7b64620b053b8ed4d5f19b2,\
    \ 301e48b7926bcd5f447612b91563e75bab476877a27e3230e117772c6fde6dd0, 464b75c7742333a94811452410a9a90c803a2a5476f57557982a8a649cf83593):\
    \ ALL FIVE PASSED (300 unexposed RAGTruth test source_ids, 900 answers, max_abs_recompute_diff=0.0 on 90 raw logit tensors).\n\
    - Exp9755-Exp9757 (sha256:89c07cce2e399e42669f09492464fbe51336f28d6994147c40a55a7eda9755d8, 2ec5d528444d2458793bcbcb7f1150b6d808aa8d5492a9e8ffc25a8aca520c41,\
    \ 89e391681a0374b6f12be93aa37e9d1e1c9bcb9d9694ecc6e7188ce931f869ad): Static/online fits passed; one-shot TEST100 audit\
    \ returned honest null (independent_generalization_score=0, prospective_energy_increment_score=0, lowdim_learning_signal_score=0).\
    \ Forensic audit showed three causes: (1) Exp9126 global-mean raw_energy reduced to 3 non-constant scalars (no_adjacent_pair=0\
    \ constant; within-task mean_absolute_spill near chance 0.496-0.543 because global averaging washed out localized spans),\
    \ so raw_energy (0.7851/0.1806) tied probability_length (0.7901/0.1776); (2) Data2txt 82.1 percent vs QA 25.5 percent\
    \ and Summary 22.2 percent base-rate skew created Simpson's paradox (+10pp pooled vs within-task); and (3) IID STREAM150\
    \ had zero distribution shift from TRAIN150.\n- Exp9758 (sha256:ac48dd3cf64f9910e07ccc14b9137b15abc6d24a3e66a3040e2f9a6e2cdee281,\
    \ 1204.9s, zero flags): Achieved max_cross_process_prob_diff=0.0 across 3,960 rows (0/1980 glitches across 3 fresh processes,\
    \ warm_uncached 0.428s/call, cached_head_only 0.063ms/call), failing service_cost_ready_score=0 solely because flash_attn=True\
    \ GPU1 outputs were checked against V822 Exp9730/Exp9731 flash_attn=False GPU0 expected probabilities (183/1980 within\
    \ 1e-6).\n- Exp9759 (sha256:8653d18b2f2a2554e69c7990acadca2ab25c52cd19185bab6d113dc3c12ad9a1, 200.0s): PASSED (reconciliation_ready_score=1,\
    \ verdict_class=positive).\n\nV824 is preserved byte-for-byte in openspec/change-proposals/research-roadmap-v824-preserved-20261203.md\
    \ (sha256:a66e39a86c206232d39ad8516d632259a39e380f6f1434fc487cc56a852d1a65) and openspec/change-proposals/research-roadmap-v824-queue-preserved-20261203.yaml\
    \ (sha256:8bc49c4d831e77b2d09b5b162c9667d0aba8c12ecb44c694c2917834ec9e8122), alongside openspec/change-proposals/v824-contract-inputs.json\
    \ (sha256:3edc241dc4cfce83639d6350cd77bb7dcc45060450e899285c5d9e8ecfc4d328) and openspec/change-proposals/v824-capstone-inputs.json\
    \ (sha256:de3027abb531bdae48dea08f5ba765a4779326dbb6ce32fbb7c7b3af96427e2e).\n\nIn V824, Exp9749 (sha256:57564c67ed8037ffab7c2316db4fd06a7625bc43041c05db8387ea3b694fe724)\
    \ qualified Victris v25_exp9749 cleanly offline (victris_v25_ready_score=1, verdict_class=null, 25 generations v1_exp9258..v25_exp9749)\
    \ under the external 1000 ms reply budget gate only.\nV825 advances FR-11 continuous self-learning in Victris to v26_exp9762\
    \ using three verified 2026 online conformal findings added to research-references.md:\n1. Drift-Aware Spectral Conformal\
    \ Prediction for Non-Exchangeable Streaming Data (DASC, arXiv:2606.15953, Opoku, Banahene et al., Jun/Nov 2026): weights\
    \ calibration residuals by local spectral similarity to the active window and dynamically updates target miscoverage via\
    \ a transport drift score with per-step spectral Lipschitz coverage bounds.\n2. Simultaneous Coverage and Efficiency Guarantee\
    \ in Online Conformal Prediction (arXiv:2607.26577, Jul 2026): eliminates signed-error ACI cancellation by jointly bounding\
    \ absolute non-cancelling coverage violations and prediction-set efficiency.\n3. The Cost of Enforcing Long-Run Coverage:\
    \ A Phase Transition in Online Conformal Prediction (arXiv:2611.21542, Gui, Barber & Ma, Nov 2026): enforces the beta\
    \ <= 1/2 step-size phase-transition regime so long-run coverage protection does not trigger oscillatory instability on\
    \ stationary segments.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting\
    \ instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score\
    \ and every other *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks\
    \ include every existing test that imports a changed module. If there is nothing to check, or a check did not run, the\
    \ gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository\
    \ health run. Run it after the gating checks, with a time limit. The artifact field health_run is required: record what\
    \ ran, and every failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock\
    \ timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass or fail, and\
    \ new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts\
    \ and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in\
    \ every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/victris/counterfactual_nonmono_bandits_9749.py\
    \ (READ-ONLY reference for v25_exp9749 structure — do NOT modify any older Victris files!)\n- results/experiment_9749_v824_victris_counterfactual_nonmono_bandits.json\n\
    - openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9762: Advance Victris continuous self-learning (FR-11)\
    \ from v25_exp9749 to v26_exp9762 without modifying any pre-existing Victris module. Deliver results/experiment_9762_v825_victris_dasc_efficiency_phase.json.\n\
    1. Create ONLY new V825-owned files (define local fixtures in tests; zero imports of older Victris test files):\n   -\
    \ python/carnot/victris/dasc_efficiency_phase_9762.py\n   - scripts/experiments/experiment_9762_v825_victris_dasc_efficiency_phase.py\n\
    \   - tests/python/test_victris_dasc_efficiency_phase_9762.py\n2. Implement three mathematically grounded, deterministic\
    \ online conformal controllers in dasc_efficiency_phase_9762.py:\n   - (a) DASC spectral-similarity residual weighting\
    \ and transport-drift miscoverage controller (arXiv:2606.15953) tested across stationary, abrupt-shift, and recurring-regime\
    \ streams;\n   - (b) Simultaneous non-cancelling absolute-coverage and set-efficiency online controller (arXiv:2607.26577)\
    \ comparing signed vs absolute miscoverage tracking and set-size efficiency;\n   - (c) Long-run coverage phase-transition\
    \ step-size guard (arXiv:2611.21542) comparing stable beta <= 0.5 schedules against unstable beta > 0.5 schedules and\
    \ verifying bounded oscillation on stationary runs while preserving drift recovery;\n   - (d) 26-generation archive continuity\
    \ (v1_exp9258..v26_exp9762) with Conformal Elo synthetic ladder and strict external 1000 ms reply budget verification\
    \ (no sub-1000ms internal wall-clock assertions in unit tests!).\n3. Detect local arena-sim wheel honestly: if absent,\
    \ emit honest offline qualification (honest_verdict=complete_null_victris_v26_dasc_efficiency_phase, verdict_class=null,\
    \ arena_sim_installed=false, heldout_matches_played=0, arena_strength_established=false, victris_v26_ready_score=1). If\
    \ authenticated wheel is present, run held-out matches within the 1000 ms reply budget.\n4. Record explicit monotonic\
    \ phase_timings_s and runner_identity.\nMODEL_SPECS: []. Requested inference_substrate_class: no_model_load. generated_tokens=0.\n\
    \nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after\
    \ every call that can take minutes (model load, forward pass, benchmark, or subprocess), and inside any long loop with\
    \ a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over 200 lines in chunks of at most\
    \ 200 lines with a progress message between tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-VICTRIS-9762-* and SCENARIO-VICTRIS-9762-*.\n3. Implement dasc_efficiency_phase_9762.py, experiment_9762_v825_victris_dasc_efficiency_phase.py,\
    \ and test_victris_dasc_efficiency_phase_9762.py in <=200-line chunks with zero internal wall-clock test assertions (except\
    \ the external 1000 ms Victris reply budget).\n4. Run all gating checks (owned pytest with 100.0 percent statement coverage,\
    \ AST zero pre-existing importers, ruff check/format, strict mypy, spec coverage, cold replay), then a 180s non-blocking\
    \ health_run.\n5. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict, publish atomically\
    \ (<10 MB primary JSON), and reconcile docs.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9762), milestone (2026.12.825),\
    \ task_id (exp9762-victris-dasc-efficiency-phase), run_date, duration_s, phase_timings_s, runner_identity, task_classification\
    \ (synthesis_only), random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_victris_v26_offline),\
    \ inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_null_victris_v26_dasc_efficiency_phase\
    \ or complete_positive_victris_v26_dasc_efficiency_phase or complete_disqualified_victris_v26_dasc_efficiency_phase.\n\
    - verdict_class: null | positive | disqualified | blocked | partial.\n- victris_v26_ready_score: integer 0/1.\n- archive_versions\
    \ (26 entries v1_exp9258..v26_exp9762), arena_sim_installed, heldout_matches_played, arena_strength_established, within_1000ms_budget,\
    \ max_tick_ms, dasc_rows, efficiency_rows, phase_transition_rows, rows, per_unit_rows, gate_check_summary, owned_statement_coverage,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_9762_v825_victris_dasc_efficiency_phase.py --date {date}\nDo NOT\
    \ push. Do NOT modify scripts/research_conductor.py."
- id: exp9763-halueval-general-cohort-authority
  title: 'Exp9763: Seal 900 completely unexposed, ID-disjoint and 12-word-prose-disjoint human-labeled HaluEval/general queries
    (<=512 Qwen3.8-27B tokens, TRAIN450/CAL150/TEST300, 3 balanced 300-item shards) with pre-registered localized_contrastive_energy
    primary hypothesis'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.825
  deliverable: results/experiment_9763_v825_halueval_general_cohort_authority.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: opus
  agent_type: claude
  gated_on:
  - upstream: exp9760-contract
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nV824 (2026.12.824) completed all 13 tasks cleanly in 119.0 min\
    \ with zero adversarial flags (results/operational_retro_2026_12_824.json, sha256:44f7111dabe09c1e27dc8c5eb76a40f32800971093949e63efd66e0372dadd41):\n\
    - Exp9747 (sha256:b8bccf6be3a5556b3962c6acfb9669bd0ce7cb8c915ee9a94c10efcc1ee8c1d0, 772.0s): PASSED (contract_ready_score=1,\
    \ v823_lineage_retained_score=1, v822_lineage_retained_score=1, read-only historical_contract_inputs.py, 8/8 gating checks).\n\
    - Exp9748 (sha256:3bff26ee4d84b3745d63b86417569cac3e0fe19b407e4828fe438d02413ab172, 815.3s): PASSED (runtime_determinism_ready_score=1,\
    \ pad1024_ready_score=1, execution_mode=single_pass). GPU1 flash_attn=True with GGML_CUDA_DISABLE_GRAPHS=1 and CUBLAS_WORKSPACE_CONFIG=:4096:8\
    \ permanently eliminated the llama.cpp 0.3.33 qwen35 CUDA race (0/200 at L_pad=256, 0/30 at L_pad=1024, 0.0 3-process\
    \ parity, isolated CPU alignment N=449 r>=0.9980, and >3,100 consecutive glitch-free single-pass forwards across Exp9748,\
    \ Exp9751-Exp9753, and Exp9758).\n- Exp9749 (sha256:57564c67ed8037ffab7c2316db4fd06a7625bc43041c05db8387ea3b694fe724,\
    \ 209.4s): PASSED (victris_v25_ready_score=1, verdict_class=null offline, 25 generations).\n- Exp9750-Exp9754 (sha256:5b9a8c5319d5c38c70c1cce6e12dfd7ae1245e052f835bb158502d76465f55c0,\
    \ 564d50f8eb8fd41516c02535cb64841bac549b0588d8ea9955915ee6c057d592, 79ea190cad16a6ecb6977f69ed22b668d6198708f7b64620b053b8ed4d5f19b2,\
    \ 301e48b7926bcd5f447612b91563e75bab476877a27e3230e117772c6fde6dd0, 464b75c7742333a94811452410a9a90c803a2a5476f57557982a8a649cf83593):\
    \ ALL FIVE PASSED (300 unexposed RAGTruth test source_ids, 900 answers, max_abs_recompute_diff=0.0 on 90 raw logit tensors).\n\
    - Exp9755-Exp9757 (sha256:89c07cce2e399e42669f09492464fbe51336f28d6994147c40a55a7eda9755d8, 2ec5d528444d2458793bcbcb7f1150b6d808aa8d5492a9e8ffc25a8aca520c41,\
    \ 89e391681a0374b6f12be93aa37e9d1e1c9bcb9d9694ecc6e7188ce931f869ad): Static/online fits passed; one-shot TEST100 audit\
    \ returned honest null (independent_generalization_score=0, prospective_energy_increment_score=0, lowdim_learning_signal_score=0).\
    \ Forensic audit showed three causes: (1) Exp9126 global-mean raw_energy reduced to 3 non-constant scalars (no_adjacent_pair=0\
    \ constant; within-task mean_absolute_spill near chance 0.496-0.543 because global averaging washed out localized spans),\
    \ so raw_energy (0.7851/0.1806) tied probability_length (0.7901/0.1776); (2) Data2txt 82.1 percent vs QA 25.5 percent\
    \ and Summary 22.2 percent base-rate skew created Simpson's paradox (+10pp pooled vs within-task); and (3) IID STREAM150\
    \ had zero distribution shift from TRAIN150.\n- Exp9758 (sha256:ac48dd3cf64f9910e07ccc14b9137b15abc6d24a3e66a3040e2f9a6e2cdee281,\
    \ 1204.9s, zero flags): Achieved max_cross_process_prob_diff=0.0 across 3,960 rows (0/1980 glitches across 3 fresh processes,\
    \ warm_uncached 0.428s/call, cached_head_only 0.063ms/call), failing service_cost_ready_score=0 solely because flash_attn=True\
    \ GPU1 outputs were checked against V822 Exp9730/Exp9731 flash_attn=False GPU0 expected probabilities (183/1980 within\
    \ 1e-6).\n- Exp9759 (sha256:8653d18b2f2a2554e69c7990acadca2ab25c52cd19185bab6d113dc3c12ad9a1, 200.0s): PASSED (reconciliation_ready_score=1,\
    \ verdict_class=positive).\n\nV824 is preserved byte-for-byte in openspec/change-proposals/research-roadmap-v824-preserved-20261203.md\
    \ (sha256:a66e39a86c206232d39ad8516d632259a39e380f6f1434fc487cc56a852d1a65) and openspec/change-proposals/research-roadmap-v824-queue-preserved-20261203.yaml\
    \ (sha256:8bc49c4d831e77b2d09b5b162c9667d0aba8c12ecb44c694c2917834ec9e8122), alongside openspec/change-proposals/v824-contract-inputs.json\
    \ (sha256:3edc241dc4cfce83639d6350cd77bb7dcc45060450e899285c5d9e8ecfc4d328) and openspec/change-proposals/v824-capstone-inputs.json\
    \ (sha256:de3027abb531bdae48dea08f5ba765a4779326dbb6ce32fbb7c7b3af96427e2e).\n\nV824's Exp9757 audited 300 RAGTruth answers\
    \ (100 qids across QA, Data2txt, Summary), exposing two structural confounds: (1) multi-task base-rate skew (Data2txt\
    \ 82.1 percent vs QA 25.5 percent and Summary 22.2 percent), and (2) global-mean scalar features washing out localized\
    \ spans.\nDirect disk inspection verified a completely unexposed, single-domain, human-annotated corpus already cached\
    \ locally:\n- Path: /home/ianblenke/.cache/huggingface/hub/datasets--pminervini--HaluEval/snapshots/12a856119f03975a94509091e8cada3e6be6ead7/general/data-00000-of-00001.parquet\n\
    - SHA256: d3ea13db77f51eaab6ad107911d1b1044b9001606bc9e113f91d509745cc5540\n- Verified size: 4,507 unique human-annotated\
    \ open-ended user queries + ChatGPT responses (4,505 non-trivial >=10 chars each, 813 human-labeled hallucinations = 18.0\
    \ percent, zero mentions in scripts/, python/, or openspec/, zero overlap with data/eval_manifests/halueval_20260522.jsonl\
    \ which came from HaluEval:qa only, max 282 words / 1,665 chars, fitting cleanly inside L_pad=512).\nSealing 900 independent\
    \ queries (TRAIN450 / CAL150 / TEST300) strictly BEFORE label inspection triples independent test power (N_eff=300 independent\
    \ queries vs V824's 100 correlated qids) with zero multi-task prevalence skew.\n\nVALIDATION GATE POLICY (operator decision\
    \ 2026-11-30). This policy overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n\
    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code\
    \ that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there\
    \ is nothing to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical\
    \ shards, repository-wide suites) are a repository health run. Run it after the gating checks, with a time limit. The\
    \ artifact field health_run is required: record what ran, and every failure and timeout. A health run result never changes\
    \ a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement.\
    \ It is never part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget\
    \ remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/ragtruth_cohort_9750.py\
    \ (READ-ONLY design reference for blind role sealing, prose-body 12-word shingle exclusion, CPU vocab_only=True Qwen3.8-27B\
    \ tokenization, and evaluator-only label vault — do NOT import V824 modules in tests!)\n- results/experiment_9750_v824_ragtruth_cohort_authority.json\
    \ (READ-ONLY reference)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9763: Build and seal the unexposed\
    \ single-domain human-labeled HaluEval/general 900-item cohort authority with blind role sealing strictly before label\
    \ access, exact Qwen3.8-27B CPU vocab_only=True tokenization (<=512 tokens), and pre-registered localized_contrastive_energy\
    \ primary hypothesis. Deliver results/experiment_9763_v825_halueval_general_cohort_authority.json.\n1. Create ONLY new\
    \ V825-owned files (local fixtures in tests; AST importer gate):\n   - python/carnot/reporting/halueval_general_cohort_9763.py\n\
    \   - scripts/experiments/experiment_9763_v825_halueval_general_cohort_authority.py\n   - tests/python/test_halueval_general_cohort_9763.py\n\
    2. Authenticate the pinned HaluEval/general parquet file (sha256:d3ea13db77f51eaab6ad107911d1b1044b9001606bc9e113f91d509745cc5540).\n\
    3. Build a comprehensive historical exposure inventory across all prior exposed corpus/manifest files (including V824's\
    \ 300 RAGTruth items and data/eval_manifests/halueval_20260522.jsonl) and exclude any HaluEval/general item sharing an\
    \ ID or any normalized 12-word prose shingle with any exposed file.\n4. Load unsloth/Qwen3.8-27B-GGUF on CPU with vocab_only=True\
    \ (generated_tokens=0, model_load_no_generation) and tokenize BOTH:\n   - conditional input: deterministic prompt template\
    \ formatting user_query + chatgpt_response (recording exact answer_start_token_idx and total_tokens_cond), and\n   - unconditional\
    \ input: deterministic response-only template formatting chatgpt_response alone (recording exact answer_start_token_idx_uncond\
    \ and total_tokens_uncond).\n   Filter to non-trivial items (>=10 chars query, >=10 chars response, answer_tokens >= 4,\
    \ total_tokens_cond <= 512, total_tokens_uncond <= 512).\n5. BLIND ROLE SEALING STRICTLY BEFORE LABEL INSPECTION:\n  \
    \ - Deterministically rank all clean eligible items by SHA256(seed || item_id) WITHOUT reading the hallucination column,\
    \ select the first 900 independent queries, and seal them into:\n     * static_role: TRAIN450 (items 0:450), CAL150 (450:600),\
    \ TEST300 (600:900);\n     * online_role: STREAM450 (ordered into 15 blocks of 30 items for delayed online self-learning\
    \ with cross-domain V824 RAGTruth prior + length-ordered regime shift), CAL150 (450:600), TEST300 (600:900);\n     * 3\
    \ balanced collection shards: shard_a (items 0:300), shard_b (300:600), shard_c (600:900).\n   - Write public_roster,\
    \ shard_a/b/c rosters (ZERO label fields!), and public_seal_reference FIRST; only THEN write the separate hashed evaluator_label_reference\
    \ (hallucination binary label int(h==\"yes\") + span count metadata) linking back to public_seal_reference.sha256, proving\
    \ roles_sealed_before_label_access=true.\n6. Pre-register the V825 scientific protocol inside preregistered_protocol:\n\
    \   - Exact 16-feature localized_contrastive_energy feature vector (zero softmax probability features: log1p_answer_length,\
    \ mean/p90/p95/max/std/contrast(p95-median) of conditional marginal_energy M_t=-LSE(z_t), mean_abs/p95_abs/max_pos/signed_mean\
    \ of conditional spill D_t, mean/p95 of conditional token_energy -z_t[a_t], and context-contrastive energy drops mean_delta_M_ctx,\
    \ p95_delta_M_ctx, mean_delta_E_tok_ctx comparing conditional minus unconditional forwards);\n   - Fair matched probability_length_rich\
    \ control (log1p_answer_length, mean/p90/p95/max/std of conditional nll, mean/p90/p95/max/std of conditional entropy,\
    \ and conditional-minus-unconditional PMI mean_delta_nll_ctx, p95_delta_nll_ctx, mean_delta_ent_ctx);\n   - Exact paired\
    \ TEST300 bootstrap bounds (10,000 independent-query draws, two-sided 95 percent CI, tail=0.025) required for prospective_energy_increment_score=1\
    \ and independent_generalization_score=1.\n7. Record monotonic phase_timings_s and runner_identity. Emit complete_positive_v825_halueval_cohort\
    \ (cohort_authority_ready_score=1, verdict_class=positive) iff all 900 items seal cleanly with 0 overlap.\nMODEL_SPECS:\
    \ [unsloth/Qwen3.8-27B-GGUF Q4_K_M]. Requested inference_substrate_class: model_load_no_generation. generated_tokens=0.\n\
    \nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after\
    \ every call that can take minutes (model load, forward pass, benchmark, or subprocess), and inside any long loop with\
    \ a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over 200 lines in chunks of at most\
    \ 200 lines with a progress message between tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9763-* and SCENARIO-REPORT-9763-*.\n3. Implement the three V825-owned files in <=200-line chunks with\
    \ zero wall-clock test assertions and 100.0 percent owned statement coverage.\n4. Run the cohort authority sealing script\
    \ on CPU (vocab_only=True), verify zero label fields in public/shard rosters, verify 0 ID and 0 12-word prose overlap,\
    \ and verify all 900 items have total_tokens_cond <= 512 and total_tokens_uncond <= 512.\n5. Run gating checks (owned\
    \ pytest + 100.0 percent coverage, AST zero pre-existing importers, ruff check/format, strict mypy, spec coverage, cold\
    \ replay), then a 300s non-blocking health_run.\n6. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py\
    \ --strict, publish atomically (<10 MB primary JSON), and reconcile docs.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id\
    \ (9763), milestone (2026.12.825), task_id (exp9763-halueval-general-cohort-authority), run_date, duration_s, phase_timings_s,\
    \ runner_identity, task_classification (synthesis_only), random_seed, reproducibility_checksum, MODEL_SPECS, inference_substrate\
    \ (cpu_qwen38_27b_vocab_only_cohort_authority), inference_substrate_class (model_load_no_generation), requested_inference_substrate_class\
    \ (model_load_no_generation), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v825_halueval_cohort\
    \ or complete_null_v825_halueval_cohort.\n- verdict_class: positive | null | disqualified | blocked | partial.\n- cohort_authority_ready_score:\
    \ integer 0/1.\n- independent_cohort_verified (true), roles_sealed_before_label_access (true), question_count (900), response_count\
    \ (900), max_total_tokens (<=512), source_id_overlap_count (0), prose_shingle_overlap_count (0), preregistered_protocol,\
    \ public_roster_reference, shard_a_roster_reference, shard_b_roster_reference, shard_c_roster_reference, seal_reference,\
    \ evaluator_label_reference, rows, per_unit_rows, gate_check_summary, owned_statement_coverage, preconditions_checked,\
    \ sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u\
    \ scripts/experiments/experiment_9763_v825_halueval_general_cohort_authority.py --date {date}\nDo NOT push. Do NOT modify\
    \ scripts/research_conductor.py."
- id: exp9764-halueval-logits-a
  title: 'Exp9764: Collect deterministic dual-pass (conditional + unconditional) L_pad=512 frozen Qwen3.8-27B logits and localized
    contrastive energy features for unexposed HaluEval/general Shard A (items 0:300)'
  phase: 2
  track: inference
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.825
  deliverable: results/experiment_9764_v825_halueval_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9761-pad512-runtime-determinism
    artifact_field: pad512_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9761-pad512-runtime-determinism
    artifact_field: dual_pass_isolation_ready_score
    op: ==
    value: 1
  - upstream: exp9763-halueval-general-cohort-authority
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nV824 (2026.12.824) completed all 13 tasks cleanly in 119.0 min\
    \ with zero adversarial flags (results/operational_retro_2026_12_824.json, sha256:44f7111dabe09c1e27dc8c5eb76a40f32800971093949e63efd66e0372dadd41):\n\
    - Exp9747 (sha256:b8bccf6be3a5556b3962c6acfb9669bd0ce7cb8c915ee9a94c10efcc1ee8c1d0, 772.0s): PASSED (contract_ready_score=1,\
    \ v823_lineage_retained_score=1, v822_lineage_retained_score=1, read-only historical_contract_inputs.py, 8/8 gating checks).\n\
    - Exp9748 (sha256:3bff26ee4d84b3745d63b86417569cac3e0fe19b407e4828fe438d02413ab172, 815.3s): PASSED (runtime_determinism_ready_score=1,\
    \ pad1024_ready_score=1, execution_mode=single_pass). GPU1 flash_attn=True with GGML_CUDA_DISABLE_GRAPHS=1 and CUBLAS_WORKSPACE_CONFIG=:4096:8\
    \ permanently eliminated the llama.cpp 0.3.33 qwen35 CUDA race (0/200 at L_pad=256, 0/30 at L_pad=1024, 0.0 3-process\
    \ parity, isolated CPU alignment N=449 r>=0.9980, and >3,100 consecutive glitch-free single-pass forwards across Exp9748,\
    \ Exp9751-Exp9753, and Exp9758).\n- Exp9749 (sha256:57564c67ed8037ffab7c2316db4fd06a7625bc43041c05db8387ea3b694fe724,\
    \ 209.4s): PASSED (victris_v25_ready_score=1, verdict_class=null offline, 25 generations).\n- Exp9750-Exp9754 (sha256:5b9a8c5319d5c38c70c1cce6e12dfd7ae1245e052f835bb158502d76465f55c0,\
    \ 564d50f8eb8fd41516c02535cb64841bac549b0588d8ea9955915ee6c057d592, 79ea190cad16a6ecb6977f69ed22b668d6198708f7b64620b053b8ed4d5f19b2,\
    \ 301e48b7926bcd5f447612b91563e75bab476877a27e3230e117772c6fde6dd0, 464b75c7742333a94811452410a9a90c803a2a5476f57557982a8a649cf83593):\
    \ ALL FIVE PASSED (300 unexposed RAGTruth test source_ids, 900 answers, max_abs_recompute_diff=0.0 on 90 raw logit tensors).\n\
    - Exp9755-Exp9757 (sha256:89c07cce2e399e42669f09492464fbe51336f28d6994147c40a55a7eda9755d8, 2ec5d528444d2458793bcbcb7f1150b6d808aa8d5492a9e8ffc25a8aca520c41,\
    \ 89e391681a0374b6f12be93aa37e9d1e1c9bcb9d9694ecc6e7188ce931f869ad): Static/online fits passed; one-shot TEST100 audit\
    \ returned honest null (independent_generalization_score=0, prospective_energy_increment_score=0, lowdim_learning_signal_score=0).\
    \ Forensic audit showed three causes: (1) Exp9126 global-mean raw_energy reduced to 3 non-constant scalars (no_adjacent_pair=0\
    \ constant; within-task mean_absolute_spill near chance 0.496-0.543 because global averaging washed out localized spans),\
    \ so raw_energy (0.7851/0.1806) tied probability_length (0.7901/0.1776); (2) Data2txt 82.1 percent vs QA 25.5 percent\
    \ and Summary 22.2 percent base-rate skew created Simpson's paradox (+10pp pooled vs within-task); and (3) IID STREAM150\
    \ had zero distribution shift from TRAIN150.\n- Exp9758 (sha256:ac48dd3cf64f9910e07ccc14b9137b15abc6d24a3e66a3040e2f9a6e2cdee281,\
    \ 1204.9s, zero flags): Achieved max_cross_process_prob_diff=0.0 across 3,960 rows (0/1980 glitches across 3 fresh processes,\
    \ warm_uncached 0.428s/call, cached_head_only 0.063ms/call), failing service_cost_ready_score=0 solely because flash_attn=True\
    \ GPU1 outputs were checked against V822 Exp9730/Exp9731 flash_attn=False GPU0 expected probabilities (183/1980 within\
    \ 1e-6).\n- Exp9759 (sha256:8653d18b2f2a2554e69c7990acadca2ab25c52cd19185bab6d113dc3c12ad9a1, 200.0s): PASSED (reconciliation_ready_score=1,\
    \ verdict_class=positive).\n\nV824 is preserved byte-for-byte in openspec/change-proposals/research-roadmap-v824-preserved-20261203.md\
    \ (sha256:a66e39a86c206232d39ad8516d632259a39e380f6f1434fc487cc56a852d1a65) and openspec/change-proposals/research-roadmap-v824-queue-preserved-20261203.yaml\
    \ (sha256:8bc49c4d831e77b2d09b5b162c9667d0aba8c12ecb44c694c2917834ec9e8122), alongside openspec/change-proposals/v824-contract-inputs.json\
    \ (sha256:3edc241dc4cfce83639d6350cd77bb7dcc45060450e899285c5d9e8ecfc4d328) and openspec/change-proposals/v824-capstone-inputs.json\
    \ (sha256:de3027abb531bdae48dea08f5ba765a4779326dbb6ce32fbb7c7b3af96427e2e).\n\nExp9761 qualified GPU1 flash_attn=True\
    \ single_pass L_pad=512 deterministic execution and bit-exact dual-pass isolation (0.0 error). Exp9763 sealed 900 unexposed\
    \ human-labeled HaluEval/general items (<=512 tokens) into three balanced 300-item shards without opening labels.\nExp9764\
    \ collects Shard A (items 0:300, 300 items x 2 passes = 600 live L_pad=512 GPU1 forwards, ~9-10 min total) strictly without\
    \ accessing evaluator labels, computing exact per-token localized energy + context-contrastive energy + matched probability-length\
    \ + legacy Exp9126 features and archiving 30 designated raw answer logit pairs (conditional + unconditional) for independent\
    \ cold recompute in Exp9767.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting\
    \ instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score\
    \ and every other *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks\
    \ include every existing test that imports a changed module. If there is nothing to check, or a check did not run, the\
    \ gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository\
    \ health run. Run it after the gating checks, with a time limit. The artifact field health_run is required: record what\
    \ ran, and every failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock\
    \ timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass or fail, and\
    \ new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts\
    \ and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in\
    \ every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- results/experiment_9761_v825_pad512_runtime_determinism.json\
    \ (READ-ONLY exact qualified_runtime_config_pad512)\n- results/experiment_9763_v825_halueval_general_cohort_authority.json\
    \ (READ-ONLY shard_a_roster_reference and preregistered_protocol — NEVER open evaluator_label_reference!)\n- python/carnot/infra/gpu_lease.py\
    \ (READ-ONLY exclusive GpuLease)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9764: Collect deterministic\
    \ dual-pass (conditional query+response and unconditional response-only) frozen unsloth/Qwen3.8-27B-GGUF logits at L_pad=512\
    \ for Shard A (items 0:300) using Exp9761's verified runtime config. Deliver results/experiment_9764_v825_halueval_logits_a.json.\n\
    1. Create ONLY new V825-owned files (do NOT import other shards or V824 modules in tests; use local test fixtures and\
    \ AST importer gate):\n   - python/carnot/reporting/halueval_logits_a_9764.py\n   - scripts/experiments/experiment_9764_v825_halueval_logits_a.py\n\
    \   - tests/python/test_halueval_logits_a_9764.py\n2. Authenticate Exp9761 and Exp9763 artifacts and load ONLY shard_a_roster_reference\
    \ (assert zero label keys present; record label_access_count=0).\n3. Under exclusive GpuLease on Exp9761's qualified GPU1\
    \ flash_attn=True single_pass L_pad=512 config (generated_tokens=0), process all 300 items in shard_a with per-item durable\
    \ checkpoints:\n   - Run conditional forward (prompt + response padded to L_pad=512) and unconditional forward (response-only\
    \ padded to L_pad=512) with memory_clear before every forward.\n   - Extract exact per-token vectors on answer positions:\
    \ nll_t, entropy_t, marginal_energy_t = -LSE(z_t), spill_t = -z_t[a_t] + LSE(z_(t+1)), token_energy_t = -z_t[a_t], for\
    \ both conditional and unconditional passes, plus token-aligned context contrasts delta_M_t = M_cond_t - M_uncond_t, delta_D_t\
    \ = D_cond_t - D_uncond_t, delta_E_tok_t = E_tok_cond_t - E_tok_uncond_t, delta_nll_t = nll_cond_t - nll_uncond_t, delta_ent_t\
    \ = ent_cond_t - ent_uncond_t.\n   - Compute and store per-item feature dicts matching Exp9763's preregistered_protocol\
    \ (16-feature localized_contrastive_energy, matched 14-feature probability_length_rich, combined_rich, and legacy 7-feature\
    \ Exp9126 vector), plus SHA256 of both raw logit tensors.\n   - Archive 30 designated raw answer logit pairs (every 10th\
    \ item: indices 0, 10, ..., 290, saved as float32 .npy with SHA256) for Exp9767 independent cold recompute.\n   - Run\
    \ a 5-item end-of-shard determinism spot-check (re-evaluating 5 items both conditionally and unconditionally and verifying\
    \ max_abs_logit_error == 0.0).\n4. Record explicit monotonic phase_timings_s (queue_s, model_load_s, inference_s, spot_check_s,\
    \ validation_s, artifact_write_s), runner_identity, concurrent_model_count=1, and gpu_telemetry (explicit status=\"unavailable\"\
    \ if monitor absent).\n5. CRITICAL VERDICT RULE: After running live GPU forwards, NEVER emit blocked_*. Emit complete_positive_v825_halueval_logits_a\
    \ (verdict_class=positive, logits_a_ready_score=1) iff all 300 items, 30 raw archives, and 5/5 spot-checks pass bit-exact;\
    \ else complete_null_v825_halueval_logits_a (verdict_class=null, logits_a_ready_score=0).\nMODEL_SPECS: [unsloth/Qwen3.8-27B-GGUF\
    \ Q4_K_M]. Requested inference_substrate_class: model_load_no_generation. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1.\
    \ Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after every call that can\
    \ take minutes (model load, forward pass, benchmark, or subprocess), and inside any long loop with a 60-second heartbeat\
    \ so every silence gap stays below 600 seconds. Write any file over 200 lines in chunks of at most 200 lines with a progress\
    \ message between tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9764-* and SCENARIO-REPORT-9764-*.\n3. Implement the three V825-owned files in <=200-line chunks with\
    \ zero wall-clock test assertions and 100.0 percent owned statement coverage.\n4. Run Shard A collection on GPU1 under\
    \ exclusive GpuLease, emitting a flushed progress line every 10 items (and every <=60s), stopping measurement by 3300s\
    \ if needed.\n5. Run gating checks (owned pytest + 100.0 percent coverage, AST zero pre-existing importers, ruff check/format,\
    \ strict mypy, spec coverage, cold replay), then a 300s non-blocking health_run.\n6. Offload per-item feature table to\
    \ a hashed sidecar so primary JSON stays <10 MB. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py\
    \ --strict, publish atomically, and reconcile docs.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9764), milestone (2026.12.825),\
    \ task_id (exp9764-halueval-logits-a), run_date, duration_s, phase_timings_s, runner_identity, concurrent_model_count\
    \ (1), gpu_telemetry, task_classification (compute_bound), random_seed, reproducibility_checksum, MODEL_SPECS, inference_substrate\
    \ (live_gpu_qwen38_27b_halueval_shard_a), inference_substrate_class (model_load_no_generation), requested_inference_substrate_class\
    \ (model_load_no_generation), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v825_halueval_logits_a\
    \ or complete_null_v825_halueval_logits_a.\n- verdict_class: positive | null | disqualified | blocked | partial.\n- logits_a_ready_score:\
    \ integer 0/1.\n- execution_mode (single_pass), response_count (300), dual_pass_forward_count (600), label_access_count\
    \ (0), designated_raw_archive_count (30), spot_check_max_abs_diff (0.0), shard_features_reference, raw_archive_manifest_reference,\
    \ rows, per_unit_rows, gate_check_summary, owned_statement_coverage, preconditions_checked, sample_size_budget, current_work_receipts.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9764_v825_halueval_logits_a.py\
    \ --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9765-halueval-logits-b
  title: 'Exp9765: Collect deterministic dual-pass (conditional + unconditional) L_pad=512 frozen Qwen3.8-27B logits and localized
    contrastive energy features for unexposed HaluEval/general Shard B (items 300:600)'
  phase: 2
  track: inference
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.825
  deliverable: results/experiment_9765_v825_halueval_logits_b.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9761-pad512-runtime-determinism
    artifact_field: pad512_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9761-pad512-runtime-determinism
    artifact_field: dual_pass_isolation_ready_score
    op: ==
    value: 1
  - upstream: exp9763-halueval-general-cohort-authority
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nV824 (2026.12.824) completed all 13 tasks cleanly in 119.0 min\
    \ with zero adversarial flags (results/operational_retro_2026_12_824.json, sha256:44f7111dabe09c1e27dc8c5eb76a40f32800971093949e63efd66e0372dadd41):\n\
    - Exp9747 (sha256:b8bccf6be3a5556b3962c6acfb9669bd0ce7cb8c915ee9a94c10efcc1ee8c1d0, 772.0s): PASSED (contract_ready_score=1,\
    \ v823_lineage_retained_score=1, v822_lineage_retained_score=1, read-only historical_contract_inputs.py, 8/8 gating checks).\n\
    - Exp9748 (sha256:3bff26ee4d84b3745d63b86417569cac3e0fe19b407e4828fe438d02413ab172, 815.3s): PASSED (runtime_determinism_ready_score=1,\
    \ pad1024_ready_score=1, execution_mode=single_pass). GPU1 flash_attn=True with GGML_CUDA_DISABLE_GRAPHS=1 and CUBLAS_WORKSPACE_CONFIG=:4096:8\
    \ permanently eliminated the llama.cpp 0.3.33 qwen35 CUDA race (0/200 at L_pad=256, 0/30 at L_pad=1024, 0.0 3-process\
    \ parity, isolated CPU alignment N=449 r>=0.9980, and >3,100 consecutive glitch-free single-pass forwards across Exp9748,\
    \ Exp9751-Exp9753, and Exp9758).\n- Exp9749 (sha256:57564c67ed8037ffab7c2316db4fd06a7625bc43041c05db8387ea3b694fe724,\
    \ 209.4s): PASSED (victris_v25_ready_score=1, verdict_class=null offline, 25 generations).\n- Exp9750-Exp9754 (sha256:5b9a8c5319d5c38c70c1cce6e12dfd7ae1245e052f835bb158502d76465f55c0,\
    \ 564d50f8eb8fd41516c02535cb64841bac549b0588d8ea9955915ee6c057d592, 79ea190cad16a6ecb6977f69ed22b668d6198708f7b64620b053b8ed4d5f19b2,\
    \ 301e48b7926bcd5f447612b91563e75bab476877a27e3230e117772c6fde6dd0, 464b75c7742333a94811452410a9a90c803a2a5476f57557982a8a649cf83593):\
    \ ALL FIVE PASSED (300 unexposed RAGTruth test source_ids, 900 answers, max_abs_recompute_diff=0.0 on 90 raw logit tensors).\n\
    - Exp9755-Exp9757 (sha256:89c07cce2e399e42669f09492464fbe51336f28d6994147c40a55a7eda9755d8, 2ec5d528444d2458793bcbcb7f1150b6d808aa8d5492a9e8ffc25a8aca520c41,\
    \ 89e391681a0374b6f12be93aa37e9d1e1c9bcb9d9694ecc6e7188ce931f869ad): Static/online fits passed; one-shot TEST100 audit\
    \ returned honest null (independent_generalization_score=0, prospective_energy_increment_score=0, lowdim_learning_signal_score=0).\
    \ Forensic audit showed three causes: (1) Exp9126 global-mean raw_energy reduced to 3 non-constant scalars (no_adjacent_pair=0\
    \ constant; within-task mean_absolute_spill near chance 0.496-0.543 because global averaging washed out localized spans),\
    \ so raw_energy (0.7851/0.1806) tied probability_length (0.7901/0.1776); (2) Data2txt 82.1 percent vs QA 25.5 percent\
    \ and Summary 22.2 percent base-rate skew created Simpson's paradox (+10pp pooled vs within-task); and (3) IID STREAM150\
    \ had zero distribution shift from TRAIN150.\n- Exp9758 (sha256:ac48dd3cf64f9910e07ccc14b9137b15abc6d24a3e66a3040e2f9a6e2cdee281,\
    \ 1204.9s, zero flags): Achieved max_cross_process_prob_diff=0.0 across 3,960 rows (0/1980 glitches across 3 fresh processes,\
    \ warm_uncached 0.428s/call, cached_head_only 0.063ms/call), failing service_cost_ready_score=0 solely because flash_attn=True\
    \ GPU1 outputs were checked against V822 Exp9730/Exp9731 flash_attn=False GPU0 expected probabilities (183/1980 within\
    \ 1e-6).\n- Exp9759 (sha256:8653d18b2f2a2554e69c7990acadca2ab25c52cd19185bab6d113dc3c12ad9a1, 200.0s): PASSED (reconciliation_ready_score=1,\
    \ verdict_class=positive).\n\nV824 is preserved byte-for-byte in openspec/change-proposals/research-roadmap-v824-preserved-20261203.md\
    \ (sha256:a66e39a86c206232d39ad8516d632259a39e380f6f1434fc487cc56a852d1a65) and openspec/change-proposals/research-roadmap-v824-queue-preserved-20261203.yaml\
    \ (sha256:8bc49c4d831e77b2d09b5b162c9667d0aba8c12ecb44c694c2917834ec9e8122), alongside openspec/change-proposals/v824-contract-inputs.json\
    \ (sha256:3edc241dc4cfce83639d6350cd77bb7dcc45060450e899285c5d9e8ecfc4d328) and openspec/change-proposals/v824-capstone-inputs.json\
    \ (sha256:de3027abb531bdae48dea08f5ba765a4779326dbb6ce32fbb7c7b3af96427e2e).\n\nExp9761 qualified GPU1 flash_attn=True\
    \ single_pass L_pad=512 deterministic execution and bit-exact dual-pass isolation (0.0 error). Exp9763 sealed 900 unexposed\
    \ human-labeled HaluEval/general items (<=512 tokens) into three balanced 300-item shards without opening labels.\nExp9765\
    \ collects Shard B (items 300:600, 300 items x 2 passes = 600 live L_pad=512 GPU1 forwards, ~9-10 min total) strictly\
    \ without accessing evaluator labels, computing exact per-token localized energy + context-contrastive energy + matched\
    \ probability-length + legacy Exp9126 features and archiving 30 designated raw answer logit pairs (conditional + unconditional)\
    \ for independent cold recompute in Exp9767.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides\
    \ any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including\
    \ contract_ready_score and every other *_ready_score, depend only on checks of the code that this milestone creates or\
    \ changes. Those checks include every existing test that imports a changed module. If there is nothing to check, or a\
    \ check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\
    \ suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact field health_run\
    \ is required: record what ran, and every failure and timeout. A health run result never changes a gate, a verdict, or\
    \ a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never\
    \ part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a\
    \ gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- results/experiment_9761_v825_pad512_runtime_determinism.json\
    \ (READ-ONLY exact qualified_runtime_config_pad512)\n- results/experiment_9763_v825_halueval_general_cohort_authority.json\
    \ (READ-ONLY shard_b_roster_reference and preregistered_protocol — NEVER open evaluator_label_reference!)\n- python/carnot/infra/gpu_lease.py\
    \ (READ-ONLY exclusive GpuLease)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9765: Collect deterministic\
    \ dual-pass (conditional query+response and unconditional response-only) frozen unsloth/Qwen3.8-27B-GGUF logits at L_pad=512\
    \ for Shard B (items 300:600) using Exp9761's verified runtime config. Deliver results/experiment_9765_v825_halueval_logits_b.json.\n\
    1. Create ONLY new V825-owned files (do NOT import other shards or V824 modules in tests; use local test fixtures and\
    \ AST importer gate):\n   - python/carnot/reporting/halueval_logits_b_9765.py\n   - scripts/experiments/experiment_9765_v825_halueval_logits_b.py\n\
    \   - tests/python/test_halueval_logits_b_9765.py\n2. Authenticate Exp9761 and Exp9763 artifacts and load ONLY shard_b_roster_reference\
    \ (assert zero label keys present; record label_access_count=0).\n3. Under exclusive GpuLease on Exp9761's qualified GPU1\
    \ flash_attn=True single_pass L_pad=512 config (generated_tokens=0), process all 300 items in shard_b with per-item durable\
    \ checkpoints:\n   - Run conditional forward (prompt + response padded to L_pad=512) and unconditional forward (response-only\
    \ padded to L_pad=512) with memory_clear before every forward.\n   - Extract exact per-token vectors on answer positions:\
    \ nll_t, entropy_t, marginal_energy_t = -LSE(z_t), spill_t = -z_t[a_t] + LSE(z_(t+1)), token_energy_t = -z_t[a_t], for\
    \ both conditional and unconditional passes, plus token-aligned context contrasts delta_M_t = M_cond_t - M_uncond_t, delta_D_t\
    \ = D_cond_t - D_uncond_t, delta_E_tok_t = E_tok_cond_t - E_tok_uncond_t, delta_nll_t = nll_cond_t - nll_uncond_t, delta_ent_t\
    \ = ent_cond_t - ent_uncond_t.\n   - Compute and store per-item feature dicts matching Exp9763's preregistered_protocol\
    \ (16-feature localized_contrastive_energy, matched 14-feature probability_length_rich, combined_rich, and legacy 7-feature\
    \ Exp9126 vector), plus SHA256 of both raw logit tensors.\n   - Archive 30 designated raw answer logit pairs (every 10th\
    \ item: indices 0, 10, ..., 290, saved as float32 .npy with SHA256) for Exp9767 independent cold recompute.\n   - Run\
    \ a 5-item end-of-shard determinism spot-check (re-evaluating 5 items both conditionally and unconditionally and verifying\
    \ max_abs_logit_error == 0.0).\n4. Record explicit monotonic phase_timings_s (queue_s, model_load_s, inference_s, spot_check_s,\
    \ validation_s, artifact_write_s), runner_identity, concurrent_model_count=1, and gpu_telemetry (explicit status=\"unavailable\"\
    \ if monitor absent).\n5. CRITICAL VERDICT RULE: After running live GPU forwards, NEVER emit blocked_*. Emit complete_positive_v825_halueval_logits_b\
    \ (verdict_class=positive, logits_b_ready_score=1) iff all 300 items, 30 raw archives, and 5/5 spot-checks pass bit-exact;\
    \ else complete_null_v825_halueval_logits_b (verdict_class=null, logits_b_ready_score=0).\nMODEL_SPECS: [unsloth/Qwen3.8-27B-GGUF\
    \ Q4_K_M]. Requested inference_substrate_class: model_load_no_generation. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1.\
    \ Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after every call that can\
    \ take minutes (model load, forward pass, benchmark, or subprocess), and inside any long loop with a 60-second heartbeat\
    \ so every silence gap stays below 600 seconds. Write any file over 200 lines in chunks of at most 200 lines with a progress\
    \ message between tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9765-* and SCENARIO-REPORT-9765-*.\n3. Implement the three V825-owned files in <=200-line chunks with\
    \ zero wall-clock test assertions and 100.0 percent owned statement coverage.\n4. Run Shard B collection on GPU1 under\
    \ exclusive GpuLease, emitting a flushed progress line every 10 items (and every <=60s), stopping measurement by 3300s\
    \ if needed.\n5. Run gating checks (owned pytest + 100.0 percent coverage, AST zero pre-existing importers, ruff check/format,\
    \ strict mypy, spec coverage, cold replay), then a 300s non-blocking health_run.\n6. Offload per-item feature table to\
    \ a hashed sidecar so primary JSON stays <10 MB. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py\
    \ --strict, publish atomically, and reconcile docs.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9765), milestone (2026.12.825),\
    \ task_id (exp9765-halueval-logits-b), run_date, duration_s, phase_timings_s, runner_identity, concurrent_model_count\
    \ (1), gpu_telemetry, task_classification (compute_bound), random_seed, reproducibility_checksum, MODEL_SPECS, inference_substrate\
    \ (live_gpu_qwen38_27b_halueval_shard_b), inference_substrate_class (model_load_no_generation), requested_inference_substrate_class\
    \ (model_load_no_generation), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v825_halueval_logits_b\
    \ or complete_null_v825_halueval_logits_b.\n- verdict_class: positive | null | disqualified | blocked | partial.\n- logits_b_ready_score:\
    \ integer 0/1.\n- execution_mode (single_pass), response_count (300), dual_pass_forward_count (600), label_access_count\
    \ (0), designated_raw_archive_count (30), spot_check_max_abs_diff (0.0), shard_features_reference, raw_archive_manifest_reference,\
    \ rows, per_unit_rows, gate_check_summary, owned_statement_coverage, preconditions_checked, sample_size_budget, current_work_receipts.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9765_v825_halueval_logits_b.py\
    \ --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9766-halueval-logits-c
  title: 'Exp9766: Collect deterministic dual-pass (conditional + unconditional) L_pad=512 frozen Qwen3.8-27B logits and localized
    contrastive energy features for unexposed HaluEval/general Shard C (items 600:900)'
  phase: 2
  track: inference
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.825
  deliverable: results/experiment_9766_v825_halueval_logits_c.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9761-pad512-runtime-determinism
    artifact_field: pad512_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9761-pad512-runtime-determinism
    artifact_field: dual_pass_isolation_ready_score
    op: ==
    value: 1
  - upstream: exp9763-halueval-general-cohort-authority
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nV824 (2026.12.824) completed all 13 tasks cleanly in 119.0 min\
    \ with zero adversarial flags (results/operational_retro_2026_12_824.json, sha256:44f7111dabe09c1e27dc8c5eb76a40f32800971093949e63efd66e0372dadd41):\n\
    - Exp9747 (sha256:b8bccf6be3a5556b3962c6acfb9669bd0ce7cb8c915ee9a94c10efcc1ee8c1d0, 772.0s): PASSED (contract_ready_score=1,\
    \ v823_lineage_retained_score=1, v822_lineage_retained_score=1, read-only historical_contract_inputs.py, 8/8 gating checks).\n\
    - Exp9748 (sha256:3bff26ee4d84b3745d63b86417569cac3e0fe19b407e4828fe438d02413ab172, 815.3s): PASSED (runtime_determinism_ready_score=1,\
    \ pad1024_ready_score=1, execution_mode=single_pass). GPU1 flash_attn=True with GGML_CUDA_DISABLE_GRAPHS=1 and CUBLAS_WORKSPACE_CONFIG=:4096:8\
    \ permanently eliminated the llama.cpp 0.3.33 qwen35 CUDA race (0/200 at L_pad=256, 0/30 at L_pad=1024, 0.0 3-process\
    \ parity, isolated CPU alignment N=449 r>=0.9980, and >3,100 consecutive glitch-free single-pass forwards across Exp9748,\
    \ Exp9751-Exp9753, and Exp9758).\n- Exp9749 (sha256:57564c67ed8037ffab7c2316db4fd06a7625bc43041c05db8387ea3b694fe724,\
    \ 209.4s): PASSED (victris_v25_ready_score=1, verdict_class=null offline, 25 generations).\n- Exp9750-Exp9754 (sha256:5b9a8c5319d5c38c70c1cce6e12dfd7ae1245e052f835bb158502d76465f55c0,\
    \ 564d50f8eb8fd41516c02535cb64841bac549b0588d8ea9955915ee6c057d592, 79ea190cad16a6ecb6977f69ed22b668d6198708f7b64620b053b8ed4d5f19b2,\
    \ 301e48b7926bcd5f447612b91563e75bab476877a27e3230e117772c6fde6dd0, 464b75c7742333a94811452410a9a90c803a2a5476f57557982a8a649cf83593):\
    \ ALL FIVE PASSED (300 unexposed RAGTruth test source_ids, 900 answers, max_abs_recompute_diff=0.0 on 90 raw logit tensors).\n\
    - Exp9755-Exp9757 (sha256:89c07cce2e399e42669f09492464fbe51336f28d6994147c40a55a7eda9755d8, 2ec5d528444d2458793bcbcb7f1150b6d808aa8d5492a9e8ffc25a8aca520c41,\
    \ 89e391681a0374b6f12be93aa37e9d1e1c9bcb9d9694ecc6e7188ce931f869ad): Static/online fits passed; one-shot TEST100 audit\
    \ returned honest null (independent_generalization_score=0, prospective_energy_increment_score=0, lowdim_learning_signal_score=0).\
    \ Forensic audit showed three causes: (1) Exp9126 global-mean raw_energy reduced to 3 non-constant scalars (no_adjacent_pair=0\
    \ constant; within-task mean_absolute_spill near chance 0.496-0.543 because global averaging washed out localized spans),\
    \ so raw_energy (0.7851/0.1806) tied probability_length (0.7901/0.1776); (2) Data2txt 82.1 percent vs QA 25.5 percent\
    \ and Summary 22.2 percent base-rate skew created Simpson's paradox (+10pp pooled vs within-task); and (3) IID STREAM150\
    \ had zero distribution shift from TRAIN150.\n- Exp9758 (sha256:ac48dd3cf64f9910e07ccc14b9137b15abc6d24a3e66a3040e2f9a6e2cdee281,\
    \ 1204.9s, zero flags): Achieved max_cross_process_prob_diff=0.0 across 3,960 rows (0/1980 glitches across 3 fresh processes,\
    \ warm_uncached 0.428s/call, cached_head_only 0.063ms/call), failing service_cost_ready_score=0 solely because flash_attn=True\
    \ GPU1 outputs were checked against V822 Exp9730/Exp9731 flash_attn=False GPU0 expected probabilities (183/1980 within\
    \ 1e-6).\n- Exp9759 (sha256:8653d18b2f2a2554e69c7990acadca2ab25c52cd19185bab6d113dc3c12ad9a1, 200.0s): PASSED (reconciliation_ready_score=1,\
    \ verdict_class=positive).\n\nV824 is preserved byte-for-byte in openspec/change-proposals/research-roadmap-v824-preserved-20261203.md\
    \ (sha256:a66e39a86c206232d39ad8516d632259a39e380f6f1434fc487cc56a852d1a65) and openspec/change-proposals/research-roadmap-v824-queue-preserved-20261203.yaml\
    \ (sha256:8bc49c4d831e77b2d09b5b162c9667d0aba8c12ecb44c694c2917834ec9e8122), alongside openspec/change-proposals/v824-contract-inputs.json\
    \ (sha256:3edc241dc4cfce83639d6350cd77bb7dcc45060450e899285c5d9e8ecfc4d328) and openspec/change-proposals/v824-capstone-inputs.json\
    \ (sha256:de3027abb531bdae48dea08f5ba765a4779326dbb6ce32fbb7c7b3af96427e2e).\n\nExp9761 qualified GPU1 flash_attn=True\
    \ single_pass L_pad=512 deterministic execution and bit-exact dual-pass isolation (0.0 error). Exp9763 sealed 900 unexposed\
    \ human-labeled HaluEval/general items (<=512 tokens) into three balanced 300-item shards without opening labels.\nExp9766\
    \ collects Shard C (items 600:900, 300 items x 2 passes = 600 live L_pad=512 GPU1 forwards, ~9-10 min total) strictly\
    \ without accessing evaluator labels, computing exact per-token localized energy + context-contrastive energy + matched\
    \ probability-length + legacy Exp9126 features and archiving 30 designated raw answer logit pairs (conditional + unconditional)\
    \ for independent cold recompute in Exp9767.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides\
    \ any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including\
    \ contract_ready_score and every other *_ready_score, depend only on checks of the code that this milestone creates or\
    \ changes. Those checks include every existing test that imports a changed module. If there is nothing to check, or a\
    \ check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\
    \ suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact field health_run\
    \ is required: record what ran, and every failure and timeout. A health run result never changes a gate, a verdict, or\
    \ a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never\
    \ part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a\
    \ gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- results/experiment_9761_v825_pad512_runtime_determinism.json\
    \ (READ-ONLY exact qualified_runtime_config_pad512)\n- results/experiment_9763_v825_halueval_general_cohort_authority.json\
    \ (READ-ONLY shard_c_roster_reference and preregistered_protocol — NEVER open evaluator_label_reference!)\n- python/carnot/infra/gpu_lease.py\
    \ (READ-ONLY exclusive GpuLease)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9766: Collect deterministic\
    \ dual-pass (conditional query+response and unconditional response-only) frozen unsloth/Qwen3.8-27B-GGUF logits at L_pad=512\
    \ for Shard C (items 600:900) using Exp9761's verified runtime config. Deliver results/experiment_9766_v825_halueval_logits_c.json.\n\
    1. Create ONLY new V825-owned files (do NOT import other shards or V824 modules in tests; use local test fixtures and\
    \ AST importer gate):\n   - python/carnot/reporting/halueval_logits_c_9766.py\n   - scripts/experiments/experiment_9766_v825_halueval_logits_c.py\n\
    \   - tests/python/test_halueval_logits_c_9766.py\n2. Authenticate Exp9761 and Exp9763 artifacts and load ONLY shard_c_roster_reference\
    \ (assert zero label keys present; record label_access_count=0).\n3. Under exclusive GpuLease on Exp9761's qualified GPU1\
    \ flash_attn=True single_pass L_pad=512 config (generated_tokens=0), process all 300 items in shard_c with per-item durable\
    \ checkpoints:\n   - Run conditional forward (prompt + response padded to L_pad=512) and unconditional forward (response-only\
    \ padded to L_pad=512) with memory_clear before every forward.\n   - Extract exact per-token vectors on answer positions:\
    \ nll_t, entropy_t, marginal_energy_t = -LSE(z_t), spill_t = -z_t[a_t] + LSE(z_(t+1)), token_energy_t = -z_t[a_t], for\
    \ both conditional and unconditional passes, plus token-aligned context contrasts delta_M_t = M_cond_t - M_uncond_t, delta_D_t\
    \ = D_cond_t - D_uncond_t, delta_E_tok_t = E_tok_cond_t - E_tok_uncond_t, delta_nll_t = nll_cond_t - nll_uncond_t, delta_ent_t\
    \ = ent_cond_t - ent_uncond_t.\n   - Compute and store per-item feature dicts matching Exp9763's preregistered_protocol\
    \ (16-feature localized_contrastive_energy, matched 14-feature probability_length_rich, combined_rich, and legacy 7-feature\
    \ Exp9126 vector), plus SHA256 of both raw logit tensors.\n   - Archive 30 designated raw answer logit pairs (every 10th\
    \ item: indices 0, 10, ..., 290, saved as float32 .npy with SHA256) for Exp9767 independent cold recompute.\n   - Run\
    \ a 5-item end-of-shard determinism spot-check (re-evaluating 5 items both conditionally and unconditionally and verifying\
    \ max_abs_logit_error == 0.0).\n4. Record explicit monotonic phase_timings_s (queue_s, model_load_s, inference_s, spot_check_s,\
    \ validation_s, artifact_write_s), runner_identity, concurrent_model_count=1, and gpu_telemetry (explicit status=\"unavailable\"\
    \ if monitor absent).\n5. CRITICAL VERDICT RULE: After running live GPU forwards, NEVER emit blocked_*. Emit complete_positive_v825_halueval_logits_c\
    \ (verdict_class=positive, logits_c_ready_score=1) iff all 300 items, 30 raw archives, and 5/5 spot-checks pass bit-exact;\
    \ else complete_null_v825_halueval_logits_c (verdict_class=null, logits_c_ready_score=0).\nMODEL_SPECS: [unsloth/Qwen3.8-27B-GGUF\
    \ Q4_K_M]. Requested inference_substrate_class: model_load_no_generation. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1.\
    \ Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after every call that can\
    \ take minutes (model load, forward pass, benchmark, or subprocess), and inside any long loop with a 60-second heartbeat\
    \ so every silence gap stays below 600 seconds. Write any file over 200 lines in chunks of at most 200 lines with a progress\
    \ message between tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9766-* and SCENARIO-REPORT-9766-*.\n3. Implement the three V825-owned files in <=200-line chunks with\
    \ zero wall-clock test assertions and 100.0 percent owned statement coverage.\n4. Run Shard C collection on GPU1 under\
    \ exclusive GpuLease, emitting a flushed progress line every 10 items (and every <=60s), stopping measurement by 3300s\
    \ if needed.\n5. Run gating checks (owned pytest + 100.0 percent coverage, AST zero pre-existing importers, ruff check/format,\
    \ strict mypy, spec coverage, cold replay), then a 300s non-blocking health_run.\n6. Offload per-item feature table to\
    \ a hashed sidecar so primary JSON stays <10 MB. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py\
    \ --strict, publish atomically, and reconcile docs.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9766), milestone (2026.12.825),\
    \ task_id (exp9766-halueval-logits-c), run_date, duration_s, phase_timings_s, runner_identity, concurrent_model_count\
    \ (1), gpu_telemetry, task_classification (compute_bound), random_seed, reproducibility_checksum, MODEL_SPECS, inference_substrate\
    \ (live_gpu_qwen38_27b_halueval_shard_c), inference_substrate_class (model_load_no_generation), requested_inference_substrate_class\
    \ (model_load_no_generation), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v825_halueval_logits_c\
    \ or complete_null_v825_halueval_logits_c.\n- verdict_class: positive | null | disqualified | blocked | partial.\n- logits_c_ready_score:\
    \ integer 0/1.\n- execution_mode (single_pass), response_count (300), dual_pass_forward_count (600), label_access_count\
    \ (0), designated_raw_archive_count (30), spot_check_max_abs_diff (0.0), shard_features_reference, raw_archive_manifest_reference,\
    \ rows, per_unit_rows, gate_check_summary, owned_statement_coverage, preconditions_checked, sample_size_budget, current_work_receipts.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9766_v825_halueval_logits_c.py\
    \ --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9767-halueval-admission
  title: 'Exp9767: Admit all 900 unexposed HaluEval/general dual-pass L_pad=512 feature rows, cold-recompute 90 archived raw
    logit pairs (0.0 diff), and publish unified static/online views without opening labels'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.825
  deliverable: results/experiment_9767_v825_halueval_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9764-halueval-logits-a
    artifact_field: logits_a_ready_score
    op: ==
    value: 1
  - upstream: exp9765-halueval-logits-b
    artifact_field: logits_b_ready_score
    op: ==
    value: 1
  - upstream: exp9766-halueval-logits-c
    artifact_field: logits_c_ready_score
    op: ==
    value: 1
  - upstream: exp9763-halueval-general-cohort-authority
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nV824 (2026.12.824) completed all 13 tasks cleanly in 119.0 min\
    \ with zero adversarial flags (results/operational_retro_2026_12_824.json, sha256:44f7111dabe09c1e27dc8c5eb76a40f32800971093949e63efd66e0372dadd41):\n\
    - Exp9747 (sha256:b8bccf6be3a5556b3962c6acfb9669bd0ce7cb8c915ee9a94c10efcc1ee8c1d0, 772.0s): PASSED (contract_ready_score=1,\
    \ v823_lineage_retained_score=1, v822_lineage_retained_score=1, read-only historical_contract_inputs.py, 8/8 gating checks).\n\
    - Exp9748 (sha256:3bff26ee4d84b3745d63b86417569cac3e0fe19b407e4828fe438d02413ab172, 815.3s): PASSED (runtime_determinism_ready_score=1,\
    \ pad1024_ready_score=1, execution_mode=single_pass). GPU1 flash_attn=True with GGML_CUDA_DISABLE_GRAPHS=1 and CUBLAS_WORKSPACE_CONFIG=:4096:8\
    \ permanently eliminated the llama.cpp 0.3.33 qwen35 CUDA race (0/200 at L_pad=256, 0/30 at L_pad=1024, 0.0 3-process\
    \ parity, isolated CPU alignment N=449 r>=0.9980, and >3,100 consecutive glitch-free single-pass forwards across Exp9748,\
    \ Exp9751-Exp9753, and Exp9758).\n- Exp9749 (sha256:57564c67ed8037ffab7c2316db4fd06a7625bc43041c05db8387ea3b694fe724,\
    \ 209.4s): PASSED (victris_v25_ready_score=1, verdict_class=null offline, 25 generations).\n- Exp9750-Exp9754 (sha256:5b9a8c5319d5c38c70c1cce6e12dfd7ae1245e052f835bb158502d76465f55c0,\
    \ 564d50f8eb8fd41516c02535cb64841bac549b0588d8ea9955915ee6c057d592, 79ea190cad16a6ecb6977f69ed22b668d6198708f7b64620b053b8ed4d5f19b2,\
    \ 301e48b7926bcd5f447612b91563e75bab476877a27e3230e117772c6fde6dd0, 464b75c7742333a94811452410a9a90c803a2a5476f57557982a8a649cf83593):\
    \ ALL FIVE PASSED (300 unexposed RAGTruth test source_ids, 900 answers, max_abs_recompute_diff=0.0 on 90 raw logit tensors).\n\
    - Exp9755-Exp9757 (sha256:89c07cce2e399e42669f09492464fbe51336f28d6994147c40a55a7eda9755d8, 2ec5d528444d2458793bcbcb7f1150b6d808aa8d5492a9e8ffc25a8aca520c41,\
    \ 89e391681a0374b6f12be93aa37e9d1e1c9bcb9d9694ecc6e7188ce931f869ad): Static/online fits passed; one-shot TEST100 audit\
    \ returned honest null (independent_generalization_score=0, prospective_energy_increment_score=0, lowdim_learning_signal_score=0).\
    \ Forensic audit showed three causes: (1) Exp9126 global-mean raw_energy reduced to 3 non-constant scalars (no_adjacent_pair=0\
    \ constant; within-task mean_absolute_spill near chance 0.496-0.543 because global averaging washed out localized spans),\
    \ so raw_energy (0.7851/0.1806) tied probability_length (0.7901/0.1776); (2) Data2txt 82.1 percent vs QA 25.5 percent\
    \ and Summary 22.2 percent base-rate skew created Simpson's paradox (+10pp pooled vs within-task); and (3) IID STREAM150\
    \ had zero distribution shift from TRAIN150.\n- Exp9758 (sha256:ac48dd3cf64f9910e07ccc14b9137b15abc6d24a3e66a3040e2f9a6e2cdee281,\
    \ 1204.9s, zero flags): Achieved max_cross_process_prob_diff=0.0 across 3,960 rows (0/1980 glitches across 3 fresh processes,\
    \ warm_uncached 0.428s/call, cached_head_only 0.063ms/call), failing service_cost_ready_score=0 solely because flash_attn=True\
    \ GPU1 outputs were checked against V822 Exp9730/Exp9731 flash_attn=False GPU0 expected probabilities (183/1980 within\
    \ 1e-6).\n- Exp9759 (sha256:8653d18b2f2a2554e69c7990acadca2ab25c52cd19185bab6d113dc3c12ad9a1, 200.0s): PASSED (reconciliation_ready_score=1,\
    \ verdict_class=positive).\n\nV824 is preserved byte-for-byte in openspec/change-proposals/research-roadmap-v824-preserved-20261203.md\
    \ (sha256:a66e39a86c206232d39ad8516d632259a39e380f6f1434fc487cc56a852d1a65) and openspec/change-proposals/research-roadmap-v824-queue-preserved-20261203.yaml\
    \ (sha256:8bc49c4d831e77b2d09b5b162c9667d0aba8c12ecb44c694c2917834ec9e8122), alongside openspec/change-proposals/v824-contract-inputs.json\
    \ (sha256:3edc241dc4cfce83639d6350cd77bb7dcc45060450e899285c5d9e8ecfc4d328) and openspec/change-proposals/v824-capstone-inputs.json\
    \ (sha256:de3027abb531bdae48dea08f5ba765a4779326dbb6ce32fbb7c7b3af96427e2e).\n\nExp9764, Exp9765, and Exp9766 collected\
    \ all 900 unexposed HaluEval/general dual-pass L_pad=512 answers across Shards A, B, and C using Exp9761's uniform GPU1\
    \ flash_attn=True single_pass runtime. Exp9767 admits the complete 900-item cohort, independently cold-recomputes all\
    \ 90 archived raw conditional+unconditional logit pairs from float32 .npy tensors, verifies uniform runtime provenance\
    \ and zero finite/NaN anomalies, and publishes separate static (TRAIN450/CAL150/TEST300) and online (STREAM450/CAL150/TEST300)\
    \ feature views without ever reading evaluator labels.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This\
    \ policy overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and\
    \ verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code that this\
    \ milestone creates or changes. Those checks include every existing test that imports a changed module. If there is nothing\
    \ to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards,\
    \ repository-wide suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact\
    \ field health_run is required: record what ran, and every failure and timeout. A health run result never changes a gate,\
    \ a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement.\
    \ It is never part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget\
    \ remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- results/experiment_9763_v825_halueval_general_cohort_authority.json\
    \ (READ-ONLY — NEVER open evaluator_label_reference!)\n- results/experiment_9764_v825_halueval_logits_a.json, experiment_9765_v825_halueval_logits_b.json,\
    \ experiment_9766_v825_halueval_logits_c.json\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9767:\
    \ Admit all 900 unexposed HaluEval/general items, cold-recompute 90 archived raw dual-pass logit pairs, and publish hashed\
    \ static and online feature views. Deliver results/experiment_9767_v825_halueval_admission.json.\n1. Create ONLY new V825-owned\
    \ files (local fixtures in tests; AST importer gate):\n   - python/carnot/reporting/halueval_admission_9767.py\n   - scripts/experiments/experiment_9767_v825_halueval_admission.py\n\
    \   - tests/python/test_halueval_admission_9767.py\n2. Authenticate Exp9763 and all three shard artifacts (Exp9764-Exp9766).\
    \ Verify uniform runtime config, identical GGUF/libggml hashes, exact 900 disjoint items matching Exp9763's public roster,\
    \ and label_access_count == 0.\n3. Independently cold-recompute all 90 archived raw conditional+unconditional .npy logit\
    \ pairs (30 per shard) and assert max_abs_recompute_diff <= 1e-6 across every feature in localized_contrastive_energy,\
    \ probability_length_rich, combined_rich, and legacy Exp9126 vectors.\n4. Check feature finiteness and non-degeneracy\
    \ (std > 0 on every non-constant feature) and publish separate hashed static_features_reference and online_features_reference\
    \ (ZERO labels included).\n5. Record explicit monotonic phase_timings_s and runner_identity. Emit admission_ready_score=1\
    \ (honest_verdict=complete_positive_v825_halueval_admission, verdict_class=positive) iff all 900 items and 90 cold recomputes\
    \ pass.\nMODEL_SPECS: []. Requested inference_substrate_class: no_model_load. generated_tokens=0.\n\nCONCRETE STEPS:\n\
    \n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after every call that\
    \ can take minutes (model load, forward pass, benchmark, or subprocess), and inside any long loop with a 60-second heartbeat\
    \ so every silence gap stays below 600 seconds. Write any file over 200 lines in chunks of at most 200 lines with a progress\
    \ message between tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9767-* and SCENARIO-REPORT-9767-*.\n3. Implement the three V825-owned files in <=200-line chunks with\
    \ zero wall-clock test assertions and 100.0 percent owned statement coverage.\n4. Run admission and 90-pair cold recompute\
    \ on CPU, printing progress every 15 pairs.\n5. Run gating checks (owned pytest + 100.0 percent coverage, AST zero pre-existing\
    \ importers, ruff check/format, strict mypy, spec coverage, cold replay), then a 300s non-blocking health_run.\n6. Run\
    \ scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict, publish atomically (<10 MB primary\
    \ JSON), and reconcile docs.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9767), milestone (2026.12.825), task_id (exp9767-halueval-admission),\
    \ run_date, duration_s, phase_timings_s, runner_identity, task_classification (synthesis_only), random_seed, reproducibility_checksum,\
    \ MODEL_SPECS ([]), inference_substrate (cpu_halueval_admission_v825), inference_substrate_class (no_model_load), generated_tokens\
    \ (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n- health_run: object with ran, passed,\
    \ failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v825_halueval_admission or complete_null_v825_halueval_admission.\n\
    - verdict_class: positive | null | disqualified | blocked | partial.\n- admission_ready_score: integer 0/1.\n- admitted_question_count\
    \ (900), admitted_response_count (900), designated_raw_pair_count (90), max_abs_recompute_diff, label_access_count (0),\
    \ static_features_reference, online_features_reference, recompute_reference, rows, per_unit_rows, gate_check_summary,\
    \ owned_statement_coverage, preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9767_v825_halueval_admission.py --date {date}\n\
    Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9768-prospective-contrastive-energy
  title: 'Exp9768: Fit and seal 8 prospective calibrated binary Gibbs energy arms on unexposed HaluEval/general TRAIN450/CAL150
    (pre-registered primary localized_contrastive_energy vs matched probability_length_rich, energy_donor, legacy raw_energy,
    combined_rich, prevalence, KAN-TSL 2503.01195, and SVGP-KAN 2512.05306)'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.825
  deliverable: results/experiment_9768_v825_prospective_contrastive_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9767-halueval-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9760-contract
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nV824 (2026.12.824) completed all 13 tasks cleanly in 119.0 min\
    \ with zero adversarial flags (results/operational_retro_2026_12_824.json, sha256:44f7111dabe09c1e27dc8c5eb76a40f32800971093949e63efd66e0372dadd41):\n\
    - Exp9747 (sha256:b8bccf6be3a5556b3962c6acfb9669bd0ce7cb8c915ee9a94c10efcc1ee8c1d0, 772.0s): PASSED (contract_ready_score=1,\
    \ v823_lineage_retained_score=1, v822_lineage_retained_score=1, read-only historical_contract_inputs.py, 8/8 gating checks).\n\
    - Exp9748 (sha256:3bff26ee4d84b3745d63b86417569cac3e0fe19b407e4828fe438d02413ab172, 815.3s): PASSED (runtime_determinism_ready_score=1,\
    \ pad1024_ready_score=1, execution_mode=single_pass). GPU1 flash_attn=True with GGML_CUDA_DISABLE_GRAPHS=1 and CUBLAS_WORKSPACE_CONFIG=:4096:8\
    \ permanently eliminated the llama.cpp 0.3.33 qwen35 CUDA race (0/200 at L_pad=256, 0/30 at L_pad=1024, 0.0 3-process\
    \ parity, isolated CPU alignment N=449 r>=0.9980, and >3,100 consecutive glitch-free single-pass forwards across Exp9748,\
    \ Exp9751-Exp9753, and Exp9758).\n- Exp9749 (sha256:57564c67ed8037ffab7c2316db4fd06a7625bc43041c05db8387ea3b694fe724,\
    \ 209.4s): PASSED (victris_v25_ready_score=1, verdict_class=null offline, 25 generations).\n- Exp9750-Exp9754 (sha256:5b9a8c5319d5c38c70c1cce6e12dfd7ae1245e052f835bb158502d76465f55c0,\
    \ 564d50f8eb8fd41516c02535cb64841bac549b0588d8ea9955915ee6c057d592, 79ea190cad16a6ecb6977f69ed22b668d6198708f7b64620b053b8ed4d5f19b2,\
    \ 301e48b7926bcd5f447612b91563e75bab476877a27e3230e117772c6fde6dd0, 464b75c7742333a94811452410a9a90c803a2a5476f57557982a8a649cf83593):\
    \ ALL FIVE PASSED (300 unexposed RAGTruth test source_ids, 900 answers, max_abs_recompute_diff=0.0 on 90 raw logit tensors).\n\
    - Exp9755-Exp9757 (sha256:89c07cce2e399e42669f09492464fbe51336f28d6994147c40a55a7eda9755d8, 2ec5d528444d2458793bcbcb7f1150b6d808aa8d5492a9e8ffc25a8aca520c41,\
    \ 89e391681a0374b6f12be93aa37e9d1e1c9bcb9d9694ecc6e7188ce931f869ad): Static/online fits passed; one-shot TEST100 audit\
    \ returned honest null (independent_generalization_score=0, prospective_energy_increment_score=0, lowdim_learning_signal_score=0).\
    \ Forensic audit showed three causes: (1) Exp9126 global-mean raw_energy reduced to 3 non-constant scalars (no_adjacent_pair=0\
    \ constant; within-task mean_absolute_spill near chance 0.496-0.543 because global averaging washed out localized spans),\
    \ so raw_energy (0.7851/0.1806) tied probability_length (0.7901/0.1776); (2) Data2txt 82.1 percent vs QA 25.5 percent\
    \ and Summary 22.2 percent base-rate skew created Simpson's paradox (+10pp pooled vs within-task); and (3) IID STREAM150\
    \ had zero distribution shift from TRAIN150.\n- Exp9758 (sha256:ac48dd3cf64f9910e07ccc14b9137b15abc6d24a3e66a3040e2f9a6e2cdee281,\
    \ 1204.9s, zero flags): Achieved max_cross_process_prob_diff=0.0 across 3,960 rows (0/1980 glitches across 3 fresh processes,\
    \ warm_uncached 0.428s/call, cached_head_only 0.063ms/call), failing service_cost_ready_score=0 solely because flash_attn=True\
    \ GPU1 outputs were checked against V822 Exp9730/Exp9731 flash_attn=False GPU0 expected probabilities (183/1980 within\
    \ 1e-6).\n- Exp9759 (sha256:8653d18b2f2a2554e69c7990acadca2ab25c52cd19185bab6d113dc3c12ad9a1, 200.0s): PASSED (reconciliation_ready_score=1,\
    \ verdict_class=positive).\n\nV824 is preserved byte-for-byte in openspec/change-proposals/research-roadmap-v824-preserved-20261203.md\
    \ (sha256:a66e39a86c206232d39ad8516d632259a39e380f6f1434fc487cc56a852d1a65) and openspec/change-proposals/research-roadmap-v824-queue-preserved-20261203.yaml\
    \ (sha256:8bc49c4d831e77b2d09b5b162c9667d0aba8c12ecb44c694c2917834ec9e8122), alongside openspec/change-proposals/v824-contract-inputs.json\
    \ (sha256:3edc241dc4cfce83639d6350cd77bb7dcc45060450e899285c5d9e8ecfc4d328) and openspec/change-proposals/v824-capstone-inputs.json\
    \ (sha256:de3027abb531bdae48dea08f5ba765a4779326dbb6ce32fbb7c7b3af96427e2e).\n\nV824's Exp9755-Exp9757 proved global-mean\
    \ 3-scalar raw_energy tied probability_length on multi-task RAGTruth because global averages diluted localized hallucination\
    \ spans. Exp9768 fulfills the Energy-Based Calibrated-Decision Training Floor on the completely unexposed single-domain\
    \ HaluEval/general cohort (TRAIN450 / CAL150, sealing blind predictions for TEST300 strictly BEFORE TEST300 labels are\
    \ opened in Exp9770).\nPrimary hypothesis (pre-registered in Exp9763, grounded in ARM-EBM 2512.15605 + Spilled Energy\
    \ 2602.18671 + Context-Contrastive Energy): localized_contrastive_energy (pure unnormalized energy trajectory quantiles\
    \ + context-contrastive conditional-minus-unconditional energy drops, zero softmax probability features) beats BOTH the\
    \ matched probability_length_rich control (given the exact same tail quantiles and conditional-minus-unconditional PMI\
    \ features for complete fairness!) and the energy_donor label-permuted control.\n\nVALIDATION GATE POLICY (operator decision\
    \ 2026-11-30). This policy overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n\
    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code\
    \ that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there\
    \ is nothing to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical\
    \ shards, repository-wide suites) are a repository health run. Run it after the gating checks, with a time limit. The\
    \ artifact field health_run is required: record what ran, and every failure and timeout. A health run result never changes\
    \ a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement.\
    \ It is never part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget\
    \ remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- results/experiment_9763_v825_halueval_general_cohort_authority.json\
    \ (READ-ONLY — access ONLY TRAIN450 and CAL150 labels; NEVER read TEST300 labels!)\n- results/experiment_9767_v825_halueval_admission.json\
    \ (READ-ONLY static_features_reference)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9768: Fit,\
    \ calibrate, and seal 8 prospective typed-decision (accept/escalate/reject) verifier arms on TRAIN450/CAL150 of unexposed\
    \ HaluEval/general, writing sealed TEST300 predictions without opening TEST300 labels. Deliver results/experiment_9768_v825_prospective_contrastive_energy.json.\n\
    1. Create ONLY new V825-owned files (own cohort helpers locally; NEVER import Exp9769 or V824 static/online files; use\
    \ AST importer gate):\n   - python/carnot/reporting/prospective_contrastive_energy_9768.py\n   - scripts/experiments/experiment_9768_v825_prospective_contrastive_energy.py\n\
    \   - tests/python/test_prospective_contrastive_energy_9768.py\n2. Authenticate Exp9767 and Exp9763. Read labels ONLY\
    \ for TRAIN450 (450 items) and CAL150 (150 items); assert test300_labels_accessed == false and record label_access_roles=[\"\
    TRAIN450\", \"CAL150\"].\n3. Fit and calibrate on TRAIN450/CAL150 (with L2-regularized convex logistic/spline calibration\
    \ selected strictly on TRAIN450 CV + CAL150 temperature/threshold calibration, zero TEST300 leakage) all 8 arms:\n   -\
    \ (1) localized_contrastive_energy (PRE-REGISTERED PRIMARY: 16 pure unnormalized energy trajectory + context-contrastive\
    \ energy features, zero probability/entropy features);\n   - (2) probability_length_rich (FAIR MATCHED CONTROL: 14 matched\
    \ length + NLL/entropy trajectory quantiles + conditional-minus-unconditional PMI features);\n   - (3) energy_donor (MATCHED\
    \ DONOR CONTROL: identical 16 localized_contrastive_energy features trained with deterministic seed-permuted donor labels\
    \ on TRAIN450);\n   - (4) legacy_raw_energy (V824 baseline: log1p_answer_length, mean_marginal_energy, mean_absolute_spill);\n\
    \   - (5) combined_rich (localized_contrastive_energy + probability_length_rich);\n   - (6) prevalence (TRAIN450 constant\
    \ base rate);\n   - (7) kan_tsl_energy (secondary 1D-KAN B-spline with Temperature-Scaled Loss, arXiv:2503.01195, over\
    \ primary energy score);\n   - (8) svgp_kan_energy (secondary Sparse Variational GP-inspired heteroscedastic spline uncertainty\
    \ arm, arXiv:2512.05306, outputting calibrated mean probability + epistemic variance).\n4. Seal all fitted head weights/parameters\
    \ (heads_reference, needed by Exp9771 for native flash_attn=True complete-service cost verification!) and all 300 blind\
    \ TEST300 probability + typed-decision predictions inside prediction_seal_reference (SHA256-pinned).\n5. Record monotonic\
    \ phase_timings_s and runner_identity. Emit static_predictions_ready_score=1 (honest_verdict=complete_positive_v825_prospective_static,\
    \ verdict_class=positive) iff all 8 arms fit, calibrate, seal, and pass all gating checks.\nMODEL_SPECS: []. Requested\
    \ inference_substrate_class: no_model_load. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line\
    \ (`print(..., flush=True)`) at each phase boundary, before and after every call that can take minutes (model load, forward\
    \ pass, benchmark, or subprocess), and inside any long loop with a 60-second heartbeat so every silence gap stays below\
    \ 600 seconds. Write any file over 200 lines in chunks of at most 200 lines with a progress message between tool calls.\
    \ Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md with REQ-REPORT-9768-*\
    \ and SCENARIO-REPORT-9768-*.\n3. Implement the three V825-owned files in <=200-line chunks with zero wall-clock test\
    \ assertions and 100.0 percent owned statement coverage.\n4. Run fitting and sealing on CPU, verifying exact TRAIN450/CAL150-only\
    \ label isolation and deterministic replay parity.\n5. Run gating checks (owned pytest + 100.0 percent coverage, AST zero\
    \ pre-existing importers, ruff check/format, strict mypy, spec coverage, cold replay), then a 300s non-blocking health_run.\n\
    6. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict, publish atomically (<10 MB\
    \ primary JSON), and reconcile docs.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9768), milestone (2026.12.825), task_id\
    \ (exp9768-prospective-contrastive-energy), run_date, duration_s, phase_timings_s, runner_identity, task_classification\
    \ (synthesis_only), random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_prospective_contrastive_energy_v825),\
    \ inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v825_prospective_static\
    \ or complete_null_v825_prospective_static.\n- verdict_class: positive | null | disqualified | blocked | partial.\n- static_predictions_ready_score:\
    \ integer 0/1.\n- primary_arm (localized_contrastive_energy), test300_labels_accessed (false), label_access_roles, train_cal_diagnostics,\
    \ heads_reference, prediction_seal_reference, rows, per_unit_rows, gate_check_summary, owned_statement_coverage, preconditions_checked,\
    \ sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u\
    \ scripts/experiments/experiment_9768_v825_prospective_contrastive_energy.py --date {date}\nDo NOT push. Do NOT modify\
    \ scripts/research_conductor.py."
- id: exp9769-shifted-stream-self-learning
  title: 'Exp9769: Advance FR-11 continuous self-learning under genuine cross-domain shift (V824 RAGTruth prior -> unexposed
    HaluEval/general delayed stream) with low-dim adaptive_localized_energy, real E2E-020 crash recovery, and DASC/PromptShift-CRC/2607.26577/2611.21542
    shadows'
  phase: 3
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.825
  deliverable: results/experiment_9769_v825_shifted_stream_self_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9767-halueval-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9760-contract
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nV824 (2026.12.824) completed all 13 tasks cleanly in 119.0 min\
    \ with zero adversarial flags (results/operational_retro_2026_12_824.json, sha256:44f7111dabe09c1e27dc8c5eb76a40f32800971093949e63efd66e0372dadd41):\n\
    - Exp9747 (sha256:b8bccf6be3a5556b3962c6acfb9669bd0ce7cb8c915ee9a94c10efcc1ee8c1d0, 772.0s): PASSED (contract_ready_score=1,\
    \ v823_lineage_retained_score=1, v822_lineage_retained_score=1, read-only historical_contract_inputs.py, 8/8 gating checks).\n\
    - Exp9748 (sha256:3bff26ee4d84b3745d63b86417569cac3e0fe19b407e4828fe438d02413ab172, 815.3s): PASSED (runtime_determinism_ready_score=1,\
    \ pad1024_ready_score=1, execution_mode=single_pass). GPU1 flash_attn=True with GGML_CUDA_DISABLE_GRAPHS=1 and CUBLAS_WORKSPACE_CONFIG=:4096:8\
    \ permanently eliminated the llama.cpp 0.3.33 qwen35 CUDA race (0/200 at L_pad=256, 0/30 at L_pad=1024, 0.0 3-process\
    \ parity, isolated CPU alignment N=449 r>=0.9980, and >3,100 consecutive glitch-free single-pass forwards across Exp9748,\
    \ Exp9751-Exp9753, and Exp9758).\n- Exp9749 (sha256:57564c67ed8037ffab7c2316db4fd06a7625bc43041c05db8387ea3b694fe724,\
    \ 209.4s): PASSED (victris_v25_ready_score=1, verdict_class=null offline, 25 generations).\n- Exp9750-Exp9754 (sha256:5b9a8c5319d5c38c70c1cce6e12dfd7ae1245e052f835bb158502d76465f55c0,\
    \ 564d50f8eb8fd41516c02535cb64841bac549b0588d8ea9955915ee6c057d592, 79ea190cad16a6ecb6977f69ed22b668d6198708f7b64620b053b8ed4d5f19b2,\
    \ 301e48b7926bcd5f447612b91563e75bab476877a27e3230e117772c6fde6dd0, 464b75c7742333a94811452410a9a90c803a2a5476f57557982a8a649cf83593):\
    \ ALL FIVE PASSED (300 unexposed RAGTruth test source_ids, 900 answers, max_abs_recompute_diff=0.0 on 90 raw logit tensors).\n\
    - Exp9755-Exp9757 (sha256:89c07cce2e399e42669f09492464fbe51336f28d6994147c40a55a7eda9755d8, 2ec5d528444d2458793bcbcb7f1150b6d808aa8d5492a9e8ffc25a8aca520c41,\
    \ 89e391681a0374b6f12be93aa37e9d1e1c9bcb9d9694ecc6e7188ce931f869ad): Static/online fits passed; one-shot TEST100 audit\
    \ returned honest null (independent_generalization_score=0, prospective_energy_increment_score=0, lowdim_learning_signal_score=0).\
    \ Forensic audit showed three causes: (1) Exp9126 global-mean raw_energy reduced to 3 non-constant scalars (no_adjacent_pair=0\
    \ constant; within-task mean_absolute_spill near chance 0.496-0.543 because global averaging washed out localized spans),\
    \ so raw_energy (0.7851/0.1806) tied probability_length (0.7901/0.1776); (2) Data2txt 82.1 percent vs QA 25.5 percent\
    \ and Summary 22.2 percent base-rate skew created Simpson's paradox (+10pp pooled vs within-task); and (3) IID STREAM150\
    \ had zero distribution shift from TRAIN150.\n- Exp9758 (sha256:ac48dd3cf64f9910e07ccc14b9137b15abc6d24a3e66a3040e2f9a6e2cdee281,\
    \ 1204.9s, zero flags): Achieved max_cross_process_prob_diff=0.0 across 3,960 rows (0/1980 glitches across 3 fresh processes,\
    \ warm_uncached 0.428s/call, cached_head_only 0.063ms/call), failing service_cost_ready_score=0 solely because flash_attn=True\
    \ GPU1 outputs were checked against V822 Exp9730/Exp9731 flash_attn=False GPU0 expected probabilities (183/1980 within\
    \ 1e-6).\n- Exp9759 (sha256:8653d18b2f2a2554e69c7990acadca2ab25c52cd19185bab6d113dc3c12ad9a1, 200.0s): PASSED (reconciliation_ready_score=1,\
    \ verdict_class=positive).\n\nV824 is preserved byte-for-byte in openspec/change-proposals/research-roadmap-v824-preserved-20261203.md\
    \ (sha256:a66e39a86c206232d39ad8516d632259a39e380f6f1434fc487cc56a852d1a65) and openspec/change-proposals/research-roadmap-v824-queue-preserved-20261203.yaml\
    \ (sha256:8bc49c4d831e77b2d09b5b162c9667d0aba8c12ecb44c694c2917834ec9e8122), alongside openspec/change-proposals/v824-contract-inputs.json\
    \ (sha256:3edc241dc4cfce83639d6350cd77bb7dcc45060450e899285c5d9e8ecfc4d328) and openspec/change-proposals/v824-capstone-inputs.json\
    \ (sha256:de3027abb531bdae48dea08f5ba765a4779326dbb6ce32fbb7c7b3af96427e2e).\n\nIn V824 Exp9756, low-dim adaptive_raw_energy\
    \ raised CAL50 update acceptance from 14 percent (V822) to 52 percent (26/50), and adaptive_spline reached 88 percent\
    \ (44/50), yet STREAM150 came IID from the exact same RAGTruth distribution as TRAIN150, leaving near-zero drift headroom\
    \ (Brier 0.1830 -> 0.1825, lowdim_learning_signal_score=0).\nExp9769 tests FR-11 continuous self-learning under GENUINE\
    \ DOMAIN SHIFT: initialize every online energy arm from a frozen V824 RAGTruth-trained prior (40.8 percent grounded-RAG\
    \ base rate -> 18.0 percent open-domain HaluEval/general stream!), stream 450 delayed-label HaluEval/general items across\
    \ 15 blocks (30 items/block, ordered from short to long queries to add gradual covariate shift, guarded by CAL150 log-loss\
    \ non-increase), verify real E2E-020 fresh-subprocess crash recovery (hard exit code 73 mid-stream + bit-exact resume),\
    \ and compute non-interfering V825 conformal shadows (DASC 2606.15953, PromptShift-CRC 2606.15964, Simultaneous Coverage-Efficiency\
    \ 2607.26577, Phase-Transition beta<=0.5 2611.21542) plus carried V824 shadows.\n\nVALIDATION GATE POLICY (operator decision\
    \ 2026-11-30). This policy overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n\
    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code\
    \ that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there\
    \ is nothing to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical\
    \ shards, repository-wide suites) are a repository health run. Run it after the gating checks, with a time limit. The\
    \ artifact field health_run is required: record what ran, and every failure and timeout. A health run result never changes\
    \ a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement.\
    \ It is never part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget\
    \ remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- results/experiment_9755_v824_prospective_static_energy.json\
    \ (READ-ONLY V824 RAGTruth cross-domain prior head weights)\n- results/experiment_9763_v825_halueval_general_cohort_authority.json\
    \ (READ-ONLY — access ONLY STREAM450 and CAL150 labels; NEVER read TEST300 labels!)\n- results/experiment_9767_v825_halueval_admission.json\
    \ (READ-ONLY online_features_reference)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9769: Measure\
    \ FR-11 continuous self-learning under genuine cross-domain shift (V824 RAGTruth prior -> unexposed HaluEval/general delayed\
    \ stream) with real E2E-020 crash recovery and V825 conformal shadows, sealing blind TEST300 predictions at fixed block\
    \ 14 without opening TEST300 labels. Deliver results/experiment_9769_v825_shifted_stream_self_learning.json.\n1. CRITICAL\
    \ ISOLATION RULE: Create ONLY new V825-owned files (own cohort helpers locally; NEVER import Exp9768 or V824 online files;\
    \ use AST importer gate):\n   - python/carnot/reporting/shifted_stream_learning_9769.py\n   - python/carnot/reporting/shifted_stream_shadows_9769.py\n\
    \   - scripts/experiments/experiment_9769_v825_shifted_stream_self_learning.py\n   - tests/python/test_shifted_stream_learning_9769.py\n\
    2. Authenticate Exp9755 (cross-domain RAGTruth prior), Exp9763, and Exp9767. Read labels ONLY for STREAM450 and CAL150\
    \ (assert test300_labels_accessed == false).\n3. Run 15 delayed-label blocks (30 items/block = 450 stream items, delayed\
    \ by 1 block so predictions precede label arrival!) comparing:\n   - (a) Cross-domain low-dim adaptive arms starting from\
    \ V824 RAGTruth prior: adaptive_localized_energy (low-dim L2-regularized online update over localized_contrastive_energy\
    \ with CAL150 log-loss non-increase guard), energy_scale_bias (2-param Platt shift/scale adaptation over RAGTruth energy\
    \ prior), and promptshift_weighted_energy (recency/similarity weighted low-dim online update inspired by PromptShift-CRC\
    \ 2606.15964);\n   - (b) Controls: frozen_ragtruth_prior (zero online updates), donor_label_energy (permuted delayed stream\
    \ labels), plus legacy 6-arm Exp9132 baselines (frozen_spline, adaptive_spline, adaptive_linear, bias_only_spline, temperature_only_spline,\
    \ donor_label_spline).\n4. Execute REAL E2E-020 crash recovery: spawn a fresh subprocess that writes durable checkpoints,\
    \ forces hard exit code 73 after block 7, restarts in a new process, resumes cleanly through block 14, and verifies bit-exact\
    \ 0.0 parity against an uninterrupted reference run.\n5. Compute non-interfering V825 conformal shadows (DASC 2606.15953,\
    \ PromptShift-CRC 2606.15964, Simultaneous Coverage-Efficiency 2607.26577, Long-Run Phase-Transition beta<=0.5 vs beta=0.75\
    \ oscillation diagnostic 2611.21542) and carried V824 shadows (2609.30811, 2602.20151, 2512.09850, 2603.24704).\n6. Seal\
    \ block-14 fitted online heads (online_heads_reference for Exp9771) and blind TEST300 predictions (online_prediction_seal_reference).\
    \ Record monotonic phase_timings_s and runner_identity. Emit online_predictions_ready_score=1 (honest_verdict=complete_positive_v825_shifted_learning,\
    \ verdict_class=positive) iff all arms, E2E-020 recovery, and seals pass.\nMODEL_SPECS: []. Requested inference_substrate_class:\
    \ no_model_load. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`)\
    \ at each phase boundary, before and after every call that can take minutes (model load, forward pass, benchmark, or subprocess),\
    \ and inside any long loop with a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over\
    \ 200 lines in chunks of at most 200 lines with a progress message between tool calls. Never write one huge file in one\
    \ tool call.\n2. Update openspec/capabilities/research-reporting/spec.md with REQ-REPORT-9769-* and SCENARIO-REPORT-9769-*.\n\
    3. Implement the four V825-owned files in <=200-line chunks with zero wall-clock test assertions and 100.0 percent owned\
    \ statement coverage.\n4. Run shifted-stream online learning + real E2E-020 exit-73 crash recovery + shadow evaluation\
    \ on CPU.\n5. Run gating checks (owned pytest + 100.0 percent coverage, AST zero pre-existing importers, ruff check/format,\
    \ strict mypy, spec coverage, cold replay), then a 300s non-blocking health_run.\n6. Run scripts/adversarial_verify.py\
    \ and scripts/verdict_row_consistency_lint.py --strict, publish atomically (<10 MB primary JSON), and reconcile docs.\n\
    \nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9769), milestone (2026.12.825), task_id (exp9769-shifted-stream-self-learning),\
    \ run_date, duration_s, phase_timings_s, runner_identity, task_classification (synthesis_only), random_seed, reproducibility_checksum,\
    \ MODEL_SPECS ([]), inference_substrate (cpu_shifted_stream_self_learning_v825), inference_substrate_class (no_model_load),\
    \ generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n- health_run: object with\
    \ ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v825_shifted_learning\
    \ or complete_null_v825_shifted_learning.\n- verdict_class: positive | null | disqualified | blocked | partial.\n- online_predictions_ready_score:\
    \ integer 0/1.\n- test300_labels_accessed (false), e2e_020_recovery_passed (true), e2e_020_exit_code (73), e2e_020_resume_max_abs_diff\
    \ (0.0), cal150_update_acceptance, shadow_diagnostics, online_heads_reference, online_prediction_seal_reference, rows,\
    \ per_unit_rows, gate_check_summary, owned_statement_coverage, preconditions_checked, sample_size_budget, current_work_receipts.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9769_v825_shifted_stream_self_learning.py\
    \ --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9770-prospective-decision-audit
  title: 'Exp9770: One-shot sealed audit of prospective localized_contrastive_energy vs matched probability_length_rich and
    energy_donor on unexposed HaluEval/general TEST300 (N=300 independent queries), cross-domain shifted learning audit, and
    V825 conformal shadows'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.825
  deliverable: results/experiment_9770_v825_prospective_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9767-halueval-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9768-prospective-contrastive-energy
    artifact_field: static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp9769-shifted-stream-self-learning
    artifact_field: online_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nV824 (2026.12.824) completed all 13 tasks cleanly in 119.0 min\
    \ with zero adversarial flags (results/operational_retro_2026_12_824.json, sha256:44f7111dabe09c1e27dc8c5eb76a40f32800971093949e63efd66e0372dadd41):\n\
    - Exp9747 (sha256:b8bccf6be3a5556b3962c6acfb9669bd0ce7cb8c915ee9a94c10efcc1ee8c1d0, 772.0s): PASSED (contract_ready_score=1,\
    \ v823_lineage_retained_score=1, v822_lineage_retained_score=1, read-only historical_contract_inputs.py, 8/8 gating checks).\n\
    - Exp9748 (sha256:3bff26ee4d84b3745d63b86417569cac3e0fe19b407e4828fe438d02413ab172, 815.3s): PASSED (runtime_determinism_ready_score=1,\
    \ pad1024_ready_score=1, execution_mode=single_pass). GPU1 flash_attn=True with GGML_CUDA_DISABLE_GRAPHS=1 and CUBLAS_WORKSPACE_CONFIG=:4096:8\
    \ permanently eliminated the llama.cpp 0.3.33 qwen35 CUDA race (0/200 at L_pad=256, 0/30 at L_pad=1024, 0.0 3-process\
    \ parity, isolated CPU alignment N=449 r>=0.9980, and >3,100 consecutive glitch-free single-pass forwards across Exp9748,\
    \ Exp9751-Exp9753, and Exp9758).\n- Exp9749 (sha256:57564c67ed8037ffab7c2316db4fd06a7625bc43041c05db8387ea3b694fe724,\
    \ 209.4s): PASSED (victris_v25_ready_score=1, verdict_class=null offline, 25 generations).\n- Exp9750-Exp9754 (sha256:5b9a8c5319d5c38c70c1cce6e12dfd7ae1245e052f835bb158502d76465f55c0,\
    \ 564d50f8eb8fd41516c02535cb64841bac549b0588d8ea9955915ee6c057d592, 79ea190cad16a6ecb6977f69ed22b668d6198708f7b64620b053b8ed4d5f19b2,\
    \ 301e48b7926bcd5f447612b91563e75bab476877a27e3230e117772c6fde6dd0, 464b75c7742333a94811452410a9a90c803a2a5476f57557982a8a649cf83593):\
    \ ALL FIVE PASSED (300 unexposed RAGTruth test source_ids, 900 answers, max_abs_recompute_diff=0.0 on 90 raw logit tensors).\n\
    - Exp9755-Exp9757 (sha256:89c07cce2e399e42669f09492464fbe51336f28d6994147c40a55a7eda9755d8, 2ec5d528444d2458793bcbcb7f1150b6d808aa8d5492a9e8ffc25a8aca520c41,\
    \ 89e391681a0374b6f12be93aa37e9d1e1c9bcb9d9694ecc6e7188ce931f869ad): Static/online fits passed; one-shot TEST100 audit\
    \ returned honest null (independent_generalization_score=0, prospective_energy_increment_score=0, lowdim_learning_signal_score=0).\
    \ Forensic audit showed three causes: (1) Exp9126 global-mean raw_energy reduced to 3 non-constant scalars (no_adjacent_pair=0\
    \ constant; within-task mean_absolute_spill near chance 0.496-0.543 because global averaging washed out localized spans),\
    \ so raw_energy (0.7851/0.1806) tied probability_length (0.7901/0.1776); (2) Data2txt 82.1 percent vs QA 25.5 percent\
    \ and Summary 22.2 percent base-rate skew created Simpson's paradox (+10pp pooled vs within-task); and (3) IID STREAM150\
    \ had zero distribution shift from TRAIN150.\n- Exp9758 (sha256:ac48dd3cf64f9910e07ccc14b9137b15abc6d24a3e66a3040e2f9a6e2cdee281,\
    \ 1204.9s, zero flags): Achieved max_cross_process_prob_diff=0.0 across 3,960 rows (0/1980 glitches across 3 fresh processes,\
    \ warm_uncached 0.428s/call, cached_head_only 0.063ms/call), failing service_cost_ready_score=0 solely because flash_attn=True\
    \ GPU1 outputs were checked against V822 Exp9730/Exp9731 flash_attn=False GPU0 expected probabilities (183/1980 within\
    \ 1e-6).\n- Exp9759 (sha256:8653d18b2f2a2554e69c7990acadca2ab25c52cd19185bab6d113dc3c12ad9a1, 200.0s): PASSED (reconciliation_ready_score=1,\
    \ verdict_class=positive).\n\nV824 is preserved byte-for-byte in openspec/change-proposals/research-roadmap-v824-preserved-20261203.md\
    \ (sha256:a66e39a86c206232d39ad8516d632259a39e380f6f1434fc487cc56a852d1a65) and openspec/change-proposals/research-roadmap-v824-queue-preserved-20261203.yaml\
    \ (sha256:8bc49c4d831e77b2d09b5b162c9667d0aba8c12ecb44c694c2917834ec9e8122), alongside openspec/change-proposals/v824-contract-inputs.json\
    \ (sha256:3edc241dc4cfce83639d6350cd77bb7dcc45060450e899285c5d9e8ecfc4d328) and openspec/change-proposals/v824-capstone-inputs.json\
    \ (sha256:de3027abb531bdae48dea08f5ba765a4779326dbb6ce32fbb7c7b3af96427e2e).\n\nExp9768 sealed blind static predictions\
    \ for all 8 arms on unexposed HaluEval/general TEST300 (N=300 independent human-labeled queries). Exp9769 sealed blind\
    \ shifted-stream online learning predictions at fixed block 14 (no snapshot cherry-picking). Exp9770 authenticates both\
    \ prediction seals BEFORE opening Exp9763's TEST300 labels once, performs 10,000 paired independent-query bootstrap draws\
    \ (two-sided 95 percent CI, tail=0.025), tests whether localized_contrastive_energy closes GAP-ORACLE-DISTINCT against\
    \ fair matched probability_length_rich and energy_donor, audits cross-domain continuous self-learning, and reports per-length-tertile\
    \ slices plus V825 shadows and deferred reference leads (Mycelium, Paraphrase-Aware Conformal, PremiseCheck, CorVer, Conformal\
    \ Thinking, CREDO, Conformal Regret Calibration).\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy\
    \ overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts,\
    \ including contract_ready_score and every other *_ready_score, depend only on checks of the code that this milestone\
    \ creates or changes. Those checks include every existing test that imports a changed module. If there is nothing to check,\
    \ or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\
    \ suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact field health_run\
    \ is required: record what ran, and every failure and timeout. A health run result never changes a gate, a verdict, or\
    \ a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never\
    \ part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a\
    \ gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- results/experiment_9763_v825_halueval_general_cohort_authority.json\
    \ (READ-ONLY preregistered_protocol and evaluator_label_reference)\n- results/experiment_9767_v825_halueval_admission.json\n\
    - results/experiment_9768_v825_prospective_contrastive_energy.json (READ-ONLY prediction_seal_reference)\n- results/experiment_9769_v825_shifted_stream_self_learning.json\
    \ (READ-ONLY online_prediction_seal_reference)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9770:\
    \ Execute the one-shot sealed TEST300 audit for V825 prospective localized contrastive energy and cross-domain continuous\
    \ self-learning. Deliver results/experiment_9770_v825_prospective_decision_audit.json.\n1. Create ONLY new V825-owned\
    \ files (NEVER import Exp9768 or Exp9769 Python modules — read their JSON artifacts/seals only! Use AST importer gate\
    \ and local test fixtures):\n   - python/carnot/reporting/prospective_audit_v825_9770.py\n   - scripts/experiments/experiment_9770_v825_prospective_decision_audit.py\n\
    \   - tests/python/test_prospective_audit_v825_9770.py\n2. Authenticate Exp9767, Exp9768 prediction_seal_reference, and\
    \ Exp9769 online_prediction_seal_reference BEFORE reading Exp9763's TEST300 labels.\n3. Evaluate all 8 static arms on\
    \ TEST300 (N=300 independent queries): AUROC, Brier score, Murphy reliability/resolution/uncertainty decomposition (exact\
    \ unique forecast groups, murphy_residual < 1e-12), half_coverage_error, acceptance_rate, and accepted_error.\n4. Run\
    \ 10,000 paired independent-query bootstrap draws (seed=8259770, tail=0.025) for pre-registered primary localized_contrastive_energy\
    \ vs:\n   - (a) probability_length_rich (fair matched control), and\n   - (b) energy_donor (donor-label control).\n  \
    \ Set prospective_energy_increment_score=1 iff localized_contrastive_energy beats BOTH controls on Brier (lower CI95 >\
    \ 0) AND AUROC (lower CI95 > 0) with non-degraded accepted_error; set independent_generalization_score=1 iff prospective_energy_increment_score==1\
    \ AND cohort independence checks pass.\n5. Audit cross-domain continuous self-learning at fixed block 14 on TEST300 (no\
    \ snapshot selection!): compare adaptive_localized_energy, energy_scale_bias, and promptshift_weighted_energy vs frozen_ragtruth_prior\
    \ and donor_label_energy with 10,000 paired draws; set shifted_learning_signal_score=1 iff at least one low-dim adaptive\
    \ arm beats BOTH frozen_ragtruth_prior AND donor_label_energy with CI95 excluding 0 on Brier and passes CAL150 guard acceptance.\
    \ Also report legacy_learning_signal_score and length-tertile slices (short/medium/long responses).\n6. Record descriptive\
    \ V825 conformal shadow metrics (DASC 2606.15953, PromptShift-CRC 2606.15964, 2607.26577, 2611.21542) and deferred post-cohort\
    \ leads (Mycelium, Paraphrase-Aware Conformal, PremiseCheck, CorVer, Conformal Thinking, CREDO, Conformal Regret Calibration).\n\
    7. Record monotonic phase_timings_s and runner_identity. Emit honest_verdict=complete_positive_v825_decision_audit (verdict_class=positive)\
    \ iff independent_generalization_score==1 OR shifted_learning_signal_score==1, else complete_null_v825_decision_audit\
    \ (verdict_class=null). Always emit per_unit_rows covering all 300 TEST300 items so every aggregate is independently recheckable!\n\
    MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit\
    \ a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after every call that can take\
    \ minutes (model load, forward pass, benchmark, or subprocess), and inside any long loop with a 60-second heartbeat so\
    \ every silence gap stays below 600 seconds. Write any file over 200 lines in chunks of at most 200 lines with a progress\
    \ message between tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9770-* and SCENARIO-REPORT-9770-*.\n3. Implement the three V825-owned files in <=200-line chunks with\
    \ zero wall-clock test assertions and 100.0 percent owned statement coverage.\n4. Run the one-shot sealed audit on CPU,\
    \ verify seal authentication preceded label read, and verify exact row-to-aggregate consistency.\n5. Run gating checks\
    \ (owned pytest + 100.0 percent coverage, AST zero pre-existing importers, ruff check/format, strict mypy, spec coverage,\
    \ cold replay), then a 300s non-blocking health_run.\n6. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py\
    \ --strict, publish atomically (<10 MB primary JSON via sidecars), and reconcile docs.\n\nREQUIRED ARTIFACT FIELDS:\n\
    - experiment_id (9770), milestone (2026.12.825), task_id (exp9770-prospective-decision-audit), run_date, duration_s, phase_timings_s,\
    \ runner_identity, task_classification (synthesis_only), random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate\
    \ (cpu_prospective_decision_audit_v825), inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle\
    \ (false).\n- gate_policy: current_milestone_only_v1.\n- health_run: object with ran, passed, failed, timeouts, wall_time_s,\
    \ affects_gate=false.\n- honest_verdict: complete_positive_v825_decision_audit or complete_null_v825_decision_audit.\n\
    - verdict_class: positive | null | disqualified | blocked | partial.\n- audit_complete_score: integer 0/1.\n- prospective_energy_increment_score:\
    \ integer 0/1.\n- independent_generalization_score: integer 0/1.\n- shifted_learning_signal_score: integer 0/1.\n- legacy_learning_signal_score:\
    \ integer 0/1.\n- static_metrics, primary_bounds, secondary_bounds, length_tertile_slices, learning_bounds, learning_endpoint,\
    \ shadow_diagnostics, deferred_leads, rows, per_unit_rows, gate_check_summary, owned_statement_coverage, preconditions_checked,\
    \ sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u\
    \ scripts/experiments/experiment_9770_v825_prospective_decision_audit.py --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9771-complete-cost
  title: 'Exp9771: Close complete-service cost cleanly on Exp9761 flash_attn=True L_pad=512 native V825 heads (3 fresh processes,
    0.0 cross-process drift, 100 percent exact probability parity, zero SUBSTRATE_CLASS_MISMATCH) + V825 guard overhead &
    CPC (2610.31339)/Analogue-KAN (2602.07518)/SVGP-KAN hardware limits'
  phase: 4
  track: infrastructure
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.825
  deliverable: results/experiment_9771_v825_complete_cost.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9761-pad512-runtime-determinism
    artifact_field: pad512_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9768-prospective-contrastive-energy
    artifact_field: static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp9769-shifted-stream-self-learning
    artifact_field: online_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nV824 (2026.12.824) completed all 13 tasks cleanly in 119.0 min\
    \ with zero adversarial flags (results/operational_retro_2026_12_824.json, sha256:44f7111dabe09c1e27dc8c5eb76a40f32800971093949e63efd66e0372dadd41):\n\
    - Exp9747 (sha256:b8bccf6be3a5556b3962c6acfb9669bd0ce7cb8c915ee9a94c10efcc1ee8c1d0, 772.0s): PASSED (contract_ready_score=1,\
    \ v823_lineage_retained_score=1, v822_lineage_retained_score=1, read-only historical_contract_inputs.py, 8/8 gating checks).\n\
    - Exp9748 (sha256:3bff26ee4d84b3745d63b86417569cac3e0fe19b407e4828fe438d02413ab172, 815.3s): PASSED (runtime_determinism_ready_score=1,\
    \ pad1024_ready_score=1, execution_mode=single_pass). GPU1 flash_attn=True with GGML_CUDA_DISABLE_GRAPHS=1 and CUBLAS_WORKSPACE_CONFIG=:4096:8\
    \ permanently eliminated the llama.cpp 0.3.33 qwen35 CUDA race (0/200 at L_pad=256, 0/30 at L_pad=1024, 0.0 3-process\
    \ parity, isolated CPU alignment N=449 r>=0.9980, and >3,100 consecutive glitch-free single-pass forwards across Exp9748,\
    \ Exp9751-Exp9753, and Exp9758).\n- Exp9749 (sha256:57564c67ed8037ffab7c2316db4fd06a7625bc43041c05db8387ea3b694fe724,\
    \ 209.4s): PASSED (victris_v25_ready_score=1, verdict_class=null offline, 25 generations).\n- Exp9750-Exp9754 (sha256:5b9a8c5319d5c38c70c1cce6e12dfd7ae1245e052f835bb158502d76465f55c0,\
    \ 564d50f8eb8fd41516c02535cb64841bac549b0588d8ea9955915ee6c057d592, 79ea190cad16a6ecb6977f69ed22b668d6198708f7b64620b053b8ed4d5f19b2,\
    \ 301e48b7926bcd5f447612b91563e75bab476877a27e3230e117772c6fde6dd0, 464b75c7742333a94811452410a9a90c803a2a5476f57557982a8a649cf83593):\
    \ ALL FIVE PASSED (300 unexposed RAGTruth test source_ids, 900 answers, max_abs_recompute_diff=0.0 on 90 raw logit tensors).\n\
    - Exp9755-Exp9757 (sha256:89c07cce2e399e42669f09492464fbe51336f28d6994147c40a55a7eda9755d8, 2ec5d528444d2458793bcbcb7f1150b6d808aa8d5492a9e8ffc25a8aca520c41,\
    \ 89e391681a0374b6f12be93aa37e9d1e1c9bcb9d9694ecc6e7188ce931f869ad): Static/online fits passed; one-shot TEST100 audit\
    \ returned honest null (independent_generalization_score=0, prospective_energy_increment_score=0, lowdim_learning_signal_score=0).\
    \ Forensic audit showed three causes: (1) Exp9126 global-mean raw_energy reduced to 3 non-constant scalars (no_adjacent_pair=0\
    \ constant; within-task mean_absolute_spill near chance 0.496-0.543 because global averaging washed out localized spans),\
    \ so raw_energy (0.7851/0.1806) tied probability_length (0.7901/0.1776); (2) Data2txt 82.1 percent vs QA 25.5 percent\
    \ and Summary 22.2 percent base-rate skew created Simpson's paradox (+10pp pooled vs within-task); and (3) IID STREAM150\
    \ had zero distribution shift from TRAIN150.\n- Exp9758 (sha256:ac48dd3cf64f9910e07ccc14b9137b15abc6d24a3e66a3040e2f9a6e2cdee281,\
    \ 1204.9s, zero flags): Achieved max_cross_process_prob_diff=0.0 across 3,960 rows (0/1980 glitches across 3 fresh processes,\
    \ warm_uncached 0.428s/call, cached_head_only 0.063ms/call), failing service_cost_ready_score=0 solely because flash_attn=True\
    \ GPU1 outputs were checked against V822 Exp9730/Exp9731 flash_attn=False GPU0 expected probabilities (183/1980 within\
    \ 1e-6).\n- Exp9759 (sha256:8653d18b2f2a2554e69c7990acadca2ab25c52cd19185bab6d113dc3c12ad9a1, 200.0s): PASSED (reconciliation_ready_score=1,\
    \ verdict_class=positive).\n\nV824 is preserved byte-for-byte in openspec/change-proposals/research-roadmap-v824-preserved-20261203.md\
    \ (sha256:a66e39a86c206232d39ad8516d632259a39e380f6f1434fc487cc56a852d1a65) and openspec/change-proposals/research-roadmap-v824-queue-preserved-20261203.yaml\
    \ (sha256:8bc49c4d831e77b2d09b5b162c9667d0aba8c12ecb44c694c2917834ec9e8122), alongside openspec/change-proposals/v824-contract-inputs.json\
    \ (sha256:3edc241dc4cfce83639d6350cd77bb7dcc45060450e899285c5d9e8ecfc4d328) and openspec/change-proposals/v824-capstone-inputs.json\
    \ (sha256:de3027abb531bdae48dea08f5ba765a4779326dbb6ce32fbb7c7b3af96427e2e).\n\nIn V824, Exp9758 proved max_cross_process_prob_diff=0.0\
    \ across 3,960 rows (0/1980 glitches across 3 fresh GPU1 processes) with zero adversarial flags, and failed service_cost_ready_score=0\
    \ ONLY because it compared flash_attn=True GPU1 probabilities against V822's legacy flash_attn=False GPU0 expected probabilities\
    \ (183/1980 matched within 1e-6).\nExp9771 closes service_cost_ready_score=1 cleanly by benchmarking complete end-to-end\
    \ service cost on V825's OWN flash_attn=True L_pad=512-native heads (Exp9768 static + Exp9769 shifted-stream online) across\
    \ 3 fresh GPU1 processes on 100 fixed TEST300 items (300 cold/warm dual-pass L_pad=512 calls = 600 GPU1 forwards total,\
    \ ~9 min — well under Exp9758's 20-min wall time!).\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy\
    \ overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts,\
    \ including contract_ready_score and every other *_ready_score, depend only on checks of the code that this milestone\
    \ creates or changes. Those checks include every existing test that imports a changed module. If there is nothing to check,\
    \ or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\
    \ suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact field health_run\
    \ is required: record what ran, and every failure and timeout. A health run result never changes a gate, a verdict, or\
    \ a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never\
    \ part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a\
    \ gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- results/experiment_9761_v825_pad512_runtime_determinism.json\
    \ (READ-ONLY qualified_runtime_config_pad512)\n- results/experiment_9768_v825_prospective_contrastive_energy.json (READ-ONLY\
    \ heads_reference and prediction_seal_reference)\n- results/experiment_9769_v825_shifted_stream_self_learning.json (READ-ONLY\
    \ online_heads_reference and online_prediction_seal_reference)\n- results/experiment_9758_v824_complete_cost.json (READ-ONLY\
    \ reference schema)\n- python/carnot/infra/gpu_lease.py (READ-ONLY exclusive GpuLease)\n- openspec/capabilities/research-reporting/spec.md\n\
    \nTASK:\n\nExp9771: Measure complete end-to-end dual-pass L_pad=512 service cost, durable adaptation cost, V825 conformal\
    \ guard overhead, Amdahl ceilings, and external hardware operation limits on Exp9761's verified flash_attn=True runtime\
    \ with native V825 heads. Deliver results/experiment_9771_v825_complete_cost.json.\n1. Create ONLY new V825-owned files\
    \ (NEVER import Exp9768/Exp9769/Exp9758 Python modules — read JSON artifacts only! Use AST importer gate and local test\
    \ fixtures):\n   - python/carnot/reporting/complete_cost_v825_9771.py\n   - scripts/experiments/experiment_9771_v825_complete_cost.py\n\
    \   - tests/python/test_complete_cost_v825_9771.py\n2. Authenticate Exp9761, Exp9768, and Exp9769. Select the first 100\
    \ TEST300 items deterministically (zero label access needed).\n3. Under exclusive GpuLease across 3 fresh subprocesses\
    \ on GPU1 (Exp9761 flash_attn=True single_pass L_pad=512 config, generated_tokens=0):\n   - Measure cold_load (3 processes),\
    \ warm_uncached dual-pass end-to-end (3 processes x 100 items = 300 dual-pass calls = 600 live forwards -> exact probabilities\
    \ for localized_contrastive_energy + adaptive_localized_energy), and cached_head_only (3 processes x 100 items = 300 cached\
    \ head evaluations).\n   - Verify BOTH: (a) max_cross_process_prob_diff == 0.0 across all 3 fresh processes, AND (b) max_expected_prob_diff\
    \ <= 1e-6 against Exp9768/Exp9769 sealed TEST300 predictions (100 percent exact parity on flash_attn=True native heads!).\n\
    4. Measure durable E2E-020 online adaptation step cost and per-tick CPU overhead of V825 conformal guards (DASC 2606.15953,\
    \ PromptShift-CRC 2606.15964, Simultaneous Coverage-Efficiency 2607.26577, Phase-Transition beta<=0.5 2611.21542) and\
    \ compute exact Amdahl necessary-condition ceilings 1/(1-f) for 10x and 100x speedup targets (clearly noting forward-pass\
    \ LLM logit extraction dominates total wall time).\n5. Record V825 verified external hardware and library operation-mapping\
    \ leads (external leads only; zero local FPGA, ASIC, analogue, or TSU speedup claims): Continuous-State Probabilistic\
    \ Computer FPGA (arXiv:2610.31339), Physical Analogue KAN (arXiv:2602.07518), SVGP-KAN (arXiv:2512.05306), Parallel Inertia\
    \ PIM (2604.17109), Multi-FPGA Sparse NQS Boltzmann (2512.24558), srigas/jaxKAN, avitai/artifex, edisanch/extropic-thrml-exploration,\
    \ Extropic THRML/Z1, Logical Intelligence Kona/Aleph.\n6. Record explicit monotonic phase_timings_s (queue_s, model_load_s,\
    \ inference_s, adaptation_cost_s, validation_s, artifact_write_s), runner_identity, concurrent_model_count=1, and gpu_telemetry\
    \ (explicit status=\"unavailable\" if monitor absent).\n7. CRITICAL VERDICT RULE: After live GPU forwards, NEVER emit\
    \ blocked_*. Emit complete_positive_v825_complete_cost (verdict_class=positive, service_cost_ready_score=1, adaptation_cost_ready_score=1,\
    \ cost_inventory_ready_score=1) iff all 300 dual-pass calls match bit-exact across 3 processes AND within 1e-6 of native\
    \ expected heads; else complete_null_v825_complete_cost (verdict_class=null).\nMODEL_SPECS: [unsloth/Qwen3.8-27B-GGUF\
    \ Q4_K_M]. Requested inference_substrate_class: model_load_no_generation. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1.\
    \ Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after every call that can\
    \ take minutes (model load, forward pass, benchmark, or subprocess), and inside any long loop with a 60-second heartbeat\
    \ so every silence gap stays below 600 seconds. Write any file over 200 lines in chunks of at most 200 lines with a progress\
    \ message between tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9771-* and SCENARIO-REPORT-9771-*.\n3. Implement the three V825-owned files in <=200-line chunks with\
    \ zero wall-clock test assertions and 100.0 percent owned statement coverage.\n4. Run 3-process live GPU1 service-cost\
    \ measurement under exclusive GpuLease, printing progress every 10 items per process (stopping measurement by 3300s if\
    \ needed).\n5. Run gating checks (owned pytest + 100.0 percent coverage, AST zero pre-existing importers, ruff check/format,\
    \ strict mypy, spec coverage, cold replay), then a 300s non-blocking health_run.\n6. Run scripts/adversarial_verify.py\
    \ and scripts/verdict_row_consistency_lint.py --strict, publish atomically (<10 MB primary JSON via sidecars), and reconcile\
    \ docs.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9771), milestone (2026.12.825), task_id (exp9771-complete-cost),\
    \ run_date, duration_s, phase_timings_s, runner_identity, concurrent_model_count (1), gpu_telemetry, task_classification\
    \ (compute_bound), random_seed, reproducibility_checksum, MODEL_SPECS, inference_substrate (live_gpu_qwen38_27b_pad512_complete_cost),\
    \ inference_substrate_class (model_load_no_generation), requested_inference_substrate_class (model_load_no_generation),\
    \ generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n- health_run: object with\
    \ ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v825_complete_cost\
    \ or complete_null_v825_complete_cost.\n- verdict_class: positive | null | disqualified | blocked | partial.\n- service_cost_ready_score:\
    \ integer 0/1.\n- adaptation_cost_ready_score: integer 0/1.\n- cost_inventory_ready_score: integer 0/1.\n- execution_mode\
    \ (single_pass), max_cross_process_prob_diff, max_expected_prob_diff, compared_probability_rows, amdahl_target_requirements,\
    \ adaptation_cost_rows, hardware_operation_rows, v825_monitoring_cost_and_hardware_leads, rows, per_unit_rows, gate_check_summary,\
    \ owned_statement_coverage, preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9771_v825_complete_cost.py --date {date}\nDo\
    \ NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9772-capstone
  title: 'Exp9772: Reconcile thirteen V825 outcomes under current_milestone_only_v1, preserve V789-V824 lineage without modifying
    historical_contract_inputs.py, emit monotonic phase_timings_s, enforce <10 MB sidecar compactness, and freeze exact V826
    continuation boundaries'
  phase: 4
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.825
  deliverable: results/experiment_9772_v825_capstone.json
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nV824 (2026.12.824) completed all 13 tasks cleanly in 119.0 min\
    \ with zero adversarial flags (results/operational_retro_2026_12_824.json, sha256:44f7111dabe09c1e27dc8c5eb76a40f32800971093949e63efd66e0372dadd41):\n\
    - Exp9747 (sha256:b8bccf6be3a5556b3962c6acfb9669bd0ce7cb8c915ee9a94c10efcc1ee8c1d0, 772.0s): PASSED (contract_ready_score=1,\
    \ v823_lineage_retained_score=1, v822_lineage_retained_score=1, read-only historical_contract_inputs.py, 8/8 gating checks).\n\
    - Exp9748 (sha256:3bff26ee4d84b3745d63b86417569cac3e0fe19b407e4828fe438d02413ab172, 815.3s): PASSED (runtime_determinism_ready_score=1,\
    \ pad1024_ready_score=1, execution_mode=single_pass). GPU1 flash_attn=True with GGML_CUDA_DISABLE_GRAPHS=1 and CUBLAS_WORKSPACE_CONFIG=:4096:8\
    \ permanently eliminated the llama.cpp 0.3.33 qwen35 CUDA race (0/200 at L_pad=256, 0/30 at L_pad=1024, 0.0 3-process\
    \ parity, isolated CPU alignment N=449 r>=0.9980, and >3,100 consecutive glitch-free single-pass forwards across Exp9748,\
    \ Exp9751-Exp9753, and Exp9758).\n- Exp9749 (sha256:57564c67ed8037ffab7c2316db4fd06a7625bc43041c05db8387ea3b694fe724,\
    \ 209.4s): PASSED (victris_v25_ready_score=1, verdict_class=null offline, 25 generations).\n- Exp9750-Exp9754 (sha256:5b9a8c5319d5c38c70c1cce6e12dfd7ae1245e052f835bb158502d76465f55c0,\
    \ 564d50f8eb8fd41516c02535cb64841bac549b0588d8ea9955915ee6c057d592, 79ea190cad16a6ecb6977f69ed22b668d6198708f7b64620b053b8ed4d5f19b2,\
    \ 301e48b7926bcd5f447612b91563e75bab476877a27e3230e117772c6fde6dd0, 464b75c7742333a94811452410a9a90c803a2a5476f57557982a8a649cf83593):\
    \ ALL FIVE PASSED (300 unexposed RAGTruth test source_ids, 900 answers, max_abs_recompute_diff=0.0 on 90 raw logit tensors).\n\
    - Exp9755-Exp9757 (sha256:89c07cce2e399e42669f09492464fbe51336f28d6994147c40a55a7eda9755d8, 2ec5d528444d2458793bcbcb7f1150b6d808aa8d5492a9e8ffc25a8aca520c41,\
    \ 89e391681a0374b6f12be93aa37e9d1e1c9bcb9d9694ecc6e7188ce931f869ad): Static/online fits passed; one-shot TEST100 audit\
    \ returned honest null (independent_generalization_score=0, prospective_energy_increment_score=0, lowdim_learning_signal_score=0).\
    \ Forensic audit showed three causes: (1) Exp9126 global-mean raw_energy reduced to 3 non-constant scalars (no_adjacent_pair=0\
    \ constant; within-task mean_absolute_spill near chance 0.496-0.543 because global averaging washed out localized spans),\
    \ so raw_energy (0.7851/0.1806) tied probability_length (0.7901/0.1776); (2) Data2txt 82.1 percent vs QA 25.5 percent\
    \ and Summary 22.2 percent base-rate skew created Simpson's paradox (+10pp pooled vs within-task); and (3) IID STREAM150\
    \ had zero distribution shift from TRAIN150.\n- Exp9758 (sha256:ac48dd3cf64f9910e07ccc14b9137b15abc6d24a3e66a3040e2f9a6e2cdee281,\
    \ 1204.9s, zero flags): Achieved max_cross_process_prob_diff=0.0 across 3,960 rows (0/1980 glitches across 3 fresh processes,\
    \ warm_uncached 0.428s/call, cached_head_only 0.063ms/call), failing service_cost_ready_score=0 solely because flash_attn=True\
    \ GPU1 outputs were checked against V822 Exp9730/Exp9731 flash_attn=False GPU0 expected probabilities (183/1980 within\
    \ 1e-6).\n- Exp9759 (sha256:8653d18b2f2a2554e69c7990acadca2ab25c52cd19185bab6d113dc3c12ad9a1, 200.0s): PASSED (reconciliation_ready_score=1,\
    \ verdict_class=positive).\n\nV824 is preserved byte-for-byte in openspec/change-proposals/research-roadmap-v824-preserved-20261203.md\
    \ (sha256:a66e39a86c206232d39ad8516d632259a39e380f6f1434fc487cc56a852d1a65) and openspec/change-proposals/research-roadmap-v824-queue-preserved-20261203.yaml\
    \ (sha256:8bc49c4d831e77b2d09b5b162c9667d0aba8c12ecb44c694c2917834ec9e8122), alongside openspec/change-proposals/v824-contract-inputs.json\
    \ (sha256:3edc241dc4cfce83639d6350cd77bb7dcc45060450e899285c5d9e8ecfc4d328) and openspec/change-proposals/v824-capstone-inputs.json\
    \ (sha256:de3027abb531bdae48dea08f5ba765a4779326dbb6ce32fbb7c7b3af96427e2e).\n\nExp9772 is the unconditional V825 (2026.12.825)\
    \ capstone reconciling all 13 V825 tasks (Exp9760-Exp9772) honestly under gate_policy = current_milestone_only_v1, recomputing\
    \ stable historical publication gates G1-G4 via scripts/publication_gate.py --json, preserving V789-V824 lineage without\
    \ modifying historical_contract_inputs.py, and freezing exact honest continuation decisions for V826.\n\nVALIDATION GATE\
    \ POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task, in a prior milestone,\
    \ or in a reused module.\n1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend\
    \ only on checks of the code that this milestone creates or changes. Those checks include every existing test that imports\
    \ a changed module. If there is nothing to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct\
    \ consumer shards, historical shards, repository-wide suites) are a repository health run. Run it after the gating checks,\
    \ with a time limit. The artifact field health_run is required: record what ran, and every failure and timeout. A health\
    \ run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration)\
    \ is a reported measurement. It is never part of pass or fail, and new tests do not assert it. Exception: the external\
    \ Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum\
    \ duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v824_capstone_9759.py (READ-ONLY reference pattern — do NOT\
    \ modify historical_contract_inputs.py or any V824 file!)\n- openspec/change-proposals/v824-capstone-inputs.json\n- results/experiment_9759_v824_capstone.json\n\
    - scripts/publication_gate.py\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9772: Unconditionally\
    \ reconcile all 13 V825 outcomes (Exp9760-Exp9772), verify stable G1-G4 historical publication gates, preserve V789-V824\
    \ lineage data-driven, and freeze exact V826 continuation boundaries. Deliver results/experiment_9772_v825_capstone.json.\n\
    1. CRITICAL NON-MUTATION RULE: Do NOT modify python/carnot/reporting/historical_contract_inputs.py or any pre-existing\
    \ shared Python module. Create ONLY new V825-owned files (define local fixtures in tests; keep invocation scratch beside\
    \ explicit --output; use AST importer gate):\n   - python/carnot/reporting/v825_capstone_9772.py\n   - scripts/experiments/experiment_9772_v825_capstone.py\n\
    \   - tests/python/test_v825_capstone_9772.py\n   - openspec/change-proposals/v825-capstone-inputs.json\n2. Read every\
    \ V825 artifact (Exp9760-Exp9771) honestly from disk, recording exact SHA256, verdict_class, honest_verdict, readiness\
    \ scores, and disposition (passed | null | blocked | disqualified | missing). Never upgrade a null or blocked upstream\
    \ task into a win.\n3. Run scripts/publication_gate.py --json as a subprocess and embed its exact G1-G4 output and receipt\
    \ (do NOT emit deprecated publication_blocker_count!). Clearly separate historical FoVer paper_ready from current_science_paper_ready\
    \ (true iff Exp9770 independent_generalization_score==1 AND Exp9771 service_cost_ready_score==1).\n4. Record explicit\
    \ continuation_decisions for all five branches (pad512_runtime, halueval_contrastive_energy, shifted_stream_learning,\
    \ victris_v26, complete_cost) with exact reopen conditions for V826.\n5. Record monotonic phase_timings_s and runner_identity,\
    \ offload bulky tables to hashed sidecars so results/experiment_9772_v825_capstone.json stays < 10,485,760 bytes, and\
    \ emit reconciliation_ready_score=1 (honest_verdict=complete_positive_v825_reconciliation, verdict_class=positive) iff\
    \ all V825-owned gating checks and cold replay pass.\nMODEL_SPECS: []. Requested inference_substrate_class: no_model_load.\
    \ generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary,\
    \ before and after every call that can take minutes (model load, forward pass, benchmark, or subprocess), and inside any\
    \ long loop with a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over 200 lines in\
    \ chunks of at most 200 lines with a progress message between tool calls. Never write one huge file in one tool call.\n\
    2. Update openspec/capabilities/research-reporting/spec.md with REQ-REPORT-9772-* and SCENARIO-REPORT-9772-*.\n3. Implement\
    \ the four V825-owned files in <=200-line chunks with zero wall-clock test assertions and 100.0 percent owned statement\
    \ coverage.\n4. Run reconciliation on CPU, recompute G1-G4 via scripts/publication_gate.py --json, and verify preserved-path\
    \ relocation safety for future V826 rollover.\n5. Run gating checks (owned pytest + 100.0 percent coverage, AST zero pre-existing\
    \ importers, ruff check/format, strict mypy, spec coverage, cold replay), then a 600s non-blocking health_run.\n6. Run\
    \ scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict, publish atomically, and reconcile\
    \ openspec/, _bmad/traceability.md, ops/status.md, and ops/changelog.md.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id\
    \ (9772), milestone (2026.12.825), task_id (exp9772-capstone), run_date, duration_s, phase_timings_s, runner_identity,\
    \ task_classification (synthesis_only), random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_v825_capstone_reconciliation),\
    \ inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v825_reconciliation\
    \ or complete_disqualified_v825_reconciliation.\n- verdict_class: positive | disqualified | blocked | null | partial.\n\
    - reconciliation_ready_score: integer 0/1.\n- publication_gates (G1-G4 from publication_gate.py --json), current_science_paper_ready,\
    \ outcome_rows (13 rows), continuation_decisions, pad512_runtime_summary, halueval_science_summary, shifted_learning_summary,\
    \ victris_summary, cost_summary, preserved_v824_reference, rows, per_unit_rows, gate_check_summary, owned_statement_coverage,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_9772_v825_capstone.py --date {date}\nDo NOT push. Do NOT modify scripts/research_conductor.py."
```
