# Carnot Research Roadmap v844: V843 Retained L_pad=1024 GPU1 Runtime (Exp9981), Unopened 100%-Official-Holdout lettucedetect-wikipedia Cohort Authority (Exp9994, 900 Items, 91.78% >512 Tokens), & 12-Source Transfer Heads (Exp9987 ACL through Exp9799 General), Nested-shard_spec TAUTOLOGY-Clean 3-Shard L_pad=1024 Logits (Fixing V843 Exp9996-Exp9998 Top-Level slice_start/slice_end Collision with <=1e-12 Cross-Run Parity & Sidecar Atomic Resume) & 900-Item Admission, Sealed Official TEST300 Audit + Smoothed Conformal Testing (arXiv:2611.27315) + TOUCKAN alpha=0.10 Replication, Cross-Length vs Cross-Domain Shifted Self-Learning (FEVER L_pad=512 vs ACL L_pad=1024 -> Wikipedia L_pad=1024 with Configuration-Shift 2608.01460 & PACE Shadows), Qualified Native L_pad=1024 Service Cost & Zero-Unsafe 23-Head Pure-Rust Parity, Dedicated 13-Benchmark Cross-Domain & Cross-Length Regime Synthesis (V828-V844, N=3,800), and Victris v45 (Configuration-Shift Recalibration 2608.01460 / Multi-Agent Score-Mechanism Shift / CRAM / TRACT)

**Milestone:** 2026.12.844
**Created:** 2026-12-09 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.12.843, complete (`experiments_completed=7` in `results/operational_retro_2026_12_843.json`, `sha256:fb6fe7090f811cea13232f1f39eb4168574317142a3c16191d3528dc7309f6ee`, `130.5 min` total). Four non-shard tasks passed cleanly under `gate_policy = current_milestone_only_v1` with `identity_issues=[]`: `Exp9993` contract (`contract_ready_score=1`), `Exp9994` **`lettucedetect-wikipedia` 100%-official-holdout 900-item cohort authority** (`wiki_cohort_authority_ready_score=1`, `300/300` official `test-00000` rows in `TEST300`, `91.78%` >512 tokens, `prior_exposure_overlap_count=0`, `100.0%` coverage, `cold_replay` exit `0`, **`evaluator_vault_unopened=true`**), `Exp9995` Victris `v44_exp9995` (`victris_v44_ready_score=1`, offline `null`, `max_tick_ms=0.5225`, external 1000 ms budget passed), and `Exp10005` capstone (`reconciliation_ready_score=1`, `verdict_class="blocked"`, `paper_ready=true`, `unmet_gates=[]`, `identity_issues=[]`). Forensic audit isolated ONE exact mechanical schema defect across `Exp9996`, `Exp9997`, and `Exp9998`: all three finished 100 percent of their live GPU1 work (`300` items, `600` forwards, `30` raw `.npy` pairs, `spot_check_max_abs_logit_error=0.0`, `checkpoint_resume max_abs_diff=0.0`, `label_access_count=0`, `100.0%` coverage, `cold_replay` exit `0`, `9/10` gates passed) and disqualified solely on `adversarial_verify.py` `CRITICAL: TAUTOLOGY` because top-level integer `slice_start` and `slice_end` (`0/300`, `300/600`, `600/900`) numerically matched `item_count=300`, `shard_item_count=300`, and `live_forward_count=600`. `Exp9999`–`Exp10004` pre-gate blocked cleanly with zero wasted GPU time, keeping `Exp9994`'s `TEST300` vault strictly unopened. V844 retains passed `Exp9994` directly (15 retained passed upstream assets), fixes the TAUTOLOGY collision mechanically via nested `shard_spec` + a 3-range `adversarial_verify.py` unit test, completes the full `lettucedetect-wikipedia` audit + qualified native `L_pad=1024` service cost + 23-head zero-unsafe pure-Rust parity, advances Victris to `v45_exp10007`, and uses the freed 13th slot (`Exp10017`) for Carnot's dedicated SHA256-authenticated **13-Benchmark Cross-Domain & Cross-Length Configuration-Shift Regime Synthesis (`V828`–`V844`, `N=3,800` sealed `TEST` items)**.
**Execution contract:** Exactly **13 tasks, Exp10006 through Exp10018**, in the order below, across **four phases**. The full embedded YAML contract below equals `research-roadmap-next.yaml` byte for byte, including prompts, gates, and model metadata.

The [V843 preserved queue](research-roadmap-v843-queue-preserved-20261209.yaml) (`sha256:bfa471177254d58559f6f97679c97e47a604e0a2c86672d6c9f4fb11e0134878`) and [V843 preserved design](research-roadmap-v843-preserved-20261209.md) (`sha256:fa28519dd92a608f0b69fa1983a8b2e8c3e2b38097c60f19c16b1d6a47634ad7`) are saved byte for byte alongside `openspec/change-proposals/v843-contract-inputs.json` (`sha256:24fe3eaf3d9dcfa3716fdb7e96afb35b6d02ab857ef36f0ead409b0c4395e9b4`), `openspec/change-proposals/v843-capstone-inputs.json` (`sha256:ca3a69277eadb868416606e7b82ff29f3e24c5bad4bf5dafbb9b0a4d28f366b8`), `results/operational_retro_2026_12_843.json` (`sha256:fb6fe7090f811cea13232f1f39eb4168574317142a3c16191d3528dc7309f6ee`), and all V843 artifacts (`Exp9993`–`Exp9998`, `Exp10005`). The active queue (`research-roadmap.yaml`), conductor (`scripts/research_conductor.py`), completion archive, and exclusion manifest stay unchanged.

## What V843 proved and why V844 advances the north star

| Experiment / Milestone | Observed outcome | What it does not establish |
|---|---|---|
| V843 Non-Shard Tasks (`Exp9993`, `Exp9994`, `Exp9995`, `Exp10005`) | **4 OF 4 PASSED CLEANLY (`identity_issues=[]`, G1–G4 all `true`):** `Exp9994` sealed `900` completely unexposed `lettucedetect-wikipedia` items (`300/300` official `test-00000` holdout in `TEST300`, `91.78%` >512 tokens, `answer_len_auroc=0.6047`, `ctx_len_auroc=0.5160`, `median_hallu_span_fraction=0.1723`, `evaluator_vault_unopened=true`); `Exp9995` qualified Victris `v44_exp9995` (`max_tick_ms=0.5225`, offline `null`, external 1000 ms budget passed). | `Exp9999`–`Exp10004` pre-gate blocked behind `Exp9996`–`Exp9998`, so the sealed official `TEST300` Wikipedia audit, Smoothed Conformal Testing (`2611.27315`), qualified `L_pad=1024` service cost, 23-head pure-Rust parity, and 13-benchmark synthesis (`N=3,800`) remain unmeasured. |
| V843 Wikipedia GPU1 Shards (`Exp9996`, `Exp9997`, `Exp9998`) | **100% LIVE GPU1 WORK CLEAN; SINGLE TOP-LEVEL SCHEMA DEFECT ISOLATED:** All three shards ran `600` live `L_pad=1024` GPU1 forwards (`1,800` total), wrote `30` raw `.npy` pairs (`90` total), verified `spot_check_max_abs_logit_error=0.0`, `checkpoint_resume max_abs_diff=0.0`, `label_access_count=0`, `100.0%` coverage, and `cold_replay` exit `0`. All three disqualified solely on `CRITICAL: TAUTOLOGY` from top-level `slice_start`/`slice_end` colliding with `item_count=300` / `shard_item_count=300` / `live_forward_count=600`. | Disqualified shards are never retained as passed authorities. V844 `Exp10008`–`Exp10010` nest shard bounds inside `shard_spec`, verify `<=1e-12` cross-run parity vs diagnostic `Exp9996`–`Exp9998`, offload checkpoint refs to a hashed sidecar, and unit-test `adversarial_verify.py` across all three shard ranges (`0:300`, `300:600`, `600:900`). |
| Multi-Benchmark Corpus (`V828`–`V842`, 12 Sealed Audits) | **12 SEALED BENCHMARKS COMPLETE (`N=3,500`):** `Exp9896` (`HaluEval/summarization`) won static (`+13.62pp` AUROC) and online (`+21.58pp`); `Exp9989` (`lettucedetect-acl`, first `L_pad=1024` audit) showed `touckan_energy` as sole `alpha=0.10` certifier (`61/300` at `3.28%`), `cgm_semantic_energy > cgm_prob_control` (`+5.74pp`), and `token_contrastive_energy > token_prob_entropy` (`+8.60pp`) while discrete `CiteGuard` hit `0/4,410` discoveries. | Retaining `Exp9994` frees the 13th slot (`Exp10017`) for a dedicated SHA256-authenticated 13-benchmark cross-domain AND cross-length synthesis (`L_pad=512` `k=11` vs `L_pad=1024` `k=2`, `N=3,800`), testing `2608.01460` configuration-shift coverage bounds and 3-corpus Span-FDR smoothing (`README`/`ACL`/`Wikipedia`). |

## Three biggest gaps between current state and PRD

1. **FR-12 / North Star (Execute Sealed 100%-Official-Holdout `lettucedetect-wikipedia` Audit Under TAUTOLOGY-Clean Nested-`shard_spec` Shards + Dedicated 13-Benchmark Cross-Domain & Cross-Length Regime Synthesis `N=3,800`):** Retained `Exp9994` holds `900` completely unexposed unique-context span-labeled Wikipedia items (`91.78%` >512 tokens, `300/300` official `test-00000` holdout in `TEST300`, `evaluator_vault_unopened=true`). `Exp10008`–`Exp10011` cleanly re-collect and admit all `900` items under the nested-`shard_spec` TAUTOLOGY fix (`<=1e-12` cross-run parity vs diagnostic `Exp9996`–`Exp9998`, `90`-pair float64 recompute `<=1e-12`). `Exp10012` and `Exp10014` seal and audit 23 item heads + 3 token/span heads, testing `touckan_energy` `alpha=0.10` replication, symmetric `CGM`, deterministic tie-block Smoothed Conformal Testing (`arXiv:2611.27315`) vs discrete `CiteGuard` Span-FDR, and `TRACT`-style length-tertile invariance. Using the freed 13th slot, `Exp10017` delivers Carnot's SHA256-authenticated **13-Benchmark Cross-Domain & Cross-Length Regime Synthesis (`V828`–`V844`, `N=3,800`)**, separating `L_pad=512` (`k=11`) vs `L_pad=1024` (`k=2`) under `arXiv:2608.01460` Configuration-Shift coverage bounds.
2. **FR-06 / FR-11 (Cross-Length `FEVER L_pad=512` vs Cross-Domain `ACL L_pad=1024 -> Wikipedia L_pad=1024` Shifted Self-Learning + Victris `v45_exp10007`):** `Exp10007` advances Victris to `v45_exp10007` with Configuration-Shift Bound-Inspired Recalibration & Fragility-Aware Calibration Ensembling (`arXiv:2608.01460`), Multi-Agent Score-Mechanism Shift Guard (`arXiv:2609.04445`), `CRAM` Recurrent Energy-Bound Controller, `TRACT` Invariance Guard, and 45-generation Conformal Elo under the external 1000 ms reply budget only. `Exp10013` directly contrasts same-domain shorter-context warm-start (`V831 FEVER L_pad=512`) vs same-length cross-domain warm-start (`V842 ACL L_pad=1024`) on `Wikipedia L_pad=1024` `STREAM360` with `KAN-CL`, non-interfering `2608.01460` Configuration-Shift + `PACE` + Cost-Aware ACI + `CPV` shadows, and real E2E-020 exit-73 recovery (`0.0` diff).
3. **FR-05 / FR-08 / NFR-01 / NFR-02 (First Qualified Native `L_pad=1024` Complete-Service Cost + Zero-Unsafe 23-Head + Token/Span Pure-Rust Parity + V843 Retro Telemetry Closure):** `Exp10015` closes Carnot's first admitted native `L_pad=1024` complete-service cost across 3 fresh GPU1 processes (`0.0` drift, `100%` parity, unit-tested `random_seed=10015`, direct-import strict `mypy`, controlled shared-prep A/B `0.0` diff, task-linked `gpu_telemetry`, structured dict `phase_timings_s`, and 2026 external HW/Rust map incl. `CN101` `2608.00754`, `Anechoic` `2610.13368`, `KANELÉ`, Extropic `Z1`/`THRML`, `Kona 1.0`/`Aleph`). `Exp10016` proves TAUTOLOGY-clean zero-unsafe pure-Rust parity (`crates/carnot-core/src/bin/contrastive_energy_10016.rs`, `<=1e-12` across `900` items, `23` item heads, `3` token/span heads, and all `Pure-CAL240` lanes including Smoothed Conformal Testing `2611.27315`, `0` unsafe).

The November 7 north star stays the oracle-distinct verifier. ARC stays opportunistic and is not scheduled in V844. Generator weights stay frozen.

## Research recorded before experiment design

The V844 scan in [research-references.md](../../research-references.md) checks all eight primary arXiv topics and all six secondary channels on 2026-12-09 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| *Conformalized Large Language Models under Configuration Shift* (Zhu, Yu, Staab, Dokania, Torr et al., [`arXiv:2608.01460`](https://arxiv.org/abs/2608.01460), Aug 2026) | Active bound-inspired recalibration & fragility-aware calibration ensemble in `Exp10007` (`v45_exp10007`); non-interfering cross-length shift shadow in `Exp10013`; `L_pad=512` vs `L_pad=1024` coverage-drop synthesis in `Exp10017` | Diagnostic shadow in `Exp10013` never alters confirmatory predictions; zero generator weight or prompt changes |
| *Smoothed Conformal Testing with Small Calibration Sets* (Deng & Fu, [`arXiv:2611.27315`](https://arxiv.org/abs/2611.27315), Nov 2026) | Evaluates deterministic tie-block smoothed conformal p-values vs discrete `CiteGuard` BH/BY Span-FDR on `Pure-CAL240` (`Exp10012`, `Exp10014`, `Exp10016`) and across all 3 span-labeled corpora (`README`/`ACL`/`Wiki`) in `Exp10017` | Deterministic tie-block smoothing only; never alters raw scores or leaks `TEST300` labels |
| *Multi-Agent Score-Mechanism Shift* (`arXiv:2609.04445`), *CRAM* Energy-Based Recurrent Reasoner (HF 2026), & *Sanity Checks for Reasoning-Based Hallucination Detection (`FORCE`/`REMOVE`/`TRACT`)* (Zollicoffer et al., OpenReview 2026) | Active controllers in `Exp10007` (`v45_exp10007`); mandatory length-tertile invariance audit in `Exp10014` and 13-benchmark length-confound check in `Exp10017` | External 1000 ms reply budget only in `Exp10007`; frozen teacher-forced logits only (`generated_tokens=0`) |
| *CN101: Digital Thermodynamic Computer* (`arXiv:2608.00754`), *Scaling Up Thermodynamic AI* (`2607.00170`), *Anechoic Onsager FPGA Ising* (`2610.13368`), *FPGA-ASIC Ising Co-Design* (`2602.15985`), *KANELÉ* (`2512.12850`), `OmnAI-Lab/spilled-energy`, `srigas/jaxKAN`, `stergiosba/kanx`, `VlaDexa/burn-efficient-kan`, `AndresCdo/kan-rust`, Extropic `Z1`/`Z1T`/`THRML`/`Torx`/`Thermalizers`, Logical Intelligence `Kona 1.0`/`Aleph` | External hardware/solver operation map in `Exp10015`; zero-unsafe pure-Rust production parity in `Exp10016` | External leads only; zero local FPGA, ASIC, NPU, or TSU speedup claims; zero `unsafe` Rust |

## Architecture

```mermaid
flowchart TD
  O["Retained 15 passed assets: Exp9981 L_pad=1024 runtime + Exp9774 L_pad=512 runtime + Exp9994 unopened 100%-official-holdout Wikipedia cohort authority + 12 passed transfer head authorities (Exp9987 ACL through Exp9799 general) + V843 lineage"]
  P["Validation Gate Policy (current_milestone_only_v1) + Step-6 Nested-shard_spec TAUTOLOGY Fix + Dict phase_timings_s + Smoothed Conformal Testing (2611.27315) + Configuration Shift (2608.01460) + 13-Benchmark Synthesis"]
  C["Exp10006: V844 13-task contract, V780-V843 isolation, read-only historical_contract_inputs.py, retain 15 passed upstream assets + V843 lineage"]
  V["Exp10007: Victris v45 Config-Shift Recalibration (2608.01460), Multi-Agent Score Shift (2609.04445), CRAM Energy-Bound, TRACT Invariance, 45-Gen Conformal Elo"]
  SA["Exp10008: Wiki Shard A (nested shard_spec 0:300, 600 GPU1 fwds, <=1e-12 vs Exp9996, sidecar atomic resume, zero TAUTOLOGY)"]
  SB["Exp10009: Wiki Shard B (nested shard_spec 300:600, 600 GPU1 fwds, <=1e-12 vs Exp9997, sidecar atomic resume, zero TAUTOLOGY)"]
  SC["Exp10010: Wiki Shard C (nested shard_spec 600:900, 600 GPU1 fwds, <=1e-12 vs Exp9998, sidecar atomic resume, zero TAUTOLOGY)"]
  M["Exp10011: Admit all 900 Wiki items + 90-pair float64 recompute (<=1e-12) + CGM/Semantic/Spilled/CORTEX/GURI/SHARS/Yamada-Arase/PACE/Config-Shift features"]
  S["Exp10012: Wiki 23 prospective item heads + 3 token/span heads + Pure-CAL240 FST-CP/Smoothed-CT(2611.27315)/CiteGuard/HG-CRC/DS-CP/CSA/CLIFT/e-Closure"]
  L["Exp10013: TAUTOLOGY-clean cross-length vs cross-domain FR-11 self-learning (FEVER L_pad=512 vs ACL L_pad=1024 -> Wiki STREAM360, KAN-CL, 2608.01460 & PACE shadows, E2E-020)"]
  E["Exp10014: One-shot sealed official Wiki TEST300 item & span audit (N=300, 10k bootstrap, seed=9994) + Smoothed-CT vs CiteGuard + TRACT length tertiles"]
  K["Exp10015: First qualified native L_pad=1024 Wiki complete-service cost (3 GPU1 procs, 0.0 drift, random_seed=10015, strict-mypy clean, shared-prep A/B, GPU telemetry) + HW/Rust map"]
  R["Exp10016: TAUTOLOGY-clean zero-unsafe pure-Rust 23-head + 3 token/span + Smoothed-CT parity (<=1e-12 on 900 items, 0 unsafe)"]
  X["Exp10017: Dedicated 13-Benchmark Cross-Domain & Cross-Length Regime Synthesis (V828-V844, N=3,800, L_pad=512 k=11 vs L_pad=1024 k=2, Config-Shift 2608.01460, 3-corpus Span-FDR, 13x13 transfer)"]
  Z["Exp10018: Unconditional 13-outcome V844 capstone reconciliation (milestone==2026.12.844, G1-G4, V789-V843 lineage, V845 boundaries)"]
  P --> C
  O --> C
  C --> SA
  C --> SB
  C --> SC
  C --> M
  SA --> M
  SB --> M
  SC --> M
  M --> S --> E
  M --> L --> E
  C -. "static & 12-source transfer authorities" .-> S
  C -. "online & FEVER/ACL authorities" .-> L
  C -. "retained Exp9981 L_pad=1024 runtime" .-> K
  S --> K
  L --> K
  M --> R
  S --> R
  C --> X
  E --> X
  E --> Z
  K --> Z
  R --> Z
  X --> Z
  V --> Z
  C --> Z
```

Labels and character spans stay strictly outside model inputs. Retained `Exp9994` sealed `lettucedetect-wikipedia` `TRAIN360/CAL240/TEST300` roles before evaluator vault materialization; `Exp10008`–`Exp10013`, `Exp10015`, and `Exp10016` keep `TEST300` labels and spans strictly unopened; `Exp10014` opens `TEST300` labels and spans once after authenticating `Exp10012` and `Exp10013` seals; and `Exp10017` reads only published sealed audit JSONs with `label_access_count=0`. All four GPU tasks (`Exp10008`–`Exp10010`, `Exp10015`) run teacher-forced forward passes at `L_pad=1024` and generate zero tokens.

## Phase 1 — Read-Only V844 Contract (Retaining 15 Passed Upstream Assets Incl. Unopened `Exp9994` Wikipedia Cohort) and Victris v45 (`Exp10006`–`Exp10007`)

`Exp10006` qualifies the 13-task V844 (`2026.12.844`) contract, isolates V780–V843 data-driven in `v844-contract-inputs.json` without modifying `historical_contract_inputs.py`, directly retains all 15 passed upstream scientific assets (`Exp9981` `L_pad=1024` runtime, `Exp9774` `L_pad=512` runtime, `Exp9994` unopened 100%-official-holdout 900-item `lettucedetect-wikipedia` cohort authority, plus all 12 passed transfer head authorities `Exp9987` through `Exp9799`) plus V843 passed lineage (`Exp9993`–`Exp9995`, `Exp10005`, keeping disqualified `Exp9996`–`Exp9998` diagnostic-only), authenticates all 12 prior sealed audit artifacts for `Exp10017`, and enforces nested-`shard_spec` TAUTOLOGY prevention, unified `verifier_check`, explicit `random_seed` + `reproducibility_checksum`, direct-import strict `mypy`, and runner-entry dict `phase_timings_s`.

`Exp10007` advances FR-11 continuous self-learning in Victris from `v44_exp9995` to `v45_exp10007` with Configuration-Shift Bound-Inspired Recalibration & Fragility-Aware Calibration Ensembling (`arXiv:2608.01460`), Multi-Agent Score-Mechanism Shift Guard (`arXiv:2609.04445`), `CRAM` Recurrent Energy-Bound Controller, `TRACT` Controlled-Invariance Guard, and 45-generation Conformal Elo under the external 1000 ms reply gate only.

## Phase 2 — TAUTOLOGY-Clean Nested-`shard_spec` 3-Shard `L_pad=1024` `lettucedetect-wikipedia` GPU1 Logits (`<=1e-12` Parity vs Diagnostic `Exp9996`–`Exp9998`) and 900-Item Admission (`Exp10008`–`Exp10011`)

`Exp10008`, `Exp10009`, and `Exp10010` collect deterministic dual-pass `L_pad=1024` frozen `Qwen3.8-27B` logits for all three retained `Exp9994` `lettucedetect-wikipedia` shards (`0:300`, `300:600`, `600:900`; `600` collection forwards + `2` spot-check forwards = `602` live forwards and `30` raw `.npy` pairs per shard, `spot_check_max_abs_logit_error=0.0`, `label_access_count=0`, verified atomic per-item checkpoint resume stored in a compact hashed sidecar, `<=1e-12` cross-run parity vs diagnostic `Exp9996`–`Exp9998`, task-linked `gpu_telemetry`, structured dict `phase_timings_s`, and per-answer-token UTF-8 byte-offset traces with zero extra GPU passes). Every shard nests slice bounds inside `shard_spec` (never top-level `slice_start`/`slice_end`) and unit-tests `scripts/adversarial_verify.py --json` on all three shard ranges asserting zero `TAUTOLOGY` flags.

`Exp10011` admits all `900` `lettucedetect-wikipedia` items across `Exp10008`–`Exp10010`, cold-recomputes all `90` raw `.npy` pairs in float64 (`diff <= 1e-12`), verifies UTF-8 byte-offset token traces, derives symmetric `CGM` + Semantic/Spilled/CORTEX/`GURI`/`SHARS`/Yamada-Arase/`PACE`/Configuration-Shift features with `label_access_count=0`, and publishes hashed `TRAIN360/CAL240/TEST300`, `STREAM360`, and trace views.

## Phase 3 — `lettucedetect-wikipedia` 23-Head Prospective Static & 12-Source Transfer + Smoothed Conformal Testing (`2611.27315`), Cross-Length vs Cross-Domain Shifted Self-Learning, and Sealed Official `TEST300` Audit (`Exp10012`–`Exp10014`)

`Exp10012` fulfills the `Energy-Based Calibrated-Decision Training Floor` on `TRAIN360/CAL240`, sealing 23 prospective item arms (10 in-domain + 13 unchanged zero-shot heads from all 12 retained authorities) plus 3 token/span heads and `Pure-CAL240` `FST-CP` / deterministic tie-block Smoothed Conformal Testing (`arXiv:2611.27315`) / discrete `CiteGuard` Span-FDR / `HG-CRC` / `DS-CP` / `CSA` / `CLIFT` / `e-Closure` strictly before `TEST300` access.

`Exp10013` runs TAUTOLOGY-clean causal delayed-block FR-11 shifted self-learning (`V831 FEVER Gold L_pad=512` same-domain shorter prior vs `V842 lettucedetect-acl L_pad=1024` same-length cross-domain prior -> `lettucedetect-wikipedia L_pad=1024` `STREAM360`, 12 blocks of 30) with `KAN-CL`, non-interfering `2608.01460` Configuration-Shift / `PACE` / Cost-Aware ACI / `CPV` / `UP-OCP` / `OLCP` / IPW-OCP shadows, and real E2E-020 exit-73 crash recovery (`0.0` diff).

`Exp10014` authenticates `Exp10012` and `Exp10013` seals before opening retained `Exp9994`'s 100%-official-holdout `TEST300` labels and character spans once (`N=300`, 10,000 draws, `seed=9994`), auditing long-context contradiction `GAP-ORACLE-DISTINCT`, `TRACT`-style answer-length tertile invariance, `touckan_energy` `alpha=0.10` replication, symmetric `CGM`, Smoothed Conformal Testing (`2611.27315`) vs discrete `CiteGuard` Span-FDR, token/span localization, 12-source transfer (`FEVER` vs `ACL`), and cross-length vs cross-domain shifted self-learning.

## Phase 4 — First Qualified Native `L_pad=1024` Complete-Service Cost, Zero-Unsafe 23-Head + Token/Span Pure-Rust Parity, Dedicated 13-Benchmark Cross-Domain & Cross-Length Regime Synthesis (`N=3,800`), and Unconditional V844 Capstone (`Exp10015`–`Exp10018`)

`Exp10015` qualifies Carnot's first admitted native `L_pad=1024` complete-service cost across 3 fresh GPU1 processes on the first 100 sealed `lettucedetect-wikipedia` `TEST300` items (`600` live forwards, `0.0` drift, `100%` parity, unit-tested `random_seed=10015` fixing V842 `Exp9990`, direct-import strict `mypy`, controlled shared-prep A/B `0.0` diff, task-linked `gpu_telemetry`, structured dict `phase_timings_s`), measures V844 overhead and frozen-LLM Amdahl ceilings, and updates the 2026 external hardware/Rust map (`CN101` `2608.00754`, `2607.00170`, `Anechoic` `2610.13368`, `2602.15985`, `KANELÉ`, `OmnAI-Lab/spilled-energy`, `srigas/jaxKAN`, `stergiosba/kanx`, `VlaDexa/burn-efficient-kan`, `AndresCdo/kan-rust`, Extropic `Z1`/`THRML`, `Kona 1.0`/`Aleph`) with zero local speedup claims.

`Exp10016` implements TAUTOLOGY-clean zero-unsafe `crates/carnot-core/src/bin/contrastive_energy_10016.rs` (FR-05/FR-08/NFR-01/NFR-02) scoring all `900` admitted `lettucedetect-wikipedia` items across all 23 item heads, 3 token/span heads, and all `Pure-CAL240` lanes including Smoothed Conformal Testing (`2611.27315`) (`<=1e-12` float64 parity, `100%` decision agreement, `0` unsafe).

`Exp10017` executes a dedicated, pure-CPU, read-only, SHA256-authenticated **13-benchmark cross-domain & cross-length regime synthesis (`V828`–`V844`, `N=3,800` sealed `TEST` items)** upgrading V840 `Exp9963` (`k=11`, `N=3,200`) with DerSimonian-Laird random-effects meta-analysis, *Mycelium* provenance/typology stratification, explicit `L_pad=512` (`k=11`) vs `L_pad=1024` (`k=2`) Configuration-Shift (`arXiv:2608.01460`) coverage-drop stratification, 3-corpus Span-FDR smoothing synthesis (`README`/`ACL`/`Wikipedia`), `TRACT`-style length-invariance meta-check, leave-one-benchmark-out sensitivity, and a complete 13-benchmark transfer matrix with zero re-fitting and `label_access_count=0`.

`Exp10018` unconditionally reconciles all 13 V844 outcomes (`Exp10006`–`Exp10018`), recomputes stable G1–G4 via `scripts/publication_gate.py --json`, preserves V789–V843 lineage read-only (`historical_lineage_count=55`), integrates `Exp10014` Wikipedia audit, `Exp10015` qualified `L_pad=1024` cost, `Exp10016` 23-head Rust parity, `Exp10017` 13-benchmark synthesis (`N=3,800`), and `Exp10007` Victris v45, asserts `milestone == "2026.12.844"`, exact `task_id`, and integer `random_seed` on every row, enforces `<10 MB` primary JSON via hashed sidecars, and freezes honest continuation boundaries for V845.

## Complete cost and hardware requirements

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 24-thread / 125 GiB host: current-milestone gating checks first under `current_milestone_only_v1` with `historical_contract_inputs.py` read-only, direct-import strict `mypy`, and AST import inspection, then bounded non-blocking `health_run`; 90-pair float64 recompute, 23-arm + token/span fitting, 10,000-draw paired bootstrap, 13-benchmark DerSimonian-Laird meta-synthesis, real E2E-020 exit-73 recovery, and owned Rust `cargo build --release`/`test`/`clippy`. |
| Private disk | At least 20 GiB free for 90 fresh `L_pad=1024` `lettucedetect-wikipedia` raw dual-pass `.npy` logit pairs, per-answer-token UTF-8 trace sidecars, compact checkpoint sidecars, hashed artifacts, Rust build artifacts, and logs. |
| Dual RTX 3090 24 GB (GPU1) | Verify CUDA offload under exclusive `GpuLease`. Four tasks (`Exp10008`–`Exp10010` Shards A/B/C and `Exp10015` native complete-service cost) use GPU1 (`CUDA_VISIBLE_DEVICES=1`) at retained `Exp9981` `L_pad=1024` (`generated_tokens=0`), logging explicit task-linked `gpu_telemetry`, `gpu_monitor_available`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, and structured dict `phase_timings_s`. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`, `architecture=qwen35`, `sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169`); pin GGUF, embedded tokenizer, and `libggml-*.so` hashes; `generated_tokens=0` across all four GPU tasks (`Exp10008`–`Exp10010`, `Exp10015`). |
| Victris `arena-sim` wheel | Optional local wheel; absent wheel qualifies `Exp10007` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`). |
| KV260 / PolarFire / GateMate / Wishlist | Preserve existing KV260 `k_max<=5`, PolarFire Linux CPU, and unchanged GateMate JTAG blocker. `CN101` (`2608.00754`), `2607.00170`, `Anechoic` (`2610.13368`), `2602.15985`, `KANELÉ`, `OmnAI-Lab/spilled-energy`, Extropic `Z1`/`Z1T`/`THRML`/`Torx`/`Thermalizers`, Logical Intelligence `Kona 1.0`/`Aleph`, NPU, and larger FPGAs stay external leads with zero local speedup claims. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at each phase boundary, before and after minute-scale calls, and inside long loops (`<=60s` heartbeat) so every silence gap stays below 600 seconds. Files over 200 lines must be written in chunks of at most 200 lines with progress messages between calls. Each task stops measurement by 3300 seconds, reserving 1200 seconds for verification and 300 seconds for publication within the 4800-second hard cap. Every task obeys `gate_policy = current_milestone_only_v1`, keeps `historical_contract_inputs.py` unmodified, imports helpers directly from defining modules for strict `mypy`, uses AST import inspection, explicitly asserts `milestone=="2026.12.844"`, exact `task_id`, exact `experiment_id`, integer `random_seed`, `sha256` `reproducibility_checksum`, and all four severity branches of unified `verifier_check` in owned tests, initializes fine-grained execution phase clocks strictly at runner entry, emits explicit `target_model` provenance, structured dict `phase_timings_s`, `task_timestamps`, `task_clock_reference`, and `runner_identity`, and records required field `health_run`.

`Exp10006` (contract) uses Claude Opus (`max_turns=100`). Formulaic Wikipedia Shards A/B/C, 900-item admission, and zero-unsafe 23-head + token/span pure-Rust parity (`Exp10008`, `Exp10009`, `Exp10010`, `Exp10011`, `Exp10016`) use Codex `gpt-6.1-sol`. Victris v45, prospective static/12-source transfer + Smoothed Conformal Testing, cross-length vs cross-domain shifted self-learning, sealed official `TEST300` audit, native `L_pad=1024` service cost, dedicated 13-benchmark regime synthesis, and capstone reconciliation (`Exp10007`, `Exp10012`, `Exp10013`, `Exp10014`, `Exp10015`, `Exp10017`, `Exp10018`, each `max_turns=50`) use Claude Sonnet. All four GPU tasks declare `unsloth/Qwen3.8-27B-GGUF` with `model_load_no_generation` (`generated_tokens=0`); all nine CPU tasks declare `no_model_load` and `MODEL_SPECS: []` with explicit `target_model`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp10006`, `Exp10007`, and `Exp10018` have no structured upstream gate.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp10006-contract | None; authenticate own inputs |
| exp10007-victris-config-shift-cram-msm | None; authenticate own inputs |
| exp10008-wiki-logits-a | exp10006-contract.v842_pad1024_runtime_retained_score; exp10006-contract.v843_wiki_cohort_retained_score |
| exp10009-wiki-logits-b | exp10006-contract.v842_pad1024_runtime_retained_score; exp10006-contract.v843_wiki_cohort_retained_score |
| exp10010-wiki-logits-c | exp10006-contract.v842_pad1024_runtime_retained_score; exp10006-contract.v843_wiki_cohort_retained_score |
| exp10011-wiki-admission | exp10006-contract.v843_wiki_cohort_retained_score; exp10008-wiki-logits-a.wiki_logits_a_ready_score; exp10009-wiki-logits-b.wiki_logits_b_ready_score; exp10010-wiki-logits-c.wiki_logits_c_ready_score |
| exp10012-wiki-prospective-energy | exp10011-wiki-admission.wiki_admission_ready_score; exp10006-contract.static_methods_ready_score; exp10006-contract.v842_acl_heads_retained_score; exp10006-contract.v840_mmlupro_heads_retained_score; exp10006-contract.v838_nlifever_heads_retained_score; exp10006-contract.v837_tool_heads_retained_score; exp10006-contract.v836_readme_heads_retained_score; exp10006-contract.v835_summ_heads_retained_score; exp10006-contract.v834_gsmplus_heads_retained_score; exp10006-contract.v833_prmbench_heads_retained_score; exp10006-contract.v831_fever_heads_retained_score; exp10006-contract.v830_qa_heads_retained_score; exp10006-contract.v829_dialogue_heads_retained_score; exp10006-contract.v828_general_heads_retained_score |
| exp10013-wiki-shifted-self-learning | exp10011-wiki-admission.wiki_admission_ready_score; exp10006-contract.online_methods_ready_score; exp10006-contract.v831_fever_heads_retained_score; exp10006-contract.v842_acl_heads_retained_score |
| exp10014-wiki-decision-audit | exp10011-wiki-admission.wiki_admission_ready_score; exp10012-wiki-prospective-energy.wiki_static_predictions_ready_score; exp10013-wiki-shifted-self-learning.wiki_online_predictions_ready_score |
| exp10015-wiki-complete-cost | exp10006-contract.v842_pad1024_runtime_retained_score; exp10012-wiki-prospective-energy.wiki_static_predictions_ready_score; exp10013-wiki-shifted-self-learning.wiki_online_predictions_ready_score |
| exp10016-wiki-rust-parity | exp10011-wiki-admission.wiki_admission_ready_score; exp10012-wiki-prospective-energy.wiki_static_predictions_ready_score |
| exp10017-thirteen-benchmark-regime-synthesis | exp10006-contract.contract_ready_score; exp10014-wiki-decision-audit.wiki_audit_complete_score |
| exp10018-capstone | None; authenticate own inputs |

## Task contract

Exactly 13 tasks, Exp10006 through Exp10018, in this exact order. Each path is a distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp10006-contract | results/experiment_10006_v844_contract.json |
| 2 | 1 | exp10007-victris-config-shift-cram-msm | results/experiment_10007_v844_victris_config_shift_cram_msm.json |
| 3 | 2 | exp10008-wiki-logits-a | results/experiment_10008_v844_wiki_logits_a.json |
| 4 | 2 | exp10009-wiki-logits-b | results/experiment_10009_v844_wiki_logits_b.json |
| 5 | 2 | exp10010-wiki-logits-c | results/experiment_10010_v844_wiki_logits_c.json |
| 6 | 2 | exp10011-wiki-admission | results/experiment_10011_v844_wiki_admission.json |
| 7 | 3 | exp10012-wiki-prospective-energy | results/experiment_10012_v844_wiki_prospective_energy.json |
| 8 | 3 | exp10013-wiki-shifted-self-learning | results/experiment_10013_v844_wiki_shifted_self_learning.json |
| 9 | 3 | exp10014-wiki-decision-audit | results/experiment_10014_v844_wiki_decision_audit.json |
| 10 | 4 | exp10015-wiki-complete-cost | results/experiment_10015_v844_wiki_complete_cost.json |
| 11 | 4 | exp10016-wiki-rust-parity | results/experiment_10016_v844_wiki_rust_parity.json |
| 12 | 4 | exp10017-thirteen-benchmark-regime-synthesis | results/experiment_10017_v844_thirteen_benchmark_regime_synthesis.json |
| 13 | 4 | exp10018-capstone | results/experiment_10018_v844_capstone.json |

## Embedded execution YAML contract

```yaml
milestone: 2026.12.844
milestone_title: V843 Retained L_pad=1024 GPU1 Runtime (Exp9981), Unopened 100%-Official-Holdout lettucedetect-wikipedia Cohort
  Authority (Exp9994, 900 Items, 91.78% >512 Tokens), & 12-Source Transfer Heads (Exp9987 ACL through Exp9799 General), Nested-shard_spec
  TAUTOLOGY-Clean 3-Shard L_pad=1024 Logits (Fixing V843 Exp9996-Exp9998 Top-Level slice_start/slice_end Collision with <=1e-12
  Cross-Run Parity & Sidecar Atomic Resume) & 900-Item Admission, Sealed Official TEST300 Audit + Smoothed Conformal Testing
  (arXiv:2611.27315) + TOUCKAN alpha=0.10 Replication, Cross-Length vs Cross-Domain Shifted Self-Learning (FEVER L_pad=512
  vs ACL L_pad=1024 -> Wikipedia L_pad=1024 with Configuration-Shift 2608.01460 & PACE Shadows), Qualified Native L_pad=1024
  Service Cost & Zero-Unsafe 23-Head Pure-Rust Parity, Dedicated 13-Benchmark Cross-Domain & Cross-Length Regime Synthesis
  (V828-V844, N=3,800), and Victris v45 (Configuration-Shift Recalibration 2608.01460 / Multi-Agent Score-Mechanism Shift
  / CRAM / TRACT)
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp10006-contract
  title: 'Exp10006: Qualify 13-task V844 contract with read-only historical_contract_inputs.py (V780-V843 isolation), nested-shard_spec
    TAUTOLOGY prevention, runner-entry dict phase_timings_s, unified verifier_check, explicit random_seed/reproducibility_checksum,
    and retain 15 passed upstream assets (Exp9981 L_pad=1024 runtime + Exp9774 L_pad=512 runtime + Exp9994 unopened 100%-official-holdout
    Wikipedia cohort authority + all 12 passed transfer head authorities Exp9987-Exp9799) plus V843 lineage'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.844
  deliverable: results/experiment_10006_v844_contract.json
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
  prompt: "CONTEXT:\nV843 (2026.12.843) completed 7 executed tasks in 130.5 min (results/operational_retro_2026_12_843.json,\
    \ sha256:fb6fe7090f811cea13232f1f39eb4168574317142a3c16191d3528dc7309f6ee). Four non-shard tasks passed cleanly under\
    \ gate_policy = current_milestone_only_v1 with identity_issues=[]: Exp9993 contract (sha256:9102100976c7f6f81fc84c887e853de4d0a2dd5d8eddd4e1f03028ad3f953b55),\
    \ Exp9994 lettucedetect-wikipedia 100%-official-holdout cohort authority (sha256:ce30b39e35feedae98119f65e0de282fd0cc67a4f2a48068819f8d234f3b6800,\
    \ 900 items, 300/300 official test rows in TEST300, 91.78% >512 tokens, evaluator_vault_unopened=true), Exp9995 Victris\
    \ v44 (sha256:cd2246c1253c8e9b02f1dfe396ff44d60ddadd06fe95b4bc95db04f578539b72, max_tick_ms=0.5225, offline null), and\
    \ Exp10005 capstone (sha256:318d351cdf0ad894fde1dad9ae325fda7c4accda01bb722dccfb8ad6a79ae9c2, reconciliation_ready_score=1,\
    \ paper_ready=true, unmet_gates=[]).\nForensic audit isolated ONE exact mechanical schema bug in V843: all three Wikipedia\
    \ GPU1 shards (Exp9996 sha256:f6d3c698d35b2429b35f92c9fa155c7d7cfe1478974cdb867bd9029488716a6d, Exp9997 sha256:a84df734e83c1e85a43be5ae56e1e56d21f85121fe34100003caeabf5fa005a3,\
    \ Exp9998 sha256:154010216cc6c7dad67728f01f4d2797253666e19e50a15594de2f5920b772af) finished 100 percent of their live\
    \ GPU1 work (300 items, 600 forwards, 30 raw .npy pairs, spot_check_max_abs_logit_error=0.0, checkpoint_resume max_abs_diff=0.0,\
    \ label_access_count=0, 100.0 percent coverage, cold_replay exit 0) and disqualified solely on adversarial_verify.py CRITICAL:\
    \ TAUTOLOGY because top-level slice_start and slice_end (0/300, 300/600, 600/900) numerically collided with item_count=300,\
    \ shard_item_count=300, and live_forward_count=600. Exp9999-Exp10004 pre-gate blocked cleanly with zero wasted GPU time,\
    \ keeping Exp9994's TEST300 vault strictly unopened.\nPreserved V843 assets on disk:\n- Preserved V843 design: openspec/change-proposals/research-roadmap-v843-preserved-20261209.md\
    \ (sha256:fa28519dd92a608f0b69fa1983a8b2e8c3e2b38097c60f19c16b1d6a47634ad7)\n- Preserved V843 queue: openspec/change-proposals/research-roadmap-v843-queue-preserved-20261209.yaml\
    \ (sha256:bfa471177254d58559f6f97679c97e47a604e0a2c86672d6c9f4fb11e0134878)\n- V843 contract inputs: openspec/change-proposals/v843-contract-inputs.json\
    \ (sha256:24fe3eaf3d9dcfa3716fdb7e96afb35b6d02ab857ef36f0ead409b0c4395e9b4)\n- V843 capstone inputs: openspec/change-proposals/v843-capstone-inputs.json\
    \ (sha256:ca3a69277eadb868416606e7b82ff29f3e24c5bad4bf5dafbb9b0a4d28f366b8)\n- V843 capstone: results/experiment_10005_v843_capstone.json\
    \ (sha256:318d351cdf0ad894fde1dad9ae325fda7c4accda01bb722dccfb8ad6a79ae9c2)\n- Retained Exp9981 L_pad=1024 runtime: results/experiment_9981_v842_pad1024_runtime_determinism.json\
    \ (sha256:dce10001e92f01918b52566cf24611fdc34be3d2856e06ed985c5b1f7cd1a4ff)\n- Retained Exp9774 L_pad=512 runtime: results/experiment_9774_v826_pad512_runtime_determinism.json\
    \ (sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7)\n- Retained Exp9994 unopened Wikipedia cohort\
    \ authority: results/experiment_9994_v843_wiki_cohort_authority.json (sha256:ce30b39e35feedae98119f65e0de282fd0cc67a4f2a48068819f8d234f3b6800)\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v843_contract.py (READ-ONLY passed V843 reference)\n- python/carnot/reporting/v843_contract_evidence.py\
    \ (READ-ONLY passed V843 reference)\n- scripts/experiments/experiment_9993_v843_contract.py (READ-ONLY)\n- tests/python/test_v843_contract_9993.py\
    \ (READ-ONLY)\n- openspec/change-proposals/v843-contract-inputs.json (READ-ONLY)\n- openspec/change-proposals/research-roadmap-vNEXT.md\
    \ and research-roadmap.yaml (verify active 13-task V844 contract)\n\nTASK:\nCreate V844 spec (openspec/capabilities/reporting/spec.md\
    \ or milestone-scoped spec under openspec/capabilities/), data manifest openspec/change-proposals/v844-contract-inputs.json,\
    \ python/carnot/reporting/v844_contract_evidence.py, python/carnot/reporting/v844_contract.py, scripts/experiments/experiment_10006_v844_contract.py,\
    \ and tests/python/test_v844_contract_10006.py without modifying python/carnot/reporting/historical_contract_inputs.py\
    \ or any other existing shared module.\n1. Isolate V780-V843 lineage purely data-driven in openspec/change-proposals/v844-contract-inputs.json\
    \ (reading historical_contract_inputs read-only and pinning V843 preserved design/queue/contract/capstone/retro digests).\n\
    2. Authenticate exact 13-task parity between openspec/change-proposals/research-roadmap-vNEXT.md (table + embedded YAML)\
    \ and the active V844 queue (Exp10006 through Exp10018), verifying every gated_on field matches the upstream task's REQUIRED\
    \ ARTIFACT FIELDS and every shard task forbids top-level slice_start/slice_end.\n3. Retain all 15 passed upstream scientific\
    \ assets via SHA256 verification and emit individual 0/1 readiness scores:\n   - v842_pad1024_runtime_retained_score (Exp9981)\n\
    \   - v826_runtime_retained_score (Exp9774)\n   - v843_wiki_cohort_retained_score (Exp9994 — also verify evaluator_vault_unopened==true\
    \ and official_test_in_test300_count==300)\n   - All 12 passed transfer head authorities: v842_acl_heads_retained_score\
    \ (Exp9987), v840_mmlupro_heads_retained_score (Exp9958), v838_nlifever_heads_retained_score (Exp9933), v837_tool_heads_retained_score\
    \ (Exp9920), v836_readme_heads_retained_score (Exp9907), v835_summ_heads_retained_score (Exp9894), v834_gsmplus_heads_retained_score\
    \ (Exp9881), v833_prmbench_heads_retained_score (Exp9868), v831_fever_heads_retained_score (Exp9838), v830_qa_heads_retained_score\
    \ (Exp9825), v829_dialogue_heads_retained_score (Exp9812), v828_general_heads_retained_score (Exp9799).\n4. Record disqualified\
    \ V843 Exp9996-Exp9998 (plus prior V842 Exp9990, V841 Exp9966, V840 Exp9961) strictly under diagnostic_only with readiness_authority=false.\n\
    5. Also authenticate all 12 prior sealed audit artifacts (Exp9801, Exp9814, Exp9827, Exp9840, Exp9870, Exp9883, Exp9896,\
    \ Exp9909, Exp9922, Exp9935, Exp9960, Exp9989) so Exp10017 can synthesize all 13 benchmarks cleanly.\n6. Keep primary\
    \ JSON strictly under 10 MB via hashed compact sidecars and emit per-unit rows across all 13 tasks.\n\nVALIDATION GATE\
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
    \nCONCRETE STEPS:\n1. Print a flushed progress line before and after reading the EXISTING CODE TO READ FIRST files and\
    \ verifying the 15 upstream asset SHA256 digests on disk.\n2. Add REQ-REPORT-10006-* / SCENARIO-REPORT-10006-* specs,\
    \ then write openspec/change-proposals/v844-contract-inputs.json, python/carnot/reporting/v844_contract_evidence.py, python/carnot/reporting/v844_contract.py,\
    \ scripts/experiments/experiment_10006_v844_contract.py, and tests/python/test_v844_contract_10006.py in chunks <=200\
    \ lines with flushed progress lines between tool calls.\n3. Print flushed progress lines before and after running owned\
    \ pytest (100.0 percent statement coverage, zero exclusions), AST importer check, ruff check, ruff format --check, mypy\
    \ --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, unified adversarial_verify.py --json, and verdict_row_consistency_lint.py\
    \ --strict.\n4. Print flushed progress lines before and after running the time-limited post-gate health_run (affects_gate=false)\
    \ and publishing results/experiment_10006_v844_contract.json.\n- Emit a flushed progress line (`print(..., flush=True)`)\
    \ at EVERY phase boundary, before and after every minute-scale call (model load, inference, benchmark, subprocess, test\
    \ suite), and inside long loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over\
    \ 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by\
    \ 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.\n- Do NOT modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any other pre-existing shared Python module. Import any read-only helper directly from its defining module (mypy\
    \ --strict direct-import hygiene).\n- Include owned unit tests explicitly asserting: (a) artifact milestone == \"2026.12.844\"\
    , exact task_id, exact integer experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified\
    \ verifier_check passes on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1,\
    \ all flags severity==\"info\"), and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing\
    \ the canonical deliverable JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to\
    \ a pre-run agent file) and emit structured top-level dict phase_timings_s (disjoint append-only monotonic seconds across\
    \ launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication, plus GPU subphases on\
    \ GPU tasks), task_timestamps (started_at_utc, ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per\
    \ V843 operational retro).\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check,\
    \ ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10006), task_id\
    \ ('exp10006-contract'), milestone ('2026.12.844'), gate_policy ('current_milestone_only_v1'), random_seed (10006), reproducibility_checksum,\
    \ verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS ([]), inference_substrate_class ('no_model_load'),\
    \ verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference,\
    \ contract_ready_score, source_ready_score, static_methods_ready_score, online_methods_ready_score, replay_authority_ready_score,\
    \ v842_pad1024_runtime_retained_score, v826_runtime_retained_score, v843_wiki_cohort_retained_score, v842_acl_heads_retained_score,\
    \ v840_mmlupro_heads_retained_score, v838_nlifever_heads_retained_score, v837_tool_heads_retained_score, v836_readme_heads_retained_score,\
    \ v835_summ_heads_retained_score, v834_gsmplus_heads_retained_score, v833_prmbench_heads_retained_score, v831_fever_heads_retained_score,\
    \ v830_qa_heads_retained_score, v829_dialogue_heads_retained_score, v828_general_heads_retained_score, diagnostic_only,\
    \ sealed_twelve_audit_references, full_task_objects, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\
    \nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10006_v844_contract.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp10007-victris-config-shift-cram-msm
  title: 'Exp10007: Advance Victris FR-11 continuous self-learning to generation 45 (v45_exp10007) with Configuration-Shift
    Bound-Inspired Recalibration & Fragility-Aware Calibration Ensembling (arXiv:2608.01460), Multi-Agent Score-Mechanism
    Shift Guard (arXiv:2609.04445), CRAM Recurrent Energy-Bound Controller, TRACT Invariance Guard, and 45-generation Conformal
    Elo under the external 1000 ms reply budget only'
  phase: 1
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 10
  per_unit_rows: true
  milestone: 2026.12.844
  deliverable: results/experiment_10007_v844_victris_config_shift_cram_msm.json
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
  prompt: 'CONTEXT:

    In V843, Exp9995 (results/experiment_9995_v843_victris_pace_caci_cpv_smooth.json, sha256:cd2246c1253c8e9b02f1dfe396ff44d60ddadd06fe95b4bc95db04f578539b72)
    qualified Victris generation 44 (v44_exp9995) cleanly offline (verdict_class="null", heldout_matches_played=0, max_tick_ms=0.5225,
    external_1000ms_budget_passed=true, 100.0 percent coverage, zero warnings/criticals).

    V844 advances FR-11 continuous self-learning in Victris to generation 45 (v45_exp10007) without modifying any older Victris
    modules, integrating four verified 2026 literature contributions recorded in research-references.md:

    1. Configuration-Shift Bound-Inspired Recalibration & Fragility-Aware Calibration Ensembling (Zhu, Yu, Staab, Dokania,
    Torr et al., arXiv:2608.01460): tracks plug-in score-distribution shift across runtime/horizon/temperature configuration
    changes and ensembles calibration quantiles to protect coverage validity.

    2. Multi-Agent Score-Mechanism Shift Guard (arXiv:2609.04445): detects opponent/peer-induced conformity score-mechanism
    shifts when task distributions stay stationary and adapts risk thresholds safely.

    3. CRAM Recurrent Energy-Bound Controller (HF Papers 2026): evaluates bounded-step recurrent energy descent over tactical
    action candidates for constraint-preserving pruning within deterministic step caps.

    4. TRACT Controlled-Invariance Guard (Zollicoffer et al., OpenReview 2026): verifies decision stability under surface-feature
    perturbations so utility updates track genuine strategic signal rather than endpoint artifacts.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/victris_pace_caci_cpv_smooth_9995.py (READ-ONLY passed V843 reference)

    - scripts/experiments/experiment_9995_v843_victris_pace_caci_cpv_smooth.py (READ-ONLY)

    - tests/python/test_v843_victris_pace_caci_cpv_smooth_9995.py (READ-ONLY)


    TASK:

    Create V844 Victris spec entries, python/carnot/reporting/victris_config_shift_cram_msm_10007.py, scripts/experiments/experiment_10007_v844_victris_config_shift_cram_msm.py,
    and tests/python/test_v844_victris_config_shift_cram_msm_10007.py.

    1. Authenticate prior Exp9995 artifact SHA256 read-only and build the 45-generation Conformal Elo lineage without modifying
    Exp9995 or older Victris files.

    2. Implement deterministic bounded controllers for Configuration-Shift Recalibration + Fragility-Aware Calibration Ensembling
    (2608.01460), Multi-Agent Score-Mechanism Shift Guard (2609.04445), CRAM Recurrent Energy-Bound Controller, and TRACT
    Invariance Guard.

    3. Enforce ONLY the external 1000.0 ms reply budget as a timing gate (max_tick_ms < 1000.0); never assert sub-millisecond
    or tight internal latency gates in tests.

    4. If the optional arena-sim wheel is absent, qualify cleanly offline with verdict_class="null", heldout_matches_played=0,
    arena_strength_established=false, and honest_verdict="complete_null_victris_v45_config_shift_cram_msm".


    VALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,
    in a prior milestone, or in a reused module.

    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code
    that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there
    is nothing to check, or a check did not run, the gate fails.

    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.
    Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every
    failure and timeout. A health run result never changes a gate, a verdict, or a score.

    3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass
    or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process
    safety timeouts and artifact fabrication checks (such as minimum duration) remain.

    4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.


    CONCRETE STEPS:

    1. Print a flushed progress line before and after reading EXISTING CODE TO READ FIRST files.

    2. Add REQ-VICTRIS-10007-* / SCENARIO-VICTRIS-10007-* specs, then write victris_config_shift_cram_msm_10007.py, experiment_10007_v844_victris_config_shift_cram_msm.py,
    and test_v844_victris_config_shift_cram_msm_10007.py in chunks <=200 lines with flushed progress lines between calls.

    3. Print flushed progress lines before and after running all 45-generation offline simulations, all owned gating checks
    (100.0 percent coverage, AST importer check, ruff, format, mypy --strict, spec coverage, cold replay, unified adversarial_verify
    --json, verdict_row_consistency_lint --strict), and the post-gate health_run.

    4. Publish results/experiment_10007_v844_victris_config_shift_cram_msm.json and print a final flushed summary.

    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale
    call (model load, inference, benchmark, subprocess, test suite), and inside long loops (at least once every 60s) so no
    silence gap ever approaches 600s.

    - Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.

    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.

    - Do NOT modify python/carnot/reporting/historical_contract_inputs.py or any other pre-existing shared Python module.
    Import any read-only helper directly from its defining module (mypy --strict direct-import hygiene).

    - Include owned unit tests explicitly asserting: (a) artifact milestone == "2026.12.844", exact task_id, exact integer
    experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified verifier_check passes on clean
    (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1, all flags severity=="info"),
    and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing the canonical deliverable
    JSON.

    - Initialize the execution phase clock strictly at runner entry (never backdating to a pre-run agent file) and emit structured
    top-level dict phase_timings_s (disjoint append-only monotonic seconds across launch, input_load, compute, owned_gates,
    cold_replay, artifact_gates, health_run, publication, plus GPU subphases on GPU tasks), task_timestamps (started_at_utc,
    ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per V843 operational retro).

    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check, ruff check, ruff format
    --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json
    under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py
    --strict BEFORE publishing the canonical deliverable JSON.

    - Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10007), task_id (''exp10007-victris-config-shift-cram-msm''), milestone (''2026.12.844''), gate_policy
    (''current_milestone_only_v1''), random_seed (10007), reproducibility_checksum, verdict_class (''null''), honest_verdict,
    health_run, target_model, MODEL_SPECS ([]), inference_substrate_class (''no_model_load''), verifier_is_oracle (false),
    runner_identity, phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference, victris_v45_ready_score,
    generation_count (45), max_tick_ms, external_reply_budget_ms (1000.0), external_1000ms_budget_passed, heldout_matches_played,
    arena_strength_established, config_shift_recalibration_summary, multi_agent_score_shift_summary, cram_energy_bound_summary,
    tract_invariance_summary, conformal_elo_summary, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10007_v844_victris_config_shift_cram_msm.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp10008-wiki-logits-a
  title: 'Exp10008: Collect TAUTOLOGY-clean deterministic dual-pass L_pad=1024 frozen Qwen3.8-27B logits & UTF-8 byte-offset
    token traces for retained Exp9994 lettucedetect-wikipedia Shard A (0:300, 600 GPU1 forwards, 30 raw .npy pairs, nested
    shard_spec fixing V843 Exp9996 TAUTOLOGY, <=1e-12 cross-run parity vs diagnostic Exp9996, sidecar atomic resume, task-linked
    GPU telemetry)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 36
  per_unit_rows: true
  milestone: 2026.12.844
  deliverable: results/experiment_10008_v844_wiki_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10006-contract
    artifact_field: v842_pad1024_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp10006-contract
    artifact_field: v843_wiki_cohort_retained_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9996-wiki-logits-a
    verdict: complete_disqualified_v843_wiki_logits_a
    addressed_by: 'In V843, Exp9996 (results/experiment_9996_v843_wiki_logits_a.json, sha256:f6d3c698d35b2429b35f92c9fa155c7d7cfe1478974cdb867bd9029488716a6d)
      finished 100 percent of its live GPU1 work (300 items, 600 forwards, 30 raw .npy pairs, spot_check_max_abs_logit_error=0.0,
      checkpoint_resume max_abs_diff=0.0, label_access_count=0, 100.0 percent coverage, cold_replay exit 0, 9/10 gates passed)
      and disqualified solely on adversarial_verify.py CRITICAL: TAUTOLOGY because top-level integer slice_start/slice_end
      (0/300) numerically collided with item_count=300, shard_item_count=300, and live_forward_count=600. Exp10008 moves shard
      slice bounds strictly inside nested shard_spec (never top-level slice_start, slice_end, or duplicate shard_item_count/raw_npy_pair_count),
      uses distinct top-level counts (item_count=300, collection_forward_count=600, spot_check_forward_count=2, overall_live_forwards=602,
      raw_pair_count=30) matching passed V840 Exp9954-Exp9956, offloads per-item checkpoint refs to a hashed sidecar, verifies
      <=1e-12 cross-run parity against diagnostic Exp9996, and adds a mandatory owned unit test running scripts/adversarial_verify.py
      --json on synthetic shard payloads for 0:300, 300:600, and 600:900 asserting zero TAUTOLOGY flags and zero warnings/criticals.'
    retire_if_same_verdict: true
  - experiment_id: exp9969-acl-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V841, exp9969-acl-logits-a was pre-emptively skipped by the conductor (zero GPU/CPU waste) because upstream
      exp9966-acl-cohort-authority blocked exp9967-pad1024-runtime-determinism solely on its brittle len(official) != 78 check
      (actual measured eligible official test rows = 79). V842 Exp9980 fixes the check via the Range-Checked All-Eligible-Official-Holdout
      Rule, unblocking Exp9981 and the entire ACL pipeline cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9942-mmlupro-logits-a
    verdict: complete_disqualified_v839_mmlupro_logits_a
    addressed_by: In V839, Exp9942 (sha256:02c41b3b7999911e95ce07d22158c817cdaf2671069c0e87e56bcade133b5862) completed 100
      percent of its GPU1 work cleanly (300 items, 600 forwards, 30 raw .npy pairs, spot_check_max_abs_logit_error=0.0, 100
      percent owned coverage, cold_replay passed) and disqualified SOLELY on verifier_check because V839 required exit_code==0
      and flagged_count==0 while bit-exact 0.0 emits one severity='info' notice (max_severity=0, exit_code=1) — identical
      to passed V838 Exp9929. Exp9954 enforces the unified V840 verifier_check predicate (accepting clean -1 and info-only
      0, failing closed on warn/crit) and verifies <=1e-12 cross-run parity against diagnostic Exp9942.
    retire_if_same_verdict: true
  - experiment_id: exp9851-prmbench-logits-a
    verdict: blocked_gate_check_failed
    addressed_by: In V832, exp9851-prmbench-logits-a (sha256:b59e5648788ede0ca63cc722a4d408e73b8175a669007d136298c1745d682cf2)
      was pre-gate blocked cleanly because Exp9849 disqualified on self-inflicted exposure rejection of Exp9843's un-evaluated
      roster. V833 Exp9862 resolves that blocker via the Authenticated Evaluated-Exposure Rule with cryptographic zero-forward
      unopened-vault proof and passing in-run cold replay.
    retire_if_same_verdict: true
  - experiment_id: exp9844-prmbench-logits-a
    verdict: blocked_gate_check_failed
    addressed_by: In V831, exp9844-prmbench-logits-a (sha256:7ca5ae0f4defb19e6adedfc97958fade8df3bdc27ae8b226d5680e431ce43fd1)
      pre-gate blocked because upstream Exp9843 disqualified solely on outside_checkout_cold_replay. V832 Exp9849 cleanly
      qualifies PRMBench_Preview cohort authority with in-run passing cold replay, unblocking Shard A on retained Exp9774
      gpu1_fa_fp32_nographs_nb512 runtime.
    retire_if_same_verdict: true
  - experiment_id: exp9776-halueval-logits-a
    verdict: complete_null_v826_halueval_logits_a
    addressed_by: In V826, Exp9776 (results/experiment_9776_v826_halueval_logits_a.json, sha256:4d23b4d6774147c748a066908faede90b361420fe776047be5f3d3de55c94ccf,
      793.0s) collected all 300 Shard A items (600 live GPU1 forwards), archived 30 SHA256-verified raw .npy pairs, passed
      cold_replay (23.18s), 100.0 percent coverage, and spot_check_max_abs_logit_error=0.0. It returned logits_a_ready_score=0
      solely because halueval_logits_a_9776.py:849 checked raw exit_code==0 on scripts/adversarial_verify.py instead of verifier_check(result)
      (max_severity==0, zero warnings/criticals) used in Exp9777 and Exp9778, tripping on a single severity=info note for
      spot_check_max_abs_logit_error=0.0. Exp9786 collects Shard A cleanly under retained Exp9774 runtime using Exp9777/Exp9778's
      verifier_check rule and cross-checks 0.0 feature parity against Exp9776's archived features.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nExp10006 retains BOTH Carnot's qualified L_pad=1024 deterministic GPU1 runtime (Exp9981, results/experiment_9981_v842_pad1024_runtime_determinism.json,\
    \ sha256:dce10001e92f01918b52566cf24611fdc34be3d2856e06ed985c5b1f7cd1a4ff) AND V843's passed, unopened 100%-official-holdout\
    \ lettucedetect-wikipedia 900-item cohort authority (Exp9994, results/experiment_9994_v843_wiki_cohort_authority.json,\
    \ sha256:ce30b39e35feedae98119f65e0de282fd0cc67a4f2a48068819f8d234f3b6800, evaluator_vault_unopened=true).\nIn V843, Exp9996\
    \ (results/experiment_9996_v843_wiki_logits_a.json, sha256:f6d3c698d35b2429b35f92c9fa155c7d7cfe1478974cdb867bd9029488716a6d)\
    \ completed all 300 items (600 live GPU1 forwards, 30 raw .npy pairs, 0.0 spot-check error, 0.0 atomic resume diff, 100.0\
    \ percent coverage, cold_replay exit 0) and disqualified SOLELY on adversarial_verify.py CRITICAL: TAUTOLOGY because it\
    \ emitted top-level integer slice_start (0) and slice_end (300) next to item_count=300, shard_item_count=300, and live_forward_count=600.\n\
    Exp10008 fixes this defect mechanically (Error Lifecycle Step 6) and cleanly re-collects Shard A (0:300) while proving\
    \ <=1e-12 cross-run parity against diagnostic Exp9996.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/wiki_logits_a_9996.py\
    \ (READ-ONLY diagnostic V843 reference — DO NOT copy its top-level slice_start/slice_end or duplicate count keys)\n- python/carnot/reporting/mmlupro_logits_a_9954.py\
    \ (or inspect results/experiment_9954_v840_mmlupro_logits_a.json top-level schema — passed V840 zero-TAUTOLOGY reference)\n\
    - scripts/experiments/experiment_9996_v843_wiki_logits_a.py (READ-ONLY)\n- tests/python/test_v843_wiki_logits_a_9996.py\
    \ (READ-ONLY)\n- scripts/adversarial_verify.py (check TAUTOLOGY and _is_count_field rules)\n\nTASK:\nCreate V844 spec\
    \ entries, python/carnot/reporting/wiki_logits_a_10008.py, scripts/experiments/experiment_10008_v844_wiki_logits_a.py,\
    \ and tests/python/test_v844_wiki_logits_a_10008.py.\n1. Authenticate retained Exp9981 runtime config (gpu1_fa_fp32_nographs_nb1024,\
    \ L_pad=1024, flash_attn=True, CUDA_VISIBLE_DEVICES=1, exclusive GpuLease) and retained Exp9994 public_roster.json ONLY\
    \ (strictly zero label/vault access: label_access_count=0).\n2. Run deterministic dual-pass teacher-forced forward passes\
    \ (generated_tokens=0, unsloth/Qwen3.8-27B-GGUF Q4_K_M sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169)\
    \ on Shard A (indices 0:300, 300 items = 600 collection forwards + 2 fresh spot-check forwards = 602 overall live forwards),\
    \ archive 30 raw dual-pass .npy logit pairs, record UTF-8 byte-offset per-answer-token contrastive energy, Semantic Energy\
    \ (2508.14496), Spilled Energy (2602.18671), CGM, Yamada-Arase predictability (2608.15804), GURI logit-margin, SHARS prefix-drift,\
    \ and entropy traces with zero extra GPU passes.\n3. Verify atomic per-item checkpoint resume with 0.0 diff and store\
    \ the 300 per-item checkpoint references in a compact hashed sidecar JSON (do NOT inline 300 checkpoint path dicts in\
    \ the top-level deliverable JSON).\n4. Compute cross_run_vs_exp9996_max_abs_diff against diagnostic Exp9996's authenticated\
    \ shard features on disk (verifying <=1e-12 parity; Exp9996 stays diagnostic-only, never substituted for live GPU collection).\n\
    5. CRITICAL TAUTOLOGY-PREVENTION SCHEMA RULE (Error Lifecycle Step 6):\n   - NEVER emit top-level slice_start, slice_end,\
    \ shard_item_count, raw_npy_pair_count, or live_forward_count.\n   - Store shard bounds strictly inside nested dict shard_spec\
    \ (keys: shard_id=\"A\", slice_range=\"0:300\", slice_start=0, slice_end=300).\n   - Use ONLY clean, non-colliding top-level\
    \ counts matching passed V840 Exp9954-Exp9956: item_count (300), collection_forward_count (600), spot_check_forward_count\
    \ (2), overall_live_forwards (602), raw_pair_count (30), generated_tokens (0), label_access_count (0).\n   - Add a MANDATORY\
    \ owned unit test that constructs synthetic candidate artifacts for ALL THREE shard ranges (0:300, 300:600, 600:900) and\
    \ invokes scripts/adversarial_verify.py --json, asserting zero TAUTOLOGY flags and zero warning/critical flags on all\
    \ three.\n6. Per V843 operational retro, emit structured top-level dict phase_timings_s (with disjoint monotonic runner-entry\
    \ durations including launch, input_load, model_load, forward_cond, forward_uncond, cpu_features, raw_archive_and_spot_check,\
    \ checkpoint_resume, owned_gates, cold_replay, artifact_gates, health_run, publication), task_timestamps, and task-linked\
    \ gpu_telemetry (gpu_monitor_available, concurrent_model_count=1, runner_selection=\"single_gpu_leased_gpu1\").\n\nVALIDATION\
    \ GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task, in a prior\
    \ milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and every other *_ready_score,\
    \ depend only on checks of the code that this milestone creates or changes. Those checks include every existing test that\
    \ imports a changed module. If there is nothing to check, or a check did not run, the gate fails.\n2. Older milestone\
    \ tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run. Run it after\
    \ the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every failure\
    \ and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency, test\
    \ duration, shard duration) is a reported measurement. It is never part of pass or fail, and new tests do not assert it.\
    \ Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication\
    \ checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports\
    \ a readiness score.\n\nCONCRETE STEPS:\n1. Print a flushed progress line before and after reading EXISTING CODE TO READ\
    \ FIRST files and authenticating Exp9981 and Exp9994 inputs.\n2. Add REQ-REPORT-10008-* / SCENARIO-REPORT-10008-* specs,\
    \ then write wiki_logits_a_10008.py, experiment_10008_v844_wiki_logits_a.py, and test_v844_wiki_logits_a_10008.py in chunks\
    \ <=200 lines with flushed progress lines between calls.\n3. Print flushed progress lines before and after model load,\
    \ every 15 items (and <=60s) during the 300-item dual-pass GPU1 loop, after spot-check & atomic resume verification, and\
    \ after diagnostic Exp9996 cross-run parity check.\n4. Print flushed progress lines before and after each owned gating\
    \ check (pytest 100.0 percent coverage including the 3-range adversarial_verify TAUTOLOGY unit test, AST importer check,\
    \ ruff, format, mypy --strict, spec coverage, cold replay, unified adversarial_verify --json, verdict_row_consistency_lint\
    \ --strict) and the post-gate health_run.\n5. Publish results/experiment_10008_v844_wiki_logits_a.json and print a final\
    \ flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after\
    \ every minute-scale call (model load, inference, benchmark, subprocess, test suite), and inside long loops (at least\
    \ once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines\
    \ with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and\
    \ 300s for publication within the 4800s hard cap.\n- Do NOT modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any other pre-existing shared Python module. Import any read-only helper directly from its defining module (mypy\
    \ --strict direct-import hygiene).\n- Include owned unit tests explicitly asserting: (a) artifact milestone == \"2026.12.844\"\
    , exact task_id, exact integer experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified\
    \ verifier_check passes on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1,\
    \ all flags severity==\"info\"), and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing\
    \ the canonical deliverable JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to\
    \ a pre-run agent file) and emit structured top-level dict phase_timings_s (disjoint append-only monotonic seconds across\
    \ launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication, plus GPU subphases on\
    \ GPU tasks), task_timestamps (started_at_utc, ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per\
    \ V843 operational retro).\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check,\
    \ ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10008), task_id\
    \ ('exp10008-wiki-logits-a'), milestone ('2026.12.844'), gate_policy ('current_milestone_only_v1'), random_seed (10008),\
    \ reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS (['unsloth/Qwen3.8-27B-GGUF']),\
    \ inference_substrate_class ('model_load_no_generation'), generated_tokens (0), verifier_is_oracle (false), runner_identity,\
    \ phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference, gpu_telemetry, gpu_monitor_available, concurrent_model_count\
    \ (1), runner_selection ('single_gpu_leased_gpu1'), wiki_logits_a_ready_score, shard_spec (nested dict with shard_id 'A',\
    \ slice_range '0:300', slice_start 0, slice_end 300 — NO top-level slice_start/slice_end), item_count (300), collection_forward_count\
    \ (600), spot_check_forward_count (2), overall_live_forwards (602), raw_pair_count (30), spot_check_max_abs_logit_error\
    \ (0.0), cross_run_vs_exp9996_max_abs_diff, checkpoint_resume_summary (compact with hashed sidecar reference), label_access_count\
    \ (0), shard_features_reference, raw_pairs_manifest_reference, token_traces_reference, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary.\n\nRun: cd {project_root} && CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10008_v844_wiki_logits_a.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp10009-wiki-logits-b
  title: 'Exp10009: Collect TAUTOLOGY-clean deterministic dual-pass L_pad=1024 frozen Qwen3.8-27B logits & UTF-8 byte-offset
    token traces for retained Exp9994 lettucedetect-wikipedia Shard B (300:600, 600 GPU1 forwards, 30 raw .npy pairs, nested
    shard_spec fixing V843 Exp9997 TAUTOLOGY, <=1e-12 cross-run parity vs diagnostic Exp9997, sidecar atomic resume, task-linked
    GPU telemetry)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 36
  per_unit_rows: true
  milestone: 2026.12.844
  deliverable: results/experiment_10009_v844_wiki_logits_b.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10006-contract
    artifact_field: v842_pad1024_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp10006-contract
    artifact_field: v843_wiki_cohort_retained_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9997-wiki-logits-b
    verdict: disqualified_v843_wiki_logits_b
    addressed_by: 'In V843, Exp9997 (results/experiment_9997_v843_wiki_logits_b.json, sha256:a84df734e83c1e85a43be5ae56e1e56d21f85121fe34100003caeabf5fa005a3)
      finished 100 percent of its live GPU1 work (300 items, 600 forwards, 30 raw .npy pairs, spot_check_max_abs_logit_error=0.0,
      checkpoint_resume max_abs_diff=0.0, label_access_count=0, 100.0 percent coverage, cold_replay exit 0, 9/10 gates passed)
      and disqualified solely on adversarial_verify.py CRITICAL: TAUTOLOGY because top-level integer slice_start/slice_end
      (300/600) numerically collided with item_count=300, shard_item_count=300, and live_forward_count=600. Exp10009 moves
      shard slice bounds strictly inside nested shard_spec (never top-level slice_start, slice_end, or duplicate shard_item_count/raw_npy_pair_count),
      uses distinct top-level counts (item_count=300, collection_forward_count=600, spot_check_forward_count=2, overall_live_forwards=602,
      raw_pair_count=30) matching passed V840 Exp9954-Exp9956, offloads per-item checkpoint refs to a hashed sidecar, verifies
      <=1e-12 cross-run parity against diagnostic Exp9997, and adds a mandatory owned unit test running scripts/adversarial_verify.py
      --json on synthetic shard payloads for 0:300, 300:600, and 600:900 asserting zero TAUTOLOGY flags and zero warnings/criticals.'
    retire_if_same_verdict: true
  - experiment_id: exp9970-acl-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V841, exp9970-acl-logits-b was pre-emptively skipped by the conductor (zero GPU/CPU waste) because upstream
      exp9966-acl-cohort-authority blocked exp9967-pad1024-runtime-determinism solely on its brittle len(official) != 78 check
      (actual measured eligible official test rows = 79). V842 Exp9980 fixes the check via the Range-Checked All-Eligible-Official-Holdout
      Rule, unblocking Exp9981 and the entire ACL pipeline cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9943-mmlupro-logits-b
    verdict: complete_disqualified_v839_mmlupro_logits_b
    addressed_by: In V839, Exp9943 (sha256:5af6605d505697a13a346604d6c9cd3c7e7bf4a644ee48967ff09ee86dd7176c) completed 100
      percent of its GPU1 work cleanly (300 items, 600 forwards, 30 raw .npy pairs, spot_check_max_abs_logit_error=0.0, 100
      percent owned coverage, cold_replay passed) and disqualified SOLELY on verifier_check because V839 required exit_code==0
      and flagged_count==0 while bit-exact 0.0 emits one severity='info' notice (max_severity=0, exit_code=1) — identical
      to passed V838 Exp9929. Exp9955 enforces the unified V840 verifier_check predicate (accepting clean -1 and info-only
      0, failing closed on warn/crit) and verifies <=1e-12 cross-run parity against diagnostic Exp9943.
    retire_if_same_verdict: true
  - experiment_id: exp9852-prmbench-logits-b
    verdict: blocked_gate_check_failed
    addressed_by: In V832, exp9852-prmbench-logits-b (sha256:5ced5446910cfd5f0670fda15f2eb32db1dc38a5396a9dea3810b646fd20c22d)
      was pre-gate blocked cleanly because Exp9849 disqualified on self-inflicted exposure rejection of Exp9843's un-evaluated
      roster. V833 Exp9862 resolves that blocker via the Authenticated Evaluated-Exposure Rule with cryptographic zero-forward
      unopened-vault proof and passing in-run cold replay.
    retire_if_same_verdict: true
  - experiment_id: exp9845-prmbench-logits-b
    verdict: blocked_gate_check_failed
    addressed_by: In V831, exp9845-prmbench-logits-b (sha256:ba9d79d59a23ef085d3531f71a998ea5ea268bc76369fa60e279174104294507)
      pre-gate blocked because upstream Exp9843 disqualified solely on outside_checkout_cold_replay. V832 Exp9849 cleanly
      qualifies PRMBench_Preview cohort authority with in-run passing cold replay, unblocking Shard B on retained Exp9774
      gpu1_fa_fp32_nographs_nb512 runtime.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nExp10006 retains BOTH Carnot's qualified L_pad=1024 deterministic GPU1 runtime (Exp9981, results/experiment_9981_v842_pad1024_runtime_determinism.json,\
    \ sha256:dce10001e92f01918b52566cf24611fdc34be3d2856e06ed985c5b1f7cd1a4ff) AND V843's passed, unopened 100%-official-holdout\
    \ lettucedetect-wikipedia 900-item cohort authority (Exp9994, results/experiment_9994_v843_wiki_cohort_authority.json,\
    \ sha256:ce30b39e35feedae98119f65e0de282fd0cc67a4f2a48068819f8d234f3b6800, evaluator_vault_unopened=true).\nIn V843, Exp9997\
    \ (results/experiment_9997_v843_wiki_logits_b.json, sha256:a84df734e83c1e85a43be5ae56e1e56d21f85121fe34100003caeabf5fa005a3)\
    \ completed all 300 items (600 live GPU1 forwards, 30 raw .npy pairs, 0.0 spot-check error, 0.0 atomic resume diff, 100.0\
    \ percent coverage, cold_replay exit 0) and disqualified SOLELY on adversarial_verify.py CRITICAL: TAUTOLOGY because it\
    \ emitted top-level integer slice_start (300) and slice_end (600) next to item_count=300, shard_item_count=300, and live_forward_count=600.\n\
    Exp10009 fixes this defect mechanically (Error Lifecycle Step 6) and cleanly re-collects Shard B (300:600) while proving\
    \ <=1e-12 cross-run parity against diagnostic Exp9997.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/wiki_logits_b_9997.py\
    \ (READ-ONLY diagnostic V843 reference — DO NOT copy its top-level slice_start/slice_end or duplicate count keys)\n- python/carnot/reporting/mmlupro_logits_b_9955.py\
    \ (or inspect results/experiment_9955_v840_mmlupro_logits_b.json top-level schema — passed V840 zero-TAUTOLOGY reference)\n\
    - scripts/experiments/experiment_9997_v843_wiki_logits_b.py (READ-ONLY)\n- tests/python/test_v843_wiki_logits_b_9997.py\
    \ (READ-ONLY)\n- scripts/adversarial_verify.py (check TAUTOLOGY and _is_count_field rules)\n\nTASK:\nCreate V844 spec\
    \ entries, python/carnot/reporting/wiki_logits_b_10009.py, scripts/experiments/experiment_10009_v844_wiki_logits_b.py,\
    \ and tests/python/test_v844_wiki_logits_b_10009.py.\n1. Authenticate retained Exp9981 runtime config (gpu1_fa_fp32_nographs_nb1024,\
    \ L_pad=1024, flash_attn=True, CUDA_VISIBLE_DEVICES=1, exclusive GpuLease) and retained Exp9994 public_roster.json ONLY\
    \ (strictly zero label/vault access: label_access_count=0).\n2. Run deterministic dual-pass teacher-forced forward passes\
    \ (generated_tokens=0, unsloth/Qwen3.8-27B-GGUF Q4_K_M sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169)\
    \ on Shard B (indices 300:600, 300 items = 600 collection forwards + 2 fresh spot-check forwards = 602 overall live forwards),\
    \ archive 30 raw dual-pass .npy logit pairs, record UTF-8 byte-offset per-answer-token contrastive energy, Semantic Energy\
    \ (2508.14496), Spilled Energy (2602.18671), CGM, Yamada-Arase predictability (2608.15804), GURI logit-margin, SHARS prefix-drift,\
    \ and entropy traces with zero extra GPU passes.\n3. Verify atomic per-item checkpoint resume with 0.0 diff and store\
    \ the 300 per-item checkpoint references in a compact hashed sidecar JSON (do NOT inline 300 checkpoint path dicts in\
    \ the top-level deliverable JSON).\n4. Compute cross_run_vs_exp9997_max_abs_diff against diagnostic Exp9997's authenticated\
    \ shard features on disk (verifying <=1e-12 parity; Exp9997 stays diagnostic-only, never substituted for live GPU collection).\n\
    5. CRITICAL TAUTOLOGY-PREVENTION SCHEMA RULE (Error Lifecycle Step 6):\n   - NEVER emit top-level slice_start, slice_end,\
    \ shard_item_count, raw_npy_pair_count, or live_forward_count.\n   - Store shard bounds strictly inside nested dict shard_spec\
    \ (keys: shard_id=\"B\", slice_range=\"300:600\", slice_start=300, slice_end=600).\n   - Use ONLY clean, non-colliding\
    \ top-level counts matching passed V840 Exp9954-Exp9956: item_count (300), collection_forward_count (600), spot_check_forward_count\
    \ (2), overall_live_forwards (602), raw_pair_count (30), generated_tokens (0), label_access_count (0).\n   - Add a MANDATORY\
    \ owned unit test that constructs synthetic candidate artifacts for ALL THREE shard ranges (0:300, 300:600, 600:900) and\
    \ invokes scripts/adversarial_verify.py --json, asserting zero TAUTOLOGY flags and zero warning/critical flags on all\
    \ three.\n6. Per V843 operational retro, emit structured top-level dict phase_timings_s (with disjoint monotonic runner-entry\
    \ durations including launch, input_load, model_load, forward_cond, forward_uncond, cpu_features, raw_archive_and_spot_check,\
    \ checkpoint_resume, owned_gates, cold_replay, artifact_gates, health_run, publication), task_timestamps, and task-linked\
    \ gpu_telemetry (gpu_monitor_available, concurrent_model_count=1, runner_selection=\"single_gpu_leased_gpu1\").\n\nVALIDATION\
    \ GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task, in a prior\
    \ milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and every other *_ready_score,\
    \ depend only on checks of the code that this milestone creates or changes. Those checks include every existing test that\
    \ imports a changed module. If there is nothing to check, or a check did not run, the gate fails.\n2. Older milestone\
    \ tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run. Run it after\
    \ the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every failure\
    \ and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency, test\
    \ duration, shard duration) is a reported measurement. It is never part of pass or fail, and new tests do not assert it.\
    \ Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication\
    \ checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports\
    \ a readiness score.\n\nCONCRETE STEPS:\n1. Print a flushed progress line before and after reading EXISTING CODE TO READ\
    \ FIRST files and authenticating Exp9981 and Exp9994 inputs.\n2. Add REQ-REPORT-10009-* / SCENARIO-REPORT-10009-* specs,\
    \ then write wiki_logits_b_10009.py, experiment_10009_v844_wiki_logits_b.py, and test_v844_wiki_logits_b_10009.py in chunks\
    \ <=200 lines with flushed progress lines between calls.\n3. Print flushed progress lines before and after model load,\
    \ every 15 items (and <=60s) during the 300-item dual-pass GPU1 loop, after spot-check & atomic resume verification, and\
    \ after diagnostic Exp9997 cross-run parity check.\n4. Print flushed progress lines before and after each owned gating\
    \ check (pytest 100.0 percent coverage including the 3-range adversarial_verify TAUTOLOGY unit test, AST importer check,\
    \ ruff, format, mypy --strict, spec coverage, cold replay, unified adversarial_verify --json, verdict_row_consistency_lint\
    \ --strict) and the post-gate health_run.\n5. Publish results/experiment_10009_v844_wiki_logits_b.json and print a final\
    \ flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after\
    \ every minute-scale call (model load, inference, benchmark, subprocess, test suite), and inside long loops (at least\
    \ once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines\
    \ with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and\
    \ 300s for publication within the 4800s hard cap.\n- Do NOT modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any other pre-existing shared Python module. Import any read-only helper directly from its defining module (mypy\
    \ --strict direct-import hygiene).\n- Include owned unit tests explicitly asserting: (a) artifact milestone == \"2026.12.844\"\
    , exact task_id, exact integer experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified\
    \ verifier_check passes on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1,\
    \ all flags severity==\"info\"), and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing\
    \ the canonical deliverable JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to\
    \ a pre-run agent file) and emit structured top-level dict phase_timings_s (disjoint append-only monotonic seconds across\
    \ launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication, plus GPU subphases on\
    \ GPU tasks), task_timestamps (started_at_utc, ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per\
    \ V843 operational retro).\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check,\
    \ ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10009), task_id\
    \ ('exp10009-wiki-logits-b'), milestone ('2026.12.844'), gate_policy ('current_milestone_only_v1'), random_seed (10009),\
    \ reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS (['unsloth/Qwen3.8-27B-GGUF']),\
    \ inference_substrate_class ('model_load_no_generation'), generated_tokens (0), verifier_is_oracle (false), runner_identity,\
    \ phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference, gpu_telemetry, gpu_monitor_available, concurrent_model_count\
    \ (1), runner_selection ('single_gpu_leased_gpu1'), wiki_logits_b_ready_score, shard_spec (nested dict with shard_id 'B',\
    \ slice_range '300:600', slice_start 300, slice_end 600 — NO top-level slice_start/slice_end), item_count (300), collection_forward_count\
    \ (600), spot_check_forward_count (2), overall_live_forwards (602), raw_pair_count (30), spot_check_max_abs_logit_error\
    \ (0.0), cross_run_vs_exp9997_max_abs_diff, checkpoint_resume_summary (compact with hashed sidecar reference), label_access_count\
    \ (0), shard_features_reference, raw_pairs_manifest_reference, token_traces_reference, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary.\n\nRun: cd {project_root} && CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10009_v844_wiki_logits_b.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp10010-wiki-logits-c
  title: 'Exp10010: Collect TAUTOLOGY-clean deterministic dual-pass L_pad=1024 frozen Qwen3.8-27B logits & UTF-8 byte-offset
    token traces for retained Exp9994 lettucedetect-wikipedia Shard C (600:900, 600 GPU1 forwards, 30 raw .npy pairs, nested
    shard_spec fixing V843 Exp9998 TAUTOLOGY, <=1e-12 cross-run parity vs diagnostic Exp9998, sidecar atomic resume, task-linked
    GPU telemetry)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 36
  per_unit_rows: true
  milestone: 2026.12.844
  deliverable: results/experiment_10010_v844_wiki_logits_c.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10006-contract
    artifact_field: v842_pad1024_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp10006-contract
    artifact_field: v843_wiki_cohort_retained_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9998-wiki-logits-c
    verdict: disqualified_v843_wiki_logits_c
    addressed_by: 'In V843, Exp9998 (results/experiment_9998_v843_wiki_logits_c.json, sha256:154010216cc6c7dad67728f01f4d2797253666e19e50a15594de2f5920b772af)
      finished 100 percent of its live GPU1 work (300 items, 600 forwards, 30 raw .npy pairs, spot_check_max_abs_logit_error=0.0,
      checkpoint_resume max_abs_diff=0.0, label_access_count=0, 100.0 percent coverage, cold_replay exit 0, 9/10 gates passed)
      and disqualified solely on adversarial_verify.py CRITICAL: TAUTOLOGY because top-level integer slice_start/slice_end
      (600/900) numerically collided with item_count=300, shard_item_count=300, and live_forward_count=600. Exp10010 moves
      shard slice bounds strictly inside nested shard_spec (never top-level slice_start, slice_end, or duplicate shard_item_count/raw_npy_pair_count),
      uses distinct top-level counts (item_count=300, collection_forward_count=600, spot_check_forward_count=2, overall_live_forwards=602,
      raw_pair_count=30) matching passed V840 Exp9954-Exp9956, offloads per-item checkpoint refs to a hashed sidecar, verifies
      <=1e-12 cross-run parity against diagnostic Exp9998, and adds a mandatory owned unit test running scripts/adversarial_verify.py
      --json on synthetic shard payloads for 0:300, 300:600, and 600:900 asserting zero TAUTOLOGY flags and zero warnings/criticals.'
    retire_if_same_verdict: true
  - experiment_id: exp9971-acl-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V841, exp9971-acl-logits-c was pre-emptively skipped by the conductor (zero GPU/CPU waste) because upstream
      exp9966-acl-cohort-authority blocked exp9967-pad1024-runtime-determinism solely on its brittle len(official) != 78 check
      (actual measured eligible official test rows = 79). V842 Exp9980 fixes the check via the Range-Checked All-Eligible-Official-Holdout
      Rule, unblocking Exp9981 and the entire ACL pipeline cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9944-mmlupro-logits-c
    verdict: complete_disqualified_v839_mmlupro_logits_c
    addressed_by: In V839, Exp9944 (sha256:cb8fe45c1c7b948e81c12b629c2241b4496e0a18b68385d7cfb0685dc538f0a7) completed 100
      percent of its GPU1 work cleanly (300 items, 600 forwards, 30 raw .npy pairs, spot_check_max_abs_logit_error=0.0, 100
      percent owned coverage, cold_replay passed) and disqualified SOLELY on verifier_check because V839 required exit_code==0
      and flagged_count==0 while bit-exact 0.0 emits one severity='info' notice (max_severity=0, exit_code=1) — identical
      to passed V838 Exp9929. Exp9956 enforces the unified V840 verifier_check predicate (accepting clean -1 and info-only
      0, failing closed on warn/crit) and verifies <=1e-12 cross-run parity against diagnostic Exp9944.
    retire_if_same_verdict: true
  - experiment_id: exp9853-prmbench-logits-c
    verdict: blocked_gate_check_failed
    addressed_by: In V832, exp9853-prmbench-logits-c (sha256:ced009e5e80c5bcd1cb9e203122be984575ae33504d44121c54e955247a13730)
      was pre-gate blocked cleanly because Exp9849 disqualified on self-inflicted exposure rejection of Exp9843's un-evaluated
      roster. V833 Exp9862 resolves that blocker via the Authenticated Evaluated-Exposure Rule with cryptographic zero-forward
      unopened-vault proof and passing in-run cold replay.
    retire_if_same_verdict: true
  - experiment_id: exp9846-prmbench-logits-c
    verdict: blocked_gate_check_failed
    addressed_by: In V831, exp9846-prmbench-logits-c (sha256:9fe1f90751f38cde0ff2d02527a1a2c1f7339ce1b1397c734283569f52fa42d4)
      pre-gate blocked because upstream Exp9843 disqualified solely on outside_checkout_cold_replay. V832 Exp9849 cleanly
      qualifies PRMBench_Preview cohort authority with in-run passing cold replay, unblocking Shard C on retained Exp9774
      gpu1_fa_fp32_nographs_nb512 runtime.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nExp10006 retains BOTH Carnot's qualified L_pad=1024 deterministic GPU1 runtime (Exp9981, results/experiment_9981_v842_pad1024_runtime_determinism.json,\
    \ sha256:dce10001e92f01918b52566cf24611fdc34be3d2856e06ed985c5b1f7cd1a4ff) AND V843's passed, unopened 100%-official-holdout\
    \ lettucedetect-wikipedia 900-item cohort authority (Exp9994, results/experiment_9994_v843_wiki_cohort_authority.json,\
    \ sha256:ce30b39e35feedae98119f65e0de282fd0cc67a4f2a48068819f8d234f3b6800, evaluator_vault_unopened=true).\nIn V843, Exp9998\
    \ (results/experiment_9998_v843_wiki_logits_c.json, sha256:154010216cc6c7dad67728f01f4d2797253666e19e50a15594de2f5920b772af)\
    \ completed all 300 items (600 live GPU1 forwards, 30 raw .npy pairs, 0.0 spot-check error, 0.0 atomic resume diff, 100.0\
    \ percent coverage, cold_replay exit 0) and disqualified SOLELY on adversarial_verify.py CRITICAL: TAUTOLOGY because it\
    \ emitted top-level integer slice_start (600) and slice_end (900) next to item_count=300, shard_item_count=300, and live_forward_count=600.\n\
    Exp10010 fixes this defect mechanically (Error Lifecycle Step 6) and cleanly re-collects Shard C (600:900) while proving\
    \ <=1e-12 cross-run parity against diagnostic Exp9998.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/wiki_logits_c_9998.py\
    \ (READ-ONLY diagnostic V843 reference — DO NOT copy its top-level slice_start/slice_end or duplicate count keys)\n- python/carnot/reporting/mmlupro_logits_c_9956.py\
    \ (or inspect results/experiment_9956_v840_mmlupro_logits_c.json top-level schema — passed V840 zero-TAUTOLOGY reference)\n\
    - scripts/experiments/experiment_9998_v843_wiki_logits_c.py (READ-ONLY)\n- tests/python/test_v843_wiki_logits_c_9998.py\
    \ (READ-ONLY)\n- scripts/adversarial_verify.py (check TAUTOLOGY and _is_count_field rules)\n\nTASK:\nCreate V844 spec\
    \ entries, python/carnot/reporting/wiki_logits_c_10010.py, scripts/experiments/experiment_10010_v844_wiki_logits_c.py,\
    \ and tests/python/test_v844_wiki_logits_c_10010.py.\n1. Authenticate retained Exp9981 runtime config (gpu1_fa_fp32_nographs_nb1024,\
    \ L_pad=1024, flash_attn=True, CUDA_VISIBLE_DEVICES=1, exclusive GpuLease) and retained Exp9994 public_roster.json ONLY\
    \ (strictly zero label/vault access: label_access_count=0).\n2. Run deterministic dual-pass teacher-forced forward passes\
    \ (generated_tokens=0, unsloth/Qwen3.8-27B-GGUF Q4_K_M sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169)\
    \ on Shard C (indices 600:900, 300 items = 600 collection forwards + 2 fresh spot-check forwards = 602 overall live forwards),\
    \ archive 30 raw dual-pass .npy logit pairs, record UTF-8 byte-offset per-answer-token contrastive energy, Semantic Energy\
    \ (2508.14496), Spilled Energy (2602.18671), CGM, Yamada-Arase predictability (2608.15804), GURI logit-margin, SHARS prefix-drift,\
    \ and entropy traces with zero extra GPU passes.\n3. Verify atomic per-item checkpoint resume with 0.0 diff and store\
    \ the 300 per-item checkpoint references in a compact hashed sidecar JSON (do NOT inline 300 checkpoint path dicts in\
    \ the top-level deliverable JSON).\n4. Compute cross_run_vs_exp9998_max_abs_diff against diagnostic Exp9998's authenticated\
    \ shard features on disk (verifying <=1e-12 parity; Exp9998 stays diagnostic-only, never substituted for live GPU collection).\n\
    5. CRITICAL TAUTOLOGY-PREVENTION SCHEMA RULE (Error Lifecycle Step 6):\n   - NEVER emit top-level slice_start, slice_end,\
    \ shard_item_count, raw_npy_pair_count, or live_forward_count.\n   - Store shard bounds strictly inside nested dict shard_spec\
    \ (keys: shard_id=\"C\", slice_range=\"600:900\", slice_start=600, slice_end=900).\n   - Use ONLY clean, non-colliding\
    \ top-level counts matching passed V840 Exp9954-Exp9956: item_count (300), collection_forward_count (600), spot_check_forward_count\
    \ (2), overall_live_forwards (602), raw_pair_count (30), generated_tokens (0), label_access_count (0).\n   - Add a MANDATORY\
    \ owned unit test that constructs synthetic candidate artifacts for ALL THREE shard ranges (0:300, 300:600, 600:900) and\
    \ invokes scripts/adversarial_verify.py --json, asserting zero TAUTOLOGY flags and zero warning/critical flags on all\
    \ three.\n6. Per V843 operational retro, emit structured top-level dict phase_timings_s (with disjoint monotonic runner-entry\
    \ durations including launch, input_load, model_load, forward_cond, forward_uncond, cpu_features, raw_archive_and_spot_check,\
    \ checkpoint_resume, owned_gates, cold_replay, artifact_gates, health_run, publication), task_timestamps, and task-linked\
    \ gpu_telemetry (gpu_monitor_available, concurrent_model_count=1, runner_selection=\"single_gpu_leased_gpu1\").\n\nVALIDATION\
    \ GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task, in a prior\
    \ milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and every other *_ready_score,\
    \ depend only on checks of the code that this milestone creates or changes. Those checks include every existing test that\
    \ imports a changed module. If there is nothing to check, or a check did not run, the gate fails.\n2. Older milestone\
    \ tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run. Run it after\
    \ the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every failure\
    \ and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency, test\
    \ duration, shard duration) is a reported measurement. It is never part of pass or fail, and new tests do not assert it.\
    \ Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication\
    \ checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports\
    \ a readiness score.\n\nCONCRETE STEPS:\n1. Print a flushed progress line before and after reading EXISTING CODE TO READ\
    \ FIRST files and authenticating Exp9981 and Exp9994 inputs.\n2. Add REQ-REPORT-10010-* / SCENARIO-REPORT-10010-* specs,\
    \ then write wiki_logits_c_10010.py, experiment_10010_v844_wiki_logits_c.py, and test_v844_wiki_logits_c_10010.py in chunks\
    \ <=200 lines with flushed progress lines between calls.\n3. Print flushed progress lines before and after model load,\
    \ every 15 items (and <=60s) during the 300-item dual-pass GPU1 loop, after spot-check & atomic resume verification, and\
    \ after diagnostic Exp9998 cross-run parity check.\n4. Print flushed progress lines before and after each owned gating\
    \ check (pytest 100.0 percent coverage including the 3-range adversarial_verify TAUTOLOGY unit test, AST importer check,\
    \ ruff, format, mypy --strict, spec coverage, cold replay, unified adversarial_verify --json, verdict_row_consistency_lint\
    \ --strict) and the post-gate health_run.\n5. Publish results/experiment_10010_v844_wiki_logits_c.json and print a final\
    \ flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after\
    \ every minute-scale call (model load, inference, benchmark, subprocess, test suite), and inside long loops (at least\
    \ once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines\
    \ with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and\
    \ 300s for publication within the 4800s hard cap.\n- Do NOT modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any other pre-existing shared Python module. Import any read-only helper directly from its defining module (mypy\
    \ --strict direct-import hygiene).\n- Include owned unit tests explicitly asserting: (a) artifact milestone == \"2026.12.844\"\
    , exact task_id, exact integer experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified\
    \ verifier_check passes on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1,\
    \ all flags severity==\"info\"), and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing\
    \ the canonical deliverable JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to\
    \ a pre-run agent file) and emit structured top-level dict phase_timings_s (disjoint append-only monotonic seconds across\
    \ launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication, plus GPU subphases on\
    \ GPU tasks), task_timestamps (started_at_utc, ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per\
    \ V843 operational retro).\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check,\
    \ ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10010), task_id\
    \ ('exp10010-wiki-logits-c'), milestone ('2026.12.844'), gate_policy ('current_milestone_only_v1'), random_seed (10010),\
    \ reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS (['unsloth/Qwen3.8-27B-GGUF']),\
    \ inference_substrate_class ('model_load_no_generation'), generated_tokens (0), verifier_is_oracle (false), runner_identity,\
    \ phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference, gpu_telemetry, gpu_monitor_available, concurrent_model_count\
    \ (1), runner_selection ('single_gpu_leased_gpu1'), wiki_logits_c_ready_score, shard_spec (nested dict with shard_id 'C',\
    \ slice_range '600:900', slice_start 600, slice_end 900 — NO top-level slice_start/slice_end), item_count (300), collection_forward_count\
    \ (600), spot_check_forward_count (2), overall_live_forwards (602), raw_pair_count (30), spot_check_max_abs_logit_error\
    \ (0.0), cross_run_vs_exp9998_max_abs_diff, checkpoint_resume_summary (compact with hashed sidecar reference), label_access_count\
    \ (0), shard_features_reference, raw_pairs_manifest_reference, token_traces_reference, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary.\n\nRun: cd {project_root} && CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10010_v844_wiki_logits_c.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp10011-wiki-admission
  title: 'Exp10011: Admit all 900 unexposed lettucedetect-wikipedia L_pad=1024 dual-pass items across V844 Shards A/B/C (Exp10008-Exp10010),
    cold-recompute all 90 raw .npy pairs in float64 (diff<=1e-12), verify UTF-8 byte-offset token traces, derive symmetric
    CGM + Semantic/Spilled/CORTEX/GURI/SHARS/Yamada-Arase/PACE/Configuration-Shift features with label_access_count=0, and
    publish hashed static/online/trace views'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.844
  deliverable: results/experiment_10011_v844_wiki_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10006-contract
    artifact_field: v843_wiki_cohort_retained_score
    op: ==
    value: 1
  - upstream: exp10008-wiki-logits-a
    artifact_field: wiki_logits_a_ready_score
    op: ==
    value: 1
  - upstream: exp10009-wiki-logits-b
    artifact_field: wiki_logits_b_ready_score
    op: ==
    value: 1
  - upstream: exp10010-wiki-logits-c
    artifact_field: wiki_logits_c_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9999-wiki-admission
    verdict: blocked_gate_check_failed
    addressed_by: In V843, Exp9999 pre-gate blocked cleanly with zero wasted compute because Exp9996-Exp9998 disqualified
      solely on top-level slice_start/slice_end TAUTOLOGY flags. Exp10011 gates on TAUTOLOGY-clean V844 Shards A/B/C (Exp10008-Exp10010)
      and retained passed Exp9994 cohort authority.
    retire_if_same_verdict: true
  - experiment_id: exp9972-acl-admission
    verdict: blocked_upstream_retired
    addressed_by: In V841, exp9972-acl-admission was pre-emptively skipped by the conductor (zero GPU/CPU waste) because upstream
      exp9966-acl-cohort-authority blocked exp9967-pad1024-runtime-determinism solely on its brittle len(official) != 78 check
      (actual measured eligible official test rows = 79). V842 Exp9980 fixes the check via the Range-Checked All-Eligible-Official-Holdout
      Rule, unblocking Exp9981 and the entire ACL pipeline cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9945-mmlupro-admission
    verdict: blocked_gate_check_failed
    addressed_by: In V839, Exp9945 pre-gate blocked cleanly because Exp9942-Exp9944 disqualified solely on V839's overly strict
      verifier_check rejecting info-only max_severity=0 on bit-exact 0.0 spot-check error. V840 Exp9954-Exp9956 enforce the
      unified verifier_check predicate, unblocking Exp9957.
    retire_if_same_verdict: true
  - experiment_id: exp9788-halueval-admission
    verdict: complete_null_v827_halueval_admission
    addressed_by: In V827, Exp9788 (sha256:44868fdf6b91731c70830bab0bd678aeb948bcce3775747ef5ca1275a9f6593c) admitted all
      900 items and cold-recomputed all 90 archived raw .npy logit pairs with max_abs_recompute_diff=0.0, label_access_count=0,
      100.0 percent coverage (249/249), and passing owned_pytest/ruff/format/mypy/spec/cold_replay. It returned admission_ready_score=0
      solely because candidate.json set MODEL_SPECS=[] without target_model, triggering adversarial_verify WARN METHODOLOGY_MISSING.
      Exp9797 explicitly sets target_model='not_applicable_no_model_load' alongside MODEL_SPECS=[], checks adversarial_verify
      via verifier_check (max_severity==0), and cross-checks 0.0 feature parity against Exp9788.
    retire_if_same_verdict: true
  - experiment_id: exp9779-halueval-admission
    verdict: blocked_gate_check_failed
    addressed_by: In V826, Exp9779 (results/experiment_9779_halueval_admission.json, sha256:4045073b87c388b18074d8ad286cba14d94d97f4c9bfabce2cd43551838145bb)
      blocked solely on exp9776-halueval-logits-a.logits_a_ready_score==0 (caused by halueval_logits_a_9776.py:849 checking
      exit_code==0 on info-only adversarial_verify output), while Shards B (Exp9777) and C (Exp9778) both passed. Exp9788
      consumes Exp9786's clean Shard A (with verifier_check) alongside retained Exp9777 Shard B and Exp9778 Shard C.
    retire_if_same_verdict: true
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
  prompt: 'CONTEXT:

    Exp10006 retains passed Exp9994 lettucedetect-wikipedia cohort authority (900 items = TRAIN360/CAL240/TEST300, 100% official
    test-00000 TEST300, evaluator_vault_unopened=true). Exp10008-Exp10010 cleanly collected all three L_pad=1024 GPU1 shards
    (0:300, 300:600, 600:900; 1,800 collection forwards, 90 raw .npy pairs, UTF-8 token traces, zero TAUTOLOGY flags).


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/acl_admission_9986.py (READ-ONLY passed V842 reference)

    - scripts/experiments/experiment_9986_v842_acl_admission.py (READ-ONLY)

    - tests/python/test_v842_acl_admission_9986.py (READ-ONLY)


    TASK:

    Create V844 spec entries, python/carnot/reporting/wiki_admission_10011.py, scripts/experiments/experiment_10011_v844_wiki_admission.py,
    and tests/python/test_v844_wiki_admission_10011.py.

    1. Authenticate retained Exp9994 public_roster.json (never opening evaluator_vault.json; label_access_count=0) and all
    three V844 shard artifacts (Exp10008-Exp10010), confirming exact disjoint coverage of all 900 items and 90 raw .npy pairs.

    2. Cold-recompute all 90 raw dual-pass .npy logit pairs in float64 and assert max_abs_recompute_diff <= 1e-12.

    3. Verify UTF-8 byte-offset token trace integrity across all 900 items and derive symmetric CGM, Semantic Energy (2508.14496),
    Spilled Energy (2602.18671), CORTEX residual, GURI logit-margin stability, SHARS prefix-drift, Yamada-Arase input-side
    predictability (2608.15804), PACE relative-Mahalanobis covariates, and 2608.01460 configuration-shift summary statistics
    with zero label access.

    4. Publish SHA256-hashed static (TRAIN360/CAL240/TEST300), online (STREAM360 = 12 blocks of 30), and token-trace views
    under results/raw/experiment_10011_v844_wiki_admission/. Keep primary deliverable JSON compact and TAUTOLOGY-clean (no
    duplicate numeric summary aliases).


    VALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,
    in a prior milestone, or in a reused module.

    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code
    that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there
    is nothing to check, or a check did not run, the gate fails.

    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.
    Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every
    failure and timeout. A health run result never changes a gate, a verdict, or a score.

    3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass
    or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process
    safety timeouts and artifact fabrication checks (such as minimum duration) remain.

    4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.


    CONCRETE STEPS:

    1. Print a flushed progress line before and after reading EXISTING CODE TO READ FIRST files.

    2. Add REQ-REPORT-10011-* / SCENARIO-REPORT-10011-* specs, then write wiki_admission_10011.py, experiment_10011_v844_wiki_admission.py,
    and test_v844_wiki_admission_10011.py in chunks <=200 lines with flushed progress lines between calls.

    3. Print flushed progress lines after shard authentication, every 15 raw .npy pairs during float64 cold recompute, and
    after writing hashed static/online/trace views.

    4. Run all owned gating checks (100.0 percent coverage, AST importer check, ruff, format, mypy --strict, spec coverage,
    cold replay, unified adversarial_verify --json, verdict_row_consistency_lint --strict) and the time-limited post-gate
    health_run with flushed progress lines before and after each check.

    5. Publish results/experiment_10011_v844_wiki_admission.json and print a final flushed summary.

    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale
    call (model load, inference, benchmark, subprocess, test suite), and inside long loops (at least once every 60s) so no
    silence gap ever approaches 600s.

    - Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.

    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.

    - Do NOT modify python/carnot/reporting/historical_contract_inputs.py or any other pre-existing shared Python module.
    Import any read-only helper directly from its defining module (mypy --strict direct-import hygiene).

    - Include owned unit tests explicitly asserting: (a) artifact milestone == "2026.12.844", exact task_id, exact integer
    experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified verifier_check passes on clean
    (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1, all flags severity=="info"),
    and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing the canonical deliverable
    JSON.

    - Initialize the execution phase clock strictly at runner entry (never backdating to a pre-run agent file) and emit structured
    top-level dict phase_timings_s (disjoint append-only monotonic seconds across launch, input_load, compute, owned_gates,
    cold_replay, artifact_gates, health_run, publication, plus GPU subphases on GPU tasks), task_timestamps (started_at_utc,
    ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per V843 operational retro).

    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check, ruff check, ruff format
    --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json
    under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py
    --strict BEFORE publishing the canonical deliverable JSON.

    - Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10011), task_id (''exp10011-wiki-admission''), milestone (''2026.12.844''), gate_policy (''current_milestone_only_v1''),
    random_seed (10011), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS ([]),
    inference_substrate_class (''no_model_load''), verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s,
    task_timestamps, task_clock_reference, wiki_admission_ready_score, admitted_item_count (900), raw_pair_count (90), max_abs_recompute_diff,
    label_access_count (0), split_counts, shars_prefix_drift_summary, config_shift_feature_summary, static_view_reference,
    online_stream_reference, token_trace_view_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10011_v844_wiki_admission.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp10012-wiki-prospective-energy
  title: 'Exp10012: Fit and seal 23 prospective lettucedetect-wikipedia item arms (10 in-domain incl. localized_contrastive_energy,
    probability_length_rich, symmetric cgm_semantic_energy vs cgm_prob_control, touckan_energy [2610.29909], kan_tsl_energy,
    svgp_kan_energy, combined_rich, legacy_raw_energy, length_only + 13 unchanged zero-shot heads from all 12 retained upstream
    authorities) plus 3 token/span heads on TRAIN360/CAL240 with Pure-CAL240 FST-CP, Smoothed Conformal Testing (arXiv:2611.27315),
    discrete CiteGuard Span-FDR, HG-CRC, DS-CP, CSA, CLIFT, and e-Closure'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.844
  deliverable: results/experiment_10012_v844_wiki_prospective_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10011-wiki-admission
    artifact_field: wiki_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10006-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  - upstream: exp10006-contract
    artifact_field: v842_acl_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10006-contract
    artifact_field: v840_mmlupro_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10006-contract
    artifact_field: v838_nlifever_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10006-contract
    artifact_field: v837_tool_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10006-contract
    artifact_field: v836_readme_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10006-contract
    artifact_field: v835_summ_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10006-contract
    artifact_field: v834_gsmplus_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10006-contract
    artifact_field: v833_prmbench_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10006-contract
    artifact_field: v831_fever_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10006-contract
    artifact_field: v830_qa_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10006-contract
    artifact_field: v829_dialogue_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10006-contract
    artifact_field: v828_general_heads_retained_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp10000-wiki-prospective-energy
    verdict: blocked_gate_check_failed
    addressed_by: In V843, Exp10000 pre-gate blocked cleanly because Exp9996-Exp9998 disqualified on top-level slice_start/slice_end
      TAUTOLOGY flags. Exp10012 gates on TAUTOLOGY-clean V844 admission (Exp10011) and all 12 retained transfer head authorities
      in Exp10006.
    retire_if_same_verdict: true
  - experiment_id: exp9973-acl-prospective-energy
    verdict: blocked_upstream_retired
    addressed_by: In V841, exp9973-acl-prospective-energy was pre-emptively skipped by the conductor (zero GPU/CPU waste)
      because upstream exp9966-acl-cohort-authority blocked exp9967-pad1024-runtime-determinism solely on its brittle len(official)
      != 78 check (actual measured eligible official test rows = 79). V842 Exp9980 fixes the check via the Range-Checked All-Eligible-Official-Holdout
      Rule, unblocking Exp9981 and the entire ACL pipeline cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9789-prospective-contrastive-energy
    verdict: blocked_gate_check_failed
    addressed_by: In V827, Exp9789 was gate-blocked solely because Exp9788 set admission_ready_score=0 on an omitted target_model
      warning despite 0.0 recompute diff across 90 raw pairs. Exp9797 fixes target_model provenance cleanly, unblocking Exp9799
      on the exact 900-item HaluEval/general admitted view.
    retire_if_same_verdict: true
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
  prompt: 'CONTEXT:

    Exp10011 admitted all 900 unexposed lettucedetect-wikipedia items (L_pad=1024, 91.78% >512 tokens, 100% official test-00000
    TEST300 strictly unopened). This task fulfills CLAUDE.md''s Energy-Based Calibrated-Decision Training Floor without touching
    generator weights.

    In V842 (Exp9989 on lettucedetect-acl), touckan_energy (2610.29909) was the sole alpha=0.10 Pure-CAL240 FST-CP certifier
    (61/300 at 3.28% error), cgm_semantic_energy beat cgm_prob_control by +5.74pp AUROC, token_contrastive_energy beat token_prob_entropy
    by +8.60pp token AUROC, and discrete CiteGuard Span-FDR made 0/4,410 discoveries under CAL240''s 1/(n_cal+1) floor. Exp10012
    prospectively seals all 23 item heads + 3 token/span heads + deterministic tie-block Smoothed Conformal Testing (arXiv:2611.27315)
    alongside discrete CiteGuard Span-FDR strictly before TEST300 access.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/acl_prospective_energy_9987.py (READ-ONLY passed V842 reference)

    - scripts/experiments/experiment_9987_v842_acl_prospective_energy.py (READ-ONLY)

    - tests/python/test_v842_acl_prospective_energy_9987.py (READ-ONLY)


    TASK:

    Create V844 spec entries, python/carnot/reporting/wiki_prospective_energy_10012.py, scripts/experiments/experiment_10012_v844_wiki_prospective_energy.py,
    and tests/python/test_v844_wiki_prospective_energy_10012.py.

    1. Fit all 10 in-domain item heads strictly on TRAIN360 (with 5-fold OOF temperature scaling so CAL240 stays pure): localized_contrastive_energy,
    probability_length_rich, symmetric cgm_semantic_energy vs cgm_prob_control, touckan_energy (2610.29909), kan_tsl_energy,
    svgp_kan_energy, combined_rich, legacy_raw_energy, length_only.

    2. Score all 13 unchanged zero-shot transfer heads authenticated from all 12 retained upstream authorities (Exp9987 ACL,
    Exp9958 MMLU-Pro, Exp9933 NLI-FEVER, Exp9920 Tool, Exp9907 README, Exp9894 Summ, Exp9881 GSM-Plus, Exp9868 PRMBench, Exp9838
    FEVER, Exp9825 QA, Exp9812 Dialogue, Exp9799 General — including both ACL localized_contrastive_energy and ACL touckan_energy)
    without re-fitting.

    3. Fit 3 token/span localization heads strictly on TRAIN360 character spans: token_contrastive_energy, token_prob_entropy,
    and token_yamada_arase_predictability (2608.15804).

    4. Calibrate strictly on Pure-CAL240 (zero TEST300 label/span access; test300_label_access_count=0): Primary-First FST-CP
    (q_start=0.15, n_min=29, alpha=0.10/0.20/0.40 + multi-alpha monotonicity check), deterministic tie-block Smoothed Conformal
    Testing (arXiv:2611.27315) Span-FDR vs discrete CiteGuard BH/BY Span-FDR (q=0.10/0.20), HG-CRC, DS-CP, CSA, CLIFT, and
    e-Closure.

    5. Seal fitted_heads.json and predictions.json with SHA256 digests strictly before TEST300 access, keeping TEST300 labels
    and spans completely unopened.


    VALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,
    in a prior milestone, or in a reused module.

    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code
    that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there
    is nothing to check, or a check did not run, the gate fails.

    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.
    Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every
    failure and timeout. A health run result never changes a gate, a verdict, or a score.

    3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass
    or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process
    safety timeouts and artifact fabrication checks (such as minimum duration) remain.

    4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.


    CONCRETE STEPS:

    1. Print a flushed progress line before and after reading EXISTING CODE TO READ FIRST files and authenticating Exp10011
    + all 12 retained head authorities.

    2. Add REQ-REPORT-10012-* / SCENARIO-REPORT-10012-* specs, then write wiki_prospective_energy_10012.py, experiment_10012_v844_wiki_prospective_energy.py,
    and test_v844_wiki_prospective_energy_10012.py in chunks <=200 lines with flushed progress lines between calls.

    3. Print flushed progress lines after fitting the 10 in-domain item heads, scoring the 13 transfer heads, fitting the
    3 token/span heads, calibrating Pure-CAL240 FST-CP / Smoothed-CT (2611.27315) / CiteGuard / e-Closure, and writing hashed
    seals.

    4. Run all owned gating checks (100.0 percent coverage, AST importer check, ruff, format, mypy --strict, spec coverage,
    cold replay, unified adversarial_verify --json, verdict_row_consistency_lint --strict) and the post-gate health_run with
    flushed progress lines before and after each check.

    5. Publish results/experiment_10012_v844_wiki_prospective_energy.json and print a final flushed summary.

    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale
    call (model load, inference, benchmark, subprocess, test suite), and inside long loops (at least once every 60s) so no
    silence gap ever approaches 600s.

    - Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.

    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.

    - Do NOT modify python/carnot/reporting/historical_contract_inputs.py or any other pre-existing shared Python module.
    Import any read-only helper directly from its defining module (mypy --strict direct-import hygiene).

    - Include owned unit tests explicitly asserting: (a) artifact milestone == "2026.12.844", exact task_id, exact integer
    experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified verifier_check passes on clean
    (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1, all flags severity=="info"),
    and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing the canonical deliverable
    JSON.

    - Initialize the execution phase clock strictly at runner entry (never backdating to a pre-run agent file) and emit structured
    top-level dict phase_timings_s (disjoint append-only monotonic seconds across launch, input_load, compute, owned_gates,
    cold_replay, artifact_gates, health_run, publication, plus GPU subphases on GPU tasks), task_timestamps (started_at_utc,
    ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per V843 operational retro).

    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check, ruff check, ruff format
    --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json
    under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py
    --strict BEFORE publishing the canonical deliverable JSON.

    - Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10012), task_id (''exp10012-wiki-prospective-energy''), milestone (''2026.12.844''), gate_policy (''current_milestone_only_v1''),
    random_seed (10012), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS ([]),
    inference_substrate_class (''no_model_load''), verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s,
    task_timestamps, task_clock_reference, wiki_static_predictions_ready_score, item_head_count (23), token_head_count (3),
    test300_label_access_count (0), test300_span_access_count (0), fitted_heads_reference, sealed_predictions_reference, pure_cal240_calibration_summary,
    smoothed_ct_calibration_summary, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10012_v844_wiki_prospective_energy.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp10013-wiki-shifted-self-learning
  title: 'Exp10013: Run TAUTOLOGY-clean cross-length vs cross-domain FR-11 shifted continuous self-learning (V831 FEVER Gold
    L_pad=512 same-domain shorter prior vs V842 lettucedetect-acl L_pad=1024 same-length cross-domain prior -> lettucedetect-wikipedia
    L_pad=1024 STREAM360, 12 delayed blocks of 30) with KAN-CL (2605.12306), Configuration-Shift (2608.01460) + PACE + Cost-Aware
    ACI (2605.24463) + CPV + UP-OCP/OLCP diagnostic shadows, and real E2E-020 exit-73 recovery (0.0 diff)'
  phase: 3
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.844
  deliverable: results/experiment_10013_v844_wiki_shifted_self_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10011-wiki-admission
    artifact_field: wiki_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10006-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  - upstream: exp10006-contract
    artifact_field: v831_fever_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10006-contract
    artifact_field: v842_acl_heads_retained_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp10001-wiki-shifted-self-learning
    verdict: blocked_gate_check_failed
    addressed_by: In V843, Exp10001 pre-gate blocked cleanly because Exp9996-Exp9998 disqualified on top-level slice_start/slice_end
      TAUTOLOGY flags. Exp10013 gates on TAUTOLOGY-clean V844 admission (Exp10011) and retained V831 FEVER + V842 ACL authorities
      in Exp10006.
    retire_if_same_verdict: true
  - experiment_id: exp9974-acl-shifted-self-learning
    verdict: blocked_upstream_retired
    addressed_by: In V841, exp9974-acl-shifted-self-learning was pre-emptively skipped by the conductor (zero GPU/CPU waste)
      because upstream exp9966-acl-cohort-authority blocked exp9967-pad1024-runtime-determinism solely on its brittle len(official)
      != 78 check (actual measured eligible official test rows = 79). V842 Exp9980 fixes the check via the Range-Checked All-Eligible-Official-Holdout
      Rule, unblocking Exp9981 and the entire ACL pipeline cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9921-tool-shifted-self-learning
    verdict: complete_null_v837_tool_shifted_learning
    addressed_by: In V837, Exp9921 (results/experiment_9921_v837_tool_shifted_self_learning.json, sha256:874563d98a3fd8058516a9414707fe58e37beec7468a33001759db9d55101a84)
      passed all owned functional/coverage/recovery checks but was marked disposition='blocked' in Exp9925 because three top-level
      numeric fields (label_access_count=360.0, stream_items=360.0, stream_item_count=360.0) triggered CRITICAL TAUTOLOGY
      in adversarial_verify.py. Exp9934 eliminates duplicate top-level numeric aliases (keeping only top-level label_access_count
      while nesting stream_schedule block_count=12 and block_size=30), enforces scripts/adversarial_verify.py --json max_severity==0
      BEFORE publication, and tests same-domain pure-regime-shift (V831 FEVER Contradiction -> V838 NLI-FEVER NEI) plus extrinsic
      warm-start (V835 Summ -> NEI).
    retire_if_same_verdict: true
  - experiment_id: exp9790-shifted-stream-self-learning
    verdict: blocked_gate_check_failed
    addressed_by: In V827, Exp9790 was gate-blocked solely because Exp9788 set admission_ready_score=0 on an omitted target_model
      warning. Exp9797 fixes target_model provenance cleanly, unblocking Exp9800.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nExp10011 published the 360-item causal online stream (STREAM360 = 12 blocks of 30) for lettucedetect-wikipedia\
    \ (L_pad=1024) while keeping TEST300 labels strictly unopened. Exp10013 directly tests a crisp scientific contrast motivated\
    \ by arXiv:2608.01460 (Conformalized LLMs under Configuration Shift): under causal delayed-block self-learning on long-context\
    \ Wikipedia contradictions (L_pad=1024), does a same-domain shorter-context warm-start (V831 FEVER Gold L_pad=512, Exp9838)\
    \ beat or lose to a same-length cross-domain warm-start (V842 lettucedetect-acl L_pad=1024, Exp9987)?\n\nEXISTING CODE\
    \ TO READ FIRST:\n- python/carnot/reporting/acl_shifted_self_learning_9988.py (READ-ONLY passed V842 reference)\n- scripts/experiments/experiment_9988_v842_acl_shifted_self_learning.py\
    \ (READ-ONLY)\n- tests/python/test_v842_acl_shifted_self_learning_9988.py (READ-ONLY)\n\nTASK:\nCreate V844 spec entries,\
    \ python/carnot/reporting/wiki_shifted_self_learning_10013.py, scripts/experiments/experiment_10013_v844_wiki_shifted_self_learning.py,\
    \ and tests/python/test_v844_wiki_shifted_self_learning_10013.py (local helper isolation: do NOT import Exp10012).\n1.\
    \ Run causal delayed-block online updates across STREAM360 (12 blocks of 30; predict block b strictly before observing\
    \ block b labels; zero TEST300 label access) comparing:\n   - adaptive_localized_energy_from_fever (V831 FEVER L_pad=512\
    \ warm-start)\n   - adaptive_localized_energy_from_acl (V842 ACL L_pad=1024 warm-start)\n   - adaptive_probability_length_rich_from_fever\
    \ and adaptive_probability_length_rich_from_acl (matched online controls)\n   - adaptive_kan_cl_refit (KAN-CL per-knot\
    \ regularization 2605.12306)\n   - frozen_fever_prior and frozen_acl_prior (zero-update baselines)\n2. Run non-interfering\
    \ diagnostic shadows (never altering confirmatory predictions): arXiv:2608.01460 Configuration-Shift plug-in bound & fragility-aware\
    \ calibration shadow, PACE relative-Mahalanobis proactive shift detector, Cost-Aware ACI (2605.24463), CPV trajectory\
    \ CRC, UP-OCP, OLCP, and Counterfactual IPW-OCP.\n3. Verify real fresh-subprocess E2E-020 exit-73 hard-exit crash recovery\
    \ (0.0 numeric diff between uninterrupted and resumed trajectories) and seal TEST300 online predictions with SHA256 before\
    \ TEST300 access.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction\
    \ in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and\
    \ every other *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks include\
    \ every existing test that imports a changed module. If there is nothing to check, or a check did not run, the gate fails.\n\
    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.\
    \ Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every\
    \ failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency,\
    \ test duration, shard duration) is a reported measurement. It is never part of pass or fail, and new tests do not assert\
    \ it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication\
    \ checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports\
    \ a readiness score.\n\nCONCRETE STEPS:\n1. Print a flushed progress line before and after reading EXISTING CODE TO READ\
    \ FIRST files.\n2. Add REQ-REPORT-10013-* / SCENARIO-REPORT-10013-* specs, then write wiki_shifted_self_learning_10013.py,\
    \ experiment_10013_v844_wiki_shifted_self_learning.py, and test_v844_wiki_shifted_self_learning_10013.py in chunks <=200\
    \ lines with flushed progress lines between calls.\n3. Print flushed progress lines after each causal block group, after\
    \ the diagnostic shadows, after real subprocess E2E-020 exit-73 recovery (0.0 diff), and after writing the sealed online\
    \ predictions.\n4. Run all owned gating checks (100.0 percent coverage, AST importer check, ruff, format, mypy --strict,\
    \ spec coverage, cold replay, unified adversarial_verify --json, verdict_row_consistency_lint --strict) and the post-gate\
    \ health_run with flushed progress lines before and after each check.\n5. Publish results/experiment_10013_v844_wiki_shifted_self_learning.json\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, benchmark, subprocess, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Do NOT modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any other pre-existing shared Python module. Import any read-only helper directly from its defining module (mypy\
    \ --strict direct-import hygiene).\n- Include owned unit tests explicitly asserting: (a) artifact milestone == \"2026.12.844\"\
    , exact task_id, exact integer experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified\
    \ verifier_check passes on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1,\
    \ all flags severity==\"info\"), and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing\
    \ the canonical deliverable JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to\
    \ a pre-run agent file) and emit structured top-level dict phase_timings_s (disjoint append-only monotonic seconds across\
    \ launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication, plus GPU subphases on\
    \ GPU tasks), task_timestamps (started_at_utc, ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per\
    \ V843 operational retro).\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check,\
    \ ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10013), task_id\
    \ ('exp10013-wiki-shifted-self-learning'), milestone ('2026.12.844'), gate_policy ('current_milestone_only_v1'), random_seed\
    \ (10013), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS ([]), inference_substrate_class\
    \ ('no_model_load'), verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps,\
    \ task_clock_reference, wiki_online_predictions_ready_score, stream_item_count (360), block_count (12), test300_label_access_count\
    \ (0), e2e_020_recovery_max_abs_diff (0.0), e2e_020_exit_code_observed (73), sealed_online_predictions_reference, config_shift_shadow_summary,\
    \ pace_shadow_summary, diagnostic_shadows_summary, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\
    \nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10013_v844_wiki_shifted_self_learning.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp10014-wiki-decision-audit
  title: 'Exp10014: Authenticate Exp10012/Exp10013 seals, open retained Exp9994 100%-official-holdout lettucedetect-wikipedia
    TEST300 labels & character spans once (N=300, 10,000 paired bootstrap draws, seed=9994), audit Long-Context Contradiction
    GAP-ORACLE-DISTINCT, TOUCKAN alpha=0.10 replication, symmetric CGM energy vs prob control, Smoothed Conformal Testing
    (2611.27315) vs discrete CiteGuard Span-FDR, token/span localization, length-invariance (TRACT-style) tertiles, 12-source
    transfer (FEVER vs ACL), and cross-length vs cross-domain shifted self-learning'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.844
  deliverable: results/experiment_10014_v844_wiki_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10011-wiki-admission
    artifact_field: wiki_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10012-wiki-prospective-energy
    artifact_field: wiki_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp10013-wiki-shifted-self-learning
    artifact_field: wiki_online_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp10002-wiki-decision-audit
    verdict: blocked_gate_check_failed
    addressed_by: In V843, Exp10002 pre-gate blocked cleanly because Exp9996-Exp9998 disqualified on top-level slice_start/slice_end
      TAUTOLOGY flags. Exp10014 gates on TAUTOLOGY-clean V844 admission (Exp10011), prospective seals (Exp10012), and shifted
      self-learning seals (Exp10013).
    retire_if_same_verdict: true
  - experiment_id: exp9975-acl-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V841, exp9975-acl-decision-audit was pre-emptively skipped by the conductor (zero GPU/CPU waste) because
      upstream exp9966-acl-cohort-authority blocked exp9967-pad1024-runtime-determinism solely on its brittle len(official)
      != 78 check (actual measured eligible official test rows = 79). V842 Exp9980 fixes the check via the Range-Checked All-Eligible-Official-Holdout
      Rule, unblocking Exp9981 and the entire ACL pipeline cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9840-fever-decision-audit
    verdict: complete_null_v831_fever_decision_audit
    addressed_by: In V831, Exp9840 (results/experiment_9840_v831_fever_decision_audit.json, sha256:ce631ce638c176cc8d229783f371ca55e6632f01a63c6fd68c461200c5bee31e)
      was an honest scientific null on FEVER Gold Evidence TEST300 while proving localized_contrastive_energy beat legacy_raw_energy
      by +13.35pp AUROC and adaptive_localized_energy beat adaptive control by +0.0421 Brier, and diagnosing that fixed ascending
      FST-CP halted at tau=0.01 on empty CAL150 support. Exp9857 audits a completely independent mathematical/logical step-reasoning
      cohort (PRMBench_Preview TEST200, 8 error categories) with TRAIN300-OOF-Quantile FST-CP plus Bai & Ramdas e-closure
      recertification (arXiv:2610.35821) eliminating the empty-set early stop.
    retire_if_same_verdict: true
  - experiment_id: exp9801-prospective-decision-audit
    verdict: complete_null_v828_decision_audit
    addressed_by: In V828, Exp9801 (sha256:d9a03647b237688accbd0da6f7aafea4843a5454d1d6e73e71945de1364bd18b) ran cleanly on
      open-domain HaluEval/general (no knowledge passage, only 44/300 errors) and exposed a symmetric-residual calibration
      dead-zone (conformal_radius=0.745..0.844 forcing 0/300 accepted on all 8 static arms) plus long-response degradation
      of linear lce (short=0.6716, medium=0.5145, long=0.4695; combined_rich=0.5973; adaptive_scale_bias Brier 0.5927->0.1266).
      Exp9814 audits a NEW completely unexposed knowledge-grounded 50/50-balanced corpus (HaluEval/dialogue, ~150 TEST300
      errors = 3.4x statistical power), eliminates the calibration dead-zone via Exp9804's accept_lte=0.1 + SCRC (2512.12844),
      and adds cross-dataset transfer.
    retire_if_same_verdict: true
  - experiment_id: exp9791-prospective-decision-audit
    verdict: blocked_gate_check_failed
    addressed_by: In V827, Exp9791 was pre-emptively skipped because Exp9789/Exp9790 blocked on Exp9788's missing target_model
      warning. Exp9797-Exp9800 close that defect cleanly, delivering authenticated sealed predictions for the one-shot TEST300
      audit.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nExp10012 and Exp10013 sealed all prospective static, token/span, and online predictions on retained Exp9994's\
    \ 100%-official-holdout lettucedetect-wikipedia TEST300 (N=300, 300/300 official test-00000 rows, 91.78% >512 tokens,\
    \ verifier_is_oracle=false) before any TEST300 label or span access. Exp10014 opens Exp9994's evaluator_vault.json ONCE\
    \ after cryptographically authenticating both seals, producing the authoritative 13th sealed benchmark audit (which Exp10017\
    \ then combines with all 12 prior sealed audits in the dedicated 13-benchmark regime synthesis).\n\nEXISTING CODE TO READ\
    \ FIRST:\n- python/carnot/reporting/acl_decision_audit_9989.py (READ-ONLY passed V842 reference)\n- scripts/experiments/experiment_9989_v842_acl_decision_audit.py\
    \ (READ-ONLY)\n- tests/python/test_v842_acl_decision_audit_9989.py (READ-ONLY)\n\nTASK:\nCreate V844 spec entries, python/carnot/reporting/wiki_decision_audit_10014.py,\
    \ scripts/experiments/experiment_10014_v844_wiki_decision_audit.py, and tests/python/test_v844_wiki_decision_audit_10014.py.\n\
    1. Cryptographically authenticate Exp10011, Exp10012 sealed_predictions_reference, and Exp10013 sealed_online_predictions_reference\
    \ BEFORE opening Exp9994's evaluator_vault.json; record authentication_monotonic_timestamp_ns < label_open_monotonic_timestamp_ns.\n\
    2. Evaluate all 23 item arms, 3 token/span heads, and all online shifted-learning arms on official TEST300 (N=300, 10,000\
    \ paired bootstrap draws, seed=9994) and emit all 300 per-unit rows (rows and per_unit_rows).\n3. Audit every pre-registered\
    \ scientific question honestly (reporting honest null whenever CI95 crosses 0 or control wins):\n   - Primary GAP-ORACLE-DISTINCT:\
    \ localized_contrastive_energy vs matched probability_length_rich (AUROC + Brier) and vs legacy_raw_energy;\n   - Length-invariance\
    \ sanity check (TRACT/Zollicoffer 2026 style): answer-length tertiles and length-matched pairs (note Exp9994 answer_len_auroc=0.6047,\
    \ so tertile stratification is mandatory);\n   - Symmetric secondary contrast: cgm_semantic_energy vs cgm_prob_control;\n\
    \   - Nonlinear energy certification: touckan_energy (2610.29909) vs kan_tsl_energy vs localized_contrastive_energy on\
    \ Pure-CAL240 FST-CP (alpha=0.10/0.20/0.40);\n   - Token/span localization & Span-FDR breakthrough test: token_contrastive_energy\
    \ vs token_prob_entropy vs token_yamada_arase_predictability, AND deterministic tie-block Smoothed Conformal Testing (arXiv:2611.27315)\
    \ vs discrete CiteGuard BH/BY Span-FDR (q=0.10/0.20);\n   - 12-source transfer contrast (FEVER L_pad=512 vs ACL L_pad=1024\
    \ vs README/Summ/etc.) and cross-length vs cross-domain shifted self-learning contrast (Exp10013).\n4. Set prospective_energy_increment_score,\
    \ independent_generalization_score, shifted_learning_signal_score, and pure_cal_primary_fst_certified_alpha01_score strictly\
    \ from the measured CI95 and certification gates without softening or re-tuning.\n\nVALIDATION GATE POLICY (operator decision\
    \ 2026-11-30). This policy overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n\
    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code\
    \ that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there\
    \ is nothing to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical\
    \ shards, repository-wide suites) are a repository health run. Run it after the gating checks, with a time limit. The\
    \ artifact field health_run is required: record what ran, and every failure and timeout. A health run result never changes\
    \ a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement.\
    \ It is never part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget\
    \ remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nCONCRETE STEPS:\n1. Print a flushed\
    \ progress line before and after reading EXISTING CODE TO READ FIRST files and authenticating Exp10011/Exp10012/Exp10013\
    \ seals.\n2. Add REQ-REPORT-10014-* / SCENARIO-REPORT-10014-* specs, then write wiki_decision_audit_10014.py, experiment_10014_v844_wiki_decision_audit.py,\
    \ and test_v844_wiki_decision_audit_10014.py in chunks <=200 lines with flushed progress lines between calls.\n3. Print\
    \ flushed progress lines after seal authentication, after opening TEST300 once, after 10,000-draw paired bootstrap for\
    \ item/token/online contrasts, and after Smoothed-CT vs CiteGuard Span-FDR evaluation.\n4. Run all owned gating checks\
    \ (100.0 percent coverage, AST importer check, ruff, format, mypy --strict, spec coverage, cold replay, unified adversarial_verify\
    \ --json, verdict_row_consistency_lint --strict) and the post-gate health_run with flushed progress lines before and after\
    \ each check.\n5. Publish results/experiment_10014_v844_wiki_decision_audit.json and print a final flushed summary.\n\
    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale\
    \ call (model load, inference, benchmark, subprocess, test suite), and inside long loops (at least once every 60s) so\
    \ no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed\
    \ progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication\
    \ within the 4800s hard cap.\n- Do NOT modify python/carnot/reporting/historical_contract_inputs.py or any other pre-existing\
    \ shared Python module. Import any read-only helper directly from its defining module (mypy --strict direct-import hygiene).\n\
    - Include owned unit tests explicitly asserting: (a) artifact milestone == \"2026.12.844\", exact task_id, exact integer\
    \ experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified verifier_check passes on clean\
    \ (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1, all flags severity==\"info\"\
    ), and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing the canonical deliverable\
    \ JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to a pre-run agent file) and\
    \ emit structured top-level dict phase_timings_s (disjoint append-only monotonic seconds across launch, input_load, compute,\
    \ owned_gates, cold_replay, artifact_gates, health_run, publication, plus GPU subphases on GPU tasks), task_timestamps\
    \ (started_at_utc, ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per V843 operational retro).\n\
    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check, ruff check, ruff format\
    \ --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10014), task_id\
    \ ('exp10014-wiki-decision-audit'), milestone ('2026.12.844'), gate_policy ('current_milestone_only_v1'), random_seed\
    \ (9994), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS ([]), inference_substrate_class\
    \ ('no_model_load'), verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps,\
    \ task_clock_reference, wiki_audit_complete_score, prospective_energy_increment_score, independent_generalization_score,\
    \ shifted_learning_signal_score, pure_cal_primary_fst_certified_alpha01_score, authentication_monotonic_timestamp_ns,\
    \ label_open_monotonic_timestamp_ns, bootstrap_draws (10000), static_arm_metrics, paired_bootstrap_contrasts, length_tertile_invariance_summary,\
    \ cgm_secondary_contrast, online_arm_metrics, online_bootstrap_contrasts, token_localization_summary, smoothed_ct_vs_citeguard_span_fdr_summary,\
    \ transfer_twelve_source_summary, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10014_v844_wiki_decision_audit.py --date {date}.\
    \ Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp10015-wiki-complete-cost
  title: 'Exp10015: Qualify Carnot''s first native flash_attn=True L_pad=1024 complete-service cost on lettucedetect-wikipedia
    across 3 fresh GPU1 processes (first 100 sealed TEST300 items, 600 live forwards, 0.0 drift, 100% native parity, unit-tested
    random_seed=10015 fixing V842 Exp9990, direct-import strict mypy, controlled shared-prep A/B 0.0 diff, task-linked GPU
    telemetry & dict phase_timings_s), measure V844 overhead, and map 2026 external HW/Rust leads incl. CN101 (2608.00754),
    Anechoic (2610.13368), KANELÉ, Extropic Z1/THRML, and Kona 1.0/Aleph'
  phase: 4
  track: production
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 24
  per_unit_rows: true
  milestone: 2026.12.844
  deliverable: results/experiment_10015_v844_wiki_complete_cost.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10006-contract
    artifact_field: v842_pad1024_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp10012-wiki-prospective-energy
    artifact_field: wiki_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp10013-wiki-shifted-self-learning
    artifact_field: wiki_online_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp10003-wiki-complete-cost
    verdict: blocked_gate_check_failed
    addressed_by: In V843, Exp10003 pre-gate blocked cleanly because Exp9996-Exp9998 disqualified on top-level slice_start/slice_end
      TAUTOLOGY flags. Exp10015 gates on retained Exp9981 L_pad=1024 runtime and V844 Exp10012/Exp10013 seals, and explicitly
      unit-tests random_seed=10015, direct-import strict mypy, and zero TAUTOLOGY flags.
    retire_if_same_verdict: true
  - experiment_id: exp9990-acl-complete-cost
    verdict: complete_disqualified_v842_acl_complete_cost
    addressed_by: In V842, Exp9990 (results/experiment_9990_v842_acl_complete_cost.json, sha256:ac6e669653b492c45a1380228d2ca358c5b5f3f62c6c234fca1abc2bd0454274)
      passed all 10 technical gates (ast_importers, owned_pytest, coverage_combine, ruff, format, mypy, spec, 100.0 percent
      owned statement coverage, cold_replay, row_lint), 100 percent native parity, 0.0 drift, 3.246x frozen-LLM Amdahl ceiling,
      and 0.765s shared-prep savings. It disqualified solely on verifier_check (METHODOLOGY_MISSING severity=warn) because
      the candidate artifact omitted top-level integer random_seed. Exp10003 emits explicit top-level random_seed=10003 and
      reproducibility_checksum ('sha256:...'), explicitly asserts both fields in owned unit tests, keeps direct-import strict
      mypy and unified verifier_check, and benchmarks native L_pad=1024 complete-service cost on lettucedetect-wikipedia.
    retire_if_same_verdict: true
  - experiment_id: exp9976-acl-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V841, exp9976-acl-complete-cost was pre-emptively skipped by the conductor (zero GPU/CPU waste) because
      upstream exp9966-acl-cohort-authority blocked exp9967-pad1024-runtime-determinism solely on its brittle len(official)
      != 78 check (actual measured eligible official test rows = 79). V842 Exp9980 fixes the check via the Range-Checked All-Eligible-Official-Holdout
      Rule, unblocking Exp9981 and the entire ACL pipeline cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9961-mmlupro-complete-cost
    verdict: complete_disqualified_v840_mmlupro_complete_cost
    addressed_by: In V840, Exp9961 (sha256:dd6e44a85cc0cbf7452617448e0b8b5de9d7e2d78a3d427b3f200b35b4d5db94) passed 100 percent
      of its GPU1 complete-service checks (600 live forwards, 0.0 cross-process drift, 5.55e-16 native parity, 100 percent
      decision parity, prep_reuse_max_abs_diff=0.0 saving 0.231s, 100.0 percent coverage across 301/301 statements, ruff,
      format, spec_coverage, cold_replay, verifier_check, and row_lint) and disqualified solely on mypy --strict because mmlupro_complete_cost_9961.py:285
      accessed implicitly re-exported dialogue_complete_cost_9815.code_importers. Exp9976 imports code_importers directly
      from its defining module, qualifies native L_pad=1024 complete-service cost on lettucedetect-acl under Exp9967's runtime,
      and passes mypy --strict cleanly before artifact publication.
    retire_if_same_verdict: true
  - experiment_id: exp9936-nlifever-complete-cost
    verdict: complete_disqualified_v838_nlifever_complete_cost
    addressed_by: In V838, Exp9936 (results/experiment_9936_v838_nlifever_complete_cost.json, sha256:500eb13b72221dc4267dd9f990071a0668f1211f5ff2f836d5bb1eede7bbc819)
      passed 10 of 11 gates (0.0 cross-process drift, 1.0 native parity, 0.0 shared-prep A/B diff saving 0.1726s, 9.06x frozen-LLM
      Amdahl ceiling, live GPU1 telemetry 100 percent util / 16746 MB peak VRAM) and disqualified solely on verifier_check
      because scripts/adversarial_verify.py:709 emits max_severity == -1 when flag_count == 0 and flagged_count == 0, while
      Exp9936 asserted max_severity == 0. Exp9949 fixes the verifier_check predicate mechanically to exit_code == 0 and flagged_count
      == 0 and all(r.get('max_severity', 99) <= 0 for r in reports), satisfying Exp9938's native_cost_shared_prep continuation
      condition on MMLU-Pro.
    retire_if_same_verdict: true
  - experiment_id: exp9792-complete-cost
    verdict: blocked_gate_check_failed
    addressed_by: In V827, Exp9792 was pre-emptively skipped because Exp9789/Exp9790 blocked on Exp9788's omitted target_model
      warning. Exp9797-Exp9800 unlock native Exp9799/Exp9800 flash_attn=True heads cleanly so Exp9802 closes service_cost_ready_score=1.
    retire_if_same_verdict: true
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
  prompt: 'CONTEXT:

    Carnot has not yet admitted a qualified native L_pad=1024 complete-service cost artifact (V842 Exp9990 passed all 10 technical
    gates and disqualified solely for omitting top-level integer random_seed; V843 Exp10003 pre-gate blocked behind Exp9996-Exp9998).
    Exp10015 closes this production qualification gap cleanly on retained Exp9981 L_pad=1024 runtime using the first 100 sealed
    lettucedetect-wikipedia TEST300 items (zero TEST300 label/span access).


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/acl_complete_cost_9990.py (READ-ONLY diagnostic V842 reference — note its sole defect was missing
    top-level random_seed)

    - scripts/experiments/experiment_9990_v842_acl_complete_cost.py (READ-ONLY)

    - tests/python/test_v842_acl_complete_cost_9990.py (READ-ONLY)


    TASK:

    Create V844 spec entries, python/carnot/reporting/wiki_complete_cost_10015.py, scripts/experiments/experiment_10015_v844_wiki_complete_cost.py,
    and tests/python/test_v844_wiki_complete_cost_10015.py.

    1. Run 3 fresh GPU1 subprocesses (CUDA_VISIBLE_DEVICES=1, exclusive GpuLease, retained Exp9981 L_pad=1024 config, frozen
    unsloth/Qwen3.8-27B-GGUF Q4_K_M, generated_tokens=0) over the first 100 sealed Wikipedia TEST300 items (200 forwards per
    process = 600 live forwards total; test300_label_access_count=0, test300_span_access_count=0).

    2. Verify cross_process_max_abs_drift == 0.0 and native_decision_parity_rate == 1.0 against Exp10012/Exp10013 sealed outputs,
    plus controlled shared-prep A/B (0.0 diff).

    3. Measure complete-service latency breakdown, adaptation overhead, cold model load time, and frozen-LLM Amdahl ceiling
    as descriptive measurements ONLY (never pass/fail assertions per VALIDATION GATE POLICY rule 3).

    4. Emit explicit top-level integer random_seed (10015) and sha256 reproducibility_checksum, unit-tested BEFORE publication,
    plus zero-TAUTOLOGY distinct count fields (process_count=3, benchmark_item_count=100, total_live_forwards=600) and task-linked
    gpu_telemetry + runner-entry dict phase_timings_s.

    5. Map 2026 external hardware/solver/Rust leads strictly as external references with zero local FPGA/ASIC/NPU/TSU speedup
    claims: CN101 Digital Thermodynamic Computer (arXiv:2608.00754), Scaling Up Thermodynamic AI (2607.00170), Anechoic Onsager
    FPGA Ising (2610.13368), FPGA-ASIC Ising Co-Design (2602.15985), KANELÉ FPGA''26 Best Paper (2512.12850 / Duchstf/KANELE),
    OmnAI-Lab/spilled-energy, srigas/jaxKAN, stergiosba/kanx, VlaDexa/burn-efficient-kan, AndresCdo/kan-rust, Extropic Z1/Z1T/THRML/Torx/Thermalizers,
    Logical Intelligence Kona 1.0/Aleph.


    VALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,
    in a prior milestone, or in a reused module.

    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code
    that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there
    is nothing to check, or a check did not run, the gate fails.

    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.
    Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every
    failure and timeout. A health run result never changes a gate, a verdict, or a score.

    3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass
    or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process
    safety timeouts and artifact fabrication checks (such as minimum duration) remain.

    4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.


    CONCRETE STEPS:

    1. Print a flushed progress line before and after reading EXISTING CODE TO READ FIRST files.

    2. Add REQ-REPORT-10015-* / SCENARIO-REPORT-10015-* specs, then write wiki_complete_cost_10015.py, experiment_10015_v844_wiki_complete_cost.py,
    and test_v844_wiki_complete_cost_10015.py in chunks <=200 lines with flushed progress lines between calls.

    3. Print flushed progress lines before and after each of the 3 fresh GPU1 processes (and every 25 items inside each process),
    after shared-prep A/B verification, and after assembling the external hardware/Rust map.

    4. Run all owned gating checks (100.0 percent coverage, AST importer check, ruff, format, mypy --strict with direct imports
    only, spec coverage, cold replay, unified adversarial_verify --json, verdict_row_consistency_lint --strict) and the post-gate
    health_run with flushed progress lines before and after each check.

    5. Publish results/experiment_10015_v844_wiki_complete_cost.json and print a final flushed summary.

    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale
    call (model load, inference, benchmark, subprocess, test suite), and inside long loops (at least once every 60s) so no
    silence gap ever approaches 600s.

    - Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.

    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.

    - Do NOT modify python/carnot/reporting/historical_contract_inputs.py or any other pre-existing shared Python module.
    Import any read-only helper directly from its defining module (mypy --strict direct-import hygiene).

    - Include owned unit tests explicitly asserting: (a) artifact milestone == "2026.12.844", exact task_id, exact integer
    experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified verifier_check passes on clean
    (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1, all flags severity=="info"),
    and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing the canonical deliverable
    JSON.

    - Initialize the execution phase clock strictly at runner entry (never backdating to a pre-run agent file) and emit structured
    top-level dict phase_timings_s (disjoint append-only monotonic seconds across launch, input_load, compute, owned_gates,
    cold_replay, artifact_gates, health_run, publication, plus GPU subphases on GPU tasks), task_timestamps (started_at_utc,
    ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per V843 operational retro).

    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check, ruff check, ruff format
    --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json
    under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py
    --strict BEFORE publishing the canonical deliverable JSON.

    - Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10015), task_id (''exp10015-wiki-complete-cost''), milestone (''2026.12.844''), gate_policy (''current_milestone_only_v1''),
    random_seed (10015), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS ([''unsloth/Qwen3.8-27B-GGUF'']),
    inference_substrate_class (''model_load_no_generation''), generated_tokens (0), verifier_is_oracle (false), runner_identity,
    phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference, gpu_telemetry, gpu_monitor_available, concurrent_model_count
    (1), runner_selection (''single_gpu_leased_gpu1''), service_cost_ready_score, adaptation_cost_ready_score, cost_inventory_ready_score,
    benchmark_item_count (100), total_live_forwards (600), process_count (3), test300_label_access_count (0), test300_span_access_count
    (0), cross_process_max_abs_drift (0.0), native_decision_parity_rate (1.0), shared_prep_ab_max_abs_diff (0.0), amdahl_ceiling_summary,
    external_hardware_rust_map, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10015_v844_wiki_complete_cost.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp10016-wiki-rust-parity
  title: 'Exp10016: Implement TAUTOLOGY-clean zero-unsafe pure-Rust lettucedetect-wikipedia 23-head item scorer (incl. CGM
    energy, TOUCKAN [2610.29909], & 12-source transfer) plus 3 token/span heads & Pure-CAL240 FST-CP/Smoothed-CT(2611.27315)/CiteGuard/HG-CRC/DS-CP/CSA/CLIFT/e-Closure
    parity in crates/carnot-core/src/bin/contrastive_energy_10016.rs proving <=1e-12 float64 parity across all 900 items'
  phase: 4
  track: production
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.844
  deliverable: results/experiment_10016_v844_wiki_rust_parity.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10011-wiki-admission
    artifact_field: wiki_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10012-wiki-prospective-energy
    artifact_field: wiki_static_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp10004-wiki-rust-parity
    verdict: blocked_gate_check_failed
    addressed_by: In V843, Exp10004 pre-gate blocked cleanly because Exp9996-Exp9998 disqualified on top-level slice_start/slice_end
      TAUTOLOGY flags. Exp10016 gates on TAUTOLOGY-clean V844 Exp10011 and Exp10012.
    retire_if_same_verdict: true
  - experiment_id: exp9977-acl-rust-parity
    verdict: blocked_upstream_retired
    addressed_by: In V841, exp9977-acl-rust-parity was pre-emptively skipped by the conductor (zero GPU/CPU waste) because
      upstream exp9966-acl-cohort-authority blocked exp9967-pad1024-runtime-determinism solely on its brittle len(official)
      != 78 check (actual measured eligible official test rows = 79). V842 Exp9980 fixes the check via the Range-Checked All-Eligible-Official-Holdout
      Rule, unblocking Exp9981 and the entire ACL pipeline cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9816-dialogue-rust-parity
    verdict: complete_null_v829_dialogue_rust_parity
    addressed_by: 'In V829, Exp9816 (results/experiment_9816_v829_dialogue_rust_parity.json, sha256:68435fa23ce6d2ef0df87e6264fc668e5a720da1da612984dcde98beca55f641)
      passed every technical parity and safety check (linear=5.55e-16, kan_tsl=6.66e-16, transfer=4.44e-16, decision_agreement_rate=1.0,
      scrc_decision_agreement_rate=1.0, rust_unsafe_blocks_count=0, 100.0 percent owned statement coverage, cargo test/clippy
      clean, cold_replay passed, 11.14x descriptive batch speedup). It failed solely on adversarial_verify CRITICAL: TAUTOLOGY
      because sealed_test300_max_abs_diff (a subset max over 300 of the 900 items) collided on the exact same IEEE-754 float64
      ULP (5.551115123125783e-16) as top-level max_abs_prob_diff_linear. Exp9829 eliminates overlapping top-level subset-max
      floats by emitting ONE top-level max_abs_prob_diff_all_heads and storing full per-head and per-split parity measurements
      (linear, kan_tsl, dialogue_transfer, general_transfer, sealed_test300, scrc, safer_cp, score_evalue) inside a structured
      nested parity_breakdown object plus per_unit_rows.'
    retire_if_same_verdict: true
  - experiment_id: exp9793-rust-energy-head-parity
    verdict: blocked_gate_check_failed
    addressed_by: In V827, Exp9793 was pre-emptively skipped because Exp9789 blocked on Exp9788's omitted target_model warning.
      Exp9797 and Exp9799 fix that defect cleanly, providing authenticated float64 features and heads for Exp9803.
    retire_if_same_verdict: true
  - experiment_id: exp8533-nine-input-native-qualification
    verdict: complete_disqualified_v733_nine_input_native_qualification
    addressed_by: Exp8533 modified shared crates/carnot-core/src/lib.rs and coupled to legacy nine-input streams under older
      repository-wide gating. Exp9793 isolates its zero-unsafe pure-Rust scorer in a standalone binary crates/carnot-core/src/bin/contrastive_energy_9793.rs
      without editing lib.rs or any pre-existing file, verifies <=1e-12 f64 parity across all 900 V827 admitted HaluEval/general
      items for localized_contrastive_energy and kan_tsl_energy, and reports latency strictly as a measurement under current_milestone_only_v1.
    retire_if_same_verdict: true
  - experiment_id: exp8379-native-direct-parity
    verdict: complete_disqualified_finite_native_direct_parity
    addressed_by: Exp8379 targeted legacy direct-spline artifacts and mutated shared crates/carnot-core/src/lib.rs. Exp9793
      stays fully isolated in crates/carnot-core/src/bin/contrastive_energy_9793.rs with zero shared-module mutations, explicit
      SHA256-pinned Exp9788/Exp9789 JSON inputs, zero label access, and current_milestone_only_v1 gating.
    retire_if_same_verdict: true
  prompt: 'CONTEXT:

    PRD FR-05/FR-08/NFR-01/NFR-02 require dual-language production parity in zero-unsafe Rust. V842 Exp9991 passed cleanly
    on 22 ACL heads (7.77e-16 item diff, 3.33e-16 token diff, 0 unsafe). Exp10016 brings the full V844 23-head item scorer
    + 3 token/span heads + Pure-CAL240 FST-CP + deterministic tie-block Smoothed Conformal Testing (arXiv:2611.27315) + CiteGuard/HG-CRC/DS-CP/CSA/CLIFT/e-Closure
    to zero-unsafe pure Rust across all 900 admitted Wikipedia items.


    EXISTING CODE TO READ FIRST:

    - crates/carnot-core/src/bin/contrastive_energy_9991.rs (READ-ONLY passed V842 reference)

    - python/carnot/reporting/acl_rust_parity_9991.py (READ-ONLY)

    - scripts/experiments/experiment_9991_v842_acl_rust_parity.py (READ-ONLY)

    - tests/python/test_v842_acl_rust_parity_9991.py (READ-ONLY)


    TASK:

    Create V844 spec entries, crates/carnot-core/src/bin/contrastive_energy_10016.rs, python/carnot/reporting/wiki_rust_parity_10016.py,
    scripts/experiments/experiment_10016_v844_wiki_rust_parity.py, and tests/python/test_v844_wiki_rust_parity_10016.py.

    1. Implement zero-unsafe pure-Rust scoring in crates/carnot-core/src/bin/contrastive_energy_10016.rs (zero `unsafe` blocks,
    passing `cargo fmt --check`, `cargo clippy -p carnot-core --bin contrastive_energy_10016 -- -D warnings`, `cargo test
    -p carnot-core --bin contrastive_energy_10016`, and `cargo build --release -p carnot-core --bin contrastive_energy_10016`).

    2. Score all 900 admitted Exp10011 items across all 23 item heads, all 3 token/span heads, and all Pure-CAL240 lanes including
    Smoothed Conformal Testing (2611.27315) with label_access_count=0.

    3. Verify max_abs_prob_diff_all_heads <= 1e-12, token_max_abs_diff <= 1e-12, decision_agreement_rate == 1.0, and unsafe_block_count
    == 0. Keep per-family diff breakdowns nested inside parity_breakdown (never duplicate top-level ULP maxes that could trigger
    TAUTOLOGY). Report descriptive_batch_speedup_x as a descriptive measurement only (never a pass/fail gate).


    VALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,
    in a prior milestone, or in a reused module.

    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code
    that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there
    is nothing to check, or a check did not run, the gate fails.

    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.
    Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every
    failure and timeout. A health run result never changes a gate, a verdict, or a score.

    3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass
    or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process
    safety timeouts and artifact fabrication checks (such as minimum duration) remain.

    4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.


    CONCRETE STEPS:

    1. Print a flushed progress line before and after reading EXISTING CODE TO READ FIRST files.

    2. Add REQ-REPORT-10016-* / SCENARIO-REPORT-10016-* specs, then write contrastive_energy_10016.rs, wiki_rust_parity_10016.py,
    experiment_10016_v844_wiki_rust_parity.py, and test_v844_wiki_rust_parity_10016.py in chunks <=200 lines with flushed
    progress lines between calls.

    3. Print flushed progress lines before and after cargo fmt/clippy/test/build --release, after executing the Rust binary
    across all 900 items, and after verifying <=1e-12 float64 parity.

    4. Run all owned gating checks (100.0 percent Python coverage, AST importer check, ruff, format, mypy --strict, spec coverage,
    cold replay, unified adversarial_verify --json, verdict_row_consistency_lint --strict) and the post-gate health_run with
    flushed progress lines before and after each check.

    5. Publish results/experiment_10016_v844_wiki_rust_parity.json and print a final flushed summary.

    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale
    call (model load, inference, benchmark, subprocess, test suite), and inside long loops (at least once every 60s) so no
    silence gap ever approaches 600s.

    - Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.

    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.

    - Do NOT modify python/carnot/reporting/historical_contract_inputs.py or any other pre-existing shared Python module.
    Import any read-only helper directly from its defining module (mypy --strict direct-import hygiene).

    - Include owned unit tests explicitly asserting: (a) artifact milestone == "2026.12.844", exact task_id, exact integer
    experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified verifier_check passes on clean
    (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1, all flags severity=="info"),
    and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing the canonical deliverable
    JSON.

    - Initialize the execution phase clock strictly at runner entry (never backdating to a pre-run agent file) and emit structured
    top-level dict phase_timings_s (disjoint append-only monotonic seconds across launch, input_load, compute, owned_gates,
    cold_replay, artifact_gates, health_run, publication, plus GPU subphases on GPU tasks), task_timestamps (started_at_utc,
    ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per V843 operational retro).

    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check, ruff check, ruff format
    --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json
    under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py
    --strict BEFORE publishing the canonical deliverable JSON.

    - Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10016), task_id (''exp10016-wiki-rust-parity''), milestone (''2026.12.844''), gate_policy (''current_milestone_only_v1''),
    random_seed (10016), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS ([]),
    inference_substrate_class (''no_model_load''), verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s,
    task_timestamps, task_clock_reference, wiki_rust_parity_ready_score, item_count (900), head_count (23), token_head_count
    (3), max_abs_prob_diff_all_heads, token_max_abs_diff, decision_agreement_rate, unsafe_block_count (0), descriptive_batch_speedup_x,
    parity_breakdown, label_access_count (0), rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10016_v844_wiki_rust_parity.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp10017-thirteen-benchmark-regime-synthesis
  title: 'Exp10017: Execute SHA256-authenticated 13-benchmark cross-domain & cross-length regime law meta-synthesis (V828-V844,
    N=3,800 sealed TEST items: L_pad=512 k=11 vs L_pad=1024 k=2), DerSimonian-Laird random-effects meta-analysis, Mycelium
    provenance/typology stratification, Configuration-Shift (arXiv:2608.01460) length-regime coverage bound, Smoothed-CT (2611.27315)
    vs discrete CiteGuard across all 3 span-labeled corpora (README/ACL/Wiki), leave-one-benchmark-out sensitivity, and 13x13
    transfer matrix'
  phase: 4
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.844
  deliverable: results/experiment_10017_v844_thirteen_benchmark_regime_synthesis.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10006-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  - upstream: exp10014-wiki-decision-audit
    artifact_field: wiki_audit_complete_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp5708-sota-exact-constraint-canary
    verdict: 'blocked: parse_failures'
    addressed_by: Title-token overlap only. Exp5708 was a live-generation constraint canary; Exp10017 is a pure-CPU, read-only,
      SHA256-authenticated meta-synthesis over 13 published sealed V828-V844 decision audit JSONs (N=3,800) with no_model_load,
      zero parsing of free-form LLM generations, and current_milestone_only_v1 gating.
    retire_if_same_verdict: true
  - experiment_id: exp5711-arc-relational-goal-energy-live-qualification
    verdict: 'complete: relational_goal_energy_live_route_qualified_no_solve_claim'
    addressed_by: Title-token overlap only. Exp5711 qualified an ARC live route; Exp10017 executes a non-ARC DerSimonian-Laird
      random-effects meta-analysis, Mycelium provenance/typology stratification, and L_pad=512 vs L_pad=1024 configuration-shift
      (2608.01460) synthesis over 13 sealed V828-V844 benchmarks (N=3,800 TEST items) with zero re-fitting and zero label
      access.
    retire_if_same_verdict: true
  prompt: "CONTEXT:\nBecause Exp10006 retains passed V843 Exp9994 (lettucedetect-wikipedia cohort authority) directly, V844\
    \ frees one full slot to upgrade V840's passed 11-benchmark synthesis (Exp9963, results/experiment_9963_v840_eleven_benchmark_regime_synthesis.json,\
    \ sha256:a4aa3797d6fa32e905db918ac2f3cb1bc8f5be6ffb610348944ab240030e88fc, N=3,200) into a dedicated, SHA256-authenticated,\
    \ read-only 13-benchmark cross-domain AND cross-length regime synthesis spanning ALL 13 sealed TEST audits from V828 through\
    \ V844 (N=3,800 sealed TEST items, zero re-fitting, zero label peeking, label_access_count=0):\n- L_pad=512 (k=11, N=3,200):\
    \ Exp9801 (HaluEval/general), Exp9814 (HaluEval/dialogue), Exp9827 (HaluEval/qa), Exp9840 (FEVER Gold), Exp9870 (PRMBench_Preview),\
    \ Exp9883 (GSM-Plus), Exp9896 (HaluEval/summarization), Exp9909 (lettucedetect-readme), Exp9922 (tool-output), Exp9935\
    \ (nli_fever), Exp9960 (MMLU-Pro).\n- L_pad=1024 (k=2, N=600): Exp9989 (lettucedetect-acl), Exp10014 (lettucedetect-wikipedia,\
    \ 100%-official-holdout).\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/eleven_benchmark_regime_synthesis_9963.py\
    \ (READ-ONLY passed V840 reference)\n- scripts/experiments/experiment_9963_v840_eleven_benchmark_regime_synthesis.py (READ-ONLY)\n\
    - tests/python/test_v840_eleven_benchmark_regime_synthesis_9963.py (READ-ONLY)\n- results/experiment_9989_v842_acl_decision_audit.json\
    \ (READ-ONLY 12th audit)\n\nTASK:\nCreate V844 spec entries, python/carnot/reporting/thirteen_benchmark_regime_synthesis_10017.py,\
    \ scripts/experiments/experiment_10017_v844_thirteen_benchmark_regime_synthesis.py, and tests/python/test_v844_thirteen_benchmark_regime_synthesis_10017.py.\n\
    1. Authenticate all 13 sealed audit artifacts via SHA256 (12 pinned in Exp10006 + live V844 Exp10014) with label_access_count=0\
    \ and zero re-fitting.\n2. Compute DerSimonian-Laird random-effects pooled deltas (AUROC and Brier, with tau^2, I^2, Q,\
    \ and 95% CIs) across all 13 benchmarks (N=3,800), plus explicit subgroup stratification separating:\n   - Mycelium provenance/typology\
    \ strata (grounded long-form synthesis, grounded QA/fact/contradiction, step/expert reasoning, open-domain);\n   - Length/padding\
    \ configuration regime (L_pad=512 k=11 vs L_pad=1024 k=2), evaluating the arXiv:2608.01460 Configuration-Shift coverage-drop\
    \ diagnostic across length regimes.\n3. Synthesize secondary energy signals across all applicable audits without cherry-picking:\
    \ touckan_energy alpha=0.10 Pure-CAL240 FST-CP certification, cgm_semantic_energy vs cgm_prob_control, token_contrastive_energy\
    \ vs token_prob_entropy, and Smoothed Conformal Testing (2611.27315) vs discrete CiteGuard Span-FDR across all 3 span-labeled\
    \ lettucedetect corpora (README Exp9909, ACL Exp9989, Wikipedia Exp10014).\n4. Compute leave-one-benchmark-out sensitivity,\
    \ TRACT-style length-confound correlation across all 13 cohorts (answer_len_auroc vs energy AUROC increment), online shifted\
    \ self-learning regime summary, and the available 13-benchmark transfer matrix (explicitly preserving missing cells and\
    \ dependent-cohort caveats).\n5. Emit 13 per-benchmark unit rows (rows and per_unit_rows) and report honest verdict_class\
    \ (positive ONLY if overall pooled CI95 excludes 0 in Carnot's favor; otherwise honest null summarizing subgroup regimes\
    \ without overclaiming).\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting\
    \ instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score\
    \ and every other *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks\
    \ include every existing test that imports a changed module. If there is nothing to check, or a check did not run, the\
    \ gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository\
    \ health run. Run it after the gating checks, with a time limit. The artifact field health_run is required: record what\
    \ ran, and every failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock\
    \ timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass or fail, and\
    \ new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts\
    \ and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in\
    \ every artifact that reports a readiness score.\n\nCONCRETE STEPS:\n1. Print a flushed progress line before and after\
    \ reading EXISTING CODE TO READ FIRST files and authenticating all 13 sealed audits.\n2. Add REQ-REPORT-10017-* / SCENARIO-REPORT-10017-*\
    \ specs, then write thirteen_benchmark_regime_synthesis_10017.py, experiment_10017_v844_thirteen_benchmark_regime_synthesis.py,\
    \ and test_v844_thirteen_benchmark_regime_synthesis_10017.py in chunks <=200 lines with flushed progress lines between\
    \ calls.\n3. Print flushed progress lines after DerSimonian-Laird meta-analysis, L_pad=512 vs L_pad=1024 configuration-shift\
    \ stratification, 3-corpus span/Smoothed-CT synthesis, leave-one-out sensitivity, and transfer-matrix assembly.\n4. Run\
    \ all owned gating checks (100.0 percent coverage, AST importer check, ruff, format, mypy --strict, spec coverage, cold\
    \ replay, unified adversarial_verify --json, verdict_row_consistency_lint --strict) and the post-gate health_run with\
    \ flushed progress lines before and after each check.\n5. Publish results/experiment_10017_v844_thirteen_benchmark_regime_synthesis.json\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, benchmark, subprocess, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Do NOT modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any other pre-existing shared Python module. Import any read-only helper directly from its defining module (mypy\
    \ --strict direct-import hygiene).\n- Include owned unit tests explicitly asserting: (a) artifact milestone == \"2026.12.844\"\
    , exact task_id, exact integer experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified\
    \ verifier_check passes on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1,\
    \ all flags severity==\"info\"), and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing\
    \ the canonical deliverable JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to\
    \ a pre-run agent file) and emit structured top-level dict phase_timings_s (disjoint append-only monotonic seconds across\
    \ launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication, plus GPU subphases on\
    \ GPU tasks), task_timestamps (started_at_utc, ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per\
    \ V843 operational retro).\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check,\
    \ ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10017), task_id\
    \ ('exp10017-thirteen-benchmark-regime-synthesis'), milestone ('2026.12.844'), gate_policy ('current_milestone_only_v1'),\
    \ random_seed (10017), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS\
    \ ([]), inference_substrate_class ('no_model_load'), verifier_is_oracle (false), runner_identity, phase_timing_basis,\
    \ phase_timings_s, task_timestamps, task_clock_reference, thirteen_benchmark_synthesis_ready_score, benchmark_count (13),\
    \ total_sealed_test_items (3800), label_access_count (0), authenticated_audit_references, pooled_random_effects_summary,\
    \ mycelium_regime_stratification, length_regime_config_shift_summary, span_and_smoothed_ct_synthesis, leave_one_benchmark_out_summary,\
    \ length_invariance_meta_check, transfer_matrix_summary, online_learning_regime_summary, conformal_certification_regime_summary,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python\
    \ -u scripts/experiments/experiment_10017_v844_thirteen_benchmark_regime_synthesis.py --date {date}. Do NOT push. Do NOT\
    \ modify scripts/research_conductor.py."
- id: exp10018-capstone
  title: 'Exp10018: Unconditionally reconcile all 13 V844 outcomes (Exp10006-Exp10018), recompute stable G1-G4 via publication_gate.py
    --json, preserve V789-V843 lineage read-only (55 milestones), emit fine-grained subphase profiling, integrate 100%-official-holdout
    lettucedetect-wikipedia audit, Smoothed Conformal Testing (2611.27315), qualified native L_pad=1024 service cost, 23-head
    zero-unsafe pure-Rust parity, and Exp10017''s 13-benchmark cross-domain & cross-length regime synthesis (N=3,800), assert
    milestone==2026.12.844 & task_id & random_seed identity on every row, and freeze honest continuation boundaries for V845'
  phase: 4
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.844
  deliverable: results/experiment_10018_v844_capstone.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prior_failures:
  - experiment_id: exp10005-capstone
    verdict: blocked_v843_upstream_reconciliation
    addressed_by: In V843, Exp10005 passed reconciliation_ready_score=1 (G1-G4 all true, identity_issues=[]) and honestly
      declared verdict_class='blocked' solely because Exp9996-Exp9998 disqualified on top-level slice_start/slice_end TAUTOLOGY
      flags, blocking Exp9999-Exp10004. Exp10018 unconditionally reconciles all 13 V844 outcomes (Exp10006-Exp10018) with
      the Step-6 nested-shard_spec fix in place, declaring verdict_class='blocked' (never 'partial') if any upstream task
      is missing/blocked/disqualified.
    retire_if_same_verdict: true
  - experiment_id: exp9978-capstone
    verdict: blocked_v841_upstream_reconciliation
    addressed_by: In V841, Exp9978 (results/experiment_9978_v841_capstone.json, sha256:b5b52871af5f57c4a90e440498856a79490c5e3d30760373402a1b7b996d38d9)
      passed reconciliation_ready_score=1, G1-G4 all true, and identity_issues=[], reporting honest_verdict=blocked_v841_upstream_reconciliation
      (verdict_class=blocked) because Exp9966's brittle len(official) != 78 check cascade-blocked Exp9967 and Exp9969-Exp9977.
      Exp9980 fixes Exp9966 cleanly via the Range-Checked All-Eligible-Official-Holdout Rule, and Exp9992 adds fine-grained
      subphase timing spans separating compute, owned_gates, cold_replay, artifact_gates, and health_run per results/operational_retro_2026_12_841.json.
    retire_if_same_verdict: true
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
  prompt: 'CONTEXT:

    Exp10018 is the unconditional capstone reconciliation for milestone 2026.12.844 (Exp10006-Exp10018). It has no upstream
    structured gate so every V844 outcome is reconciled honestly whether upstream tasks pass, report null, block, or disqualify.
    Remember CLAUDE.md verdict_class rule: if any upstream task is externally blocked, missing, or disqualified, declare verdict_class=''blocked''
    (NEVER ''partial'', which triggers wasted retries).


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/v843_capstone.py (READ-ONLY passed V843 reference)

    - scripts/experiments/experiment_10005_v843_capstone.py (READ-ONLY)

    - tests/python/test_v843_capstone_10005.py (READ-ONLY)

    - openspec/change-proposals/v843-capstone-inputs.json (READ-ONLY)

    - results/experiment_10005_v843_capstone.json (READ-ONLY)


    TASK:

    Create V844 spec entries, openspec/change-proposals/v844-capstone-inputs.json, python/carnot/reporting/v844_capstone.py,
    scripts/experiments/experiment_10018_v844_capstone.py, and tests/python/test_v844_capstone_10018.py.

    1. Preserve V789-V843 lineage strictly read-only (historical_lineage_count=55), anchoring Exp10005 capstone (sha256:318d351cdf0ad894fde1dad9ae325fda7c4accda01bb722dccfb8ad6a79ae9c2)
    and v843-capstone-inputs.json (sha256:ca3a69277eadb868416606e7b82ff29f3e24c5bad4bf5dafbb9b0a4d28f366b8).

    2. Inspect and cryptographically authenticate all 13 V844 outcomes (Exp10006-Exp10018), asserting milestone==''2026.12.844'',
    exact task_id, exact experiment_id, and integer random_seed on every producer row without inferring scientific efficacy
    from missing/blocked/disqualified producers.

    3. Recompute stable G1-G4 via scripts/publication_gate.py --json (reporting g1, g2, g3, g4, paper_ready, unmet_gates —
    never deprecated publication_blocker_count).

    4. Integrate measured summaries for retained L_pad=1024 runtime + Wikipedia cohort/shards, sealed official TEST300 audit
    (Exp10014), Smoothed Conformal Testing (2611.27315) vs discrete CiteGuard, cross-length vs cross-domain shifted self-learning
    (Exp10013), qualified native L_pad=1024 complete-service cost (Exp10015), 23-head zero-unsafe pure-Rust parity (Exp10016),
    Exp10017''s dedicated 13-benchmark cross-domain & cross-length regime synthesis (N=3,800), and Victris v45 (Exp10007).

    5. Enforce primary JSON < 10 MB via hashed compact sidecars and freeze honest continuation boundaries for V845.


    VALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,
    in a prior milestone, or in a reused module.

    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code
    that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there
    is nothing to check, or a check did not run, the gate fails.

    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.
    Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every
    failure and timeout. A health run result never changes a gate, a verdict, or a score.

    3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass
    or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process
    safety timeouts and artifact fabrication checks (such as minimum duration) remain.

    4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.


    CONCRETE STEPS:

    1. Print a flushed progress line before and after reading EXISTING CODE TO READ FIRST files.

    2. Add REQ-REPORT-10018-* / SCENARIO-REPORT-10018-* specs, then write v844-capstone-inputs.json, v844_capstone.py, experiment_10018_v844_capstone.py,
    and test_v844_capstone_10018.py in chunks <=200 lines with flushed progress lines between calls.

    3. Print flushed progress lines after authenticating all 13 V844 outcomes, after running scripts/publication_gate.py --json,
    and after writing any compact sidecars.

    4. Run all owned gating checks (100.0 percent coverage, AST importer check, ruff, format, mypy --strict, spec coverage,
    cold replay, unified adversarial_verify --json, verdict_row_consistency_lint --strict) and the post-gate health_run with
    flushed progress lines before and after each check.

    5. Publish results/experiment_10018_v844_capstone.json and print a final flushed summary.

    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale
    call (model load, inference, benchmark, subprocess, test suite), and inside long loops (at least once every 60s) so no
    silence gap ever approaches 600s.

    - Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.

    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.

    - Do NOT modify python/carnot/reporting/historical_contract_inputs.py or any other pre-existing shared Python module.
    Import any read-only helper directly from its defining module (mypy --strict direct-import hygiene).

    - Include owned unit tests explicitly asserting: (a) artifact milestone == "2026.12.844", exact task_id, exact integer
    experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified verifier_check passes on clean
    (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1, all flags severity=="info"),
    and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing the canonical deliverable
    JSON.

    - Initialize the execution phase clock strictly at runner entry (never backdating to a pre-run agent file) and emit structured
    top-level dict phase_timings_s (disjoint append-only monotonic seconds across launch, input_load, compute, owned_gates,
    cold_replay, artifact_gates, health_run, publication, plus GPU subphases on GPU tasks), task_timestamps (started_at_utc,
    ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per V843 operational retro).

    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check, ruff check, ruff format
    --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json
    under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py
    --strict BEFORE publishing the canonical deliverable JSON.

    - Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10018), task_id (''exp10018-capstone''), milestone (''2026.12.844''), gate_policy (''current_milestone_only_v1''),
    random_seed (10018), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS ([]),
    inference_substrate_class (''no_model_load''), verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s,
    task_timestamps, task_clock_reference, reconciliation_ready_score, g1, g2, g3, g4, paper_ready, unmet_gates, identity_issues,
    authentication_issues, historical_lineage_count (55), pad1024_runtime_summary, wiki_cohort_and_shards_summary, wiki_science_summary,
    thirteen_benchmark_synthesis_summary, shifted_learning_summary, wiki_cost_summary, wiki_rust_parity_summary, victris_summary,
    outcome_rows, continuation_decisions, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10018_v844_capstone.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
```
