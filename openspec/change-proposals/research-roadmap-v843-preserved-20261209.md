# Carnot Research Roadmap v843: V842 Retained L_pad=1024 GPU1 Runtime (Exp9981) & 12-Source Transfer Heads (Exp9987 ACL through Exp9799 General), 100%-Official-Holdout Long-Context Grounded Contradiction Authority (lettucedetect-wikipedia, 900 Items, 90.65% >512 Tokens, Zero Length Shortcut, Ground-Truth Spans), 3-Shard L_pad=1024 Logits with Verified Atomic Resume & 900-Item Admission, Sealed Official TEST300 Audit + Smoothed Conformal Testing (arXiv:2611.27315) + TOUCKAN alpha=0.10 Replication + 13-Benchmark Mycelium Synthesis (N=3,800), Cross-Length vs Cross-Domain Shifted Self-Learning (FEVER vs ACL -> Wikipedia with PACE Proactive Shift Detection), Qualified Native L_pad=1024 Service Cost (Fixing Exp9990 Missing random_seed) & Zero-Unsafe 23-Head Pure-Rust Parity, and Victris v44 (PACE/Cost-Aware-ACI/Certified-Process-Verification/Smoothed-CT)

**Milestone:** 2026.12.843
**Created:** 2026-12-08 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.12.842, complete (`experiments_completed=14` in `results/operational_retro_2026_12_842.json`, `sha256:537cc916bef0ba021fa82aad04b2dcbe6833a4a34e1e8ad9581d67430829937a`, `206.1 min` total). Thirteen of fourteen tasks passed cleanly under `gate_policy = current_milestone_only_v1`: `Exp9979` contract (`contract_ready_score=1`), `Exp9980` `lettucedetect-acl` cohort authority (`840` items, all `79` official test rows admitted), `Exp9981` **Carnot's first qualified `L_pad=1024` deterministic GPU1 runtime** (`pad1024_runtime_ready_score=1`, `0/200` canary glitches, `0.0` pad/3-process/dual-pass parity, pooled CPU `r=0.9954..0.9992`, `oom_count=0`), `Exp9982` Victris `v43_exp9982` (`max_tick_ms=0.5743`, offline `null`, external 1000 ms budget passed), `Exp9983`–`Exp9986` ACL shards and 840-item admission, `Exp9987` 22-head prospective seal, `Exp9988` cross-regime shifted self-learning, `Exp9989` sealed `TEST300` audit + 12-benchmark *Mycelium* `k=3` meta-update (`touckan_energy` sole `alpha=0.10` `Pure-CAL240` `FST-CP` certifier at `61/300` and `3.28%` error; `cgm_semantic_energy` beat `cgm_prob_control` by `+5.74pp` AUROC `CI95 [+0.0110, +0.1027]`; `token_contrastive_energy` beat `token_prob_entropy` by `+8.60pp` pooled token AUROC; primary `localized_contrastive_energy` lost `-4.51pp` honest null; discrete `CiteGuard` Span-FDR made `0/4,410` discoveries under `CAL240`'s `1/(n_cal+1)` p-value floor), `Exp9991` zero-unsafe pure-Rust parity (`7.77e-16` item diff, `3.33e-16` token diff, `0` unsafe), and `Exp9992` capstone (`reconciliation_ready_score=1`, G1–G4 all `true`, `unmet_gates=[]`, `identity_issues=[]`). Forensic audit isolated ONE single-line operational defect in `Exp9990` (`sha256:ac6e669653b492c45a1380228d2ca358c5b5f3f62c6c234fca1abc2bd0454274`): it passed all 10 technical gates (`0.0` drift, `100%` native parity, `3.246x` Amdahl ceiling, `100.0%` coverage) and disqualified solely on `verifier_check` (`METHODOLOGY_MISSING`, severity `warn`: missing top-level integer `random_seed`). V843 retains `Exp9981` `L_pad=1024` runtime + `Exp9774` `L_pad=512` runtime + all 12 passed transfer head authorities directly, advances to 100%-official-holdout `lettucedetect-wikipedia` (`900` items, `90.65%` >512 tokens, `0` shingle overlap), tests Smoothed Conformal Testing (`arXiv:2611.27315`) against discrete `CiteGuard` Span-FDR and `touckan_energy` `alpha=0.10` replication, runs cross-length vs cross-domain shifted self-learning (`FEVER` vs `ACL -> Wikipedia`) with `PACE` proactive shift detection, advances Victris to `v44_exp9995`, fixes `Exp9990`'s missing `random_seed` mechanically across every task, closes 23-head zero-unsafe pure-Rust parity, updates *Mycelium* synthesis to 13 benchmarks (`N=3,800`), and reconciles all 13 outcomes unconditionally.
**Execution contract:** Exactly **13 tasks, Exp9993 through Exp10005**, in the order below, across **four phases**. The full embedded YAML contract below equals `research-roadmap-next.yaml` byte for byte, including prompts, gates, and model metadata.

The [V842 preserved queue](research-roadmap-v842-queue-preserved-20261208.yaml) (`sha256:ea962f34421e610bd2e981ffcf2ef80df1ee744e9838f74a5c40d55e032ec70e`) and [V842 preserved design](research-roadmap-v842-preserved-20261208.md) (`sha256:7acbac10c9c027acea325c2e87233c62f69fd8cbdf69474ad22836b9664d00c7`) are saved byte for byte alongside `openspec/change-proposals/v842-contract-inputs.json` (`sha256:b70846f2635812da292b4fea09889fa17af3e397ca967af3915e8ccacfd398e0`), `openspec/change-proposals/v842-capstone-inputs.json` (`sha256:5e5df4ae265b0c68441e7db85f4576fb1bc3ace6e81f4a1670f8c59e38c4d089`), `results/operational_retro_2026_12_842.json` (`sha256:537cc916bef0ba021fa82aad04b2dcbe6833a4a34e1e8ad9581d67430829937a`), and all V842 artifacts (`Exp9979`–`Exp9992`). The active queue (`research-roadmap.yaml`), conductor (`scripts/research_conductor.py`), completion archive, and exclusion manifest stay unchanged.

## What V842 proved and why V843 advances the north star

| Experiment / Milestone | Observed outcome | What it does not establish |
|---|---|---|
| V842 `L_pad=1024` Runtime Qualification (`Exp9981`) | **FIRST `L_pad=1024` GPU1 RUNTIME QUALIFIED:** `pad1024_runtime_ready_score=1`, `dual_pass_isolation_ready_score=1`, `0/200` canary glitches, `0.0` pad/3-process/dual-pass parity, pooled CPU `r=0.9954..0.9992`, `top1_token_agreement=0.9798`, `oom_count=0`. | Retaining `Exp9981` directly in V843 saves ~45 minutes of GPU re-qualification and unblocks `lettucedetect-wikipedia` (`90.65%` >512 tokens) immediately. |
| V842 `lettucedetect-acl` Audit & 12-Benchmark *Mycelium* Update (`Exp9989`, `N=300` / `N=3,500`) | **THREE SHARP SIGNALS + HONEST PRIMARY NULL:** `touckan_energy` (`2610.29909`) was the sole `alpha=0.10` `Pure-CAL240` `FST-CP` certifier (`61/300` at `3.28%` error); `cgm_semantic_energy` beat `cgm_prob_control` by `+5.74pp` AUROC (`CI95 [+0.0110, +0.1027]`); `token_contrastive_energy` beat `token_prob_entropy` by `+8.60pp` token AUROC (`0.6298` vs `0.5438`). Primary `localized_contrastive_energy` lost `-4.51pp` AUROC (`0.9131` vs `0.9582`), 12-benchmark pooled delta is `-0.0109` (`CI95 [-0.0277, +0.0060]`), and discrete `CiteGuard` Span-FDR yielded `0/4,410` discoveries. | ACL only had `79` official test rows (mixed with `221` train rows in `TEST300`) and did not test Smoothed Conformal Testing (`2611.27315`) against the `CAL240` p-value floor. V843 tests a 100%-official-holdout `L_pad=1024` contradiction benchmark (`lettucedetect-wikipedia`, `353` eligible official test rows) plus `2611.27315` smoothing. |
| V842 Native `L_pad=1024` Service Cost (`Exp9990`) & Pure-Rust Parity (`Exp9991`) | **RUST PARITY CLEAN (`7.77e-16`, `0` UNSAFE); `Exp9990` SINGLE-FIELD DEFECT ISOLATED:** `Exp9991` passed all gates (`7.77e-16` item, `3.33e-16` token, `3.00x` descriptive batch speedup). `Exp9990` passed 10/11 gates (`0.0` drift, `100%` parity, `3.246x` Amdahl ceiling, `100.0%` coverage) and disqualified solely because top-level integer `random_seed` was omitted (`METHODOLOGY_MISSING` warn). | No qualified native `L_pad=1024` service-cost artifact is admitted yet. V843 `Exp10003` closes this gap with unit-tested `random_seed=10003` and `reproducibility_checksum`. |

## Three biggest gaps between current state and PRD

1. **FR-12 / North Star (Exploit Retained `L_pad=1024` Runtime on 100%-Official-Holdout `lettucedetect-wikipedia`, Resolve `CiteGuard`'s `CAL240` Discretization Floor via Smoothed Conformal Testing `2611.27315`, and Update *Mycelium* Meta-Synthesis to 13 Benchmarks `N=3,800`):** `Exp9994` seals `900` unexposed unique-context span-labeled `lettucedetect-wikipedia` items (`<=1024` tokens, `90.65%` >512 tokens, `answer_len_auroc=0.5361`, `0` overlap vs all 42 prior V823–V842 rosters) with **100% official `test-00000` holdout `TEST300`** (`150/150` from `353` eligible official test rows) and disjoint `train-00001/00002` `TRAIN360/CAL240`. `Exp9996`–`Exp10002` collect all 3 shards with verified atomic checkpoint resume, test prospective replication of `touckan_energy` `alpha=0.10` certification, `cgm_semantic_energy > cgm_prob_control`, and `token_contrastive_energy > token_prob_entropy`, compare deterministic tie-block Smoothed Conformal Testing (`arXiv:2611.27315`) against discrete `CiteGuard` Span-FDR, and update the SHA256-authenticated *Mycelium* meta-synthesis to 13 benchmarks (`N=3,800`, separating `L_pad=512` `k=11` vs `L_pad=1024` `k=2`).
2. **FR-06 / FR-11 (Cross-Length Same-Domain `FEVER` vs Same-Length Cross-Domain `ACL -> Wikipedia` Shifted Self-Learning with Proactive `PACE` Shift Detection + Victris `v44_exp9995`):** `Exp9995` advances Victris from `v43_exp9982` (`max_tick_ms=0.5743`) to `v44_exp9995` with `PACE` (Liu & Wu, NeurIPS 2026 Workshop, relative-Mahalanobis proactive shift detector), Cost-Aware ACI (`2605.24463`), Certified Process Verification trajectory CRC (OpenReview Sep 2026), Smoothed Conformal Testing (`2611.27315`), and 44-generation Conformal Elo under the external 1000 ms reply budget only. `Exp10001` tests whether same-domain short-context warm-start (`V831 FEVER Gold`) beats same-length cross-domain warm-start (`V842 lettucedetect-acl`) on `lettucedetect-wikipedia` `STREAM360` with `KAN-CL`, non-interfering `PACE` / Cost-Aware ACI / `UP-OCP` / `OLCP` / IPW-OCP shadows, and real E2E-020 exit-73 crash recovery (`0.0` diff).
3. **FR-05 / FR-08 / NFR-01 / NFR-02 (Qualify Native `L_pad=1024` Service Cost Fixing `Exp9990`'s Missing `random_seed`, Verified Resumable Shards per V842 Retro, and Zero-Unsafe 23-Head + Token/Span Pure-Rust Parity):** Every V843 task explicitly emits and unit-tests top-level integer `random_seed` and `sha256` `reproducibility_checksum`. `Exp10003` closes qualified native `L_pad=1024` complete-service cost across 3 fresh GPU1 processes (`0.0` drift, `100%` parity, direct-import strict `mypy`, shared-prep A/B `0.0` diff, task-linked `gpu_telemetry`, updated 2026 external HW/Rust map). `Exp10004` proves TAUTOLOGY-clean zero-unsafe pure-Rust parity (`crates/carnot-core/src/bin/contrastive_energy_10004.rs`, `<=1e-12` across `900` items, `23` item heads, `3` token/span heads, and all `Pure-CAL240` lanes including Smoothed Conformal Testing `2611.27315`, `0` unsafe).

The November 7 north star stays the oracle-distinct verifier. ARC stays opportunistic and is not scheduled in V843. Generator weights stay frozen.

## Research recorded before experiment design

The V843 scan in [research-references.md](../../research-references.md) checks all eight primary arXiv topics and all six secondary channels on 2026-12-08 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| *Smoothed Conformal Testing with Small Calibration Sets* (`arXiv:2611.27315`, Deng & Fu, Nov 2026) | Evaluates deterministic tie-block smoothed conformal p-values vs discrete `CiteGuard` BH/BY Span-FDR on `Pure-CAL240` (`Exp10000`, `Exp10002`, `Exp10004`) and active controller in `Exp9995` | Deterministic tie-block smoothing only; never alters raw scores or leaks `TEST300` labels |
| *Beyond Reactivity: Proactive Adaptive Conformal Inference (`PACE`)* (Liu & Wu, OpenReview / NeurIPS 2026 Workshop) & *Cost-Aware ACI* (`arXiv:2605.24463`) | Active controllers in `Exp9995` (`v44_exp9995`) and non-interfering diagnostic shadows in `Exp10001` shifted self-learning (`FEVER` vs `ACL -> Wikipedia`) | External 1000 ms reply budget only in `Exp9995`; diagnostic shadows never alter confirmatory `Exp10001` predictions |
| *Certified Process Verification: Trajectory-Level Risk Control* (OpenReview Sep 2026) & *Hallucination Span Detection with Input-Side Evidence Alignment* (`arXiv:2608.15804`, Aug 2026) | Active trajectory-CRC controller in `Exp9995`; input-side token predictability & UTF-8 span localization in `Exp9996`–`Exp10002`, `Exp10004` | Frozen dual-pass logits only (`generated_tokens=0`); zero hidden-state or attention hooks |
| *CAffNet* (`2605.24437`), *Screened HardNet++* (Dec 2026), *An Energy-Based Perspective on ML* (`2611.14383`), *Energy Minimization Search* (Dec 2026), *Training-Free Interventions* (`2611.29909`), *Collective Hallucination* (`2606.07941`), *2D Ising Criticality* (`2611.23586`), `OmnAI-Lab/spilled-energy`, `Duchstf/KANELE`, `2610.13368`, `2610.40522`, Extropic `Z1`/`THRML`/`Torx`/`Thermalizers`, Logical Intelligence `Kona 1.0`/`Aleph` | External hardware/solver operation map in `Exp10003`; zero-unsafe pure-Rust production parity in `Exp10004` | External leads only; zero local FPGA, ASIC, NPU, or TSU speedup claims; zero `unsafe` Rust |

## Architecture

```mermaid
flowchart TD
  O["Retained 14 passed assets: Exp9981 L_pad=1024 runtime + Exp9774 L_pad=512 runtime + 12 passed transfer head authorities (Exp9987 ACL through Exp9799 general) + V842 lineage"]
  P["Validation Gate Policy (current_milestone_only_v1) + Step-6 random_seed/checksum Gate + Verified Atomic Shard Resume + Smoothed Conformal Testing (2611.27315) + 13-Benchmark Mycelium"]
  C["Exp9993: V843 13-task contract, V780-V842 isolation, read-only historical_contract_inputs.py, retain 14 passed upstream assets + V842 lineage"]
  A["Exp9994: Seal 900 unexposed lettucedetect-wikipedia items (<=1024 tokens, 90.65% >512, 100% official test-00000 TEST300, disjoint TRAIN360/CAL240, ground-truth spans)"]
  V["Exp9995: Victris v44 PACE Proactive Shift, Cost-Aware ACI (2605.24463), Certified Process Verification, Smoothed CT (2611.27315), 44-Gen Conformal Elo"]
  SA["Exp9996: Wiki Shard A (0:300, 600 GPU1 L_pad=1024 fwds, 30 raw .npy, atomic resume, UTF-8 token traces)"]
  SB["Exp9997: Wiki Shard B (300:600, 600 GPU1 L_pad=1024 fwds, 30 raw .npy, atomic resume, UTF-8 token traces)"]
  SC["Exp9998: Wiki Shard C (600:900, 600 GPU1 L_pad=1024 fwds, 30 raw .npy, atomic resume, UTF-8 token traces)"]
  M["Exp9999: Admit all 900 Wiki items + 90-pair float64 recompute (<=1e-12) + CGM/Semantic/Spilled/CORTEX/GURI/SHARS/Yamada-Arase features"]
  S["Exp10000: Wiki 23 prospective item heads + 3 token/span heads + Pure-CAL240 FST-CP/Smoothed-CT(2611.27315)/CiteGuard/HG-CRC/DS-CP/CSA/CLIFT/e-Closure"]
  L["Exp10001: TAUTOLOGY-clean cross-length vs cross-domain FR-11 self-learning (V831 FEVER vs V842 ACL -> Wiki STREAM360, KAN-CL, PACE/Cost-Aware-ACI shadows, E2E-020)"]
  E["Exp10002: One-shot sealed official Wiki TEST300 item & span audit (N=300, 10k bootstrap) + Smoothed-CT vs CiteGuard + 13-benchmark Mycelium meta-update (N=3,800)"]
  K["Exp10003: Qualified native L_pad=1024 Wiki complete-service cost (3 GPU1 procs, 0.0 drift, random_seed=10003 unit-tested, strict-mypy clean, shared-prep A/B, GPU telemetry) + HW/Rust map"]
  R["Exp10004: TAUTOLOGY-clean zero-unsafe pure-Rust 23-head + token/span + Smoothed-CT parity (<=1e-12 on 900 items, 0 unsafe)"]
  Z["Exp10005: Unconditional 13-outcome V843 capstone reconciliation (milestone==2026.12.843, G1-G4, V789-V842 lineage, fine-grained subphase profiling, V844 boundaries)"]
  P --> C
  O --> C
  C --> A
  C --> SA
  C --> SB
  C --> SC
  A --> SA
  A --> SB
  A --> SC
  A --> M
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
  E --> Z
  K --> Z
  R --> Z
  V --> Z
  C --> Z
```

Labels and character spans stay strictly outside model inputs. `Exp9994` seals `lettucedetect-wikipedia` `TRAIN360/CAL240/TEST300` roles before evaluator vault materialization; `Exp9996`–`Exp10001`, `Exp10003`, and `Exp10004` keep `TEST300` labels and spans strictly unopened; and `Exp10002` opens `TEST300` labels and spans once after authenticating `Exp10000` and `Exp10001` seals. All four GPU tasks (`Exp9996`–`Exp9998`, `Exp10003`) run teacher-forced forward passes at `L_pad=1024` and generate zero tokens.

## Phase 1 — Read-Only V843 Contract, 100%-Official-Holdout `lettucedetect-wikipedia` Authority, and Victris v44 (`Exp9993`–`Exp9995`)

`Exp9993` qualifies the 13-task V843 (`2026.12.843`) contract, isolates V780–V842 data-driven in `v843-contract-inputs.json` without modifying `historical_contract_inputs.py`, directly retains all 14 passed upstream scientific assets (`Exp9981` `L_pad=1024` runtime, `Exp9774` `L_pad=512` runtime, plus all 12 passed transfer head authorities `Exp9987` through `Exp9799`) plus V842 passed lineage (`Exp9979`–`Exp9989`, `Exp9991`–`Exp9992`, keeping disqualified `Exp9990` diagnostic-only), and enforces unified `verifier_check`, explicit `random_seed` + `reproducibility_checksum`, direct-import strict `mypy`, and fine-grained subphase profiling.

`Exp9994` seals `900` strictly unexposed unique-context span-labeled `lettucedetect-wikipedia` items (`<=1024` tokens, `90.65%` >512 tokens, `answer_len_auroc=0.5361`, `0` shingle overlap vs all 42 prior V823–V842 rosters) with **100% official `test-00000` holdout `TEST300`** (`150/150` drawn from `353` eligible official test rows, range-checked feasibility) and strictly disjoint `train-00001/00002` `TRAIN360/CAL240` (`seed=9994`, sealed `TEST300` vault).

`Exp9995` advances FR-11 continuous self-learning in Victris from `v43_exp9982` to `v44_exp9995` with `PACE` proactive shift detection (Liu & Wu, NeurIPS 2026 Workshop), Cost-Aware ACI (`arXiv:2605.24463`), Certified Process Verification trajectory risk control (OpenReview Sep 2026), Smoothed Conformal Testing (`arXiv:2611.27315`), and 44-generation Conformal Elo under the external 1000 ms reply gate only.

## Phase 2 — Deterministic 3-Shard `L_pad=1024` `lettucedetect-wikipedia` GPU1 Logits with Atomic Resume and 900-Item Admission (`Exp9996`–`Exp9999`)

`Exp9996`, `Exp9997`, and `Exp9998` collect deterministic dual-pass `L_pad=1024` frozen `Qwen3.8-27B` logits for all three `Exp9994` `lettucedetect-wikipedia` shards (`0:300`, `300:600`, `600:900`; `600` live GPU1 forwards and `30` raw `.npy` pairs per shard, `spot_check_max_abs_logit_error=0.0`, `label_access_count=0`, verified atomic per-item checkpoint resume with `0.0` diff per V842 retro, task-linked `gpu_telemetry`, per-answer-token UTF-8 byte-offset traces with zero extra GPU passes).

`Exp9999` admits all `900` `lettucedetect-wikipedia` items across `Exp9996`–`Exp9998`, cold-recomputes all `90` raw `.npy` pairs in float64 (`diff <= 1e-12`), verifies UTF-8 byte-offset token traces, derives symmetric `CGM` + Semantic-Energy + Spilled-Energy + CORTEX + `GURI` + `SHARS` + Yamada-Arase + `PACE` covariate features with `label_access_count=0`, and publishes hashed `TRAIN360/CAL240/TEST300`, `STREAM360`, and trace views.

## Phase 3 — `lettucedetect-wikipedia` 23-Head Prospective Static & 12-Source Transfer + Smoothed Conformal Testing (`2611.27315`), Cross-Length vs Cross-Domain Shifted Self-Learning, and Sealed Official `TEST300` + 13-Benchmark `Mycelium` Audit (`Exp10000`–`Exp10002`)

`Exp10000` fulfills the `Energy-Based Calibrated-Decision Training Floor` on `TRAIN360/CAL240`, sealing 23 prospective item arms (10 in-domain + 13 unchanged zero-shot heads from all 12 retained authorities including V842 `Exp9987` ACL and V831 `Exp9838` FEVER) plus 3 token/span localization heads and `Pure-CAL240` `FST-CP` / deterministic tie-block Smoothed Conformal Testing (`arXiv:2611.27315`) / discrete `CiteGuard` Span-FDR / `HG-CRC` / `DS-CP` / `CSA` / `CLIFT` / `e-Closure` strictly before `TEST300` access.

`Exp10001` runs TAUTOLOGY-clean causal delayed-block FR-11 shifted self-learning (`V831 FEVER Gold` short-context Wikipedia prior vs `V842 lettucedetect-acl` long-context scientific prior -> `lettucedetect-wikipedia` `STREAM360`, 12 blocks of 30) with `KAN-CL`, non-interfering `PACE` / Cost-Aware ACI / Certified Process Verification / `UP-OCP` / `OLCP` / IPW-OCP shadows, and real E2E-020 exit-73 crash recovery (`0.0` diff).

`Exp10002` authenticates `Exp10000` and `Exp10001` seals before opening `Exp9994`'s 100%-official-split `TEST300` labels and character spans once (`N=300`, 10,000 draws, `seed=9994`), auditing long-context contradiction `GAP-ORACLE-DISTINCT`, `touckan_energy` `alpha=0.10` replication, symmetric `CGM`, Smoothed Conformal Testing (`2611.27315`) vs discrete `CiteGuard` Span-FDR, token/span localization, 12-source transfer (`FEVER` vs `ACL`), shifted self-learning, and updating V842 `Exp9989` to a **13-benchmark *Mycelium* meta-synthesis (`N=3,800`, separating `L_pad=512` `k=11` vs `L_pad=1024` `k=2`)**.

## Phase 4 — Qualified Native `L_pad=1024` Complete-Service Cost (Fixing `Exp9990`), Zero-Unsafe 23-Head + Token/Span Pure-Rust Parity, and Unconditional V843 Capstone (`Exp10003`–`Exp10005`)

`Exp10003` fixes V842 `Exp9990`'s single missing `random_seed` defect mechanically (emitting and unit-testing `random_seed=10003` and `sha256` `reproducibility_checksum`) and qualifies 3 fresh GPU1 processes at `L_pad=1024` on the first 100 sealed `lettucedetect-wikipedia` `TEST300` items (`600` live forwards, `0.0` drift, `100%` parity, direct-import strict `mypy`, controlled shared-prep A/B `0.0` diff, task-linked `gpu_telemetry`, fine-grained monotonic subphase spans), measures V843 overhead and frozen-LLM Amdahl ceilings, and updates the 2026 external hardware/Rust map with zero local speedup claims.

`Exp10004` implements TAUTOLOGY-clean zero-unsafe `crates/carnot-core/src/bin/contrastive_energy_10004.rs` (FR-05/FR-08/NFR-01/NFR-02) scoring all `900` admitted `lettucedetect-wikipedia` items across all 23 item heads, 3 token/span heads, and all `Pure-CAL240` lanes including Smoothed Conformal Testing (`2611.27315`) (`<=1e-12` float64 parity, `100%` decision agreement, `0` unsafe).

`Exp10005` unconditionally reconciles all 13 V843 outcomes (`Exp9993`–`Exp10005`), recomputes stable G1–G4 via `scripts/publication_gate.py --json`, preserves V789–V842 lineage read-only (`historical_lineage_count=54`), emits fine-grained subphase profiling (`launch`, `input_load`, `compute`, `owned_gates`, `cold_replay`, `artifact_gates`, `health_run`, `publication`), integrates `lettucedetect-wikipedia` 100%-official-split outcomes, Smoothed Conformal Testing (`2611.27315`), qualified native `L_pad=1024` cost, 23-head Rust parity, and `Exp10002`'s 13-benchmark *Mycelium* meta-update (`N=3,800`), asserts `milestone == "2026.12.843"`, exact `task_id`, and integer `random_seed` on every row, enforces `<10 MB` primary JSON via hashed sidecars, and freezes honest continuation boundaries for V844.

## Complete cost and hardware requirements

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 24-thread / 125 GiB host: current-milestone gating checks first under `current_milestone_only_v1` with `historical_contract_inputs.py` read-only, direct-import strict `mypy`, and AST import inspection, then bounded non-blocking `health_run`; 90-pair float64 recompute, 23-arm + token/span fitting, 10,000-draw paired bootstrap, 13-benchmark DerSimonian-Laird meta-update, real E2E-020 exit-73 recovery, and owned Rust `cargo build --release`/`test`/`clippy`. |
| Private disk | At least 20 GiB free for 90 fresh `L_pad=1024` `lettucedetect-wikipedia` raw dual-pass `.npy` logit pairs, per-answer-token UTF-8 trace sidecars, hashed artifacts, atomic per-item checkpoints, Rust build artifacts, and logs. |
| Dual RTX 3090 24 GB (GPU1) | Verify CUDA offload under exclusive `GpuLease`. Four tasks (`Exp9996`–`Exp9998` Shards A/B/C and `Exp10003` native complete-service cost) use GPU1 (`CUDA_VISIBLE_DEVICES=1`) at retained `Exp9981` `L_pad=1024` (`generated_tokens=0`), logging explicit task-linked `gpu_telemetry`, `gpu_monitor_available`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, and fine-grained runner-entry monotonic phase spans. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`, `architecture=qwen35`, `sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169`); pin GGUF, embedded tokenizer, and `libggml-*.so` hashes; `generated_tokens=0` across all four GPU tasks (`Exp9996`–`Exp9998`, `Exp10003`). |
| Victris `arena-sim` wheel | Optional local wheel; absent wheel qualifies `Exp9995` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`). |
| KV260 / PolarFire / GateMate / Wishlist | Preserve existing KV260 `k_max<=5`, PolarFire Linux CPU, and unchanged GateMate JTAG blocker. `CAffNet` (`2605.24437`), `Screened HardNet++`, `EMS`, `OmnAI-Lab/spilled-energy`, `KANELÉ` FPGA'26 Best Paper, `2610.13368` Onsager FPGA Ising, `2610.40522` PUBO Versal FPGA Ising, Extropic `Z1`/`Z1T`/`THRML`/`Torx`/`Thermalizers`, Logical Intelligence `Kona 1.0`/`Aleph`, NPU, and larger FPGAs stay external leads with zero local speedup claims. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at each phase boundary, before and after minute-scale calls, and inside long loops (`<=60s` heartbeat) so every silence gap stays below 600 seconds. Files over 200 lines must be written in chunks of at most 200 lines with progress messages between calls. Each task stops measurement by 3300 seconds, reserving 1200 seconds for verification and 300 seconds for publication within the 4800-second hard cap. Every task obeys `gate_policy = current_milestone_only_v1`, keeps `historical_contract_inputs.py` unmodified, imports helpers directly from defining modules for strict `mypy`, uses AST import inspection, explicitly asserts `milestone=="2026.12.843"`, exact `task_id`, exact `experiment_id`, integer `random_seed`, `sha256` `reproducibility_checksum`, and all four severity branches of unified `verifier_check` in owned tests, initializes fine-grained execution phase clocks strictly at runner entry, emits explicit `target_model` provenance, append-only monotonic `phase_timings_s`, `task_timestamps`, `task_clock_reference`, and `runner_identity`, and records required field `health_run`.

`Exp9993` (contract) uses Claude Opus (`max_turns=100`). Formulaic Wikipedia Shards A/B/C, 900-item admission, and zero-unsafe 23-head + token/span pure-Rust parity (`Exp9996`, `Exp9997`, `Exp9998`, `Exp9999`, `Exp10004`) use Codex `gpt-6.1-sol`. Cohort authority, Victris v44, prospective static/12-source transfer + Smoothed Conformal Testing, shifted self-learning, sealed official `TEST300` + 13-benchmark `Mycelium` audit, native `L_pad=1024` service cost, and capstone reconciliation (`Exp9994`, `Exp9995`, `Exp10000`, `Exp10001`, `Exp10002`, `Exp10003`, `Exp10005`, each `max_turns=50`) use Claude Sonnet. All four GPU tasks declare `unsloth/Qwen3.8-27B-GGUF` with `model_load_no_generation` (`generated_tokens=0`); all nine CPU tasks declare `no_model_load` and `MODEL_SPECS: []` with explicit `target_model`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp9993`, `Exp9995`, and `Exp10005` have no structured upstream gate.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp9993-contract | None; authenticate own inputs |
| exp9994-wiki-cohort-authority | exp9993-contract.contract_ready_score |
| exp9995-victris-pace-caci-cpv-smooth | None; authenticate own inputs |
| exp9996-wiki-logits-a | exp9993-contract.v842_pad1024_runtime_retained_score; exp9994-wiki-cohort-authority.wiki_cohort_authority_ready_score |
| exp9997-wiki-logits-b | exp9993-contract.v842_pad1024_runtime_retained_score; exp9994-wiki-cohort-authority.wiki_cohort_authority_ready_score |
| exp9998-wiki-logits-c | exp9993-contract.v842_pad1024_runtime_retained_score; exp9994-wiki-cohort-authority.wiki_cohort_authority_ready_score |
| exp9999-wiki-admission | exp9994-wiki-cohort-authority.wiki_cohort_authority_ready_score; exp9996-wiki-logits-a.wiki_logits_a_ready_score; exp9997-wiki-logits-b.wiki_logits_b_ready_score; exp9998-wiki-logits-c.wiki_logits_c_ready_score |
| exp10000-wiki-prospective-energy | exp9999-wiki-admission.wiki_admission_ready_score; exp9993-contract.static_methods_ready_score; exp9993-contract.v842_acl_heads_retained_score; exp9993-contract.v840_mmlupro_heads_retained_score; exp9993-contract.v838_nlifever_heads_retained_score; exp9993-contract.v837_tool_heads_retained_score; exp9993-contract.v836_readme_heads_retained_score; exp9993-contract.v835_summ_heads_retained_score; exp9993-contract.v834_gsmplus_heads_retained_score; exp9993-contract.v833_prmbench_heads_retained_score; exp9993-contract.v831_fever_heads_retained_score; exp9993-contract.v830_qa_heads_retained_score; exp9993-contract.v829_dialogue_heads_retained_score; exp9993-contract.v828_general_heads_retained_score |
| exp10001-wiki-shifted-self-learning | exp9999-wiki-admission.wiki_admission_ready_score; exp9993-contract.online_methods_ready_score; exp9993-contract.v831_fever_heads_retained_score; exp9993-contract.v842_acl_heads_retained_score |
| exp10002-wiki-decision-audit | exp9999-wiki-admission.wiki_admission_ready_score; exp10000-wiki-prospective-energy.wiki_static_predictions_ready_score; exp10001-wiki-shifted-self-learning.wiki_online_predictions_ready_score |
| exp10003-wiki-complete-cost | exp9993-contract.v842_pad1024_runtime_retained_score; exp10000-wiki-prospective-energy.wiki_static_predictions_ready_score; exp10001-wiki-shifted-self-learning.wiki_online_predictions_ready_score |
| exp10004-wiki-rust-parity | exp9999-wiki-admission.wiki_admission_ready_score; exp10000-wiki-prospective-energy.wiki_static_predictions_ready_score |
| exp10005-capstone | None; authenticate own inputs |

## Task contract

Exactly 13 tasks, Exp9993 through Exp10005, in this exact order. Each path is a distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp9993-contract | results/experiment_9993_v843_contract.json |
| 2 | 1 | exp9994-wiki-cohort-authority | results/experiment_9994_v843_wiki_cohort_authority.json |
| 3 | 1 | exp9995-victris-pace-caci-cpv-smooth | results/experiment_9995_v843_victris_pace_caci_cpv_smooth.json |
| 4 | 2 | exp9996-wiki-logits-a | results/experiment_9996_v843_wiki_logits_a.json |
| 5 | 2 | exp9997-wiki-logits-b | results/experiment_9997_v843_wiki_logits_b.json |
| 6 | 2 | exp9998-wiki-logits-c | results/experiment_9998_v843_wiki_logits_c.json |
| 7 | 2 | exp9999-wiki-admission | results/experiment_9999_v843_wiki_admission.json |
| 8 | 3 | exp10000-wiki-prospective-energy | results/experiment_10000_v843_wiki_prospective_energy.json |
| 9 | 3 | exp10001-wiki-shifted-self-learning | results/experiment_10001_v843_wiki_shifted_self_learning.json |
| 10 | 3 | exp10002-wiki-decision-audit | results/experiment_10002_v843_wiki_decision_audit.json |
| 11 | 4 | exp10003-wiki-complete-cost | results/experiment_10003_v843_wiki_complete_cost.json |
| 12 | 4 | exp10004-wiki-rust-parity | results/experiment_10004_v843_wiki_rust_parity.json |
| 13 | 4 | exp10005-capstone | results/experiment_10005_v843_capstone.json |

## Embedded execution YAML contract

```yaml
milestone: 2026.12.843
milestone_title: V842 Retained L_pad=1024 GPU1 Runtime (Exp9981) & 12-Source Transfer Heads (Exp9987 ACL through Exp9799 General),
  100%-Official-Holdout Long-Context Grounded Contradiction Authority (lettucedetect-wikipedia, 900 Items, 90.65% >512 Tokens,
  Zero Length Shortcut, Ground-Truth Spans), 3-Shard L_pad=1024 Logits with Verified Atomic Resume & 900-Item Admission, Sealed
  Official TEST300 Audit + Smoothed Conformal Testing (arXiv:2611.27315) + TOUCKAN alpha=0.10 Replication + 13-Benchmark Mycelium
  Synthesis (N=3,800), Cross-Length vs Cross-Domain Shifted Self-Learning (FEVER vs ACL -> Wikipedia with PACE Proactive Shift
  Detection), Qualified Native L_pad=1024 Service Cost (Fixing Exp9990 Missing random_seed) & Zero-Unsafe 23-Head Pure-Rust
  Parity, and Victris v44 (PACE/Cost-Aware-ACI/Certified-Process-Verification/Smoothed-CT)
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp9993-contract
  title: 'Exp9993: Qualify 13-task V843 contract with read-only historical_contract_inputs.py (V780-V842 isolation), fine-grained
    runner-entry subphase spans, unified verifier_check, explicit random_seed/reproducibility_checksum methodology gate, strict-mypy
    direct-import hygiene, and retain 14 passed upstream assets (Exp9981 L_pad=1024 runtime + Exp9774 L_pad=512 runtime +
    all 12 passed transfer head authorities Exp9987-Exp9799) plus V842 lineage'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.843
  deliverable: results/experiment_9993_v843_contract.json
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
  prompt: "CONTEXT:\nV842 (2026.12.842) completed all 14 tasks cleanly in 206.1 min (results/operational_retro_2026_12_842.json,\
    \ sha256:537cc916bef0ba021fa82aad04b2dcbe6833a4a34e1e8ad9581d67430829937a): 13 of 14 tasks passed under gate_policy =\
    \ current_milestone_only_v1, including Carnot's first qualified L_pad=1024 deterministic GPU1 runtime (Exp9981, sha256:dce10001e92f01918b52566cf24611fdc34be3d2856e06ed985c5b1f7cd1a4ff,\
    \ 0/200 canary glitches, 0.0 parity/isolation, pooled CPU r=0.9954..0.9992, oom_count=0), Exp9980 lettucedetect-acl cohort\
    \ authority (840 items), Exp9982 Victris v43 (max_tick_ms=0.5743), Exp9983-Exp9986 ACL shards & admission, Exp9987 22-head\
    \ seal (sha256:4f34c1c2d5b5c4301df05375116a396083ac6e3307ad2287fd9795128ef230f4), Exp9988 shifted self-learning, Exp9989\
    \ sealed TEST300 audit + 12-benchmark Mycelium k=3 update (touckan_energy sole alpha=0.10 Pure-CAL240 FST-CP certifier\
    \ at 61/300 & 3.28% error; cgm_semantic_energy beat cgm_prob_control by +5.74pp AUROC CI95 [+0.0110, +0.1027]; token_contrastive_energy\
    \ beat token_prob_entropy by +8.60pp pooled token AUROC; primary localized_contrastive_energy lost -4.51pp honest null;\
    \ CiteGuard Span-FDR hit 0/4,410 discoveries from discrete CAL240 p-value floor), Exp9991 zero-unsafe pure-Rust parity\
    \ (7.77e-16, 0 unsafe), and Exp9992 capstone (G1-G4 all true, identity_issues=[]). Forensic audit isolated ONE single-line\
    \ operational defect in Exp9990 (sha256:ac6e669653b492c45a1380228d2ca358c5b5f3f62c6c234fca1abc2bd0454274): it passed all\
    \ 10 technical gates (0.0 drift, 100% native parity, 3.246x Amdahl ceiling, 100.0% coverage) and disqualified solely on\
    \ verifier_check (METHODOLOGY_MISSING warn: missing top-level random_seed). Keep disqualified Exp9990 strictly diagnostic-only.\n\
    Preserved V842 assets on disk:\n- Preserved V842 design: openspec/change-proposals/research-roadmap-v842-preserved-20261208.md\
    \ (sha256:7acbac10c9c027acea325c2e87233c62f69fd8cbdf69474ad22836b9664d00c7)\n- Preserved V842 queue: openspec/change-proposals/research-roadmap-v842-queue-preserved-20261208.yaml\
    \ (sha256:ea962f34421e610bd2e981ffcf2ef80df1ee744e9838f74a5c40d55e032ec70e)\n- V842 contract inputs: openspec/change-proposals/v842-contract-inputs.json\
    \ (sha256:b70846f2635812da292b4fea09889fa17af3e397ca967af3915e8ccacfd398e0)\n- V842 capstone inputs: openspec/change-proposals/v842-capstone-inputs.json\
    \ (sha256:5e5df4ae265b0c68441e7db85f4576fb1bc3ace6e81f4a1670f8c59e38c4d089)\n- V842 capstone: results/experiment_9992_v842_capstone.json\
    \ (sha256:d70889114f0405a3295c22150ec03f0b282a2094e8e5f96165010fa6e9f8f4b1)\n- V842 contract: results/experiment_9979_v842_contract.json\
    \ (sha256:64aa087e1e2b7bbce3e5d8a425e5d55e4f3bcf4fa96ab32e31c0d3a1a02906a3)\n- V842 Victris v43: results/experiment_9982_v842_victris_upocp_olcp_cpc_shars.json\
    \ (sha256:84bdca9432ca77f743f234f53cba561db42841a15ee0a0c28556072e17d34c95)\n- V842 ACL audit + 12-benchmark Mycelium\
    \ update: results/experiment_9989_v842_acl_decision_audit.json (sha256:e15552c5f529415d772467dfb5990a96b8971655d4733281ad10013d4d95eb37)\n\
    - V842 ACL Rust parity: results/experiment_9991_v842_acl_rust_parity.json (sha256:68bc90c6db77298f9f0978175ad1323887256f9fec5e7fb4030d0c2b52436387)\n\
    - V840 11-benchmark synthesis: results/experiment_9963_v840_eleven_benchmark_regime_synthesis.json (sha256:a4aa3797d6fa32e905db918ac2f3cb1bc8f5be6ffb610348944ab240030e88fc)\n\
    Fourteen passed upstream scientific assets to retain directly (plus V842 passed lineage Exp9979-Exp9989/Exp9991-Exp9992):\n\
    - Exp9981 L_pad=1024 GPU1 runtime: results/experiment_9981_v842_pad1024_runtime_determinism.json (sha256:dce10001e92f01918b52566cf24611fdc34be3d2856e06ed985c5b1f7cd1a4ff)\n\
    - Exp9774 L_pad=512 GPU1 runtime: results/experiment_9774_v826_pad512_runtime_determinism.json (sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7)\n\
    - Exp9987 V842 ACL heads: results/experiment_9987_v842_acl_prospective_energy.json (sha256:4f34c1c2d5b5c4301df05375116a396083ac6e3307ad2287fd9795128ef230f4)\n\
    - Exp9958 V840 MMLU-Pro heads: results/experiment_9958_v840_mmlupro_prospective_energy.json (sha256:5564f133af1104643b812570fc8d794255f317605d3e2d597dfe1dc0fb0a2c8c)\n\
    - Exp9933 V838 NLI-FEVER heads: results/experiment_9933_v838_nlifever_prospective_energy.json (sha256:336196c8f8a574c567e585dd8bea1f0bc56b9edf3cbd9ca13f05862e1007f62c)\n\
    - Exp9920 V837 Tool-Output heads: results/experiment_9920_v837_tool_prospective_energy.json (sha256:76a0c1af8605edb7c839d3e8c1c072b2d41873e206a3434928c1bb26da3ec7d9)\n\
    - Exp9907 V836 README heads: results/experiment_9907_v836_readme_prospective_energy.json (sha256:6c22ae7a85657b94843afb5c8e52b1e819340248b918dbfab84750e4317d12a6)\n\
    - Exp9894 V835 Summ heads: results/experiment_9894_v835_summ_prospective_energy.json (sha256:f76338b306abed9f4450b22324990574786a334d33fdfec4c8c11139a9fddf12)\n\
    - Exp9881 V834 GSM-Plus heads: results/experiment_9881_v834_gsmplus_prospective_energy.json (sha256:6d33b9de43366db801d585558a7cdd25b214f1ec7be43cc3e0ca84452d3e0e1c)\n\
    - Exp9868 V833 PRMBench heads: results/experiment_9868_v833_prmbench_prospective_energy.json (sha256:b2e4586b63b935718be789a441ed7093ce8c7200daf905af3a9eb1ff96063d75)\n\
    - Exp9838 V831 FEVER heads: results/experiment_9838_v831_fever_prospective_energy.json (sha256:65a9104290c62c9c3d0983afcd3ccdd9ee96889ed52325ed41db66339ee2e830)\n\
    - Exp9825 V830 QA heads: results/experiment_9825_v830_qa_prospective_energy.json (sha256:a0dbc712823fc547937a4f5e7b7722ae13c1520000a0bd2e27232dc0aecdcd2a)\n\
    - Exp9812 V829 Dialogue heads: results/experiment_9812_v829_dialogue_prospective_energy.json (sha256:78203e423bc103897e36db4a5fb3753d72a1c714702042a1357c57b1da33c711)\n\
    - Exp9799 V828 General heads: results/experiment_9799_v828_prospective_contrastive_energy.json (sha256:0070d4773bd0c21d769c082194e700b7fae1e43ad5389dc48829fd9f8f1f113d)\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v842_contract.py (READ-ONLY passed V842 reference)\n- python/carnot/reporting/v842_contract_evidence.py\
    \ (READ-ONLY)\n- scripts/experiments/experiment_9979_v842_contract.py (READ-ONLY)\n- tests/python/test_v842_contract_9979.py\
    \ (READ-ONLY)\n- openspec/change-proposals/v842-contract-inputs.json (READ-ONLY)\n\nTASK:\nQualify the 13-task V843 (2026.12.843)\
    \ contract in new V843-owned files only, isolating V780-V842 data-driven in openspec/change-proposals/v843-contract-inputs.json\
    \ without modifying historical_contract_inputs.py.\n1. Create ONLY new V843-owned files:\n   - openspec/capabilities/v843-contract-9993/spec.md\n\
    \   - openspec/change-proposals/v843-contract-inputs.json\n   - python/carnot/reporting/v843_contract.py\n   - python/carnot/reporting/v843_contract_evidence.py\n\
    \   - scripts/experiments/experiment_9993_v843_contract.py\n   - tests/python/test_v843_contract_9993.py\n2. Authenticate\
    \ exact byte-for-byte parity between openspec/change-proposals/research-roadmap-vNEXT.md embedded YAML and research-roadmap.yaml\
    \ (or preserved V843 copies on rollover), verify all 13 task IDs (exp9993-contract through exp10005-capstone) and structured\
    \ gated_on contracts, retain all 14 passed upstream scientific assets (Exp9981 L_pad=1024 runtime, Exp9774 L_pad=512 runtime,\
    \ plus all 12 passed transfer head authorities Exp9987 through Exp9799) and V842 passed lineage (Exp9979-Exp9989, Exp9991-Exp9992)\
    \ by SHA256, and keep disqualified Exp9990 strictly diagnostic-only.\n3. VALIDATION GATE POLICY (gate_policy = current_milestone_only_v1):\n\
    - Compute every *_ready_score strictly from checks of code created or changed in milestone 2026.12.843 plus every existing\
    \ test importing a changed module via AST import inspection. Never modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any older milestone file.\n- Run repository health tests ONLY AFTER all gating checks with a hard time limit (<=600s)\
    \ and record required field health_run (what ran, every failure, every timeout). A health_run result never alters a gate,\
    \ verdict, or score.\n- Wall-clock timings are reported measurements only (never pass/fail assertions, except the external\
    \ Victris 1000 ms reply budget).\n- Unified verifier_check predicate (required on every task, unit-tested across all 4\
    \ severity branches: clean -1, info-only 0, warning 1, critical 2): pass iff not timed_out and loaded and max_severity\
    \ <= 0 and warning_count == 0 and critical_count == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n\
    - Mandatory methodology provenance (Step 6 fix for V842 Exp9990): emit explicit top-level integer random_seed and reproducibility_checksum\
    \ ('sha256:...') on EVERY artifact and explicitly assert isinstance(payload['random_seed'], int) and payload['reproducibility_checksum'].startswith('sha256:')\
    \ in owned unit tests.\n- Strict mypy direct-import rule: import every helper directly from its defining module. Run mypy\
    \ --config-file=/dev/null --strict --follow-imports=silent --ignore-missing-imports cleanly with exit code 0.\n- Explicitly\
    \ assert milestone == '2026.12.843', exact task_id, and exact experiment_id in owned unit tests.\n- Emit fine-grained\
    \ runner-entry append-only monotonic phase_timings_s (launch, input_load, compute, owned_gates, cold_replay, artifact_gates,\
    \ health_run, publication), explicit task_timestamps (started_at_utc, ended_at_utc, wall_time_s), and task_clock_reference.\n\
    - Emit target_model provenance, gate_policy = 'current_milestone_only_v1', verdict_class (closed enum: positive | circular_positive\
    \ | null | blocked | disqualified | partial — never use partial for external upstream blocks), honest_verdict, gate_check_summary,\
    \ rows, per_unit_rows, runner_identity, and phase_timing_basis.\n\nCONCRETE STEPS:\n1. Initialize fine-grained monotonic\
    \ runner-entry phase clocks (launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication)\
    \ and emit a flushed startup progress line.\n2. Read the V842 contract reference files and write openspec/capabilities/v843-contract-9993/spec.md\
    \ and openspec/change-proposals/v843-contract-inputs.json.\n3. Implement python/carnot/reporting/v843_contract.py, v843_contract_evidence.py,\
    \ and scripts/experiments/experiment_9993_v843_contract.py in <=200-line chunks using direct imports, explicit random_seed=9993\
    \ + reproducibility_checksum, and unified verifier_check. Print flushed progress lines after each chunk.\n4. Write tests/python/test_v843_contract_9993.py\
    \ reaching 100.0 percent owned statement coverage (asserting milestone=='2026.12.843', exact task_id, exact experiment_id,\
    \ integer random_seed, sha256 reproducibility_checksum, all 4 verifier_check branches, rollover-safe preserved roadmap\
    \ authentication, and tamper rejection).\n5. Run owned pytest + coverage, ruff, format, strict mypy, spec coverage, cold\
    \ replay, adversarial_verify.py, row lint, then bounded health_run (<=600s). Print flushed progress lines before and after\
    \ every check.\n- Emit a flushed progress line (print(..., flush=True)) at every phase boundary, before and after every\
    \ minute-scale call (model load, GPU forward pass, benchmark, pytest, mypy, cargo, adversarial_verify), and inside every\
    \ long loop at least once every 60 seconds so no silence gap reaches 600 seconds.\n- Write any file longer than 200 lines\
    \ in chunks of at most 200 lines across multiple tool calls, with a short progress message between calls.\n- Stop measurement\
    \ by 3300 seconds elapsed so 1200 seconds remain for verification and 300 seconds remain for publication inside the 4800-second\
    \ hard cap.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (9993), task_id ('exp9993-contract'), milestone ('2026.12.843'),\
    \ gate_policy ('current_milestone_only_v1'), random_seed (9993), reproducibility_checksum, verdict_class, honest_verdict,\
    \ health_run, target_model, MODEL_SPECS ([]), inference_substrate_class ('no_model_load'), verifier_is_oracle (false),\
    \ runner_identity, phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference, contract_ready_score, source_ready_score,\
    \ static_methods_ready_score, online_methods_ready_score, replay_authority_ready_score, v842_pad1024_runtime_retained_score,\
    \ v826_runtime_retained_score, v842_acl_heads_retained_score, v840_mmlupro_heads_retained_score, v838_nlifever_heads_retained_score,\
    \ v837_tool_heads_retained_score, v836_readme_heads_retained_score, v835_summ_heads_retained_score, v834_gsmplus_heads_retained_score,\
    \ v833_prmbench_heads_retained_score, v831_fever_heads_retained_score, v830_qa_heads_retained_score, v829_dialogue_heads_retained_score,\
    \ v828_general_heads_retained_score, v842_lineage_retained_score, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\
    \nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9993_v843_contract.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9994-wiki-cohort-authority
  title: 'Exp9994: Seal 900 completely unexposed unique-context span-labeled encyclopedic long-context contradiction items
    from cached lettucedetect-wikipedia (arXiv:2607.00895, <=1024 Qwen3.8-27B tokens, 90.65% >512 tokens, 100% official test-00000
    holdout TEST300 from 353 eligible official test rows + strictly disjoint train-00001/00002 TRAIN360/CAL240, 0 shingle
    overlap vs V823-V842, sealed TEST300 vault)'
  phase: 1
  track: evaluation
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.843
  deliverable: results/experiment_9994_v843_wiki_cohort_authority.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9993-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9966-acl-cohort-authority
    verdict: blocked_v841_acl_source_eligibility_mismatch
    addressed_by: In V841, Exp9966 (results/experiment_9966_v841_acl_cohort_authority.json, sha256:cfa800620672298f4abae8b258a10d004c9e3d9804d6add84412784f9b6485e8)
      passed ALL 10 technical gates (owned_tests, ast_importer_check, ruff, format, strict mypy, spec_coverage, 100.0 percent
      owned coverage across 376/376 statements, outside_checkout_cold_replay exit 0, adversarial_verify, strict_rows) and
      materialized zero public roster or vault (zero exposure). It blocked solely because acl_cohort_authority_9966.py:295
      enforced brittle exact equality len(official) != 78 (from a quick planning pre-estimate) when the exact frozen Qwen3.8-27B
      tokenizer + corpus-bounded 12-word shingle filter measured 79 eligible official test-00000 rows (1 MORE clean row) and
      903 total eligible unique-context rows (448 faith, 455 hallu, excluded_shingle_overlap_count=1). Exp9980 keeps the exact
      same eligibility filter (zero label-driven reselection), replaces exact equality ==78 with the Range-Checked All-Eligible-Official-Holdout
      Rule (75 <= len(official) <= 150 plus algebraic class-pool feasibility for 840 balanced TRAIN300/CAL240/TEST300 items,
      admitting all 79 measured eligible official test rows + 221 disjoint train rows into balanced TEST300 with fresh seed=9980),
      and adds owned unit tests covering boundary official counts (78, 79, 80 pass; <75 or infeasible class balance fail closed).
    retire_if_same_verdict: true
  - experiment_id: exp9849-prmbench-cohort-authority
    verdict: complete_disqualified_v832_prmbench_cohort_authority
    addressed_by: 'In V832, Exp9849 (results/experiment_9849_v832_prmbench_cohort_authority.json, sha256:e5331edc054717237c2635b89f7470b3edf78afb1128f9681a532ad1b930ba7f)
      passed every code, test, 100 percent coverage, lint, mypy, spec, verifier, row-lint, and outside_checkout_cold_replay
      (returncode=0) gate. It failed solely on cohort_admission (eligible_candidate_count=88 < 600) because prmbench_cohort_authority_9849.py
      applied exposure_policy=''prior public roster included regardless of verdict'', which swept in Exp9843''s un-evaluated,
      label-unopened, zero-forward public_roster.json (sha256:4eb1c021f0a0d7f5ac94392a8a6955d48d57c31646123aa7ef69cdab71e6d546)
      and rejected 610 of PRMBench_Preview''s 693 eligible questions. Exp9862 implements the Authenticated Evaluated-Exposure
      Rule: every actually-evaluated prior cohort (Exp9738, Exp9750, Exp9763, Exp9794, Exp9804, Exp9817, Exp9830) stays strictly
      in the exposure set, while Exp9843''s un-evaluated roster is excluded ONLY after cryptographically authenticating Exp9843
      (ready=0, evaluator_labels_unopened=true), Exp9844-Exp9846 (blocked_gate_check_failed, duration_s=0.0), Exp9849 (item_count=0,
      evaluator_labels_unopened=true), and Exp9851-Exp9853 (blocked_gate_check_failed, duration_s=0.0), proving zero PRMBench
      items were ever forwarded or had labels opened.'
    retire_if_same_verdict: true
  - experiment_id: exp9843-prmbench-cohort-authority
    verdict: complete_disqualified_v831_prmbench_cohort_authority
    addressed_by: In V831, Exp9843 (results/experiment_9843_v831_prmbench_cohort_authority.json, sha256:1aef6594dd6bdd4f43b126e75c40136c831429683f472fc1d19d1b71680462b6)
      passed 9 of 10 gates (including 100 percent coverage, 1.20s bounded exposure scan, 693 eligible -> 600 sealed unique-question
      items across 8 error categories, max_total_tokens=512, zero overlap, vault unopened). It failed solely on outside_checkout_cold_replay
      (returncode=1, 0.216s, empty stdout) during its 15:34 run before an on-disk fix at 15:35 passed cold replay (returncode=0)
      without republishing. Exp9849 writes fresh V832-owned PRMBench authority modules with self-contained sys.path/cwd isolation
      for outside-checkout cold replay, verifies cold replay passes inside the published invocation before publishing, records
      diagnostic cross-check against Exp9843's public roster without inheriting Exp9843's disqualified verdict, and preregisters
      OOF-Quantile FST-CP (2609.37493 / CARE 2606.08969) plus e-closure recertification (2610.35821) to close V831 Exp9838's
      stopped_at=0.01 empty-set cliff.
    retire_if_same_verdict: true
  - experiment_id: exp9794-halueval-dialogue-cohort-authority
    verdict: complete_null_v827_halueval_dialogue_cohort_authority
    addressed_by: In V827, Exp9794 (sha256:49d35325b76ea28e04c7ef6e95db762dee960485fc48cb1078523dfe6ebe6925) verified 7,332
      eligible candidates and sealed 900 unexposed HaluEval/dialogue items (max_total_tokens=270 <= 512, zero ID/shingle overlap,
      roles_sealed_before_label_access=true, 100.0 percent coverage), failing dialogue_cohort_authority_ready_score=0 solely
      on adversarial_verify WARN METHODOLOGY_MISSING because target_model was omitted. Exp9804 explicitly binds target_model
      tokenizer-metadata provenance (matching the 2026-12-04 repair) and checks adversarial_verify via verifier_check (max_severity==0).
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nV842 (2026.12.842) completed all 14 tasks cleanly in 206.1 min (results/operational_retro_2026_12_842.json,\
    \ sha256:537cc916bef0ba021fa82aad04b2dcbe6833a4a34e1e8ad9581d67430829937a): 13 of 14 tasks passed under gate_policy =\
    \ current_milestone_only_v1, including Carnot's first qualified L_pad=1024 deterministic GPU1 runtime (Exp9981, sha256:dce10001e92f01918b52566cf24611fdc34be3d2856e06ed985c5b1f7cd1a4ff,\
    \ 0/200 canary glitches, 0.0 parity/isolation, pooled CPU r=0.9954..0.9992, oom_count=0), Exp9980 lettucedetect-acl cohort\
    \ authority (840 items), Exp9982 Victris v43 (max_tick_ms=0.5743), Exp9983-Exp9986 ACL shards & admission, Exp9987 22-head\
    \ seal (sha256:4f34c1c2d5b5c4301df05375116a396083ac6e3307ad2287fd9795128ef230f4), Exp9988 shifted self-learning, Exp9989\
    \ sealed TEST300 audit + 12-benchmark Mycelium k=3 update (touckan_energy sole alpha=0.10 Pure-CAL240 FST-CP certifier\
    \ at 61/300 & 3.28% error; cgm_semantic_energy beat cgm_prob_control by +5.74pp AUROC CI95 [+0.0110, +0.1027]; token_contrastive_energy\
    \ beat token_prob_entropy by +8.60pp pooled token AUROC; primary localized_contrastive_energy lost -4.51pp honest null;\
    \ CiteGuard Span-FDR hit 0/4,410 discoveries from discrete CAL240 p-value floor), Exp9991 zero-unsafe pure-Rust parity\
    \ (7.77e-16, 0 unsafe), and Exp9992 capstone (G1-G4 all true, identity_issues=[]). Forensic audit isolated ONE single-line\
    \ operational defect in Exp9990 (sha256:ac6e669653b492c45a1380228d2ca358c5b5f3f62c6c234fca1abc2bd0454274): it passed all\
    \ 10 technical gates (0.0 drift, 100% native parity, 3.246x Amdahl ceiling, 100.0% coverage) and disqualified solely on\
    \ verifier_check (METHODOLOGY_MISSING warn: missing top-level random_seed). Keep disqualified Exp9990 strictly diagnostic-only.\n\
    Direct frozen Qwen3.8-27B vocab_only=True tokenizer audit on cached lettucedetect-wikipedia (arXiv:2607.00895, CC-BY-4.0,\
    \ zero cheap executable oracle, verifier_is_oracle=false) verified:\n- Cache dir: ~/.cache/carnot/lettucedetect-code-hallucination/866a7c5392c3cf87e4fbc2b3808815d524f54331/data/\n\
    \  - test-00000-of-00001.parquet (sha256:b0c28111ce1dfe21a3d8082438b561c7001cd8e5406cf5c1c3b48aa156524572): 353 eligible\
    \ unique-context <=1024-token official test rows (174 faithful, 179 hallucinated, 0 12-word shingle overlap vs all 42\
    \ prior V823-V842 rosters; 90.65% strictly >512 tokens; med_tot_tok=816; med_ans_chars=177; answer_len_auroc=0.5361; ctx_len_auroc=0.4711;\
    \ median_hallu_span_fraction=0.1958; 178 contradiction + 1 fabricated_reference).\n  - train-00001-of-00003.parquet (sha256:9daa028fb0e9a4420881ba927f994b22e0baf9bbf7e95146ba7318ba967d50cc)\
    \ + train-00002-of-00003.parquet (sha256:1a88072ec680fad260d1e2e9e72ab0f82d29b1bd7613a79e2943190cb6036b7d): 5,501 eligible\
    \ disjoint unique-context train rows (2,808 faithful, 2,693 hallucinated; 11 overlap excluded out of 22,577 raw rows).\n\
    Unlike ACL (which had 79 official test rows), lettucedetect-wikipedia provides >=150 faithful and >=150 hallucinated official\
    \ test rows, enabling a **100% official test-00000 TEST300 holdout** with zero train mixing!\n\nEXISTING CODE TO READ\
    \ FIRST:\n- python/carnot/reporting/acl_cohort_authority_9980.py (READ-ONLY passed V842 reference)\n- python/carnot/reporting/acl_cohort_authority_9966.py\
    \ (READ-ONLY helper reference)\n- scripts/experiments/experiment_9980_v842_acl_cohort_authority.py (READ-ONLY)\n- tests/python/test_v842_acl_cohort_authority_9980.py\
    \ (READ-ONLY)\n\nTASK:\nSeal 900 strictly unexposed unique-context span-labeled lettucedetect-wikipedia items (<=1024\
    \ Qwen3.8-27B tokens) with 100% official test-00000 TEST300 and strictly disjoint train-00001/00002 TRAIN360/CAL240.\n\
    1. Create ONLY new V843-owned files:\n   - openspec/capabilities/v843-wiki-cohort-authority-9994/spec.md\n   - python/carnot/reporting/wiki_cohort_authority_9994.py\n\
    \   - scripts/experiments/experiment_9994_v843_wiki_cohort_authority.py\n   - tests/python/test_v843_wiki_cohort_authority_9994.py\n\
    2. Enforce exact eligibility & range checks (NO brittle exact-count equality checks):\n   - Filter dataset == 'lettucedetect-wikipedia',\
    \ non-empty context/question/answer, unique context SHA256 across all three parquets (test-00000 prioritized over train),\
    \ exact dual-pass Qwen3.8-27B token budget <=1024 with identical answer token slice on cond and uncond prompts.\n   -\
    \ Run corpus-bounded 12-word shingle exclusion against ALL retained V823-V842 public_roster.json files (authorities 9738\
    \ through 9980 inclusive). Do NOT scan arbitrary results/ JSONs.\n   - Require official_test_faith >= 150 and official_test_hallu\
    \ >= 150 (range-checked algebraic feasibility, NEVER exact == 353) and train_faith >= 300 and train_hallu >= 300.\n  \
    \ - Deterministic hash-sorted selection with seed=9994: draw TEST300 (150 faith + 150 hallu = 300) EXCLUSIVELY from official\
    \ test-00000; draw TRAIN360 (180 faith + 180 hallu = 360) and CAL240 (120 faith + 120 hallu = 240) from strictly context-disjoint\
    \ train-00001 + train-00002.\n   - Write public_roster.json (ZERO labels, ZERO spans, ZERO category/subcategory leakage)\
    \ and sealed private evaluator vault (labels, exact character spans, category/subcategory) with SHA256 hashes and pre-registered\
    \ protocol (Smoothed Conformal Testing 2611.27315 + Pure-CAL240 FST-CP/CiteGuard/HG-CRC/DS-CP/CSA/CLIFT/e-Closure + 13-benchmark\
    \ Mycelium meta-update).\n   - Keep unit tests fast (<60s) via synthetic fixtures for boundary tests (testing official\
    \ counts 150/174/200 passing and <150 failing closed) without re-scanning all 22k train rows inside pytest.\n3. VALIDATION\
    \ GATE POLICY (gate_policy = current_milestone_only_v1):\n- Compute every *_ready_score strictly from checks of code created\
    \ or changed in milestone 2026.12.843 plus every existing test importing a changed module via AST import inspection. Never\
    \ modify python/carnot/reporting/historical_contract_inputs.py or any older milestone file.\n- Run repository health tests\
    \ ONLY AFTER all gating checks with a hard time limit (<=600s) and record required field health_run (what ran, every failure,\
    \ every timeout). A health_run result never alters a gate, verdict, or score.\n- Wall-clock timings are reported measurements\
    \ only (never pass/fail assertions, except the external Victris 1000 ms reply budget).\n- Unified verifier_check predicate\
    \ (required on every task, unit-tested across all 4 severity branches: clean -1, info-only 0, warning 1, critical 2):\
    \ pass iff not timed_out and loaded and max_severity <= 0 and warning_count == 0 and critical_count == 0 and all flags\
    \ have severity == 'info' and exit_code in (0, 1).\n- Mandatory methodology provenance (Step 6 fix for V842 Exp9990):\
    \ emit explicit top-level integer random_seed and reproducibility_checksum ('sha256:...') on EVERY artifact and explicitly\
    \ assert isinstance(payload['random_seed'], int) and payload['reproducibility_checksum'].startswith('sha256:') in owned\
    \ unit tests.\n- Strict mypy direct-import rule: import every helper directly from its defining module. Run mypy --config-file=/dev/null\
    \ --strict --follow-imports=silent --ignore-missing-imports cleanly with exit code 0.\n- Explicitly assert milestone ==\
    \ '2026.12.843', exact task_id, and exact experiment_id in owned unit tests.\n- Emit fine-grained runner-entry append-only\
    \ monotonic phase_timings_s (launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication),\
    \ explicit task_timestamps (started_at_utc, ended_at_utc, wall_time_s), and task_clock_reference.\n- Emit target_model\
    \ provenance, gate_policy = 'current_milestone_only_v1', verdict_class (closed enum: positive | circular_positive | null\
    \ | blocked | disqualified | partial — never use partial for external upstream blocks), honest_verdict, gate_check_summary,\
    \ rows, per_unit_rows, runner_identity, and phase_timing_basis.\n\nCONCRETE STEPS:\n1. Initialize fine-grained monotonic\
    \ runner-entry phase clocks and emit a flushed startup progress line.\n2. Read the V842 cohort authority reference files\
    \ and write openspec/capabilities/v843-wiki-cohort-authority-9994/spec.md.\n3. Implement python/carnot/reporting/wiki_cohort_authority_9994.py\
    \ and scripts/experiments/experiment_9994_v843_wiki_cohort_authority.py in <=200-line chunks using direct imports, explicit\
    \ random_seed=9994 + reproducibility_checksum, and unified verifier_check. Print flushed progress lines every 2,000 rows\
    \ during tokenization.\n4. Write tests/python/test_v843_wiki_cohort_authority_9994.py reaching 100.0 percent owned statement\
    \ coverage (asserting milestone=='2026.12.843', exact task_id, exact experiment_id, integer random_seed, sha256 reproducibility_checksum,\
    \ all 4 verifier_check branches, official-only TEST300 purity, boundary feasibility pass/fail, zero public label leakage,\
    \ and tamper rejection).\n5. Run owned pytest + coverage, ruff, format, strict mypy, spec coverage, outside-checkout cold\
    \ replay, adversarial_verify.py, row lint, then bounded health_run (<=600s). Print flushed progress lines before and after\
    \ every check.\n- Emit a flushed progress line (print(..., flush=True)) at every phase boundary, before and after every\
    \ minute-scale call (model load, GPU forward pass, benchmark, pytest, mypy, cargo, adversarial_verify), and inside every\
    \ long loop at least once every 60 seconds so no silence gap reaches 600 seconds.\n- Write any file longer than 200 lines\
    \ in chunks of at most 200 lines across multiple tool calls, with a short progress message between calls.\n- Stop measurement\
    \ by 3300 seconds elapsed so 1200 seconds remain for verification and 300 seconds remain for publication inside the 4800-second\
    \ hard cap.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (9994), task_id ('exp9994-wiki-cohort-authority'), milestone ('2026.12.843'),\
    \ gate_policy ('current_milestone_only_v1'), random_seed (9994), reproducibility_checksum, verdict_class, honest_verdict,\
    \ health_run, target_model, MODEL_SPECS ([]), inference_substrate_class ('no_model_load'), verifier_is_oracle (false),\
    \ runner_identity, phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference, wiki_cohort_authority_ready_score,\
    \ cohort_size (900), unique_context_count (900), split_counts, class_counts, split_class_counts, eligible_candidate_count,\
    \ official_test_eligible_count, official_test_in_test300_count (300), train_in_test300_count (0), max_total_tokens, gt512_fraction,\
    \ answer_len_auroc, ctx_len_auroc, median_hallu_span_fraction, overlap_excluded_count, public_roster_reference, evaluator_vault_reference,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python\
    \ -u scripts/experiments/experiment_9994_v843_wiki_cohort_authority.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9995-victris-pace-caci-cpv-smooth
  title: 'Exp9995: Advance Victris FR-11 continuous self-learning to v44_exp9995 with PACE Proactive Adaptive Conformal Inference
    (Liu & Wu, NeurIPS 2026 Workshop), Cost-Aware ACI (arXiv:2605.24463), Certified Process Verification Trajectory Risk Control
    (OpenReview Sep 2026), Smoothed Conformal Testing (arXiv:2611.27315), and 44-generation Conformal Elo (external 1000 ms
    reply budget only)'
  phase: 1
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.843
  deliverable: results/experiment_9995_v843_victris_pace_caci_cpv_smooth.json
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
  prompt: "CONTEXT:\nIn V842, Exp9982 (results/experiment_9982_v842_victris_upocp_olcp_cpc_shars.json, sha256:84bdca9432ca77f743f234f53cba561db42841a15ee0a0c28556072e17d34c95)\
    \ passed cleanly offline (victris_v43_ready_score=1, verdict_class=null, max_tick_ms=0.5743, external_1000ms_budget_passed=true,\
    \ heldout_matches_played=0).\nV843 advances Victris continuous self-learning (FR-11) to generation 44 (v44_exp9995) incorporating\
    \ four verified late-2026 literature controllers from research-references.md:\n1. PACE (Beyond Reactivity: Proactive Adaptive\
    \ Conformal Inference for Online LLM Factuality, Liu & Wu, OpenReview / NeurIPS 2026 Workshop): computes input-side relative\
    \ Mahalanobis shift score to proactively modulate online conformal step size before error lag accumulates.\n2. Cost-Aware\
    \ ACI (arXiv:2605.24463, May 2026): incorporates asymmetric violation-severity weights directly into runtime conformal\
    \ risk updates.\n3. Certified Process Verification (OpenReview Sep 2026): bridges step-level decisions to trajectory-level\
    \ risk via Learn-then-Test trajectory CRC.\n4. Smoothed Conformal Testing (arXiv:2611.27315, Deng & Fu, Nov 2026): deterministic\
    \ tie-block smoothed conformal p-values for small calibration buffers.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/victris_upocp_olcp_cpc_shars_9982.py\
    \ (or exact Exp9982 module referenced in results/experiment_9982_v842_victris_upocp_olcp_cpc_shars.json code_references\
    \ — READ-ONLY)\n- scripts/experiments/experiment_9982_v842_victris_upocp_olcp_cpc_shars.py (READ-ONLY)\n- tests/python/test_v842_victris_upocp_olcp_cpc_shars_9982.py\
    \ (READ-ONLY)\n\nTASK:\nImplement Victris generation 44 (v44_exp9995) in new V843-owned files only.\n1. Create ONLY new\
    \ V843-owned files:\n   - openspec/capabilities/v843-victris-pace-caci-cpv-smooth-9995/spec.md\n   - python/carnot/reporting/victris_pace_caci_cpv_smooth_9995.py\n\
    \   - scripts/experiments/experiment_9995_v843_victris_pace_caci_cpv_smooth.py\n   - tests/python/test_v843_victris_pace_caci_cpv_smooth_9995.py\n\
    2. Authenticate Exp9982 (sha256:84bdca9432ca77f743f234f53cba561db42841a15ee0a0c28556072e17d34c95) read-only, extend the\
    \ 43-generation Conformal Elo trace to 44 generations, and implement deterministic PACE, Cost-Aware ACI, Certified Process\
    \ Verification trajectory CRC, and Smoothed Conformal Testing controllers under the external 1000 ms reply budget gate\
    \ only (no internal synthetic tick assertions below 1000 ms).\n3. If arena-sim wheel is absent locally, emit honest offline\
    \ verdict_class='null', heldout_matches_played=0, arena_strength_established=false, victris_v44_ready_score=1 (when all\
    \ owned technical gates pass). Never claim arena strength without real heldout matches.\n4. VALIDATION GATE POLICY (gate_policy\
    \ = current_milestone_only_v1):\n- Compute every *_ready_score strictly from checks of code created or changed in milestone\
    \ 2026.12.843 plus every existing test importing a changed module via AST import inspection. Never modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any older milestone file.\n- Run repository health tests ONLY AFTER all gating checks with a hard time limit (<=600s)\
    \ and record required field health_run (what ran, every failure, every timeout). A health_run result never alters a gate,\
    \ verdict, or score.\n- Wall-clock timings are reported measurements only (never pass/fail assertions, except the external\
    \ Victris 1000 ms reply budget).\n- Unified verifier_check predicate (required on every task, unit-tested across all 4\
    \ severity branches: clean -1, info-only 0, warning 1, critical 2): pass iff not timed_out and loaded and max_severity\
    \ <= 0 and warning_count == 0 and critical_count == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n\
    - Mandatory methodology provenance (Step 6 fix for V842 Exp9990): emit explicit top-level integer random_seed and reproducibility_checksum\
    \ ('sha256:...') on EVERY artifact and explicitly assert isinstance(payload['random_seed'], int) and payload['reproducibility_checksum'].startswith('sha256:')\
    \ in owned unit tests.\n- Strict mypy direct-import rule: import every helper directly from its defining module. Run mypy\
    \ --config-file=/dev/null --strict --follow-imports=silent --ignore-missing-imports cleanly with exit code 0.\n- Explicitly\
    \ assert milestone == '2026.12.843', exact task_id, and exact experiment_id in owned unit tests.\n- Emit fine-grained\
    \ runner-entry append-only monotonic phase_timings_s (launch, input_load, compute, owned_gates, cold_replay, artifact_gates,\
    \ health_run, publication), explicit task_timestamps (started_at_utc, ended_at_utc, wall_time_s), and task_clock_reference.\n\
    - Emit target_model provenance, gate_policy = 'current_milestone_only_v1', verdict_class (closed enum: positive | circular_positive\
    \ | null | blocked | disqualified | partial — never use partial for external upstream blocks), honest_verdict, gate_check_summary,\
    \ rows, per_unit_rows, runner_identity, and phase_timing_basis.\n\nCONCRETE STEPS:\n1. Initialize fine-grained monotonic\
    \ runner-entry phase clocks and emit a flushed startup progress line.\n2. Read the V842 Exp9982 reference files and write\
    \ openspec/capabilities/v843-victris-pace-caci-cpv-smooth-9995/spec.md.\n3. Implement python/carnot/reporting/victris_pace_caci_cpv_smooth_9995.py\
    \ and scripts/experiments/experiment_9995_v843_victris_pace_caci_cpv_smooth.py in <=200-line chunks using direct imports,\
    \ explicit random_seed=9995 + reproducibility_checksum, and unified verifier_check. Print flushed progress lines after\
    \ each chunk.\n4. Write tests/python/test_v843_victris_pace_caci_cpv_smooth_9995.py reaching 100.0 percent owned statement\
    \ coverage (asserting milestone=='2026.12.843', exact task_id, exact experiment_id, integer random_seed, sha256 reproducibility_checksum,\
    \ all 4 verifier_check branches, PACE/Cost-Aware-ACI/CPV/Smoothed-CT mathematical properties, 44-generation Conformal\
    \ Elo, and external 1000 ms budget).\n5. Run owned pytest + coverage, ruff, format, strict mypy, spec coverage, cold replay,\
    \ adversarial_verify.py, row lint, then bounded health_run (<=600s). Print flushed progress lines before and after every\
    \ check.\n- Emit a flushed progress line (print(..., flush=True)) at every phase boundary, before and after every minute-scale\
    \ call (model load, GPU forward pass, benchmark, pytest, mypy, cargo, adversarial_verify), and inside every long loop\
    \ at least once every 60 seconds so no silence gap reaches 600 seconds.\n- Write any file longer than 200 lines in chunks\
    \ of at most 200 lines across multiple tool calls, with a short progress message between calls.\n- Stop measurement by\
    \ 3300 seconds elapsed so 1200 seconds remain for verification and 300 seconds remain for publication inside the 4800-second\
    \ hard cap.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (9995), task_id ('exp9995-victris-pace-caci-cpv-smooth'), milestone\
    \ ('2026.12.843'), gate_policy ('current_milestone_only_v1'), random_seed (9995), reproducibility_checksum, verdict_class\
    \ ('null'), honest_verdict, health_run, target_model, MODEL_SPECS ([]), inference_substrate_class ('no_model_load'), verifier_is_oracle\
    \ (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference, victris_v44_ready_score,\
    \ generation_count (44), max_tick_ms, external_reply_budget_ms (1000.0), external_1000ms_budget_passed, heldout_matches_played,\
    \ arena_strength_established, pace_controller_summary, cost_aware_aci_summary, cpv_trajectory_summary, smoothed_ct_summary,\
    \ conformal_elo_summary, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9995_v843_victris_pace_caci_cpv_smooth.py --date\
    \ {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9996-wiki-logits-a
  title: 'Exp9996: Collect deterministic dual-pass L_pad=1024 frozen Qwen3.8-27B logits & per-answer-token UTF-8 byte-offset
    contrastive energy, Semantic Energy (2508.14496), Spilled Energy (2602.18671), CGM, Yamada-Arase (2608.15804), GURI margin,
    and entropy traces for lettucedetect-wikipedia Shard A (0:300, 300 items = 600 live GPU1 forwards, 30 raw .npy pairs,
    0.0 spot-check, verified atomic resume checkpoint per V842 retro, task-linked GPU telemetry)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 28
  per_unit_rows: true
  milestone: 2026.12.843
  deliverable: results/experiment_9996_v843_wiki_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9993-contract
    artifact_field: v842_pad1024_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9994-wiki-cohort-authority
    artifact_field: wiki_cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\nExp9993 retains Carnot's qualified L_pad=1024 deterministic GPU1 runtime (Exp9981, results/experiment_9981_v842_pad1024_runtime_determinism.json,\
    \ sha256:dce10001e92f01918b52566cf24611fdc34be3d2856e06ed985c5b1f7cd1a4ff, gpu1_fa_fp32_nographs_nb1024, 0/200 canary\
    \ glitches, 0.0 parity/isolation). Exp9994 seals 900 unexposed lettucedetect-wikipedia items (<=1024 tokens, 100% official\
    \ test-00000 TEST300, strictly unopened labels/spans).\nPer V842 operational retro (results/operational_retro_2026_12_842.json),\
    \ collection shards must emit fine-grained runner-entry monotonic phase spans, task-linked gpu_telemetry, concurrent_model_count=1,\
    \ runner_selection='single_gpu_leased_gpu1', and verified atomic per-item checkpoint resume (0.0 resume diff).\n\nEXISTING\
    \ CODE TO READ FIRST:\n- python/carnot/reporting/acl_logits_a_9983.py (or exact Exp9983 module in results/experiment_9983_v842_acl_logits_a.json\
    \ code_references — READ-ONLY passed V842 reference)\n- scripts/experiments/experiment_9983_v842_acl_logits_a.py (READ-ONLY)\n\
    - tests/python/test_v842_acl_logits_a_9983.py (READ-ONLY)\n\nTASK:\nCollect deterministic dual-pass L_pad=1024 frozen\
    \ Qwen3.8-27B logits and per-answer-token UTF-8 byte-offset traces for lettucedetect-wikipedia Shard A (items 0:300, 300\
    \ items = 600 live GPU1 forwards, generated_tokens=0) without opening any label or span vault.\n1. Create ONLY new V843-owned\
    \ files:\n   - openspec/capabilities/v843-wiki-logits-a-9996/spec.md\n   - python/carnot/reporting/wiki_logits_a_9996.py\n\
    \   - scripts/experiments/experiment_9996_v843_wiki_logits_a.py\n   - tests/python/test_v843_wiki_logits_a_9996.py\n2.\
    \ Authenticate Exp9981 runtime config and Exp9994 public_roster.json by SHA256. Never read Exp9994 evaluator_vault_reference\
    \ (label_access_count=0).\n3. Under exclusive GPU1 GpuLease (CUDA_VISIBLE_DEVICES=1, concurrent_model_count=1, runner_selection='single_gpu_leased_gpu1'),\
    \ execute dual-pass teacher-forced L_pad=1024 forwards (cond and uncond, generated_tokens=0) across Shard A items [0:300]:\n\
    \   - Archive 30 deterministic raw dual-pass .npy logit pairs (every 10th item) with SHA256 references.\n   - Verify 0.0\
    \ spot-check max_abs_logit_error against a fresh re-forward on a deterministic subset.\n   - Emit per-answer-token UTF-8\
    \ byte-offset traces (contrastive energy delta_E_tok_t, Boltzmann free energy F_cond/F_uncond [2508.14496], Spilled Energy\
    \ [2602.18671], CGM grounding margin, Yamada-Arase predictability [2608.15804], GURI top1-top2 logit margin, token NLL,\
    \ token entropy) with ZERO extra GPU passes.\n   - Persist atomic per-item JSONL checkpoints and verify deterministic\
    \ resume equivalence (0.0 diff on resume test in owned unit tests + recorded resume telemetry).\n   - Capture explicit\
    \ task-linked nvidia-smi gpu_telemetry before load, after load, mid-shard, and after shard (gpu_monitor_available=true\
    \ when nvidia-smi responds).\n4. VALIDATION GATE POLICY (gate_policy = current_milestone_only_v1):\n- Compute every *_ready_score\
    \ strictly from checks of code created or changed in milestone 2026.12.843 plus every existing test importing a changed\
    \ module via AST import inspection. Never modify python/carnot/reporting/historical_contract_inputs.py or any older milestone\
    \ file.\n- Run repository health tests ONLY AFTER all gating checks with a hard time limit (<=600s) and record required\
    \ field health_run (what ran, every failure, every timeout). A health_run result never alters a gate, verdict, or score.\n\
    - Wall-clock timings are reported measurements only (never pass/fail assertions, except the external Victris 1000 ms reply\
    \ budget).\n- Unified verifier_check predicate (required on every task, unit-tested across all 4 severity branches: clean\
    \ -1, info-only 0, warning 1, critical 2): pass iff not timed_out and loaded and max_severity <= 0 and warning_count ==\
    \ 0 and critical_count == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n- Mandatory methodology provenance\
    \ (Step 6 fix for V842 Exp9990): emit explicit top-level integer random_seed and reproducibility_checksum ('sha256:...')\
    \ on EVERY artifact and explicitly assert isinstance(payload['random_seed'], int) and payload['reproducibility_checksum'].startswith('sha256:')\
    \ in owned unit tests.\n- Strict mypy direct-import rule: import every helper directly from its defining module. Run mypy\
    \ --config-file=/dev/null --strict --follow-imports=silent --ignore-missing-imports cleanly with exit code 0.\n- Explicitly\
    \ assert milestone == '2026.12.843', exact task_id, and exact experiment_id in owned unit tests.\n- Emit fine-grained\
    \ runner-entry append-only monotonic phase_timings_s (launch, input_load, compute, owned_gates, cold_replay, artifact_gates,\
    \ health_run, publication), explicit task_timestamps (started_at_utc, ended_at_utc, wall_time_s), and task_clock_reference.\n\
    - Emit target_model provenance, gate_policy = 'current_milestone_only_v1', verdict_class (closed enum: positive | circular_positive\
    \ | null | blocked | disqualified | partial — never use partial for external upstream blocks), honest_verdict, gate_check_summary,\
    \ rows, per_unit_rows, runner_identity, and phase_timing_basis.\n\nCONCRETE STEPS:\n1. Initialize fine-grained monotonic\
    \ runner-entry phase clocks and emit a flushed startup progress line.\n2. Read the V842 Exp9983 reference files and write\
    \ openspec/capabilities/v843-wiki-logits-a-9996/spec.md.\n3. Implement python/carnot/reporting/wiki_logits_a_9996.py and\
    \ scripts/experiments/experiment_9996_v843_wiki_logits_a.py in <=200-line chunks using direct imports, explicit random_seed=9996\
    \ + reproducibility_checksum, and unified verifier_check. Print flushed progress lines before/after model load and every\
    \ 10 items inside the GPU1 forward loop.\n4. Write tests/python/test_v843_wiki_logits_a_9996.py reaching 100.0 percent\
    \ owned statement coverage (asserting milestone=='2026.12.843', exact task_id, exact experiment_id, integer random_seed,\
    \ sha256 reproducibility_checksum, all 4 verifier_check branches, atomic checkpoint resume 0.0 diff, zero label access,\
    \ and tamper rejection).\n5. Run owned pytest + coverage, ruff, format, strict mypy, spec coverage, cold replay, adversarial_verify.py,\
    \ row lint, then bounded health_run (<=600s). Print flushed progress lines before and after every check.\n- Emit a flushed\
    \ progress line (print(..., flush=True)) at every phase boundary, before and after every minute-scale call (model load,\
    \ GPU forward pass, benchmark, pytest, mypy, cargo, adversarial_verify), and inside every long loop at least once every\
    \ 60 seconds so no silence gap reaches 600 seconds.\n- Write any file longer than 200 lines in chunks of at most 200 lines\
    \ across multiple tool calls, with a short progress message between calls.\n- Stop measurement by 3300 seconds elapsed\
    \ so 1200 seconds remain for verification and 300 seconds remain for publication inside the 4800-second hard cap.\n\n\
    REQUIRED ARTIFACT FIELDS:\nexperiment_id (9996), task_id ('exp9996-wiki-logits-a'), milestone ('2026.12.843'), gate_policy\
    \ ('current_milestone_only_v1'), random_seed (9996), reproducibility_checksum, verdict_class, honest_verdict, health_run,\
    \ target_model, MODEL_SPECS (['unsloth/Qwen3.8-27B-GGUF']), inference_substrate_class ('model_load_no_generation'), generated_tokens\
    \ (0), verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference,\
    \ gpu_telemetry, gpu_monitor_available, concurrent_model_count (1), runner_selection ('single_gpu_leased_gpu1'), wiki_logits_a_ready_score,\
    \ shard_id ('A'), slice_start (0), slice_end (300), item_count (300), live_forward_count (600), raw_npy_pair_count (30),\
    \ spot_check_max_abs_logit_error (0.0), label_access_count (0), checkpoint_resume_summary, shard_features_reference, token_traces_reference,\
    \ raw_npy_manifest_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9996_v843_wiki_logits_a.py --date {date}. Do\
    \ NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9997-wiki-logits-b
  title: 'Exp9997: Collect deterministic dual-pass L_pad=1024 frozen Qwen3.8-27B logits & per-answer-token UTF-8 byte-offset
    contrastive energy, Semantic Energy (2508.14496), Spilled Energy (2602.18671), CGM, Yamada-Arase (2608.15804), GURI margin,
    and entropy traces for lettucedetect-wikipedia Shard B (300:600, 300 items = 600 live GPU1 forwards, 30 raw .npy pairs,
    0.0 spot-check, verified atomic resume checkpoint per V842 retro, task-linked GPU telemetry)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 28
  per_unit_rows: true
  milestone: 2026.12.843
  deliverable: results/experiment_9997_v843_wiki_logits_b.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9993-contract
    artifact_field: v842_pad1024_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9994-wiki-cohort-authority
    artifact_field: wiki_cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\nExp9993 retains Carnot's qualified L_pad=1024 deterministic GPU1 runtime (Exp9981, results/experiment_9981_v842_pad1024_runtime_determinism.json,\
    \ sha256:dce10001e92f01918b52566cf24611fdc34be3d2856e06ed985c5b1f7cd1a4ff, gpu1_fa_fp32_nographs_nb1024, 0/200 canary\
    \ glitches, 0.0 parity/isolation). Exp9994 seals 900 unexposed lettucedetect-wikipedia items (<=1024 tokens, 100% official\
    \ test-00000 TEST300, strictly unopened labels/spans).\nPer V842 operational retro (results/operational_retro_2026_12_842.json),\
    \ collection shards must emit fine-grained runner-entry monotonic phase spans, task-linked gpu_telemetry, concurrent_model_count=1,\
    \ runner_selection='single_gpu_leased_gpu1', and verified atomic per-item checkpoint resume (0.0 resume diff).\n\nEXISTING\
    \ CODE TO READ FIRST:\n- python/carnot/reporting/acl_logits_b_9984.py (or exact Exp9984 module in results/experiment_9984_v842_acl_logits_b.json\
    \ code_references — READ-ONLY passed V842 reference)\n- scripts/experiments/experiment_9984_v842_acl_logits_b.py (READ-ONLY)\n\
    - tests/python/test_v842_acl_logits_b_9984.py (READ-ONLY)\n\nTASK:\nCollect deterministic dual-pass L_pad=1024 frozen\
    \ Qwen3.8-27B logits and per-answer-token UTF-8 byte-offset traces for lettucedetect-wikipedia Shard B (items 300:600,\
    \ 300 items = 600 live GPU1 forwards, generated_tokens=0) without opening any label or span vault.\n1. Create ONLY new\
    \ V843-owned files:\n   - openspec/capabilities/v843-wiki-logits-b-9997/spec.md\n   - python/carnot/reporting/wiki_logits_b_9997.py\n\
    \   - scripts/experiments/experiment_9997_v843_wiki_logits_b.py\n   - tests/python/test_v843_wiki_logits_b_9997.py\n2.\
    \ Authenticate Exp9981 runtime config and Exp9994 public_roster.json by SHA256. Never read Exp9994 evaluator_vault_reference\
    \ (label_access_count=0).\n3. Under exclusive GPU1 GpuLease (CUDA_VISIBLE_DEVICES=1, concurrent_model_count=1, runner_selection='single_gpu_leased_gpu1'),\
    \ execute dual-pass teacher-forced L_pad=1024 forwards (cond and uncond, generated_tokens=0) across Shard B items [300:600]:\n\
    \   - Archive 30 deterministic raw dual-pass .npy logit pairs (every 10th item) with SHA256 references.\n   - Verify 0.0\
    \ spot-check max_abs_logit_error against a fresh re-forward on a deterministic subset.\n   - Emit per-answer-token UTF-8\
    \ byte-offset traces (contrastive energy delta_E_tok_t, Boltzmann free energy F_cond/F_uncond [2508.14496], Spilled Energy\
    \ [2602.18671], CGM grounding margin, Yamada-Arase predictability [2608.15804], GURI top1-top2 logit margin, token NLL,\
    \ token entropy) with ZERO extra GPU passes.\n   - Persist atomic per-item JSONL checkpoints and verify deterministic\
    \ resume equivalence (0.0 diff on resume test in owned unit tests + recorded resume telemetry).\n   - Capture explicit\
    \ task-linked nvidia-smi gpu_telemetry before load, after load, mid-shard, and after shard (gpu_monitor_available=true\
    \ when nvidia-smi responds).\n4. VALIDATION GATE POLICY (gate_policy = current_milestone_only_v1):\n- Compute every *_ready_score\
    \ strictly from checks of code created or changed in milestone 2026.12.843 plus every existing test importing a changed\
    \ module via AST import inspection. Never modify python/carnot/reporting/historical_contract_inputs.py or any older milestone\
    \ file.\n- Run repository health tests ONLY AFTER all gating checks with a hard time limit (<=600s) and record required\
    \ field health_run (what ran, every failure, every timeout). A health_run result never alters a gate, verdict, or score.\n\
    - Wall-clock timings are reported measurements only (never pass/fail assertions, except the external Victris 1000 ms reply\
    \ budget).\n- Unified verifier_check predicate (required on every task, unit-tested across all 4 severity branches: clean\
    \ -1, info-only 0, warning 1, critical 2): pass iff not timed_out and loaded and max_severity <= 0 and warning_count ==\
    \ 0 and critical_count == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n- Mandatory methodology provenance\
    \ (Step 6 fix for V842 Exp9990): emit explicit top-level integer random_seed and reproducibility_checksum ('sha256:...')\
    \ on EVERY artifact and explicitly assert isinstance(payload['random_seed'], int) and payload['reproducibility_checksum'].startswith('sha256:')\
    \ in owned unit tests.\n- Strict mypy direct-import rule: import every helper directly from its defining module. Run mypy\
    \ --config-file=/dev/null --strict --follow-imports=silent --ignore-missing-imports cleanly with exit code 0.\n- Explicitly\
    \ assert milestone == '2026.12.843', exact task_id, and exact experiment_id in owned unit tests.\n- Emit fine-grained\
    \ runner-entry append-only monotonic phase_timings_s (launch, input_load, compute, owned_gates, cold_replay, artifact_gates,\
    \ health_run, publication), explicit task_timestamps (started_at_utc, ended_at_utc, wall_time_s), and task_clock_reference.\n\
    - Emit target_model provenance, gate_policy = 'current_milestone_only_v1', verdict_class (closed enum: positive | circular_positive\
    \ | null | blocked | disqualified | partial — never use partial for external upstream blocks), honest_verdict, gate_check_summary,\
    \ rows, per_unit_rows, runner_identity, and phase_timing_basis.\n\nCONCRETE STEPS:\n1. Initialize fine-grained monotonic\
    \ runner-entry phase clocks and emit a flushed startup progress line.\n2. Read the V842 Exp9984 reference files and write\
    \ openspec/capabilities/v843-wiki-logits-b-9997/spec.md.\n3. Implement python/carnot/reporting/wiki_logits_b_9997.py and\
    \ scripts/experiments/experiment_9997_v843_wiki_logits_b.py in <=200-line chunks using direct imports, explicit random_seed=9997\
    \ + reproducibility_checksum, and unified verifier_check. Print flushed progress lines before/after model load and every\
    \ 10 items inside the GPU1 forward loop.\n4. Write tests/python/test_v843_wiki_logits_b_9997.py reaching 100.0 percent\
    \ owned statement coverage (asserting milestone=='2026.12.843', exact task_id, exact experiment_id, integer random_seed,\
    \ sha256 reproducibility_checksum, all 4 verifier_check branches, atomic checkpoint resume 0.0 diff, zero label access,\
    \ and tamper rejection).\n5. Run owned pytest + coverage, ruff, format, strict mypy, spec coverage, cold replay, adversarial_verify.py,\
    \ row lint, then bounded health_run (<=600s). Print flushed progress lines before and after every check.\n- Emit a flushed\
    \ progress line (print(..., flush=True)) at every phase boundary, before and after every minute-scale call (model load,\
    \ GPU forward pass, benchmark, pytest, mypy, cargo, adversarial_verify), and inside every long loop at least once every\
    \ 60 seconds so no silence gap reaches 600 seconds.\n- Write any file longer than 200 lines in chunks of at most 200 lines\
    \ across multiple tool calls, with a short progress message between calls.\n- Stop measurement by 3300 seconds elapsed\
    \ so 1200 seconds remain for verification and 300 seconds remain for publication inside the 4800-second hard cap.\n\n\
    REQUIRED ARTIFACT FIELDS:\nexperiment_id (9997), task_id ('exp9997-wiki-logits-b'), milestone ('2026.12.843'), gate_policy\
    \ ('current_milestone_only_v1'), random_seed (9997), reproducibility_checksum, verdict_class, honest_verdict, health_run,\
    \ target_model, MODEL_SPECS (['unsloth/Qwen3.8-27B-GGUF']), inference_substrate_class ('model_load_no_generation'), generated_tokens\
    \ (0), verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference,\
    \ gpu_telemetry, gpu_monitor_available, concurrent_model_count (1), runner_selection ('single_gpu_leased_gpu1'), wiki_logits_b_ready_score,\
    \ shard_id ('B'), slice_start (300), slice_end (600), item_count (300), live_forward_count (600), raw_npy_pair_count (30),\
    \ spot_check_max_abs_logit_error (0.0), label_access_count (0), checkpoint_resume_summary, shard_features_reference, token_traces_reference,\
    \ raw_npy_manifest_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9997_v843_wiki_logits_b.py --date {date}. Do\
    \ NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9998-wiki-logits-c
  title: 'Exp9998: Collect deterministic dual-pass L_pad=1024 frozen Qwen3.8-27B logits & per-answer-token UTF-8 byte-offset
    contrastive energy, Semantic Energy (2508.14496), Spilled Energy (2602.18671), CGM, Yamada-Arase (2608.15804), GURI margin,
    and entropy traces for lettucedetect-wikipedia Shard C (600:900, 300 items = 600 live GPU1 forwards, 30 raw .npy pairs,
    0.0 spot-check, verified atomic resume checkpoint per V842 retro, task-linked GPU telemetry)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 28
  per_unit_rows: true
  milestone: 2026.12.843
  deliverable: results/experiment_9998_v843_wiki_logits_c.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9993-contract
    artifact_field: v842_pad1024_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9994-wiki-cohort-authority
    artifact_field: wiki_cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\nExp9993 retains Carnot's qualified L_pad=1024 deterministic GPU1 runtime (Exp9981, results/experiment_9981_v842_pad1024_runtime_determinism.json,\
    \ sha256:dce10001e92f01918b52566cf24611fdc34be3d2856e06ed985c5b1f7cd1a4ff, gpu1_fa_fp32_nographs_nb1024, 0/200 canary\
    \ glitches, 0.0 parity/isolation). Exp9994 seals 900 unexposed lettucedetect-wikipedia items (<=1024 tokens, 100% official\
    \ test-00000 TEST300, strictly unopened labels/spans).\nPer V842 operational retro (results/operational_retro_2026_12_842.json),\
    \ collection shards must emit fine-grained runner-entry monotonic phase spans, task-linked gpu_telemetry, concurrent_model_count=1,\
    \ runner_selection='single_gpu_leased_gpu1', and verified atomic per-item checkpoint resume (0.0 resume diff).\n\nEXISTING\
    \ CODE TO READ FIRST:\n- python/carnot/reporting/acl_logits_c_9985.py (or exact Exp9985 module in results/experiment_9985_v842_acl_logits_c.json\
    \ code_references — READ-ONLY passed V842 reference)\n- scripts/experiments/experiment_9985_v842_acl_logits_c.py (READ-ONLY)\n\
    - tests/python/test_v842_acl_logits_c_9985.py (READ-ONLY)\n\nTASK:\nCollect deterministic dual-pass L_pad=1024 frozen\
    \ Qwen3.8-27B logits and per-answer-token UTF-8 byte-offset traces for lettucedetect-wikipedia Shard C (items 600:900,\
    \ 300 items = 600 live GPU1 forwards, generated_tokens=0) without opening any label or span vault.\n1. Create ONLY new\
    \ V843-owned files:\n   - openspec/capabilities/v843-wiki-logits-c-9998/spec.md\n   - python/carnot/reporting/wiki_logits_c_9998.py\n\
    \   - scripts/experiments/experiment_9998_v843_wiki_logits_c.py\n   - tests/python/test_v843_wiki_logits_c_9998.py\n2.\
    \ Authenticate Exp9981 runtime config and Exp9994 public_roster.json by SHA256. Never read Exp9994 evaluator_vault_reference\
    \ (label_access_count=0).\n3. Under exclusive GPU1 GpuLease (CUDA_VISIBLE_DEVICES=1, concurrent_model_count=1, runner_selection='single_gpu_leased_gpu1'),\
    \ execute dual-pass teacher-forced L_pad=1024 forwards (cond and uncond, generated_tokens=0) across Shard C items [600:900]:\n\
    \   - Archive 30 deterministic raw dual-pass .npy logit pairs (every 10th item) with SHA256 references.\n   - Verify 0.0\
    \ spot-check max_abs_logit_error against a fresh re-forward on a deterministic subset.\n   - Emit per-answer-token UTF-8\
    \ byte-offset traces (contrastive energy delta_E_tok_t, Boltzmann free energy F_cond/F_uncond [2508.14496], Spilled Energy\
    \ [2602.18671], CGM grounding margin, Yamada-Arase predictability [2608.15804], GURI top1-top2 logit margin, token NLL,\
    \ token entropy) with ZERO extra GPU passes.\n   - Persist atomic per-item JSONL checkpoints and verify deterministic\
    \ resume equivalence (0.0 diff on resume test in owned unit tests + recorded resume telemetry).\n   - Capture explicit\
    \ task-linked nvidia-smi gpu_telemetry before load, after load, mid-shard, and after shard (gpu_monitor_available=true\
    \ when nvidia-smi responds).\n4. VALIDATION GATE POLICY (gate_policy = current_milestone_only_v1):\n- Compute every *_ready_score\
    \ strictly from checks of code created or changed in milestone 2026.12.843 plus every existing test importing a changed\
    \ module via AST import inspection. Never modify python/carnot/reporting/historical_contract_inputs.py or any older milestone\
    \ file.\n- Run repository health tests ONLY AFTER all gating checks with a hard time limit (<=600s) and record required\
    \ field health_run (what ran, every failure, every timeout). A health_run result never alters a gate, verdict, or score.\n\
    - Wall-clock timings are reported measurements only (never pass/fail assertions, except the external Victris 1000 ms reply\
    \ budget).\n- Unified verifier_check predicate (required on every task, unit-tested across all 4 severity branches: clean\
    \ -1, info-only 0, warning 1, critical 2): pass iff not timed_out and loaded and max_severity <= 0 and warning_count ==\
    \ 0 and critical_count == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n- Mandatory methodology provenance\
    \ (Step 6 fix for V842 Exp9990): emit explicit top-level integer random_seed and reproducibility_checksum ('sha256:...')\
    \ on EVERY artifact and explicitly assert isinstance(payload['random_seed'], int) and payload['reproducibility_checksum'].startswith('sha256:')\
    \ in owned unit tests.\n- Strict mypy direct-import rule: import every helper directly from its defining module. Run mypy\
    \ --config-file=/dev/null --strict --follow-imports=silent --ignore-missing-imports cleanly with exit code 0.\n- Explicitly\
    \ assert milestone == '2026.12.843', exact task_id, and exact experiment_id in owned unit tests.\n- Emit fine-grained\
    \ runner-entry append-only monotonic phase_timings_s (launch, input_load, compute, owned_gates, cold_replay, artifact_gates,\
    \ health_run, publication), explicit task_timestamps (started_at_utc, ended_at_utc, wall_time_s), and task_clock_reference.\n\
    - Emit target_model provenance, gate_policy = 'current_milestone_only_v1', verdict_class (closed enum: positive | circular_positive\
    \ | null | blocked | disqualified | partial — never use partial for external upstream blocks), honest_verdict, gate_check_summary,\
    \ rows, per_unit_rows, runner_identity, and phase_timing_basis.\n\nCONCRETE STEPS:\n1. Initialize fine-grained monotonic\
    \ runner-entry phase clocks and emit a flushed startup progress line.\n2. Read the V842 Exp9985 reference files and write\
    \ openspec/capabilities/v843-wiki-logits-c-9998/spec.md.\n3. Implement python/carnot/reporting/wiki_logits_c_9998.py and\
    \ scripts/experiments/experiment_9998_v843_wiki_logits_c.py in <=200-line chunks using direct imports, explicit random_seed=9998\
    \ + reproducibility_checksum, and unified verifier_check. Print flushed progress lines before/after model load and every\
    \ 10 items inside the GPU1 forward loop.\n4. Write tests/python/test_v843_wiki_logits_c_9998.py reaching 100.0 percent\
    \ owned statement coverage (asserting milestone=='2026.12.843', exact task_id, exact experiment_id, integer random_seed,\
    \ sha256 reproducibility_checksum, all 4 verifier_check branches, atomic checkpoint resume 0.0 diff, zero label access,\
    \ and tamper rejection).\n5. Run owned pytest + coverage, ruff, format, strict mypy, spec coverage, cold replay, adversarial_verify.py,\
    \ row lint, then bounded health_run (<=600s). Print flushed progress lines before and after every check.\n- Emit a flushed\
    \ progress line (print(..., flush=True)) at every phase boundary, before and after every minute-scale call (model load,\
    \ GPU forward pass, benchmark, pytest, mypy, cargo, adversarial_verify), and inside every long loop at least once every\
    \ 60 seconds so no silence gap reaches 600 seconds.\n- Write any file longer than 200 lines in chunks of at most 200 lines\
    \ across multiple tool calls, with a short progress message between calls.\n- Stop measurement by 3300 seconds elapsed\
    \ so 1200 seconds remain for verification and 300 seconds remain for publication inside the 4800-second hard cap.\n\n\
    REQUIRED ARTIFACT FIELDS:\nexperiment_id (9998), task_id ('exp9998-wiki-logits-c'), milestone ('2026.12.843'), gate_policy\
    \ ('current_milestone_only_v1'), random_seed (9998), reproducibility_checksum, verdict_class, honest_verdict, health_run,\
    \ target_model, MODEL_SPECS (['unsloth/Qwen3.8-27B-GGUF']), inference_substrate_class ('model_load_no_generation'), generated_tokens\
    \ (0), verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference,\
    \ gpu_telemetry, gpu_monitor_available, concurrent_model_count (1), runner_selection ('single_gpu_leased_gpu1'), wiki_logits_c_ready_score,\
    \ shard_id ('C'), slice_start (600), slice_end (900), item_count (300), live_forward_count (600), raw_npy_pair_count (30),\
    \ spot_check_max_abs_logit_error (0.0), label_access_count (0), checkpoint_resume_summary, shard_features_reference, token_traces_reference,\
    \ raw_npy_manifest_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9998_v843_wiki_logits_c.py --date {date}. Do\
    \ NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9999-wiki-admission
  title: 'Exp9999: Admit all 900 unexposed lettucedetect-wikipedia L_pad=1024 dual-pass items across Shards A/B/C (Exp9996-Exp9998),
    cold-recompute all 90 raw .npy pairs in float64 (diff<=1e-12), verify UTF-8 byte-offset token traces, derive symmetric
    CGM + Semantic-Energy + Spilled-Energy + CORTEX + GURI + SHARS + Yamada-Arase features with zero label access, and publish
    hashed static/online/trace views'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 16
  per_unit_rows: true
  milestone: 2026.12.843
  deliverable: results/experiment_9999_v843_wiki_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9994-wiki-cohort-authority
    artifact_field: wiki_cohort_authority_ready_score
    op: ==
    value: 1
  - upstream: exp9996-wiki-logits-a
    artifact_field: wiki_logits_a_ready_score
    op: ==
    value: 1
  - upstream: exp9997-wiki-logits-b
    artifact_field: wiki_logits_b_ready_score
    op: ==
    value: 1
  - upstream: exp9998-wiki-logits-c
    artifact_field: wiki_logits_c_ready_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\nExp9994 sealed 900 unexposed lettucedetect-wikipedia items (TRAIN360/CAL240/TEST300, 100% official test-00000\
    \ TEST300) and Exp9996-Exp9998 collected all 3 deterministic L_pad=1024 GPU1 shards (1,800 live forwards, 90 raw .npy\
    \ pairs, UTF-8 byte-offset token traces, label_access_count=0).\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/acl_admission_9986.py\
    \ (or exact Exp9986 module in results/experiment_9986_v842_acl_admission.json code_references — READ-ONLY passed V842\
    \ reference)\n- scripts/experiments/experiment_9986_v842_acl_admission.py (READ-ONLY)\n- tests/python/test_v842_acl_admission_9986.py\
    \ (READ-ONLY)\n\nTASK:\nIndependently admit all 900 lettucedetect-wikipedia items across Shards A/B/C without opening\
    \ any label or span vault.\n1. Create ONLY new V843-owned files:\n   - openspec/capabilities/v843-wiki-admission-9999/spec.md\n\
    \   - python/carnot/reporting/wiki_admission_9999.py\n   - scripts/experiments/experiment_9999_v843_wiki_admission.py\n\
    \   - tests/python/test_v843_wiki_admission_9999.py\n2. Authenticate Exp9994 public_roster.json and Exp9996-Exp9998 artifacts\
    \ and sidecars by SHA256; verify exact disjointness and complete coverage of all 900 items (360 TRAIN, 240 CAL, 300 TEST)\
    \ with label_access_count=0.\n3. Cold-recompute all 90 raw .npy dual-pass logit pairs in float64 and require max_abs_recompute_diff\
    \ <= 1e-12 across item-level features AND token-level UTF-8 byte-offset traces.\n4. Derive symmetric feature blocks cleanly\
    \ from frozen dual-pass logits (explicitly disclosing zero hidden-state hooks): localized contrastive energy, matched\
    \ probability-length features, symmetric CONCOR CGM energy vs CGM probability control, Semantic Energy (2508.14496), Spilled\
    \ Energy (2602.18671), CORTEX residual smoothing, GURI logit-margin stability, SHARS cumulative prefix drift, Yamada-Arase\
    \ input-side token predictability (2608.15804), and input-side covariate vectors for PACE relative-Mahalanobis shift monitoring.\n\
    5. Publish hashed static (TRAIN360/CAL240/TEST300), online (STREAM360 = TRAIN360 in deterministic order), and token-trace\
    \ views with zero label access.\n6. VALIDATION GATE POLICY (gate_policy = current_milestone_only_v1):\n- Compute every\
    \ *_ready_score strictly from checks of code created or changed in milestone 2026.12.843 plus every existing test importing\
    \ a changed module via AST import inspection. Never modify python/carnot/reporting/historical_contract_inputs.py or any\
    \ older milestone file.\n- Run repository health tests ONLY AFTER all gating checks with a hard time limit (<=600s) and\
    \ record required field health_run (what ran, every failure, every timeout). A health_run result never alters a gate,\
    \ verdict, or score.\n- Wall-clock timings are reported measurements only (never pass/fail assertions, except the external\
    \ Victris 1000 ms reply budget).\n- Unified verifier_check predicate (required on every task, unit-tested across all 4\
    \ severity branches: clean -1, info-only 0, warning 1, critical 2): pass iff not timed_out and loaded and max_severity\
    \ <= 0 and warning_count == 0 and critical_count == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n\
    - Mandatory methodology provenance (Step 6 fix for V842 Exp9990): emit explicit top-level integer random_seed and reproducibility_checksum\
    \ ('sha256:...') on EVERY artifact and explicitly assert isinstance(payload['random_seed'], int) and payload['reproducibility_checksum'].startswith('sha256:')\
    \ in owned unit tests.\n- Strict mypy direct-import rule: import every helper directly from its defining module. Run mypy\
    \ --config-file=/dev/null --strict --follow-imports=silent --ignore-missing-imports cleanly with exit code 0.\n- Explicitly\
    \ assert milestone == '2026.12.843', exact task_id, and exact experiment_id in owned unit tests.\n- Emit fine-grained\
    \ runner-entry append-only monotonic phase_timings_s (launch, input_load, compute, owned_gates, cold_replay, artifact_gates,\
    \ health_run, publication), explicit task_timestamps (started_at_utc, ended_at_utc, wall_time_s), and task_clock_reference.\n\
    - Emit target_model provenance, gate_policy = 'current_milestone_only_v1', verdict_class (closed enum: positive | circular_positive\
    \ | null | blocked | disqualified | partial — never use partial for external upstream blocks), honest_verdict, gate_check_summary,\
    \ rows, per_unit_rows, runner_identity, and phase_timing_basis.\n\nCONCRETE STEPS:\n1. Initialize fine-grained monotonic\
    \ runner-entry phase clocks and emit a flushed startup progress line.\n2. Read the V842 Exp9986 reference files and write\
    \ openspec/capabilities/v843-wiki-admission-9999/spec.md.\n3. Implement python/carnot/reporting/wiki_admission_9999.py\
    \ and scripts/experiments/experiment_9999_v843_wiki_admission.py in <=200-line chunks using direct imports, explicit random_seed=9999\
    \ + reproducibility_checksum, and unified verifier_check. Print flushed progress lines every 15 raw .npy pairs during\
    \ float64 cold recompute.\n4. Write tests/python/test_v843_wiki_admission_9999.py reaching 100.0 percent owned statement\
    \ coverage (asserting milestone=='2026.12.843', exact task_id, exact experiment_id, integer random_seed, sha256 reproducibility_checksum,\
    \ all 4 verifier_check branches, <=1e-12 recompute parity, zero label access, and tamper rejection).\n5. Run owned pytest\
    \ + coverage, ruff, format, strict mypy, spec coverage, cold replay, adversarial_verify.py, row lint, then bounded health_run\
    \ (<=600s). Print flushed progress lines before and after every check.\n- Emit a flushed progress line (print(..., flush=True))\
    \ at every phase boundary, before and after every minute-scale call (model load, GPU forward pass, benchmark, pytest,\
    \ mypy, cargo, adversarial_verify), and inside every long loop at least once every 60 seconds so no silence gap reaches\
    \ 600 seconds.\n- Write any file longer than 200 lines in chunks of at most 200 lines across multiple tool calls, with\
    \ a short progress message between calls.\n- Stop measurement by 3300 seconds elapsed so 1200 seconds remain for verification\
    \ and 300 seconds remain for publication inside the 4800-second hard cap.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id\
    \ (9999), task_id ('exp9999-wiki-admission'), milestone ('2026.12.843'), gate_policy ('current_milestone_only_v1'), random_seed\
    \ (9999), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS ([]), inference_substrate_class\
    \ ('no_model_load'), verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps,\
    \ task_clock_reference, wiki_admission_ready_score, item_count (900), raw_npy_recomputed_count (90), max_abs_recompute_diff,\
    \ token_trace_max_abs_recompute_diff, label_access_count (0), static_view_reference, online_view_reference, token_trace_view_reference,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python\
    \ -u scripts/experiments/experiment_9999_v843_wiki_admission.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp10000-wiki-prospective-energy
  title: 'Exp10000: Fit and seal 23 prospective lettucedetect-wikipedia long-context item arms (10 in-domain incl. localized_contrastive_energy,
    probability_length_rich, symmetric cgm_semantic_energy vs cgm_prob_control, touckan_energy [2610.29909], kan_tsl_energy,
    svgp_kan_energy, combined_rich, legacy_raw_energy, length_only + 13 unchanged zero-shot heads from all 12 retained authorities
    incl. V842 ACL & V831 FEVER) plus token/span heads on TRAIN360/CAL240 with Pure-CAL240 FST-CP, Smoothed Conformal Testing
    (2611.27315), CiteGuard Span-FDR, HG-CRC, DS-CP, CSA, CLIFT, and e-Closure'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 16
  per_unit_rows: true
  milestone: 2026.12.843
  deliverable: results/experiment_10000_v843_wiki_prospective_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9999-wiki-admission
    artifact_field: wiki_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9993-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  - upstream: exp9993-contract
    artifact_field: v842_acl_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9993-contract
    artifact_field: v840_mmlupro_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9993-contract
    artifact_field: v838_nlifever_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9993-contract
    artifact_field: v837_tool_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9993-contract
    artifact_field: v836_readme_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9993-contract
    artifact_field: v835_summ_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9993-contract
    artifact_field: v834_gsmplus_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9993-contract
    artifact_field: v833_prmbench_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9993-contract
    artifact_field: v831_fever_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9993-contract
    artifact_field: v830_qa_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9993-contract
    artifact_field: v829_dialogue_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9993-contract
    artifact_field: v828_general_heads_retained_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\nFulfills CLAUDE.md Energy-Based Calibrated-Decision Training Floor on unexposed lettucedetect-wikipedia\
    \ (Exp9999 admitted 900 items; TEST300 strictly unopened).\nIn V842 Exp9989, touckan_energy (arXiv:2610.29909) was the\
    \ ONLY arm of 22 to certify Pure-CAL240 Primary-First FST-CP at alpha=0.10 (61/300 at 3.28% error), cgm_semantic_energy\
    \ beat cgm_prob_control (+5.74pp AUROC), token_contrastive_energy beat token_prob_entropy (+8.60pp pooled token AUROC),\
    \ and discrete CiteGuard Span-FDR yielded 0/4,410 discoveries under CAL240's 1/(n_cal+1) p-value floor. V843 adds deterministic\
    \ tie-block Smoothed Conformal Testing (arXiv:2611.27315, Deng & Fu Nov 2026) alongside discrete CiteGuard Span-FDR on\
    \ Pure-CAL240 to test whether smoothing resolves small-calibration discretization while preserving empirical FDP control.\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/acl_prospective_energy_9987.py (READ-ONLY passed V842 reference)\n\
    - scripts/experiments/experiment_9987_v842_acl_prospective_energy.py (READ-ONLY)\n- tests/python/test_v842_acl_prospective_energy_9987.py\
    \ (READ-ONLY)\n\nTASK:\nFit and seal all 23 prospective item arms plus token/span localization heads on TRAIN360/CAL240\
    \ strictly before TEST300 label/span access.\n1. Create ONLY new V843-owned files:\n   - openspec/capabilities/v843-wiki-prospective-energy-10000/spec.md\n\
    \   - python/carnot/reporting/wiki_prospective_energy_10000.py\n   - scripts/experiments/experiment_10000_v843_wiki_prospective_energy.py\n\
    \   - tests/python/test_v843_wiki_prospective_energy_10000.py\n2. Authenticate Exp9999 views and all 12 retained transfer\
    \ head authorities (Exp9987 ACL through Exp9799 General) by SHA256. Access ONLY TRAIN360 and CAL240 labels/spans; assert\
    \ test300_label_access_count == 0 and test300_span_access_count == 0.\n3. Fit 10 in-domain calibrated item arms on TRAIN360\
    \ (5-fold OOF temperature, zero CAL240 temperature leakage): localized_contrastive_energy, probability_length_rich, cgm_semantic_energy,\
    \ cgm_prob_control, touckan_energy (2610.29909), kan_tsl_energy, svgp_kan_energy, combined_rich, legacy_raw_energy, length_only.\
    \ Load 13 unchanged zero-shot transfer heads from all 12 retained authorities (including acl_localized_transfer, acl_combined_transfer,\
    \ readme_localized_transfer, fever_localized_transfer, nlifever_localized_transfer, tool_localized_transfer, mmlupro_localized_transfer,\
    \ summ_localized_transfer, gsmplus_localized_transfer, prmbench_localized_transfer, qa_localized_transfer, dialogue_localized_transfer,\
    \ general_localized_transfer) with fitted_heads_parameters_unchanged=true.\n4. Fit 3 token/span localization heads on\
    \ TRAIN360 (token_contrastive_energy, token_prob_entropy, token_combined) using UTF-8 byte-offset token traces and calibrate\
    \ both discrete CiteGuard BH/BY Span-FDR AND deterministic tie-block Smoothed Conformal Testing (arXiv:2611.27315) on\
    \ Pure-CAL240.\n5. Calibrate Pure-CAL240 item certification lanes (Primary-First FST-CP at alpha=0.10/0.20/0.40 with n_min=29,\
    \ Smoothed Conformal Testing 2611.27315, HG-CRC, DS-CP, CSA, CLIFT, e-Closure) and seal all TEST300 item & token/span\
    \ predictions in hashed prediction_seal.json before TEST300 is ever opened.\n6. VALIDATION GATE POLICY (gate_policy =\
    \ current_milestone_only_v1):\n- Compute every *_ready_score strictly from checks of code created or changed in milestone\
    \ 2026.12.843 plus every existing test importing a changed module via AST import inspection. Never modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any older milestone file.\n- Run repository health tests ONLY AFTER all gating checks with a hard time limit (<=600s)\
    \ and record required field health_run (what ran, every failure, every timeout). A health_run result never alters a gate,\
    \ verdict, or score.\n- Wall-clock timings are reported measurements only (never pass/fail assertions, except the external\
    \ Victris 1000 ms reply budget).\n- Unified verifier_check predicate (required on every task, unit-tested across all 4\
    \ severity branches: clean -1, info-only 0, warning 1, critical 2): pass iff not timed_out and loaded and max_severity\
    \ <= 0 and warning_count == 0 and critical_count == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n\
    - Mandatory methodology provenance (Step 6 fix for V842 Exp9990): emit explicit top-level integer random_seed and reproducibility_checksum\
    \ ('sha256:...') on EVERY artifact and explicitly assert isinstance(payload['random_seed'], int) and payload['reproducibility_checksum'].startswith('sha256:')\
    \ in owned unit tests.\n- Strict mypy direct-import rule: import every helper directly from its defining module. Run mypy\
    \ --config-file=/dev/null --strict --follow-imports=silent --ignore-missing-imports cleanly with exit code 0.\n- Explicitly\
    \ assert milestone == '2026.12.843', exact task_id, and exact experiment_id in owned unit tests.\n- Emit fine-grained\
    \ runner-entry append-only monotonic phase_timings_s (launch, input_load, compute, owned_gates, cold_replay, artifact_gates,\
    \ health_run, publication), explicit task_timestamps (started_at_utc, ended_at_utc, wall_time_s), and task_clock_reference.\n\
    - Emit target_model provenance, gate_policy = 'current_milestone_only_v1', verdict_class (closed enum: positive | circular_positive\
    \ | null | blocked | disqualified | partial — never use partial for external upstream blocks), honest_verdict, gate_check_summary,\
    \ rows, per_unit_rows, runner_identity, and phase_timing_basis.\n\nCONCRETE STEPS:\n1. Initialize fine-grained monotonic\
    \ runner-entry phase clocks and emit a flushed startup progress line.\n2. Read the V842 Exp9987 reference files and write\
    \ openspec/capabilities/v843-wiki-prospective-energy-10000/spec.md.\n3. Implement python/carnot/reporting/wiki_prospective_energy_10000.py\
    \ and scripts/experiments/experiment_10000_v843_wiki_prospective_energy.py in <=200-line chunks using direct imports,\
    \ explicit random_seed=10000 + reproducibility_checksum, and unified verifier_check. Print flushed progress lines after\
    \ each arm group and calibration lane.\n4. Write tests/python/test_v843_wiki_prospective_energy_10000.py reaching 100.0\
    \ percent owned statement coverage (asserting milestone=='2026.12.843', exact task_id, exact experiment_id, integer random_seed,\
    \ sha256 reproducibility_checksum, all 4 verifier_check branches, 23 item heads + 3 token heads, Smoothed Conformal Testing\
    \ 2611.27315 properties, zero TEST300 label/span access, and tamper rejection).\n5. Run owned pytest + coverage, ruff,\
    \ format, strict mypy, spec coverage, cold replay, adversarial_verify.py, row lint, then bounded health_run (<=600s).\
    \ Print flushed progress lines before and after every check.\n- Emit a flushed progress line (print(..., flush=True))\
    \ at every phase boundary, before and after every minute-scale call (model load, GPU forward pass, benchmark, pytest,\
    \ mypy, cargo, adversarial_verify), and inside every long loop at least once every 60 seconds so no silence gap reaches\
    \ 600 seconds.\n- Write any file longer than 200 lines in chunks of at most 200 lines across multiple tool calls, with\
    \ a short progress message between calls.\n- Stop measurement by 3300 seconds elapsed so 1200 seconds remain for verification\
    \ and 300 seconds remain for publication inside the 4800-second hard cap.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id\
    \ (10000), task_id ('exp10000-wiki-prospective-energy'), milestone ('2026.12.843'), gate_policy ('current_milestone_only_v1'),\
    \ random_seed (10000), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS\
    \ ([]), inference_substrate_class ('no_model_load'), verifier_is_oracle (false), runner_identity, phase_timing_basis,\
    \ phase_timings_s, task_timestamps, task_clock_reference, wiki_static_predictions_ready_score, item_head_count (23), token_head_count\
    \ (3), fitted_heads_parameters_unchanged (true), test300_label_access_count (0), test300_span_access_count (0), fitted_heads_reference,\
    \ token_heads_reference, prediction_seal_reference, full_prediction_reference, token_prediction_reference, smoothed_ct_calibration_summary,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python\
    \ -u scripts/experiments/experiment_10000_v843_wiki_prospective_energy.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp10001-wiki-shifted-self-learning
  title: 'Exp10001: Run TAUTOLOGY-clean cross-length vs cross-domain FR-11 shifted continuous self-learning (V831 FEVER Gold
    short-context Wikipedia contradiction prior vs V842 lettucedetect-acl long-context scientific prior -> lettucedetect-wikipedia
    STREAM360, 12 delayed blocks of 30) with KAN-CL (2605.12306), PACE proactive relative-Mahalanobis shift shadow (Liu &
    Wu, NeurIPS 2026 Workshop), Cost-Aware ACI (2605.24463) & UP-OCP/OLCP/IPW-OCP shadows, and real E2E-020 exit-73 crash
    recovery (0.0 diff)'
  phase: 3
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 16
  per_unit_rows: true
  milestone: 2026.12.843
  deliverable: results/experiment_10001_v843_wiki_shifted_self_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9999-wiki-admission
    artifact_field: wiki_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9993-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  - upstream: exp9993-contract
    artifact_field: v831_fever_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9993-contract
    artifact_field: v842_acl_heads_retained_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\nTests FR-11 continuous self-learning on lettucedetect-wikipedia STREAM360 (12 delayed blocks of 30 items,\
    \ strictly before TEST300 label access) with a crisp scientific warm-start contrast:\n- Warm-start A (Cross-Length Same-Domain):\
    \ V831 FEVER Gold (Exp9838, Wikipedia contradiction at L_pad=512).\n- Warm-start B (Same-Length Cross-Domain): V842 lettucedetect-acl\
    \ (Exp9987, LettuceDetect family at L_pad=1024).\nAdds non-interfering diagnostic shadows for PACE (Liu & Wu, NeurIPS\
    \ 2026 Workshop, relative-Mahalanobis proactive shift detector) and Cost-Aware ACI (arXiv:2605.24463) alongside UP-OCP/OLCP/IPW-OCP/Corrupted-Feedback\
    \ OCP shadows, plus real E2E-020 exit-73 crash recovery (0.0 diff).\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/acl_shifted_self_learning_9988.py\
    \ (or exact Exp9988 module in results/experiment_9988_v842_acl_shifted_self_learning.json code_references — READ-ONLY\
    \ passed V842 reference)\n- scripts/experiments/experiment_9988_v842_acl_shifted_self_learning.py (READ-ONLY)\n- tests/python/test_v842_acl_shifted_self_learning_9988.py\
    \ (READ-ONLY)\n\nTASK:\nExecute causal delayed-block shifted online self-learning on lettucedetect-wikipedia STREAM360\
    \ and seal frozen post-stream TEST300 predictions strictly before TEST300 label access.\n1. Create ONLY new V843-owned\
    \ files:\n   - openspec/capabilities/v843-wiki-shifted-self-learning-10001/spec.md\n   - python/carnot/reporting/wiki_shifted_self_learning_10001.py\n\
    \   - scripts/experiments/experiment_10001_v843_wiki_shifted_self_learning.py\n   - tests/python/test_v843_wiki_shifted_self_learning_10001.py\n\
    2. Authenticate Exp9999 online view, Exp9838 FEVER heads, and Exp9987 ACL heads by SHA256. Keep test300_label_access_count\
    \ == 0.\n3. Run causal delayed-block online updates across 12 blocks of 30 STREAM360 items (predict block b BEFORE observing\
    \ block b labels) for both warm-starts:\n   - frozen_fever_prior, frozen_acl_prior,\n   - adaptive_localized_energy (FEVER-warm),\
    \ adaptive_acl_warm_localized_energy (ACL-warm),\n   - adaptive_probability_length_rich (FEVER-warm), adaptive_acl_probability_length_rich\
    \ (ACL-warm),\n   - adaptive_kan_cl_refit (FEVER-warm, 2605.12306), adaptive_acl_kan_cl_refit (ACL-warm, 2605.12306).\n\
    4. Run non-interfering diagnostic shadows (PACE relative-Mahalanobis proactive shift detector, Cost-Aware ACI 2605.24463,\
    \ Certified Process Verification trajectory monitor, UP-OCP, OLCP, Counterfactual IPW-OCP, Corrupted-Feedback OCP) without\
    \ altering confirmatory predictions.\n5. Verify real E2E-020 subprocess exit-73 hard-crash resume mid-stream with exact\
    \ 0.0 diff vs uninterrupted run, and avoid any TAUTOLOGY duplicate float equality fields.\n6. Seal post-stream TEST300\
    \ predictions in hashed online_prediction_seal.json and emit verdict_class='null' (no TEST300 labels opened here).\n7.\
    \ VALIDATION GATE POLICY (gate_policy = current_milestone_only_v1):\n- Compute every *_ready_score strictly from checks\
    \ of code created or changed in milestone 2026.12.843 plus every existing test importing a changed module via AST import\
    \ inspection. Never modify python/carnot/reporting/historical_contract_inputs.py or any older milestone file.\n- Run repository\
    \ health tests ONLY AFTER all gating checks with a hard time limit (<=600s) and record required field health_run (what\
    \ ran, every failure, every timeout). A health_run result never alters a gate, verdict, or score.\n- Wall-clock timings\
    \ are reported measurements only (never pass/fail assertions, except the external Victris 1000 ms reply budget).\n- Unified\
    \ verifier_check predicate (required on every task, unit-tested across all 4 severity branches: clean -1, info-only 0,\
    \ warning 1, critical 2): pass iff not timed_out and loaded and max_severity <= 0 and warning_count == 0 and critical_count\
    \ == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n- Mandatory methodology provenance (Step 6 fix\
    \ for V842 Exp9990): emit explicit top-level integer random_seed and reproducibility_checksum ('sha256:...') on EVERY\
    \ artifact and explicitly assert isinstance(payload['random_seed'], int) and payload['reproducibility_checksum'].startswith('sha256:')\
    \ in owned unit tests.\n- Strict mypy direct-import rule: import every helper directly from its defining module. Run mypy\
    \ --config-file=/dev/null --strict --follow-imports=silent --ignore-missing-imports cleanly with exit code 0.\n- Explicitly\
    \ assert milestone == '2026.12.843', exact task_id, and exact experiment_id in owned unit tests.\n- Emit fine-grained\
    \ runner-entry append-only monotonic phase_timings_s (launch, input_load, compute, owned_gates, cold_replay, artifact_gates,\
    \ health_run, publication), explicit task_timestamps (started_at_utc, ended_at_utc, wall_time_s), and task_clock_reference.\n\
    - Emit target_model provenance, gate_policy = 'current_milestone_only_v1', verdict_class (closed enum: positive | circular_positive\
    \ | null | blocked | disqualified | partial — never use partial for external upstream blocks), honest_verdict, gate_check_summary,\
    \ rows, per_unit_rows, runner_identity, and phase_timing_basis.\n\nCONCRETE STEPS:\n1. Initialize fine-grained monotonic\
    \ runner-entry phase clocks and emit a flushed startup progress line.\n2. Read the V842 Exp9988 reference files and write\
    \ openspec/capabilities/v843-wiki-shifted-self-learning-10001/spec.md.\n3. Implement python/carnot/reporting/wiki_shifted_self_learning_10001.py\
    \ and scripts/experiments/experiment_10001_v843_wiki_shifted_self_learning.py in <=200-line chunks using direct imports,\
    \ explicit random_seed=10001 + reproducibility_checksum, and unified verifier_check. Print flushed progress lines at each\
    \ delayed block and before/after the exit-73 recovery subprocess.\n4. Write tests/python/test_v843_wiki_shifted_self_learning_10001.py\
    \ reaching 100.0 percent owned statement coverage (asserting milestone=='2026.12.843', exact task_id, exact experiment_id,\
    \ integer random_seed, sha256 reproducibility_checksum, all 4 verifier_check branches, causal zero-lookahead, PACE/Cost-Aware-ACI\
    \ shadow non-interference, E2E-020 exit-73 0.0 resume diff, zero TEST300 label access, and tamper rejection).\n5. Run\
    \ owned pytest + coverage, ruff, format, strict mypy, spec coverage, cold replay, adversarial_verify.py, row lint, then\
    \ bounded health_run (<=600s). Print flushed progress lines before and after every check.\n- Emit a flushed progress line\
    \ (print(..., flush=True)) at every phase boundary, before and after every minute-scale call (model load, GPU forward\
    \ pass, benchmark, pytest, mypy, cargo, adversarial_verify), and inside every long loop at least once every 60 seconds\
    \ so no silence gap reaches 600 seconds.\n- Write any file longer than 200 lines in chunks of at most 200 lines across\
    \ multiple tool calls, with a short progress message between calls.\n- Stop measurement by 3300 seconds elapsed so 1200\
    \ seconds remain for verification and 300 seconds remain for publication inside the 4800-second hard cap.\n\nREQUIRED\
    \ ARTIFACT FIELDS:\nexperiment_id (10001), task_id ('exp10001-wiki-shifted-self-learning'), milestone ('2026.12.843'),\
    \ gate_policy ('current_milestone_only_v1'), random_seed (10001), reproducibility_checksum, verdict_class ('null'), honest_verdict,\
    \ health_run, target_model, MODEL_SPECS ([]), inference_substrate_class ('no_model_load'), verifier_is_oracle (false),\
    \ runner_identity, phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference, wiki_online_predictions_ready_score,\
    \ stream_item_count (360), block_count (12), block_size (30), test300_label_access_count (0), e2e020_exit73_resume_max_abs_diff\
    \ (0.0), pace_shadow_summary, cost_aware_aci_shadow_summary, online_prediction_seal_reference, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10001_v843_wiki_shifted_self_learning.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp10002-wiki-decision-audit
  title: 'Exp10002: Authenticate Exp10000/Exp10001 seals, open Exp9994 100%-official-split lettucedetect-wikipedia TEST300
    labels & character spans once (N=300, 10,000 paired bootstrap draws, seed=9994), audit Long-Context Contradiction GAP-ORACLE-DISTINCT,
    TOUCKAN alpha=0.10 FST-CP replication, symmetric CGM energy vs prob control, Smoothed Conformal Testing (2611.27315) vs
    CiteGuard Span-FDR, token/span localization, 12-source transfer (FEVER vs ACL), shifted self-learning, AND 13-benchmark
    Mycelium meta-synthesis update (N=3,800)'
  phase: 3
  track: evaluation
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 16
  per_unit_rows: true
  milestone: 2026.12.843
  deliverable: results/experiment_10002_v843_wiki_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9999-wiki-admission
    artifact_field: wiki_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10000-wiki-prospective-energy
    artifact_field: wiki_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp10001-wiki-shifted-self-learning
    artifact_field: wiki_online_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\nExp10000 sealed all 23 static/transfer item arms + 3 token/span heads and Pure-CAL240 certification lanes\
    \ (including Smoothed Conformal Testing 2611.27315) and Exp10001 sealed post-stream shifted self-learning predictions\
    \ on lettucedetect-wikipedia. Exp10002 performs the single pre-registered opening of Exp9994's 100%-official-split TEST300\
    \ vault (N=300) and updates Exp9989's 12-benchmark Mycelium meta-synthesis (sha256:e15552c5f529415d772467dfb5990a96b8971655d4733281ad10013d4d95eb37)\
    \ to 13 benchmarks (N=3,800, separating L_pad=512 vs L_pad=1024 and grounded long-context contradiction).\n\nEXISTING\
    \ CODE TO READ FIRST:\n- python/carnot/reporting/acl_decision_audit_9989.py (or exact Exp9989 module in results/experiment_9989_v842_acl_decision_audit.json\
    \ code_references — READ-ONLY passed V842 reference)\n- scripts/experiments/experiment_9989_v842_acl_decision_audit.py\
    \ (READ-ONLY)\n- tests/python/test_v842_acl_decision_audit_9989.py (READ-ONLY)\n\nTASK:\nAuthenticate upstream seals strictly\
    \ before opening TEST300 labels/spans once, compute all pre-registered paired bootstrap contrasts (10,000 draws, seed=9994),\
    \ and produce the 13-benchmark Mycelium meta-synthesis update (N=3,800, zero re-fitting).\n1. Create ONLY new V843-owned\
    \ files:\n   - openspec/capabilities/v843-wiki-decision-audit-10002/spec.md\n   - python/carnot/reporting/wiki_decision_audit_10002.py\n\
    \   - scripts/experiments/experiment_10002_v843_wiki_decision_audit.py\n   - tests/python/test_v843_wiki_decision_audit_10002.py\n\
    2. Record authentication_monotonic_timestamp_ns strictly BEFORE label_open_monotonic_timestamp_ns, verifying Exp9999/Exp10000/Exp10001\
    \ seal SHA256s before decrypting/reading Exp9994's TEST300 evaluator vault.\n3. Audit all pre-registered scientific hypotheses\
    \ with paired 10,000-draw percentile bootstrap (seed=9994, independent TEST300 context sampling unit):\n   - Primary GAP-ORACLE-DISTINCT\
    \ contrast: localized_contrastive_energy vs matched probability_length_rich (both AUROC and Brier, CI95 excluding 0 required\
    \ for prospective_energy_increment_score=1; emit honest null if not met).\n   - V842 replication tests: (a) touckan_energy\
    \ vs localized_contrastive_energy and Pure-CAL240 Primary-First FST-CP alpha=0.10 certification; (b) symmetric cgm_semantic_energy\
    \ vs cgm_prob_control; (c) token_contrastive_energy vs token_prob_entropy and token_combined pooled token/span AUROC &\
    \ AUPRC; (d) deterministic tie-block Smoothed Conformal Testing (arXiv:2611.27315) vs discrete CiteGuard BH/BY Span-FDR\
    \ empirical FDP & discovery count on CAL240 -> TEST300.\n   - 12-source transfer audit (FEVER short-context Wikipedia\
    \ vs ACL long-context LettuceDetect vs README vs Summ) and length-tertile breakdown (including <=512 vs >512 token slices).\n\
    \   - Online shifted self-learning audit (FEVER-warm vs ACL-warm adaptive energy vs matched online probability control\
    \ and KAN-CL).\n   - 13-benchmark SHA256-authenticated Mycelium random-effects (DerSimonian-Laird) meta-synthesis update\
    \ (N=3,800; pooling V828-V842 + V843 Wikipedia, zero re-fitting, explicit L_pad=512 k=11 vs L_pad=1024 k=2 comparison,\
    \ leave-one-benchmark-out sensitivity, and dependency caveats).\n4. Emit honest verdict_class ('positive' ONLY if primary\
    \ GAP-ORACLE-DISTINCT win criterion passes with CI95 excluding 0 on both AUROC and Brier; otherwise honest 'null'). Never\
    \ overclaim descriptive meta-pooling as an independent win.\n5. VALIDATION GATE POLICY (gate_policy = current_milestone_only_v1):\n\
    - Compute every *_ready_score strictly from checks of code created or changed in milestone 2026.12.843 plus every existing\
    \ test importing a changed module via AST import inspection. Never modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any older milestone file.\n- Run repository health tests ONLY AFTER all gating checks with a hard time limit (<=600s)\
    \ and record required field health_run (what ran, every failure, every timeout). A health_run result never alters a gate,\
    \ verdict, or score.\n- Wall-clock timings are reported measurements only (never pass/fail assertions, except the external\
    \ Victris 1000 ms reply budget).\n- Unified verifier_check predicate (required on every task, unit-tested across all 4\
    \ severity branches: clean -1, info-only 0, warning 1, critical 2): pass iff not timed_out and loaded and max_severity\
    \ <= 0 and warning_count == 0 and critical_count == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n\
    - Mandatory methodology provenance (Step 6 fix for V842 Exp9990): emit explicit top-level integer random_seed and reproducibility_checksum\
    \ ('sha256:...') on EVERY artifact and explicitly assert isinstance(payload['random_seed'], int) and payload['reproducibility_checksum'].startswith('sha256:')\
    \ in owned unit tests.\n- Strict mypy direct-import rule: import every helper directly from its defining module. Run mypy\
    \ --config-file=/dev/null --strict --follow-imports=silent --ignore-missing-imports cleanly with exit code 0.\n- Explicitly\
    \ assert milestone == '2026.12.843', exact task_id, and exact experiment_id in owned unit tests.\n- Emit fine-grained\
    \ runner-entry append-only monotonic phase_timings_s (launch, input_load, compute, owned_gates, cold_replay, artifact_gates,\
    \ health_run, publication), explicit task_timestamps (started_at_utc, ended_at_utc, wall_time_s), and task_clock_reference.\n\
    - Emit target_model provenance, gate_policy = 'current_milestone_only_v1', verdict_class (closed enum: positive | circular_positive\
    \ | null | blocked | disqualified | partial — never use partial for external upstream blocks), honest_verdict, gate_check_summary,\
    \ rows, per_unit_rows, runner_identity, and phase_timing_basis.\n\nCONCRETE STEPS:\n1. Initialize fine-grained monotonic\
    \ runner-entry phase clocks and emit a flushed startup progress line.\n2. Read the V842 Exp9989 reference files and write\
    \ openspec/capabilities/v843-wiki-decision-audit-10002/spec.md.\n3. Implement python/carnot/reporting/wiki_decision_audit_10002.py\
    \ and scripts/experiments/experiment_10002_v843_wiki_decision_audit.py in <=200-line chunks using direct imports, explicit\
    \ random_seed=9994 + reproducibility_checksum, and unified verifier_check. Print flushed progress lines before/after seal\
    \ authentication, bootstrap draws, span localization, and 13-benchmark Mycelium pooling.\n4. Write tests/python/test_v843_wiki_decision_audit_10002.py\
    \ reaching 100.0 percent owned statement coverage (asserting milestone=='2026.12.843', exact task_id, exact experiment_id,\
    \ integer random_seed, sha256 reproducibility_checksum, all 4 verifier_check branches, monotonic auth-before-open invariant,\
    \ Smoothed Conformal Testing vs discrete CiteGuard Span-FDR, 13-benchmark DerSimonian-Laird math, and tamper rejection).\n\
    5. Run owned pytest + coverage, ruff, format, strict mypy, spec coverage, cold replay, adversarial_verify.py, row lint,\
    \ then bounded health_run (<=600s). Print flushed progress lines before and after every check.\n- Emit a flushed progress\
    \ line (print(..., flush=True)) at every phase boundary, before and after every minute-scale call (model load, GPU forward\
    \ pass, benchmark, pytest, mypy, cargo, adversarial_verify), and inside every long loop at least once every 60 seconds\
    \ so no silence gap reaches 600 seconds.\n- Write any file longer than 200 lines in chunks of at most 200 lines across\
    \ multiple tool calls, with a short progress message between calls.\n- Stop measurement by 3300 seconds elapsed so 1200\
    \ seconds remain for verification and 300 seconds remain for publication inside the 4800-second hard cap.\n\nREQUIRED\
    \ ARTIFACT FIELDS:\nexperiment_id (10002), task_id ('exp10002-wiki-decision-audit'), milestone ('2026.12.843'), gate_policy\
    \ ('current_milestone_only_v1'), random_seed (9994), reproducibility_checksum, verdict_class, honest_verdict, health_run,\
    \ target_model, MODEL_SPECS ([]), inference_substrate_class ('no_model_load'), verifier_is_oracle (false), runner_identity,\
    \ phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference, wiki_audit_complete_score, prospective_energy_increment_score,\
    \ independent_generalization_score, shifted_learning_signal_score, pure_cal_primary_fst_certified_alpha01_score, authentication_monotonic_timestamp_ns,\
    \ label_open_monotonic_timestamp_ns, bootstrap_draws (10000), static_arm_metrics, paired_bootstrap_contrasts, cgm_secondary_contrast,\
    \ online_arm_metrics, online_bootstrap_contrasts, token_localization_summary, smoothed_ct_vs_citeguard_span_fdr, pure_cal240_primary_first_fst_cp_test300,\
    \ length_tertile_breakdown, thirteen_benchmark_mycelium_meta_update, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\
    \nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10002_v843_wiki_decision_audit.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp10003-wiki-complete-cost
  title: 'Exp10003: Benchmark qualified native flash_attn=True L_pad=1024 complete-service cost on lettucedetect-wikipedia
    across 3 fresh GPU1 processes (first 100 sealed TEST300 items, 600 live forwards, 0.0 drift, 100% native parity, fixing
    V842 Exp9990 missing random_seed with explicit random_seed=10003 & reproducibility_checksum unit-tested, direct-import
    strict mypy, controlled shared-prep A/B 0.0 diff, task-linked GPU telemetry & runner-entry phase spans), measure V843
    overhead, and map 2026 HW/Rust leads'
  phase: 4
  track: infrastructure
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 24
  per_unit_rows: true
  milestone: 2026.12.843
  deliverable: results/experiment_10003_v843_wiki_complete_cost.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9993-contract
    artifact_field: v842_pad1024_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp10000-wiki-prospective-energy
    artifact_field: wiki_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp10001-wiki-shifted-self-learning
    artifact_field: wiki_online_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\nIn V842, Exp9990 (results/experiment_9990_v842_acl_complete_cost.json, sha256:ac6e669653b492c45a1380228d2ca358c5b5f3f62c6c234fca1abc2bd0454274)\
    \ passed ALL 10 technical gates (0.0 drift, 100% native parity, 3.246x frozen-LLM Amdahl ceiling, 7.638s mean cold load,\
    \ 0.765s shared-prep savings, 100.0% owned coverage, strict mypy clean) and disqualified SOLELY on verifier_check (METHODOLOGY_MISSING\
    \ severity=warn: missing top-level random_seed).\nExp10003 fixes that exact 1-field omission mechanically (explicit top-level\
    \ random_seed=10003 and reproducibility_checksum asserted in owned unit tests!) and qualifies native flash_attn=True L_pad=1024\
    \ complete-service cost on lettucedetect-wikipedia.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/acl_complete_cost_9990.py\
    \ (or exact Exp9990 module in results/experiment_9990_v842_acl_complete_cost.json code_references — READ-ONLY diagnostic\
    \ reference; DO NOT copy missing random_seed)\n- scripts/experiments/experiment_9990_v842_acl_complete_cost.py (READ-ONLY)\n\
    - tests/python/test_v842_acl_complete_cost_9990.py (READ-ONLY)\n\nTASK:\nBenchmark qualified native L_pad=1024 complete-service\
    \ cost on lettucedetect-wikipedia across 3 fresh GPU1 processes (first 100 sealed TEST300 items, 600 live forwards, generated_tokens=0,\
    \ zero label/span access).\n1. Create ONLY new V843-owned files:\n   - openspec/capabilities/v843-wiki-complete-cost-10003/spec.md\n\
    \   - python/carnot/reporting/wiki_complete_cost_10003.py\n   - scripts/experiments/experiment_10003_v843_wiki_complete_cost.py\n\
    \   - tests/python/test_v843_wiki_complete_cost_10003.py\n2. Authenticate Exp9981 L_pad=1024 runtime, Exp9994 public_roster.json,\
    \ Exp10000 fitted heads, and Exp10001 online heads by SHA256. Never read Exp9994 evaluator vault (test300_label_access_count=0,\
    \ test300_span_access_count=0).\n3. Run 3 fresh GPU1 worker subprocesses (CUDA_VISIBLE_DEVICES=1 under exclusive GpuLease,\
    \ concurrent_model_count=1, runner_selection='single_gpu_leased_gpu1', generated_tokens=0) over the first 100 TEST300\
    \ items (600 live forwards):\n   - Prove 0.0 cross-process drift and 100.0% native decision parity against Exp10000 sealed\
    \ predictions.\n   - Measure controlled shared-prep A/B (uncached vs reused vs uncached, verifying 0.0 deterministic feature\
    \ diff), cold model load vs persistent-model amortization, frozen-LLM Amdahl ceilings, and V843 Smoothed Conformal Testing\
    \ / PACE / Cost-Aware ACI / CPV overhead.\n   - Capture explicit task-linked nvidia-smi gpu_telemetry and fine-grained\
    \ runner-entry monotonic phase spans.\n4. Update the 2026 external hardware/solver operation map (CAffNet 2605.24437,\
    \ Screened HardNet++ Dec 2026, Energy Minimization Search Dec 2026, OmnAI-Lab/spilled-energy, KANELÉ FPGA'26 Best Paper,\
    \ Anechoic Onsager FPGA Ising 2610.13368, PUBO Versal FPGA 2610.40522, Extropic Z1/Z1T/THRML/Torx/Thermalizers, Logical\
    \ Intelligence Kona 1.0/Aleph) with explicit boundary: external leads only, zero local FPGA, ASIC, NPU, or TSU speedup\
    \ claims.\n5. CRITICAL STEP-6 FIX FOR EXP9990: Emit top-level integer random_seed=10003 and sha256 reproducibility_checksum\
    \ on the published artifact, and explicitly assert BOTH in tests/python/test_v843_wiki_complete_cost_10003.py plus run\
    \ scripts/adversarial_verify.py --json against the candidate artifact with unified verifier_check!\n6. VALIDATION GATE\
    \ POLICY (gate_policy = current_milestone_only_v1):\n- Compute every *_ready_score strictly from checks of code created\
    \ or changed in milestone 2026.12.843 plus every existing test importing a changed module via AST import inspection. Never\
    \ modify python/carnot/reporting/historical_contract_inputs.py or any older milestone file.\n- Run repository health tests\
    \ ONLY AFTER all gating checks with a hard time limit (<=600s) and record required field health_run (what ran, every failure,\
    \ every timeout). A health_run result never alters a gate, verdict, or score.\n- Wall-clock timings are reported measurements\
    \ only (never pass/fail assertions, except the external Victris 1000 ms reply budget).\n- Unified verifier_check predicate\
    \ (required on every task, unit-tested across all 4 severity branches: clean -1, info-only 0, warning 1, critical 2):\
    \ pass iff not timed_out and loaded and max_severity <= 0 and warning_count == 0 and critical_count == 0 and all flags\
    \ have severity == 'info' and exit_code in (0, 1).\n- Mandatory methodology provenance (Step 6 fix for V842 Exp9990):\
    \ emit explicit top-level integer random_seed and reproducibility_checksum ('sha256:...') on EVERY artifact and explicitly\
    \ assert isinstance(payload['random_seed'], int) and payload['reproducibility_checksum'].startswith('sha256:') in owned\
    \ unit tests.\n- Strict mypy direct-import rule: import every helper directly from its defining module. Run mypy --config-file=/dev/null\
    \ --strict --follow-imports=silent --ignore-missing-imports cleanly with exit code 0.\n- Explicitly assert milestone ==\
    \ '2026.12.843', exact task_id, and exact experiment_id in owned unit tests.\n- Emit fine-grained runner-entry append-only\
    \ monotonic phase_timings_s (launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication),\
    \ explicit task_timestamps (started_at_utc, ended_at_utc, wall_time_s), and task_clock_reference.\n- Emit target_model\
    \ provenance, gate_policy = 'current_milestone_only_v1', verdict_class (closed enum: positive | circular_positive | null\
    \ | blocked | disqualified | partial — never use partial for external upstream blocks), honest_verdict, gate_check_summary,\
    \ rows, per_unit_rows, runner_identity, and phase_timing_basis.\n\nCONCRETE STEPS:\n1. Initialize fine-grained monotonic\
    \ runner-entry phase clocks and emit a flushed startup progress line.\n2. Read the V842 Exp9990 reference files and write\
    \ openspec/capabilities/v843-wiki-complete-cost-10003/spec.md.\n3. Implement python/carnot/reporting/wiki_complete_cost_10003.py\
    \ and scripts/experiments/experiment_10003_v843_wiki_complete_cost.py in <=200-line chunks using direct imports, explicit\
    \ random_seed=10003 + reproducibility_checksum, and unified verifier_check. Print flushed progress lines before/after\
    \ each fresh GPU1 process and every 20 items inside each process.\n4. Write tests/python/test_v843_wiki_complete_cost_10003.py\
    \ reaching 100.0 percent owned statement coverage (asserting milestone=='2026.12.843', exact task_id, exact experiment_id,\
    \ integer random_seed==10003, sha256 reproducibility_checksum, all 4 verifier_check branches, 0.0 shared-prep diff, zero\
    \ label/span access, and tamper rejection).\n5. Run owned pytest + coverage, ruff, format, strict mypy, spec coverage,\
    \ cold replay, adversarial_verify.py, row lint, then bounded health_run (<=600s). Print flushed progress lines before\
    \ and after every check.\n- Emit a flushed progress line (print(..., flush=True)) at every phase boundary, before and\
    \ after every minute-scale call (model load, GPU forward pass, benchmark, pytest, mypy, cargo, adversarial_verify), and\
    \ inside every long loop at least once every 60 seconds so no silence gap reaches 600 seconds.\n- Write any file longer\
    \ than 200 lines in chunks of at most 200 lines across multiple tool calls, with a short progress message between calls.\n\
    - Stop measurement by 3300 seconds elapsed so 1200 seconds remain for verification and 300 seconds remain for publication\
    \ inside the 4800-second hard cap.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10003), task_id ('exp10003-wiki-complete-cost'),\
    \ milestone ('2026.12.843'), gate_policy ('current_milestone_only_v1'), random_seed (10003), reproducibility_checksum,\
    \ verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS (['unsloth/Qwen3.8-27B-GGUF']), inference_substrate_class\
    \ ('model_load_no_generation'), generated_tokens (0), verifier_is_oracle (false), runner_identity, phase_timing_basis,\
    \ phase_timings_s, task_timestamps, task_clock_reference, gpu_telemetry, gpu_monitor_available, concurrent_model_count\
    \ (1), runner_selection ('single_gpu_leased_gpu1'), service_cost_ready_score, adaptation_cost_ready_score, cost_inventory_ready_score,\
    \ total_live_forwards (600), process_count (3), test300_label_access_count (0), test300_span_access_count (0), cross_process_max_abs_drift\
    \ (0.0), native_decision_parity_rate (1.0), amdahl_ceiling_summary, persistent_model_amortization_summary, prep_reuse_ab_summary,\
    \ external_hardware_solver_map, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10003_v843_wiki_complete_cost.py --date {date}.\
    \ Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp10004-wiki-rust-parity
  title: 'Exp10004: Implement TAUTOLOGY-clean zero-unsafe pure-Rust lettucedetect-wikipedia 23-head item scorer (incl. CGM
    energy, TOUCKAN [2610.29909], & 12-source transfer) plus token/span localization & Pure-CAL240 FST-CP / Smoothed Conformal
    Testing (2611.27315) / CiteGuard / HG-CRC / DS-CP / CSA / CLIFT / e-Closure parity in crates/carnot-core/src/bin/contrastive_energy_10004.rs
    proving <=1e-12 float64 parity across all 900 items'
  phase: 4
  track: rust-parity
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 16
  per_unit_rows: true
  milestone: 2026.12.843
  deliverable: results/experiment_10004_v843_wiki_rust_parity.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9999-wiki-admission
    artifact_field: wiki_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10000-wiki-prospective-energy
    artifact_field: wiki_static_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\nAdvances FR-05, FR-08, NFR-01, and NFR-02 to lettucedetect-wikipedia (900 items, 23 item heads including\
    \ TOUCKAN 2610.29909 and all 12-source zero-shot transfer heads, 3 token/span localization heads, and Pure-CAL240 FST-CP\
    \ + Smoothed Conformal Testing 2611.27315 + CiteGuard + HG-CRC + DS-CP + CSA + CLIFT + e-Closure). In V842, Exp9991 (sha256:68bc90c6db77298f9f0978175ad1323887256f9fec5e7fb4030d0c2b52436387)\
    \ achieved 7.77e-16 item parity, 3.33e-16 token parity, 0 unsafe blocks, and 3.00x descriptive batch speedup.\n\nEXISTING\
    \ CODE TO READ FIRST:\n- crates/carnot-core/src/bin/contrastive_energy_9991.rs (READ-ONLY passed V842 Rust reference)\n\
    - python/carnot/reporting/acl_rust_parity_9991.py (or exact Exp9991 module in results/experiment_9991_v842_acl_rust_parity.json\
    \ code_references — READ-ONLY)\n- scripts/experiments/experiment_9991_v842_acl_rust_parity.py (READ-ONLY)\n- tests/python/test_v842_acl_rust_parity_9991.py\
    \ (READ-ONLY)\n\nTASK:\nBuild a zero-unsafe pure-Rust binary scoring all 900 admitted lettucedetect-wikipedia items across\
    \ all 23 item heads, 3 token/span heads, and all Pure-CAL240 lanes including Smoothed Conformal Testing (2611.27315),\
    \ proving <=1e-12 float64 parity and 100% decision agreement with zero label access.\n1. Create ONLY new V843-owned files:\n\
    \   - openspec/capabilities/v843-wiki-rust-parity-10004/spec.md\n   - crates/carnot-core/src/bin/contrastive_energy_10004.rs\n\
    \   - python/carnot/reporting/wiki_rust_parity_10004.py\n   - scripts/experiments/experiment_10004_v843_wiki_rust_parity.py\n\
    \   - tests/python/test_v843_wiki_rust_parity_10004.py\n2. Enforce #![forbid(unsafe_code)] in contrastive_energy_10004.rs\
    \ (unsafe_block_count=0). Run cargo fmt --check, cargo clippy -p carnot-core --bin contrastive_energy_10004 -- -D warnings,\
    \ cargo test -p carnot-core --bin contrastive_energy_10004, and cargo build --release -p carnot-core --bin contrastive_energy_10004.\n\
    3. Verify <=1e-12 float64 parity and 1.0 decision_agreement_rate across all 900 items, all 23 item heads, all 3 token/span\
    \ heads, and all Pure-CAL240 certification lanes (including deterministic tie-block Smoothed Conformal Testing 2611.27315).\
    \ Keep a SINGLE top-level max_abs_prob_diff_all_heads plus nested parity_breakdown (TAUTOLOGY-clean; never duplicate identical\
    \ float64 ULP fields at top level). Keep label_access_count == 0. Report descriptive_batch_speedup_x as a measurement\
    \ only (never a pass/fail gate).\n4. VALIDATION GATE POLICY (gate_policy = current_milestone_only_v1):\n- Compute every\
    \ *_ready_score strictly from checks of code created or changed in milestone 2026.12.843 plus every existing test importing\
    \ a changed module via AST import inspection. Never modify python/carnot/reporting/historical_contract_inputs.py or any\
    \ older milestone file.\n- Run repository health tests ONLY AFTER all gating checks with a hard time limit (<=600s) and\
    \ record required field health_run (what ran, every failure, every timeout). A health_run result never alters a gate,\
    \ verdict, or score.\n- Wall-clock timings are reported measurements only (never pass/fail assertions, except the external\
    \ Victris 1000 ms reply budget).\n- Unified verifier_check predicate (required on every task, unit-tested across all 4\
    \ severity branches: clean -1, info-only 0, warning 1, critical 2): pass iff not timed_out and loaded and max_severity\
    \ <= 0 and warning_count == 0 and critical_count == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n\
    - Mandatory methodology provenance (Step 6 fix for V842 Exp9990): emit explicit top-level integer random_seed and reproducibility_checksum\
    \ ('sha256:...') on EVERY artifact and explicitly assert isinstance(payload['random_seed'], int) and payload['reproducibility_checksum'].startswith('sha256:')\
    \ in owned unit tests.\n- Strict mypy direct-import rule: import every helper directly from its defining module. Run mypy\
    \ --config-file=/dev/null --strict --follow-imports=silent --ignore-missing-imports cleanly with exit code 0.\n- Explicitly\
    \ assert milestone == '2026.12.843', exact task_id, and exact experiment_id in owned unit tests.\n- Emit fine-grained\
    \ runner-entry append-only monotonic phase_timings_s (launch, input_load, compute, owned_gates, cold_replay, artifact_gates,\
    \ health_run, publication), explicit task_timestamps (started_at_utc, ended_at_utc, wall_time_s), and task_clock_reference.\n\
    - Emit target_model provenance, gate_policy = 'current_milestone_only_v1', verdict_class (closed enum: positive | circular_positive\
    \ | null | blocked | disqualified | partial — never use partial for external upstream blocks), honest_verdict, gate_check_summary,\
    \ rows, per_unit_rows, runner_identity, and phase_timing_basis.\n\nCONCRETE STEPS:\n1. Initialize fine-grained monotonic\
    \ runner-entry phase clocks and emit a flushed startup progress line.\n2. Read the V842 Exp9991 Rust and Python reference\
    \ files and write openspec/capabilities/v843-wiki-rust-parity-10004/spec.md.\n3. Implement crates/carnot-core/src/bin/contrastive_energy_10004.rs,\
    \ python/carnot/reporting/wiki_rust_parity_10004.py, and scripts/experiments/experiment_10004_v843_wiki_rust_parity.py\
    \ in <=200-line chunks using direct imports, explicit random_seed=10004 + reproducibility_checksum, and unified verifier_check.\
    \ Print flushed progress lines before/after cargo build/test/clippy and batch scoring.\n4. Write tests/python/test_v843_wiki_rust_parity_10004.py\
    \ reaching 100.0 percent owned statement coverage (asserting milestone=='2026.12.843', exact task_id, exact experiment_id,\
    \ integer random_seed, sha256 reproducibility_checksum, all 4 verifier_check branches, 0 unsafe blocks, <=1e-12 parity,\
    \ Smoothed Conformal Testing parity, zero label access, and tamper rejection).\n5. Run owned pytest + coverage, ruff,\
    \ format, strict mypy, spec coverage, cold replay, adversarial_verify.py, row lint, then bounded health_run (<=600s).\
    \ Print flushed progress lines before and after every check.\n- Emit a flushed progress line (print(..., flush=True))\
    \ at every phase boundary, before and after every minute-scale call (model load, GPU forward pass, benchmark, pytest,\
    \ mypy, cargo, adversarial_verify), and inside every long loop at least once every 60 seconds so no silence gap reaches\
    \ 600 seconds.\n- Write any file longer than 200 lines in chunks of at most 200 lines across multiple tool calls, with\
    \ a short progress message between calls.\n- Stop measurement by 3300 seconds elapsed so 1200 seconds remain for verification\
    \ and 300 seconds remain for publication inside the 4800-second hard cap.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id\
    \ (10004), task_id ('exp10004-wiki-rust-parity'), milestone ('2026.12.843'), gate_policy ('current_milestone_only_v1'),\
    \ random_seed (10004), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS\
    \ ([]), inference_substrate_class ('no_model_load'), verifier_is_oracle (false), runner_identity, phase_timing_basis,\
    \ phase_timings_s, task_timestamps, task_clock_reference, wiki_rust_parity_ready_score, item_count (900), head_count (23),\
    \ token_head_count (3), max_abs_prob_diff_all_heads, token_max_abs_diff, decision_agreement_rate, unsafe_block_count (0),\
    \ descriptive_batch_speedup_x, parity_breakdown, label_access_count (0), rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10004_v843_wiki_rust_parity.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp10005-capstone
  title: 'Exp10005: Unconditionally reconcile all 13 V843 outcomes (Exp9993-Exp10005), recompute stable G1-G4 via publication_gate.py
    --json, preserve V789-V842 lineage read-only (54 milestones), emit fine-grained subphase profiling separating compute
    vs owned_gates vs cold_replay vs health_run, integrate lettucedetect-wikipedia 100%-official-holdout audit, Smoothed Conformal
    Testing (2611.27315), qualified native L_pad=1024 cost, 23-head Rust parity, and 13-benchmark Mycelium synthesis (N=3,800),
    assert milestone==2026.12.843 & task_id identity on every row, and freeze honest continuation boundaries for V844'
  phase: 4
  track: synthesis
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.843
  deliverable: results/experiment_10005_v843_capstone.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prior_failures:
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
  prompt: "CONTEXT:\nUnconditional V843 milestone capstone reconciling all 13 outcomes (Exp9993-Exp10005) under gate_policy\
    \ = current_milestone_only_v1, preserving V789-V842 lineage read-only (historical_lineage_count=54), recomputing stable\
    \ G1-G4 via scripts/publication_gate.py --json (never redefining publication gates), and freezing honest continuation\
    \ boundaries for V844.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v842_capstone.py (or exact Exp9992 module\
    \ in results/experiment_9992_v842_capstone.json code_references — READ-ONLY passed V842 reference)\n- scripts/experiments/experiment_9992_v842_capstone.py\
    \ (READ-ONLY)\n- tests/python/test_v842_capstone_9992.py (READ-ONLY)\n- openspec/change-proposals/v842-capstone-inputs.json\
    \ (READ-ONLY)\n\nTASK:\nUnconditionally reconcile all 13 V843 outcomes (Exp9993-Exp10005) regardless of upstream pass/null/block/disqualification\
    \ state.\n1. Create ONLY new V843-owned files:\n   - openspec/capabilities/v843-capstone-10005/spec.md\n   - openspec/change-proposals/v843-capstone-inputs.json\n\
    \   - python/carnot/reporting/v843_capstone.py\n   - scripts/experiments/experiment_10005_v843_capstone.py\n   - tests/python/test_v843_capstone_10005.py\n\
    2. Authenticate all 12 preceding V843 artifacts (Exp9993-Exp10004) plus V842 capstone Exp9992 (sha256:d70889114f0405a3295c22150ec03f0b282a2094e8e5f96165010fa6e9f8f4b1)\
    \ and v842-capstone-inputs.json (sha256:5e5df4ae265b0c68441e7db85f4576fb1bc3ace6e81f4a1670f8c59e38c4d089) by SHA256. Assert\
    \ milestone == '2026.12.843', exact task_id, exact experiment_id, and explicit integer random_seed on every V843 row.\n\
    3. Recompute stable G1-G4 via scripts/publication_gate.py --json without inventing a replacement blocker count. Keep primary\
    \ JSON strictly <10 MB via hashed sidecars.\n4. Summarize retained L_pad=1024 runtime (Exp9981), lettucedetect-wikipedia\
    \ 100%-official-split cohort/shards/admission, static/transfer/token/Smoothed-CT/audit outcomes, 13-benchmark Mycelium\
    \ synthesis (N=3,800), cross-length vs cross-domain shifted self-learning (FEVER vs ACL -> Wikipedia with PACE shadow),\
    \ Victris v44, qualified native L_pad=1024 complete-service cost, and 23-head zero-unsafe pure-Rust parity, and freeze\
    \ honest continuation boundaries for V844 (never declaring partial for external upstream blocks — use blocked if any upstream\
    \ task was blocked/missing, else positive reconciliation when all reconciliation gates pass).\n5. VALIDATION GATE POLICY\
    \ (gate_policy = current_milestone_only_v1):\n- Compute every *_ready_score strictly from checks of code created or changed\
    \ in milestone 2026.12.843 plus every existing test importing a changed module via AST import inspection. Never modify\
    \ python/carnot/reporting/historical_contract_inputs.py or any older milestone file.\n- Run repository health tests ONLY\
    \ AFTER all gating checks with a hard time limit (<=600s) and record required field health_run (what ran, every failure,\
    \ every timeout). A health_run result never alters a gate, verdict, or score.\n- Wall-clock timings are reported measurements\
    \ only (never pass/fail assertions, except the external Victris 1000 ms reply budget).\n- Unified verifier_check predicate\
    \ (required on every task, unit-tested across all 4 severity branches: clean -1, info-only 0, warning 1, critical 2):\
    \ pass iff not timed_out and loaded and max_severity <= 0 and warning_count == 0 and critical_count == 0 and all flags\
    \ have severity == 'info' and exit_code in (0, 1).\n- Mandatory methodology provenance (Step 6 fix for V842 Exp9990):\
    \ emit explicit top-level integer random_seed and reproducibility_checksum ('sha256:...') on EVERY artifact and explicitly\
    \ assert isinstance(payload['random_seed'], int) and payload['reproducibility_checksum'].startswith('sha256:') in owned\
    \ unit tests.\n- Strict mypy direct-import rule: import every helper directly from its defining module. Run mypy --config-file=/dev/null\
    \ --strict --follow-imports=silent --ignore-missing-imports cleanly with exit code 0.\n- Explicitly assert milestone ==\
    \ '2026.12.843', exact task_id, and exact experiment_id in owned unit tests.\n- Emit fine-grained runner-entry append-only\
    \ monotonic phase_timings_s (launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication),\
    \ explicit task_timestamps (started_at_utc, ended_at_utc, wall_time_s), and task_clock_reference.\n- Emit target_model\
    \ provenance, gate_policy = 'current_milestone_only_v1', verdict_class (closed enum: positive | circular_positive | null\
    \ | blocked | disqualified | partial — never use partial for external upstream blocks), honest_verdict, gate_check_summary,\
    \ rows, per_unit_rows, runner_identity, and phase_timing_basis.\n\nCONCRETE STEPS:\n1. Initialize fine-grained monotonic\
    \ runner-entry phase clocks and emit a flushed startup progress line.\n2. Read the V842 Exp9992 reference files and write\
    \ openspec/capabilities/v843-capstone-10005/spec.md and openspec/change-proposals/v843-capstone-inputs.json.\n3. Implement\
    \ python/carnot/reporting/v843_capstone.py and scripts/experiments/experiment_10005_v843_capstone.py in <=200-line chunks\
    \ using direct imports, explicit random_seed=10005 + reproducibility_checksum, and unified verifier_check. Print flushed\
    \ progress lines after each chunk.\n4. Write tests/python/test_v843_capstone_10005.py reaching 100.0 percent owned statement\
    \ coverage (asserting milestone=='2026.12.843', exact task_id, exact experiment_id, integer random_seed, sha256 reproducibility_checksum,\
    \ all 4 verifier_check branches, 13-row identity enforcement, G1-G4 passthrough, <10 MB primary guard, and tamper rejection).\n\
    5. Run owned pytest + coverage, ruff, format, strict mypy, spec coverage, cold replay, adversarial_verify.py, row lint,\
    \ then bounded health_run (<=600s). Print flushed progress lines before and after every check.\n- Emit a flushed progress\
    \ line (print(..., flush=True)) at every phase boundary, before and after every minute-scale call (model load, GPU forward\
    \ pass, benchmark, pytest, mypy, cargo, adversarial_verify), and inside every long loop at least once every 60 seconds\
    \ so no silence gap reaches 600 seconds.\n- Write any file longer than 200 lines in chunks of at most 200 lines across\
    \ multiple tool calls, with a short progress message between calls.\n- Stop measurement by 3300 seconds elapsed so 1200\
    \ seconds remain for verification and 300 seconds remain for publication inside the 4800-second hard cap.\n\nREQUIRED\
    \ ARTIFACT FIELDS:\nexperiment_id (10005), task_id ('exp10005-capstone'), milestone ('2026.12.843'), gate_policy ('current_milestone_only_v1'),\
    \ random_seed (10005), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS\
    \ ([]), inference_substrate_class ('no_model_load'), verifier_is_oracle (false), runner_identity, phase_timing_basis,\
    \ phase_timings_s, task_timestamps, task_clock_reference, reconciliation_ready_score, g1, g2, g3, g4, paper_ready, unmet_gates,\
    \ identity_issues, authentication_issues, historical_lineage_count (54), pad1024_runtime_summary, wiki_cohort_and_shards_summary,\
    \ wiki_science_summary, thirteen_benchmark_mycelium_summary, shifted_learning_summary, wiki_cost_summary, wiki_rust_parity_summary,\
    \ victris_summary, outcome_rows, continuation_decisions, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\
    \nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10005_v843_capstone.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
```
