# Carnot Research Roadmap v855: V854 7/8 Retained Assets (Triple Runtimes C0/C3/C2, Dual Native C2 Costs Exp10106/Exp10138, Four C2 Rust Parities Exp10093/10120/10121/10139, Passed MuSR Shard Exp10145 / Admission Exp10146 / Shifted Self-Learning Exp10148, Unopened HaluEval/summarization-Long Authority Exp10153, & 20-Source Transfer Heads Exp10135-Exp9799), Clean TAUR-Lab/MuSR Closure (31-Arm Prospective Static Seal Fixing Exp10147 duration_s + CIC 2607.04430, Sealed TEST90 Audit, 3rd-Family Native MuSR C2 Cost + 2607.16183/2506.15121/2602.15985 Map, & Zero-Unsafe 31-Head Pure-Rust Parity), Full HaluEval/summarization-Long Zero-Shift C2 Replication (2x300 Shards, 600-Item Admission with 2605.18909 Decoupling, 32-Arm Prospective Energy + CIC, Shifted Self-Learning with 2511.12828 KAN-Forgetting Shadow, & Sealed TEST180 Audit), Landmark 22-Benchmark 4-Family-C2 & Short-vs-Long Synthesis (V828-V855, N=5,690, Exact C0 k=13 / C3 k=3 / C2 k=6), and Victris v56 (CIC / KAN-Forgetting / Thermo-Decoupling / Equilibrium-Thermo)

**Milestone:** 2026.12.855
**Created:** 2026-12-12 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.12.854 (`experiments_completed=8` in `results/operational_retro_2026_12_854.json`, `sha256:bc79dca954ad16a35f101b6684828353cbc43d35c1136363adc33f73649bf797`, `60.7 min` total). Seven of eight executed tasks passed cleanly under `gate_policy = current_milestone_only_v1` with zero adversarial flags: `Exp10143` contract (`sha256:c1b235dc9aaacab84c8364485135f15f03d8a9280a982000d89a9bc373b95fe9`), `Exp10144` Victris `v55_exp10144` (`sha256:49d72f2ce2b517f68d44d8de8e5ad826b508c553f3c53cf272a92336a473a8c4`, `max_tick_ms=2.6523`, offline `null`), `Exp10145` `TAUR-Lab/MuSR` single Zero-Shift `C2` shard (`sha256:0b7a92abf840cf1b8f5ca49a9fe26d2bb8cdde06babe7715d16e3a24154c5771`, `602` GPU1 forwards, `0.0` spot-check diff), `Exp10146` `MuSR` 300-item admission (`sha256:2908cfb25c851d68f9ffc1563a214daf8a82b47432fb9962ea22057104488a34`), `Exp10148` `MuSR` shifted continuous self-learning (`sha256:0d30240dfba8cf22cf930cf9a3e201ec856b928cee812d38d4b3924a43464362`, `TEST90` unopened), `Exp10153` pre-sealed unopened `HaluEval/summarization-Long` cohort authority (`sha256:c122ccde527a26a0db984fa4ea88de2f7eba5b159132ebc5a4aa294261c55e8d`, `600` unique documents, `100.0%` >512 tokens, `answer_len_auroc=0.4801`, `0` overlap vs `57` rosters, 2x300 shards, `evaluator_vault_unopened=true`), and `Exp10154` capstone (`sha256:3bba51bf3fe31e74244b801a8021de60a7d3683a169f03fd8c968bf7beb0aef7`, `reconciliation_ready_score=1`, `G1–G4` all `true`, `unmet_gates=[]`, `historical_lineage_count=65`). Only `Exp10147` (`sha256:fe368a52f2bc3c4494cfe193735b98c9d2578fe25ac06f66157231b33f11b8f9`) disqualified — solely on `verifier_check` `METHODOLOGY_MISSING` warn for omitting top-level `duration_s` — pre-gate blocking `Exp10149`–`Exp10152` cleanly with zero wasted GPU time and keeping `Exp10141` `TEST90` strictly unopened.
**Execution contract:** Exactly **14 tasks, Exp10155 through Exp10168**, in the order below, across **four phases**. The full embedded YAML contract below equals `research-roadmap-next.yaml` byte for byte, including prompts, gates, and model metadata.

The [V854 preserved queue](research-roadmap-v854-queue-preserved-20261212.yaml) (`sha256:3fdbe17a99482d70b11ce7915bb1d1129780d6e00a9ccf369706d4b4a9964cf2`) and [V854 preserved design](research-roadmap-v854-preserved-20261212.md) (`sha256:c8038cbea71c948f00a7f4fcf0a2d725a111196b7429b14b32bf9840fedd9f95`) are saved byte for byte alongside `openspec/change-proposals/v854-contract-inputs.json` (`sha256:04af3d6ff0f04de0e58380ae78c17fa1fb2c89a613d2f7773b41975057d66c70`), `openspec/change-proposals/v854-capstone-inputs.json` (`sha256:15b52f61a90ca913a6e9f15c6ccb184ef4bc84fd03be7f8fac5020b95e1c3c1f`), `results/operational_retro_2026_12_854.json` (`sha256:bc79dca954ad16a35f101b6684828353cbc43d35c1136363adc33f73649bf797`), and all V854 artifacts (`Exp10143`–`Exp10154`). The active queue (`research-roadmap.yaml`), conductor (`scripts/research_conductor.py`), completion archive, and exclusion manifest stay unchanged.

## What V854 proved and why V855 advances the north star

| Experiment / Milestone | Observed outcome | What it does not establish |
|---|---|---|
| V854 Passed `MuSR` Shard, Admission, & Shifted Self-Learning (`Exp10145`, `Exp10146`, `Exp10148`) | **ALL LIVE `MuSR` GPU LOGITS & ONLINE SELF-LEARNING PASSED:** `Exp10145` collected all `602` GPU1 forwards (`0.0` spot-check diff); `Exp10146` admitted all `300` items (`<=1e-12`); `Exp10148` sealed zero-runtime-confound shifted self-learning (`cais/mmlu C2` vs `RAGTruth/Summary C2 -> MuSR C2 STREAM120`) while keeping `TEST90` unopened. | `Exp10147` omitted top-level `duration_s` (`METHODOLOGY_MISSING` warn), pre-gate blocking `Exp10149`–`Exp10152`. V855 retains `Exp10145`/`Exp10146`/`Exp10148`, cleanly closes `Exp10147` (`Exp10157` with `duration_s > 0` + missing-`duration_s` fail-closed tests), and runs `Exp10158`–`Exp10160`. |
| V854 Pre-Sealed Unopened `HaluEval/summarization-Long` Authority (`Exp10153`) | **22ND UNEXPOSED LONG-CONTEXT AUTHORITY QUALIFIED:** `Exp10153` pre-sealed `600` unique length-matched documents (`100.0%` >512 tokens, `max_token_length=1022`, `answer_len_auroc=0.4801`, `0` overlap vs `57` rosters, `TRAIN240/CAL180/TEST180`, 2x300 Zero-Shift `C2` shards, `evaluator_vault_unopened=true`). | No GPU logits, heads, shifted self-learning, or sealed `TEST180` audit exist yet for `HaluEval/summarization-Long`. V855 executes all six stages end-to-end (`Exp10161`–`Exp10166`) to test whether Carnot's flagship `+13.62pp` V835 `HaluEval/summarization` win replicates at >512 tokens. |
| V854 Victris v55 & Capstone (`Exp10144`, `Exp10154`) | **VICTRIS v55 & CAPSTONE QUALIFIED:** `Exp10144` qualified `v55_exp10144` (`max_tick_ms=2.6523`, offline `null`); `Exp10154` reconciled all 12 outcomes (`G1–G4` all `true`, `historical_lineage_count=65`) and froze V855 continuation boundaries. | Multi-benchmark synthesis remains at 20 benchmarks (`N=5,420`). V855 extends synthesis to **22 benchmarks across 4 `C2` families (`N=5,690`, exact `C0 k=13 / C3 k=3 / C2 k=6`)** in `Exp10167` and advances Victris to `v56_exp10156` in `Exp10156`. |

## Three biggest gaps between current state and PRD

1. **FR-12 / North Star (Close `TAUR-Lab/MuSR` Sealed `TEST90` Audit + Execute Pre-Sealed `HaluEval/summarization-Long` >512-Token Replication + 22-Benchmark Synthesis `N=5,690`):** `Exp10157`–`Exp10158` fix `Exp10147`'s missing `duration_s` mechanically and open `TAUR-Lab/MuSR` `TEST90` once; `Exp10161`–`Exp10166` execute `Exp10153`'s pre-sealed `HaluEval/summarization-Long` (`100.0%` >512 tokens) end-to-end with `CIC` (`2607.04430`), `SHIFT-JEV` (`2610.34329`), and thermodynamic-decoupling diagnostics (`2605.18909`) to test long-context replication of Carnot's flagship `+13.62pp` V835 win; and `Exp10167` synthesizes all 22 sealed benchmarks (`N=5,690`, 4 `C2` families, paired short-vs-long `HaluEval/summarization` contrast).
2. **FR-05 / FR-08 / NFR-01 / NFR-02 (3rd-Family Native `C2` Complete-Service Cost + Zero-Unsafe 31-Head Pure-Rust Parity on `TAUR-Lab/MuSR`):** `Exp10159` measures native `Zero-Shift C2` complete-service cost on long-context `TAUR-Lab/MuSR` (`600` GPU1 forwards across 3 fresh processes, mandatory `<2s` Real-Heads CPU Pre-Flight Parity vs `Exp10157`, `0.0` drift, `1.0` parity, 3-family Amdahl vs `Exp10106` & `Exp10138`). `Exp10160` proves `PAIRED_METRIC_COLLAPSE`-free, ULP-tie-safe, `Kani`-disciplined zero-unsafe 31-head pure-Rust parity on `TAUR-Lab/MuSR` (`<=1e-12`, `0` unsafe).
3. **FR-11 (Same-Task Cross-Length vs Same-Runtime Cross-Family Shifted Continuous Self-Learning + `KAN-Forgetting` Shadow + Victris `v56_exp10156`):** `Exp10165` compares same-task cross-length/runtime transfer (`V835 HaluEval/summ C0 <=512` `Exp9894`) vs same-runtime cross-family transfer (`V850 RAGTruth/Summary C2 >512` `Exp10098`) onto `HaluEval/summarization-Long C2 STREAM240` with `KAN-CL`, non-interfering `KAN-Forgetting` (`2511.12828`) / `COP` / `OCIRA` / `SHIFT-JEV` shadows (`0.0` diff), and real E2E-020 exit-73 recovery. `Exp10156` advances Victris to generation 56 (`v56_exp10156`).

The November 7 north star stays the oracle-distinct verifier. ARC-AGI-3 stays opportunistic and is not scheduled in V855. Generator weights stay frozen.

## Research recorded before experiment design

The V855 scan in [research-references.md](../../research-references.md) checks all eight primary arXiv topics and all six secondary channels on 2026-12-12 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| *Uncertainty-Aware Abstention in LLMs with Provable Alignment Guarantees (`CIC`)* ([`arXiv:2607.04430`](https://arxiv.org/abs/2607.04430), July 2026) | Operationalized as frozen logit-space selective abstention (`cic_provable_abstention`) on `Pure-CAL90` (`Exp10157`/`Exp10158`/`Exp10160`) and `Pure-CAL180` (`Exp10164`/`Exp10166`) plus active Victris `v56` guard (`Exp10156`) | Explicit disclosure: frozen dual-pass logit space only (`generated_tokens=0`); zero generator edits |
| *Catastrophic Forgetting in Kolmogorov-Arnold Networks* ([`arXiv:2511.12828`](https://arxiv.org/abs/2511.12828), AAAI / Nov 2025) | Operationalized as non-interfering `kan_forgetting_retention_shadow` (`0.0` diff) in `Exp10165` delayed-block `STREAM240` and active Victris `v56` guard (`Exp10156`) | Shadow only in `Exp10165` (`0.0` interference); offline local proxy in `Exp10156` |
| *Descriptive versus Regulatory Uncertainty in Bounded Predictive Systems* ([`arXiv:2605.18909`](https://arxiv.org/abs/2605.18909), May 2026) | Operationalized as frozen dual-pass entropy-vs-energy thermodynamic-decoupling diagnostics (`thermo_decoupling_gap`) in `Exp10161`–`Exp10166` and active Victris `v56` guard (`Exp10156`) | Frozen dual-pass teacher-forced scoring (`generated_tokens=0`); diagnostic feature only |
| *Blueprint for Equilibrium-Based Differentiable Continuous-Variable Thermodynamic Computing* ([`arXiv:2607.16183`](https://arxiv.org/abs/2607.16183), July 2026), *Generative Thermodynamic Computing* ([`arXiv:2506.15121`](https://arxiv.org/abs/2506.15121), PRL), *FPGA-ASIC Co-Design for Ising Chips* ([`arXiv:2602.15985`](https://arxiv.org/abs/2602.15985), ICCAD), `model-checking/kani`, `kan-rust`, `KANELÉ`, Extropic `Z1`/`THRML`, Logical Intelligence `Kona` | Anchors Victris `v56` compute-budget guard (`Exp10156`), `Exp10160` zero-unsafe `Kani`-disciplined 31-head Rust binary, and `Exp10159`/`Exp10167` external hardware/Rust map | External leads only; zero local FPGA, ASIC, NPU, or TSU speedup claims; zero `unsafe` Rust blocks |

## Architecture

```mermaid
flowchart TD
  O["Retained 34 passed scientific assets: C0/C3/C2 runtimes + 2 C2 costs + 4 C2 Rust parities + 4 MuSR assets (Exp10141/10145/10146/10148) + unopened HaluEval/summarization-Long (Exp10153) + 20 transfer heads (Exp10135-Exp9799) + 20 sealed audits"]
  P["Validation Gate Policy (current_milestone_only_v1) + Positive Float duration_s > 0 & Missing-duration_s Fail-Closed Guard + Unified Info-Only verifier_check + PAIRED_METRIC_COLLAPSE-Free Row-Lint + <10MB Primary JSON"]
  C["Exp10155: V855 14-task contract, V780-V854 isolation, read-only historical_contract_inputs.py, retain 34 passed upstream assets + 20 sealed audits"]
  V["Exp10156: Victris v56 CIC (2607.04430), KAN-Forgetting (2511.12828), Thermo-Decoupling (2605.18909), Equilibrium-Thermo (2607.16183), 56-Gen Conformal Elo"]
  MS["Exp10157: Clean TAUR-Lab/MuSR 31-Arm Prospective Static Seal (fixes Exp10147 duration_s, <=1e-12 diagnostic parity, CIC + SHIFT-JEV + GeoCA + TECP + CPR)"]
  MA["Exp10158: One-Shot Sealed TAUR-Lab/MuSR TEST90 Audit (N=90, 10k bootstrap, seed=10141, authenticates Exp10157 + retained Exp10148)"]
  MC["Exp10159: 3rd-Family Native C2 Complete-Service Cost on MuSR (GPU1 #1: 3 fresh procs, 600 fwds, <2s Real-Heads Pre-Flight Parity vs Exp10157)"]
  MR["Exp10160: Clean PAIRED_METRIC_COLLAPSE-Free Kani-Disciplined 31-Head Pure-Rust Parity on MuSR (300 items, <=1e-12, 0 unsafe)"]
  SLA["Exp10161: HaluEval/summarization-Long C2 Shard A (GPU1 #2: nested 0:300, 602 fwds, 30 raw .npy pairs, hash_only, 2605.18909 decoupling)"]
  SLB["Exp10162: HaluEval/summarization-Long C2 Shard B (GPU1 #3: nested 300:600, 602 fwds, 30 raw .npy pairs, hash_only, 2605.18909 decoupling)"]
  SLM["Exp10163: Admit all 600 HaluEval/summarization-Long items (60 raw .npy pairs float64 <=1e-12, label_access_count=0)"]
  SLS["Exp10164: 32-Arm HaluEval/summarization-Long Prospective Static Seal (11 in-domain + 21 zero-shot incl. Exp10157 MuSR & Exp9894 Summ C0, CIC + SHIFT-JEV)"]
  SLL["Exp10165: FR-11 Shifted Self-Learning (HaluEval/summ C0 vs RAGTruth/Summary C2 -> Summ-Long C2 STREAM240, KAN-Forgetting 2511.12828 shadow 0.0 diff, E2E-020 exit-73)"]
  SLE["Exp10166: One-Shot Sealed HaluEval/summarization-Long TEST180 Audit (N=180, 10k bootstrap, seed=10153, >512-tok V835 replication test)"]
  X["Exp10167: Landmark 22-Benchmark 4-Family-C2 & Short-vs-Long Synthesis (V828-V855, N=5,690, Exact C0 k=13 / C3 k=3 / C2 k=6, 3 C2 costs, 5 C2 Rust parities)"]
  Z["Exp10168: Unconditional 14-Outcome V855 Capstone Reconciliation (milestone==2026.12.855, G1-G4, V789-V854 lineage count 66, V856 boundaries)"]
  P --> C
  O --> C
  C --> MS --> MA
  MS --> MC
  MS --> MR
  C --> SLA --> SLM
  C --> SLB --> SLM
  SLM --> SLS --> SLE
  MS --> SLS
  SLM --> SLL --> SLE
  C --> X
  MA --> X
  MC --> X
  MR --> X
  SLE --> X
  C --> Z
  V --> Z
  MA --> Z
  MC --> Z
  MR --> Z
  SLE --> Z
  X --> Z
```

Labels stay strictly outside model inputs. `Exp10141` keeps `TAUR-Lab/MuSR` `TEST90` labels unopened through `Exp10157`, `Exp10159`, and `Exp10160`; `Exp10158` opens `TEST90` once after authenticating `Exp10157` and retained `Exp10148` seals. `Exp10153` keeps `HaluEval/summarization-Long` `TEST180` labels unopened through `Exp10161`–`Exp10165`; `Exp10166` opens `TEST180` once after authenticating `Exp10164` and `Exp10165` seals. `Exp10167` reads only published audit, cost, and parity JSONs with `label_access_count=0`. All three GPU1 tasks (`Exp10159`, `Exp10161`, `Exp10162`) run teacher-forced forward passes and generate zero tokens.

## Phase 1 — Read-Only V855 Contract Retaining 34 Passed Assets and Victris v56 (`Exp10155`–`Exp10156`)

`Exp10155` qualifies the 14-task V855 (`2026.12.855`) contract, isolates V780–V854 data-driven in `v855-contract-inputs.json` without modifying `historical_contract_inputs.py`, and directly retains all 34 passed upstream scientific assets (3 runtimes `C0`/`C3`/`C2`, 2 native `C2` costs `Exp10106`/`Exp10138`, 4 `C2` Rust parities `Exp10093`/`Exp10120`/`Exp10121`/`Exp10139`, 4 passed `MuSR` assets `Exp10141`/`Exp10145`/`Exp10146`/`Exp10148`, unopened `HaluEval/summarization-Long` cohort authority `Exp10153`, and all 20 transfer head authorities `Exp10135`–`Exp9799`) plus all 20 prior sealed audits, `Exp10140` synthesis, `Exp10144` Victris v55, and `Exp10154` V854 capstone.

`Exp10156` advances FR-11 continuous self-learning in Victris from `v55_exp10144` to generation 56 (`v56_exp10156`) with `CIC` (`2607.04430`), `KAN-Forgetting` (`2511.12828`), `Thermodynamic-Decoupling` (`2605.18909`), `Equilibrium-Thermodynamic` budget (`2607.16183`), and 56-generation Conformal Elo under the external 1000 ms reply budget only.

## Phase 2 — Clean `TAUR-Lab/MuSR` Closure: 31-Arm Static Seal, Sealed `TEST90` Audit, 3rd-Family Native `C2` Cost, & 31-Head Pure-Rust Parity (`Exp10157`–`Exp10160`)

`Exp10157` cleanly fixes `Exp10147`'s missing `duration_s` defect, seals all 31 prospective `TAUR-Lab/MuSR` item arms strictly on retained `Exp10146` `TRAIN120/CAL90` with `CIC` (`2607.04430`), `SHIFT-JEV` (`2610.34329`), `GeoCA`, `TECP`, `CPR`, and full conformal suite, verifies `<=1e-12` diagnostic parity against `Exp10147` `fitted_heads.json`, and enforces fail-closed missing-`duration_s` unit tests.

`Exp10158` authenticates `Exp10157` and retained `Exp10148` seals before opening `Exp10141`'s sealed `TAUR-Lab/MuSR` `TEST90` vault once (`N=90`, 10,000 draws, `seed=10141`).

`Exp10159` measures Carnot's 3rd-family native `Zero-Shift C2` complete-service cost on long-context `TAUR-Lab/MuSR` (`100` `TRAIN120` items, `600` GPU1 forwards across 3 fresh processes, mandatory `<2s` Real-Heads CPU Pre-Flight Parity vs `Exp10157`, `0.0` drift, `1.0` parity, 3-family Amdahl vs `Exp10106` & `Exp10138`, updated Dec 2026 HW/Rust map).

`Exp10160` proves `PAIRED_METRIC_COLLAPSE`-free, ULP-tie-safe, `Kani`-disciplined zero-unsafe 31-head pure-Rust parity on `TAUR-Lab/MuSR` (`crates/carnot-core/src/bin/contrastive_energy_10160.rs`, `300` items, `<=1e-12`, `0` unsafe).

## Phase 3 — Full `HaluEval/summarization-Long` Zero-Shift `C2` Long-Context Replication (`Exp10161`–`Exp10166`)

`Exp10161` and `Exp10162` collect both Zero-Shift `C2` GPU1 shards (`nested shard_spec 0:300` and `300:600`, `602` forwards and `30` raw `.npy` pairs each, `CARNOT_LOGITS_RETENTION=hash_only` outside raw pairs, `HalluField` + `TECP` + top-5 rank-gap + `SHIFT-JEV` + `2605.18909` thermodynamic-decoupling features, `label_access_count=0`, `evaluator_vault_unopened=true`).

`Exp10163` admits all `600` unexposed `HaluEval/summarization-Long` items, cold-recomputes all `60` raw `.npy` pairs in float64 (`<=1e-12`), and publishes hashed split views (`label_access_count=0`).

`Exp10164` seals 32 prospective item arms (11 in-domain + 21 zero-shot including `Exp10157` `MuSR` and `Exp9894` `HaluEval/summ C0`) strictly on `TRAIN240/CAL180` with `CIC` (`2607.04430`), `SHIFT-JEV`, `GeoCA`, `TECP`, `CPR`, and full conformal suite.

`Exp10165` executes causal delayed-block FR-11 shifted continuous self-learning comparing same-task cross-length/runtime (`Exp9894 HaluEval/summ C0 <=512`) vs same-runtime cross-family (`Exp10098 RAGTruth/Summary C2 >512`) onto `HaluEval/summarization-Long C2 STREAM240` with `KAN-CL`, non-interfering `KAN-Forgetting` (`2511.12828`) / `COP` / `OCIRA` / `SHIFT-JEV` shadows (`0.0` diff), and real E2E-020 exit-73 recovery.

`Exp10166` authenticates `Exp10164` and `Exp10165` seals before opening `Exp10153`'s sealed `TEST180` vault once (`N=180`, 10,000 draws, `seed=10153`), directly testing whether Carnot's flagship `+13.62pp` V835 `HaluEval/summarization` win replicates at `100.0%` >512 tokens under `Zero-Shift C2`.

## Phase 4 — Landmark 22-Benchmark 4-Family-`C2` & Paired Short-vs-Long Synthesis (`N=5,690`) and Unconditional V855 Capstone (`Exp10167`–`Exp10168`)

`Exp10167` executes the read-only, SHA256-authenticated **22-benchmark cross-domain, cross-length, cross-runtime (`C0 k=13` vs `C3 k=3` vs `Zero-Shift C2 k=6` across 4 independent families: `RAGTruth`, `cais/mmlu`, `TAUR-Lab/MuSR`, `HaluEval/summarization-Long`, `runtime_count_discrepancy=null`), severity (`k=3`), rank-gap/span (`k=7`), `CGM` (`k=11`), & `combined_rich` (`k=20`) synthesis (`V828`–`V855`, `N=5,690`)**, integrating ALL THREE native `C2` service costs (`Exp10106`, `Exp10138`, `Exp10159`), ALL FIVE `C2` pure-Rust parity binaries (`Exp10093`, `Exp10120`, `Exp10121`, `Exp10139`, `Exp10160`), and the paired V835-vs-V855 short-vs-long `HaluEval/summarization` contrast.

`Exp10168` unconditionally reconciles all 14 V855 outcomes (`Exp10155`–`Exp10168`), recomputes stable G1–G4 via `scripts/publication_gate.py --json`, preserves V789–V854 lineage read-only (`historical_lineage_count=66`), integrates `Exp10156`/`Exp10158`/`Exp10159`/`Exp10160`/`Exp10166`/`Exp10167`, and freezes honest continuation boundaries for V856 (including `HaluEval/summarization-Long` 32-head Rust parity, 4th-family native `C2` cost, and 23rd unexposed authority).

## Complete cost and hardware requirements

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 24-thread / 125 GiB host: current-milestone gating checks first under `current_milestone_only_v1` with `historical_contract_inputs.py` read-only, direct-import strict `mypy`, AST import inspection, positive float `duration_s > 0` + missing-`duration_s` fail-closed tests, unified info-only `verifier_check`, and `verdict_row_consistency_lint.py --strict`, then bounded non-blocking `health_run`; 60-pair float64 recompute, 31-arm & 32-arm fitting, 10,000-draw paired bootstraps, 22-benchmark DerSimonian-Laird synthesis, real E2E-020 exit-73 recovery, and owned Rust `cargo build --release`/`test`/`clippy`. |
| Private disk | At least 15 GiB free for 60 fresh Zero-Shift `C2` `HaluEval/summarization-Long` `.npy` pairs (`CARNOT_LOGITS_RETENTION=hash_only` for all other items), native `MuSR C2` service-cost logs, hashed sidecars, and Rust build artifacts. |
| Dual RTX 3090 24 GB (GPU1) | Verify CUDA offload under exclusive `GpuLease`. Exactly THREE right-sized GPU1 tasks (`Exp10159` native `MuSR C2` complete-service cost, `600` fwds across 3 fresh procs `~24–28m`; `Exp10161` `HaluEval/summ-Long` Shard A `602` fwds `~22–26m`; `Exp10162` `HaluEval/summ-Long` Shard B `602` fwds `~22–26m`; `CUDA_VISIBLE_DEVICES=1`, `generated_tokens=0`) stay >1,300s below the 3300s safety deadline and log task-linked `gpu_telemetry` stamped `milestone="2026.12.855"`, `gpu_monitor_available`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, and structured dict `phase_timings_s`. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`, `architecture=qwen35`, `sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169`); pin GGUF, embedded tokenizer, and `libggml-*.so` hashes; `generated_tokens=0` across all three GPU tasks (`Exp10159`, `Exp10161`, `Exp10162`). |
| Victris `arena-sim` wheel | Optional local wheel; absent wheel qualifies `Exp10156` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`). |
| KV260 / PolarFire / GateMate / Wishlist | Preserve existing KV260 `k_max<=5`, PolarFire Linux CPU, and unchanged GateMate JTAG blocker. `2607.16183`, `2506.15121`, `2602.15985`, `KANELÉ` (`2512.12850`), Extropic `Z1`/`Torx`/`Thermalizers`/`THRML`, Logical Intelligence `Kona`, NPU, and larger FPGAs stay external leads with zero local speedup claims. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at each phase boundary, before and after minute-scale calls, and inside long loops (`<=60s` heartbeat) so every silence gap stays below 600 seconds. Files over 200 lines must be written in chunks of at most 200 lines with progress messages between calls. Every task prompt contains ONLY placeholders `project_root` and `date` (zero raw brace literals). Each task stops measurement by 3300 seconds, reserving 1200 seconds for verification and 300 seconds for publication within the 4800-second hard cap. Every task obeys `gate_policy = current_milestone_only_v1`, keeps `historical_contract_inputs.py` unmodified, imports helpers directly from defining modules for strict `mypy`, uses AST import inspection, explicitly asserts `milestone=="2026.12.855"`, exact `task_id`, exact `experiment_id`, integer `random_seed`, `sha256` `reproducibility_checksum`, positive finite float `duration_s > 0`, fail-closed `scripts/adversarial_verify.py --json` rejection when `duration_s` is removed from a synthetic candidate payload, primary JSON `<10 MB`, `verdict_row_consistency_lint.py --strict` exit 0, and all four severity branches of unified `verifier_check` (explicitly asserting info-only `flag_count=1, max_severity=0, warning_count=0, critical_count=0, exit_code=1` PASSES with no `flag_count==0` override) in owned tests, initializes fine-grained execution phase clocks strictly at runner entry, emits explicit `target_model` provenance, structured dict `phase_timings_s`, `task_timestamps`, `task_clock_reference`, and `runner_identity`, and records required field `health_run`. All three GPU tasks (`Exp10159`, `Exp10161`, `Exp10162`) nest planned budgets inside `run_spec`/`shard_spec`, emit structured `spot_check_max_abs_logit_error` dicts where applicable, set `CARNOT_LOGITS_RETENTION=hash_only` outside the 30 raw audit pairs per shard, assert `row["milestone"]=="2026.12.855"` on every `gpu_telemetry` row, and unit-test BOTH completed `model_load_no_generation` and `blocked_*` `blocked_no_run` payloads against `scripts/adversarial_verify.py --json`. `Exp10160` forbids `"score"`, `"rate"`, `"mean"`, and `"delta"` substrings in per-row parity diff keys and unit-tests synthetic equal-ULP and mixed `1e-14`/`0.0` rows against both `adversarial_verify.py --json` and `verdict_row_consistency_lint.py --strict`.

`Exp10155` (contract) uses Claude Opus (`max_turns=100`). Formulaic `Exp10159` (native `MuSR C2` complete-service cost), `Exp10160` (`MuSR` 31-head Rust parity), `Exp10161` (`HaluEval/summ-Long` Shard A), `Exp10162` (`HaluEval/summ-Long` Shard B), and `Exp10163` (`HaluEval/summ-Long` 600-item admission) use Codex `gpt-6.1-sol`. Victris v56, prospective static/transfer seals, sealed audits, shifted self-learning, landmark 22-benchmark synthesis, and capstone reconciliation (`Exp10156`, `Exp10157`, `Exp10158`, `Exp10164`, `Exp10165`, `Exp10166`, `Exp10167`, `Exp10168`, each `max_turns=50`) use Claude Sonnet. All three GPU tasks declare `unsloth/Qwen3.8-27B-GGUF` with `model_load_no_generation` (`generated_tokens=0`); all eleven CPU tasks declare `no_model_load` and `MODEL_SPECS: []` with explicit `target_model`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp10155`, `Exp10156`, and `Exp10168` have no structured upstream gate.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp10155-contract | None; authenticate own inputs |
| exp10156-victris-cic-kanforget-thermo-decouple | None; authenticate own inputs |
| exp10157-musr-prospective-energy | exp10155-contract.v854_musr_admission_retained_score; exp10155-contract.static_methods_ready_score; exp10155-contract.v853_mmlu_heads_retained_score; exp10155-contract.v851_ragtruth_qa_heads_retained_score; exp10155-contract.v850_ragtruth_summary_heads_retained_score; exp10155-contract.v849_ragtruth_data2txt_heads_retained_score; exp10155-contract.v848_ai2science_heads_retained_score; exp10155-contract.v846_codeagent_heads_retained_score; exp10155-contract.v845_truthfulqa_heads_retained_score; exp10155-contract.v844_wiki_heads_retained_score; exp10155-contract.v842_acl_heads_retained_score; exp10155-contract.v840_mmlupro_heads_retained_score; exp10155-contract.v838_nlifever_heads_retained_score; exp10155-contract.v837_tool_heads_retained_score; exp10155-contract.v836_readme_heads_retained_score; exp10155-contract.v835_summ_heads_retained_score; exp10155-contract.v834_gsmplus_heads_retained_score; exp10155-contract.v833_prmbench_heads_retained_score; exp10155-contract.v831_fever_heads_retained_score; exp10155-contract.v830_qa_heads_retained_score; exp10155-contract.v829_dialogue_heads_retained_score; exp10155-contract.v828_general_heads_retained_score |
| exp10158-musr-decision-audit | exp10155-contract.v854_musr_admission_retained_score; exp10157-musr-prospective-energy.musr_static_predictions_ready_score; exp10155-contract.v854_musr_online_retained_score |
| exp10159-musr-c2-complete-cost | exp10155-contract.v849_c2_runtime_retained_score; exp10155-contract.v854_musr_admission_retained_score; exp10157-musr-prospective-energy.musr_static_predictions_ready_score; exp10155-contract.v854_musr_online_retained_score |
| exp10160-musr-rust-parity | exp10155-contract.v854_musr_admission_retained_score; exp10157-musr-prospective-energy.musr_static_predictions_ready_score |
| exp10161-summ-long-logits-a | exp10155-contract.v849_c2_runtime_retained_score; exp10155-contract.v854_summ_long_cohort_retained_score |
| exp10162-summ-long-logits-b | exp10155-contract.v849_c2_runtime_retained_score; exp10155-contract.v854_summ_long_cohort_retained_score |
| exp10163-summ-long-admission | exp10155-contract.v854_summ_long_cohort_retained_score; exp10161-summ-long-logits-a.summ_long_logits_a_ready_score; exp10162-summ-long-logits-b.summ_long_logits_b_ready_score |
| exp10164-summ-long-prospective-energy | exp10163-summ-long-admission.summ_long_admission_ready_score; exp10155-contract.static_methods_ready_score; exp10157-musr-prospective-energy.musr_static_predictions_ready_score; exp10155-contract.v853_mmlu_heads_retained_score; exp10155-contract.v851_ragtruth_qa_heads_retained_score; exp10155-contract.v850_ragtruth_summary_heads_retained_score; exp10155-contract.v849_ragtruth_data2txt_heads_retained_score; exp10155-contract.v848_ai2science_heads_retained_score; exp10155-contract.v846_codeagent_heads_retained_score; exp10155-contract.v845_truthfulqa_heads_retained_score; exp10155-contract.v844_wiki_heads_retained_score; exp10155-contract.v842_acl_heads_retained_score; exp10155-contract.v840_mmlupro_heads_retained_score; exp10155-contract.v838_nlifever_heads_retained_score; exp10155-contract.v837_tool_heads_retained_score; exp10155-contract.v836_readme_heads_retained_score; exp10155-contract.v835_summ_heads_retained_score; exp10155-contract.v834_gsmplus_heads_retained_score; exp10155-contract.v833_prmbench_heads_retained_score; exp10155-contract.v831_fever_heads_retained_score; exp10155-contract.v830_qa_heads_retained_score; exp10155-contract.v829_dialogue_heads_retained_score; exp10155-contract.v828_general_heads_retained_score |
| exp10165-summ-long-shifted-self-learning | exp10163-summ-long-admission.summ_long_admission_ready_score; exp10155-contract.online_methods_ready_score; exp10155-contract.v835_summ_heads_retained_score; exp10155-contract.v850_ragtruth_summary_heads_retained_score |
| exp10166-summ-long-decision-audit | exp10163-summ-long-admission.summ_long_admission_ready_score; exp10164-summ-long-prospective-energy.summ_long_static_predictions_ready_score; exp10165-summ-long-shifted-self-learning.summ_long_online_predictions_ready_score |
| exp10167-twenty-two-benchmark-regime-synthesis | exp10155-contract.contract_ready_score; exp10155-contract.v851_c2_complete_cost_retained_score; exp10155-contract.v853_mmlu_c2_complete_cost_retained_score; exp10155-contract.v850_ragtruth_data2txt_rust_parity_retained_score; exp10155-contract.v852_ragtruth_summary_rust_parity_retained_score; exp10155-contract.v852_ragtruth_qa_rust_parity_retained_score; exp10155-contract.v853_mmlu_rust_parity_retained_score; exp10158-musr-decision-audit.musr_audit_complete_score; exp10159-musr-c2-complete-cost.musr_c2_complete_cost_ready_score; exp10160-musr-rust-parity.musr_rust_parity_ready_score; exp10166-summ-long-decision-audit.summ_long_audit_complete_score |
| exp10168-capstone | None; authenticate own inputs |

## Task contract

Exactly 14 tasks, Exp10155 through Exp10168, in this exact order. Each path is a distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp10155-contract | results/experiment_10155_v855_contract.json |
| 2 | 1 | exp10156-victris-cic-kanforget-thermo-decouple | results/experiment_10156_v855_victris_cic_kanforget_thermo_decouple.json |
| 3 | 2 | exp10157-musr-prospective-energy | results/experiment_10157_v855_musr_prospective_energy.json |
| 4 | 2 | exp10158-musr-decision-audit | results/experiment_10158_v855_musr_decision_audit.json |
| 5 | 2 | exp10159-musr-c2-complete-cost | results/experiment_10159_v855_musr_c2_complete_cost.json |
| 6 | 2 | exp10160-musr-rust-parity | results/experiment_10160_v855_musr_rust_parity.json |
| 7 | 3 | exp10161-summ-long-logits-a | results/experiment_10161_v855_summ_long_logits_a.json |
| 8 | 3 | exp10162-summ-long-logits-b | results/experiment_10162_v855_summ_long_logits_b.json |
| 9 | 3 | exp10163-summ-long-admission | results/experiment_10163_v855_summ_long_admission.json |
| 10 | 3 | exp10164-summ-long-prospective-energy | results/experiment_10164_v855_summ_long_prospective_energy.json |
| 11 | 3 | exp10165-summ-long-shifted-self-learning | results/experiment_10165_v855_summ_long_shifted_self_learning.json |
| 12 | 3 | exp10166-summ-long-decision-audit | results/experiment_10166_v855_summ_long_decision_audit.json |
| 13 | 4 | exp10167-twenty-two-benchmark-regime-synthesis | results/experiment_10167_v855_twenty_two_benchmark_regime_synthesis.json |
| 14 | 4 | exp10168-capstone | results/experiment_10168_v855_capstone.json |

## Embedded execution YAML contract

```yaml
milestone: 2026.12.855
milestone_title: V854 7/8 Retained Assets (Triple Runtimes C0/C3/C2, Dual Native C2 Costs Exp10106/Exp10138, Four C2 Rust
  Parities Exp10093/10120/10121/10139, Passed MuSR Shard Exp10145 / Admission Exp10146 / Shifted Self-Learning Exp10148, Unopened
  HaluEval/summarization-Long Authority Exp10153, & 20-Source Transfer Heads Exp10135-Exp9799), Clean TAUR-Lab/MuSR Closure
  (31-Arm Prospective Static Seal Fixing Exp10147 duration_s + CIC 2607.04430, Sealed TEST90 Audit, 3rd-Family Native MuSR
  C2 Cost + 2607.16183/2506.15121/2602.15985 Map, & Zero-Unsafe 31-Head Pure-Rust Parity), Full HaluEval/summarization-Long
  Zero-Shift C2 Replication (2x300 Shards, 600-Item Admission with 2605.18909 Decoupling, 32-Arm Prospective Energy + CIC,
  Shifted Self-Learning with 2511.12828 KAN-Forgetting Shadow, & Sealed TEST180 Audit), Landmark 22-Benchmark 4-Family-C2
  & Short-vs-Long Synthesis (V828-V855, N=5,690, Exact C0 k=13 / C3 k=3 / C2 k=6), and Victris v56 (CIC / KAN-Forgetting /
  Thermo-Decoupling / Equilibrium-Thermo)
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp10155-contract
  title: 'Exp10155: Qualify 14-task V855 contract with read-only historical_contract_inputs.py (V780-V854 isolation), programmatic
    on-disk SHA256 pins, duration_s > 0 & info-only verifier_check guards, and retain 34 passed upstream scientific assets
    (Exp9774 C0 + Exp9981 C3 + Exp10078 Zero-Shift C2 + Exp10106/Exp10138 native C2 costs + Exp10093/Exp10120/Exp10121/Exp10139
    C2 Rust parities + Exp10141/10145/10146/10148 MuSR assets + Exp10153 unopened HaluEval/summarization-Long authority +
    all 20 transfer head authorities Exp10135-Exp9799) plus all 20 sealed audits, Exp10140 synthesis, Exp10144 Victris v55,
    and V854 Exp10154 lineage'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.855
  deliverable: results/experiment_10155_v855_contract.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  prompt: 'CONTEXT:


    V854 (2026.12.854) ran 8 tasks in 60.7 min (results/operational_retro_2026_12_854.json, sha256:bc79dca954ad16a35f101b6684828353cbc43d35c1136363adc33f73649bf797).
    Seven of eight executed tasks passed cleanly with zero adversarial flags: Exp10143 contract (sha256:c1b235dc9aaacab84c8364485135f15f03d8a9280a982000d89a9bc373b95fe9),
    Exp10144 Victris v55 (sha256:49d72f2ce2b517f68d44d8de8e5ad826b508c553f3c53cf272a92336a473a8c4, max_tick_ms=2.6523, offline
    null), Exp10145 MuSR single C2 shard (sha256:0b7a92abf840cf1b8f5ca49a9fe26d2bb8cdde06babe7715d16e3a24154c5771, 602 GPU1
    fwds, 0.0 spot-check diff), Exp10146 MuSR 300-item admission (sha256:2908cfb25c851d68f9ffc1563a214daf8a82b47432fb9962ea22057104488a34),
    Exp10148 MuSR shifted self-learning (sha256:0d30240dfba8cf22cf930cf9a3e201ec856b928cee812d38d4b3924a43464362, TEST90 unopened),
    Exp10153 unopened HaluEval/summarization-Long 600-item authority (sha256:c122ccde527a26a0db984fa4ea88de2f7eba5b159132ebc5a4aa294261c55e8d,
    100.0% >512 tok, answer_len_auroc=0.4801, 0 overlap vs 57 rosters, 2x300 shards), and Exp10154 V854 capstone (sha256:3bba51bf3fe31e74244b801a8021de60a7d3683a169f03fd8c968bf7beb0aef7,
    G1-G4 all true, historical_lineage_count=65). Only Exp10147 (sha256:fe368a52f2bc3c4494cfe193735b98c9d2578fe25ac06f66157231b33f11b8f9)
    disqualified, solely because top-level duration_s was omitted (METHODOLOGY_MISSING warn), pre-gate blocking Exp10149-Exp10152
    cleanly. Preserved V854 files: research-roadmap-v854-preserved-20261212.md (sha256:c8038cbea71c948f00a7f4fcf0a2d725a111196b7429b14b32bf9840fedd9f95),
    research-roadmap-v854-queue-preserved-20261212.yaml (sha256:3fdbe17a99482d70b11ce7915bb1d1129780d6e00a9ccf369706d4b4a9964cf2),
    v854-contract-inputs.json (sha256:04af3d6ff0f04de0e58380ae78c17fa1fb2c89a613d2f7773b41975057d66c70), v854-capstone-inputs.json
    (sha256:15b52f61a90ca913a6e9f15c6ccb184ef4bc84fd03be7f8fac5020b95e1c3c1f).


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/v854_contract.py (READ-ONLY)

    - python/carnot/reporting/v854_contract_evidence.py (READ-ONLY)

    - scripts/experiments/experiment_10143_v854_contract.py (READ-ONLY)

    - tests/python/test_v854_contract_10143.py (READ-ONLY)

    - openspec/change-proposals/v854-contract-inputs.json (READ-ONLY)


    TASK:


    Qualify the 14-task V855 (Exp10155-Exp10168) contract, isolate V780-V854 in openspec/change-proposals/v855-contract-inputs.json
    without touching historical_contract_inputs.py, and retain all 34 passed upstream scientific assets (3 runtimes C0/C3/C2
    + 2 native C2 service costs Exp10106/Exp10138 + 4 C2 Rust parities Exp10093/Exp10120/Exp10121/Exp10139 + 4 passed MuSR
    assets Exp10141/Exp10145/Exp10146/Exp10148 + unopened HaluEval/summarization-Long cohort authority Exp10153 + all 20 transfer
    head authorities Exp10135 cais/mmlu through Exp9799 General) plus all 20 prior sealed audits, Exp10140 synthesis, Exp10144
    Victris v55, and V854 Exp10154 lineage (keeping Exp10147 diagnostic-only and Exp10149-Exp10152 blocked-only). Create ONLY
    new V855-owned files (openspec/capabilities/v855-contract-10155/spec.md, v855-contract-inputs.json, v855_contract.py,
    v855_contract_evidence.py, experiment_10155_v855_contract.py, test_v855_contract_10155.py).


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):


    - Gating checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified
    module (AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any pre-existing
    shared module.


    - Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure, and
    every timeout). health_run never changes a gate, verdict, or readiness score.


    - Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget
    is the sole timing gate).


    - Emit gate_policy = "current_milestone_only_v1", verdict_class (positive|circular_positive|null|blocked|disqualified|partial;
    never emit partial for external upstream blocks), per_unit_rows alongside rows, gate_check_summary, health_run, integer
    random_seed, sha256 reproducibility_checksum, positive finite float duration_s > 0, structured dict phase_timings_s (initialized
    at runner entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.855", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, positive finite float duration_s > 0, fail-closed rejection by scripts/adversarial_verify.py
    --json when duration_s is removed from a synthetic candidate payload, unified verifier_check across all four severity
    branches (clean -1, info-only 0 with flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn
    1, crit 2), scripts/verdict_row_consistency_lint.py --strict exit 0 on the final schema, direct imports from defining
    modules (strict mypy --strict clean), primary JSON <10 MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10155] phase=...", flush=True)`) at every phase boundary, before and after
    every minute-scale subprocess, inside loops at <=60s intervals, and between <=200-line file chunks.

    2. Verify exact byte-for-byte parity between active V855 YAML and openspec/change-proposals/research-roadmap-vNEXT.md
    for all 14 tasks, and verify every prompt uses only placeholders project_root and date.

    3. Write spec.md (REQ-V855-CONTRACT-1..6, SCENARIO-V855-CONTRACT-1..6) and v855-contract-inputs.json pinning V780-V854
    and all 34 retained scientific assets plus all 20 sealed audits.

    4. Implement v855_contract_evidence.py, v855_contract.py, experiment_10155_v855_contract.py, and test_v855_contract_10155.py
    (100.0% owned coverage, direct imports, duration_s > 0 plus missing-duration_s fail-closed test, all 4 verifier_check
    branches incl. info-only flag_count==1 passing, row_lint strict exit 0, cold replay).

    5. Run owned gating checks, bounded post-gate health_run (<=300s), and publish results/experiment_10155_v855_contract.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10155), task_id ("exp10155-contract"), milestone ("2026.12.855"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10155), reproducibility_checksum, duration_s, inference_substrate, inference_substrate_class
    ("no_model_load"), MODEL_SPECS ([]), target_model, verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, health_run, contract_ready_score, replay_authority_ready_score, source_ready_score, static_methods_ready_score,
    online_methods_ready_score, v826_runtime_retained_score, v842_pad1024_runtime_retained_score, v849_c2_runtime_retained_score,
    v851_c2_complete_cost_retained_score, v853_mmlu_c2_complete_cost_retained_score, v850_ragtruth_data2txt_rust_parity_retained_score,
    v852_ragtruth_summary_rust_parity_retained_score, v852_ragtruth_qa_rust_parity_retained_score, v853_mmlu_rust_parity_retained_score,
    v853_musr_cohort_retained_score, v854_musr_logits_a_retained_score, v854_musr_admission_retained_score, v854_musr_online_retained_score,
    v854_summ_long_cohort_retained_score, v853_mmlu_heads_retained_score, v851_ragtruth_qa_heads_retained_score, v850_ragtruth_summary_heads_retained_score,
    v849_ragtruth_data2txt_heads_retained_score, v848_ai2science_heads_retained_score, v846_codeagent_heads_retained_score,
    v845_truthfulqa_heads_retained_score, v844_wiki_heads_retained_score, v842_acl_heads_retained_score, v840_mmlupro_heads_retained_score,
    v838_nlifever_heads_retained_score, v837_tool_heads_retained_score, v836_readme_heads_retained_score, v835_summ_heads_retained_score,
    v834_gsmplus_heads_retained_score, v833_prmbench_heads_retained_score, v831_fever_heads_retained_score, v830_qa_heads_retained_score,
    v829_dialogue_heads_retained_score, v828_general_heads_retained_score, sealed_twenty_audit_references, full_task_objects,
    rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10155_v855_contract.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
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
    addressed_by: "Exp9297 failed for two exact reasons \u2014 V791 shipped only 9 YAML tasks against a stale V790 design\
      \ doc, and direct_consumers_v788_contract timed out at 1200.06s (28 of 29 tests passed). V792 writes both matching 14-task\
      \ files together and splits direct_consumers_v788_contract into two disjoint fast node-list shards (part a and part\
      \ b) while isolating V791 into dedicated contract and victris shards (14 fast shards total)."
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
- id: exp10156-victris-cic-kanforget-thermo-decouple
  title: 'Exp10156: Advance Victris FR-11 self-learning to v56_exp10156 adding CIC provable-alignment abstention (arXiv:2607.04430),
    KAN catastrophic-forgetting retention guard (arXiv:2511.12828), thermodynamic decoupling guard (arXiv:2605.18909), equilibrium
    thermodynamic compute-budget guard (arXiv:2607.16183), and 56-gen Conformal Elo under external 1000 ms reply budget only'
  phase: 1
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 8
  per_unit_rows: true
  milestone: 2026.12.855
  deliverable: results/experiment_10156_v855_victris_cic_kanforget_thermo_decouple.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prompt: 'CONTEXT:


    V854 Exp10144 qualified Victris generation 55 (v55_exp10144, sha256:49d72f2ce2b517f68d44d8de8e5ad826b508c553f3c53cf272a92336a473a8c4,
    max_tick_ms=2.6523, offline null, external 1000 ms reply budget passed). V855 advances continuous FR-11 self-learning
    to generation 56 (v56_exp10156) integrating four verified 2025-2026 arXiv leads recorded in research-references.md: CIC
    (arXiv:2607.04430), KAN catastrophic-forgetting retention (arXiv:2511.12828), thermodynamic decoupling (arXiv:2605.18909),
    and equilibrium continuous-variable thermodynamic computing budget (arXiv:2607.16183).


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/victris_v55_10144.py (READ-ONLY)

    - scripts/experiments/experiment_10144_v854_victris_shiftjev_cop_ocira_metaebm.py (READ-ONLY)

    - tests/python/test_victris_v55_10144.py (READ-ONLY)


    TASK:


    Implement generation 56 Victris (v56_exp10156) as new V855-owned files only (openspec/capabilities/v855-victris-10156/spec.md,
    victris_v56_10156.py, experiment_10156_v855_victris_cic_kanforget_thermo_decouple.py, test_victris_v56_10156.py). Add
    deterministic local proxy guards for CIC, KAN-Forgetting retention, Thermodynamic Decoupling, and Equilibrium Thermodynamic
    compute budget, extend Conformal Elo and archive history to 56 generations (v1_exp9258 through v56_exp10156), enforce
    only the external 1000 ms reply budget gate, and preserve honest offline null (verdict_class="null", heldout_matches_played=0)
    when arena-sim wheel is absent.


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):


    - Gating checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified
    module (AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any pre-existing
    shared module.


    - Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure, and
    every timeout). health_run never changes a gate, verdict, or readiness score.


    - Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget
    is the sole timing gate).


    - Emit gate_policy = "current_milestone_only_v1", verdict_class (positive|circular_positive|null|blocked|disqualified|partial;
    never emit partial for external upstream blocks), per_unit_rows alongside rows, gate_check_summary, health_run, integer
    random_seed, sha256 reproducibility_checksum, positive finite float duration_s > 0, structured dict phase_timings_s (initialized
    at runner entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.855", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, positive finite float duration_s > 0, fail-closed rejection by scripts/adversarial_verify.py
    --json when duration_s is removed from a synthetic candidate payload, unified verifier_check across all four severity
    branches (clean -1, info-only 0 with flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn
    1, crit 2), scripts/verdict_row_consistency_lint.py --strict exit 0 on the final schema, direct imports from defining
    modules (strict mypy --strict clean), primary JSON <10 MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10156] phase=...", flush=True)`) at every phase boundary, before and after
    every subprocess, inside loops at <=60s intervals, and between <=200-line file chunks.

    2. Write spec.md (REQ-V855-VICTRIS-1..6, SCENARIO-V855-VICTRIS-1..6).

    3. Implement victris_v56_10156.py, experiment_10156_v855_victris_cic_kanforget_thermo_decouple.py, and test_victris_v56_10156.py
    (100.0% owned coverage, direct imports, duration_s > 0 plus missing-duration_s fail-closed test, all 4 verifier_check
    branches, strict row_lint, external 1000 ms budget).

    4. Run owned gating checks, cold replay, bounded health_run (<=120s), and publish results/experiment_10156_v855_victris_cic_kanforget_thermo_decouple.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10156), task_id ("exp10156-victris-cic-kanforget-thermo-decouple"), milestone ("2026.12.855"), gate_policy
    ("current_milestone_only_v1"), honest_verdict, verdict_class ("null"), random_seed (10156), reproducibility_checksum,
    duration_s, inference_substrate ("no_model_load_victris_v56"), inference_substrate_class ("no_model_load"), MODEL_SPECS
    ([]), target_model, generated_tokens (0), verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, health_run, victris_v56_ready_score, generation_count (56), heldout_matches_played (0), max_tick_ms,
    external_1000ms_budget_passed, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10156_v855_victris_cic_kanforget_thermo_decouple.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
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
- id: exp10157-musr-prospective-energy
  title: 'Exp10157: Cleanly fit and seal 31 prospective TAUR-Lab/MuSR item arms (fixing Exp10147 missing duration_s with <=1e-12
    diagnostic parity + CIC 2607.04430 + SHIFT-JEV 2610.34329 + GeoCA + TECP + CPR + CompCRC + 20 zero-shot transfer heads)
    strictly on retained Exp10146 TRAIN120/CAL90 (test_label_access_count=0)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.855
  deliverable: results/experiment_10157_v855_musr_prospective_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10155-contract
    artifact_field: v854_musr_admission_retained_score
    op: ==
    value: 1
  - upstream: exp10155-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  - &id001
    upstream: exp10155-contract
    artifact_field: v853_mmlu_heads_retained_score
    op: ==
    value: 1
  - &id002
    upstream: exp10155-contract
    artifact_field: v851_ragtruth_qa_heads_retained_score
    op: ==
    value: 1
  - &id003
    upstream: exp10155-contract
    artifact_field: v850_ragtruth_summary_heads_retained_score
    op: ==
    value: 1
  - &id004
    upstream: exp10155-contract
    artifact_field: v849_ragtruth_data2txt_heads_retained_score
    op: ==
    value: 1
  - &id005
    upstream: exp10155-contract
    artifact_field: v848_ai2science_heads_retained_score
    op: ==
    value: 1
  - &id006
    upstream: exp10155-contract
    artifact_field: v846_codeagent_heads_retained_score
    op: ==
    value: 1
  - &id007
    upstream: exp10155-contract
    artifact_field: v845_truthfulqa_heads_retained_score
    op: ==
    value: 1
  - &id008
    upstream: exp10155-contract
    artifact_field: v844_wiki_heads_retained_score
    op: ==
    value: 1
  - &id009
    upstream: exp10155-contract
    artifact_field: v842_acl_heads_retained_score
    op: ==
    value: 1
  - &id010
    upstream: exp10155-contract
    artifact_field: v840_mmlupro_heads_retained_score
    op: ==
    value: 1
  - &id011
    upstream: exp10155-contract
    artifact_field: v838_nlifever_heads_retained_score
    op: ==
    value: 1
  - &id012
    upstream: exp10155-contract
    artifact_field: v837_tool_heads_retained_score
    op: ==
    value: 1
  - &id013
    upstream: exp10155-contract
    artifact_field: v836_readme_heads_retained_score
    op: ==
    value: 1
  - &id014
    upstream: exp10155-contract
    artifact_field: v835_summ_heads_retained_score
    op: ==
    value: 1
  - &id015
    upstream: exp10155-contract
    artifact_field: v834_gsmplus_heads_retained_score
    op: ==
    value: 1
  - &id016
    upstream: exp10155-contract
    artifact_field: v833_prmbench_heads_retained_score
    op: ==
    value: 1
  - &id017
    upstream: exp10155-contract
    artifact_field: v831_fever_heads_retained_score
    op: ==
    value: 1
  - &id018
    upstream: exp10155-contract
    artifact_field: v830_qa_heads_retained_score
    op: ==
    value: 1
  - &id019
    upstream: exp10155-contract
    artifact_field: v829_dialogue_heads_retained_score
    op: ==
    value: 1
  - &id020
    upstream: exp10155-contract
    artifact_field: v828_general_heads_retained_score
    op: ==
    value: 1
  prompt: 'CONTEXT:


    V854 Exp10146 cleanly admitted all 300 TAUR-Lab/MuSR items (sha256:2908cfb25c851d68f9ffc1563a214daf8a82b47432fb9962ea22057104488a34,
    30 raw .npy pairs <=1e-12, label_access_count=0, evaluator_vault_unopened=true). V854 Exp10147 (sha256:fe368a52f2bc3c4494cfe193735b98c9d2578fe25ac06f66157231b33f11b8f9)
    passed 9 of 10 gates cleanly (100.0% coverage across 458/458 statements, cold_replay exit 0, row_lint exit 0, test_label_access_count=0,
    fitted_heads sha256:0f9c26712219a9755b2fc4ab9b07bce201040c6ccb42da600db10cde87241dbd) and disqualified solely on verifier_check
    METHODOLOGY_MISSING because top-level duration_s was omitted. Exp10157 closes this cleanly with top-level positive float
    duration_s > 0, synthetic missing-duration_s fail-closed unit testing, <=1e-12 parity verification against diagnostic
    Exp10147 fitted_heads.json on matching heads, and CIC provable-alignment abstention (arXiv:2607.04430) alongside SHIFT-JEV
    (2610.34329), GeoCA, TECP, CPR, and CompCRC.


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/musr_prospective_energy_10147.py (READ-ONLY)

    - scripts/experiments/experiment_10147_v854_musr_prospective_energy.py (READ-ONLY)

    - tests/python/test_musr_prospective_energy_10147.py (READ-ONLY)

    - results/experiment_10146_v854_musr_admission.json (READ-ONLY)


    TASK:


    Fulfill the Energy-Based Calibrated-Decision Training Floor strictly on retained Exp10146 TAUR-Lab/MuSR TRAIN120/CAL90
    (test_label_access_count=0, evaluator_vault_unopened=true) as new V855-owned files only (openspec/capabilities/v855-musr-prospective-energy-10157/spec.md,
    musr_prospective_energy_10157.py, experiment_10157_v855_musr_prospective_energy.py, test_musr_prospective_energy_10157.py).
    Fit and seal all 31 prospective TAUR-Lab/MuSR item arms (11 in-domain incl. localized_contrastive_energy, probability_length_rich,
    combined_rich, cgm_semantic_energy, cgm_prob_control, hallufield_thermo_energy, touckan_energy + 20 zero-shot transfer
    heads from Exp10135 cais/mmlu through Exp9799 General), calibrate CIC (2607.04430), SHIFT-JEV (2610.34329), GeoCA (2604.27914),
    TECP (2509.00461), CPR (2605.08077), CompCRC, FST-CP, e-CRC, and SLICE strictly on Pure-CAL90, verify <=1e-12 numerical
    parity on matching fitted heads against diagnostic Exp10147 fitted_heads.json, emit positive finite float duration_s >
    0, and publish SHA256-hashed fitted_heads.json and sealed_predictions.json.


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):


    - Gating checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified
    module (AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any pre-existing
    shared module.


    - Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure, and
    every timeout). health_run never changes a gate, verdict, or readiness score.


    - Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget
    is the sole timing gate).


    - Emit gate_policy = "current_milestone_only_v1", verdict_class (positive|circular_positive|null|blocked|disqualified|partial;
    never emit partial for external upstream blocks), per_unit_rows alongside rows, gate_check_summary, health_run, integer
    random_seed, sha256 reproducibility_checksum, positive finite float duration_s > 0, structured dict phase_timings_s (initialized
    at runner entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.855", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, positive finite float duration_s > 0, fail-closed rejection by scripts/adversarial_verify.py
    --json when duration_s is removed from a synthetic candidate payload, unified verifier_check across all four severity
    branches (clean -1, info-only 0 with flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn
    1, crit 2), scripts/verdict_row_consistency_lint.py --strict exit 0 on the final schema, direct imports from defining
    modules (strict mypy --strict clean), primary JSON <10 MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10157] phase=...", flush=True)`) at every phase boundary, before and after
    every subprocess, inside loops at <=60s intervals, and between <=200-line file chunks.

    2. Write spec.md (REQ-V855-MUSR-STATIC-1..6, SCENARIO-V855-MUSR-STATIC-1..6).

    3. Implement musr_prospective_energy_10157.py, experiment_10157_v855_musr_prospective_energy.py, and test_musr_prospective_energy_10157.py
    (100.0% owned coverage, direct imports, positive float duration_s > 0 plus synthetic missing-duration_s fail-closed test
    against scripts/adversarial_verify.py --json, all 4 verifier_check branches, strict row_lint, cold replay).

    4. Fit and seal all 31 arms strictly on TRAIN120/CAL90, verify <=1e-12 diagnostic parity vs Exp10147 fitted_heads.json,
    verify test_label_access_count=0 and evaluator_vault_unopened=true, and save <10 MB primary JSON via sidecars.

    5. Run owned gating checks, cold replay, bounded health_run (<=120s), and publish results/experiment_10157_v855_musr_prospective_energy.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10157), task_id ("exp10157-musr-prospective-energy"), milestone ("2026.12.855"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class ("null"), random_seed (10157), reproducibility_checksum, duration_s, inference_substrate
    ("no_model_load_musr_prospective_static_v855"), inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model,
    generated_tokens (0), verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference, runner_identity,
    health_run, musr_static_predictions_ready_score, arm_count (31), in_domain_arm_count (11), zero_shot_transfer_arm_count
    (20), diagnostic_exp10147_max_abs_diff, test_label_access_count (0), evaluator_vault_unopened (true), fitted_heads_reference,
    sealed_predictions_reference, cic_calibration_summary, shift_jev_calibration_summary, geoca_calibration_summary, tecp_calibration_summary,
    cpr_calibration_summary, conformal_policy_summary, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10157_v855_musr_prospective_energy.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
  prior_failures:
  - &id021
    experiment_id: exp10147-musr-prospective-energy
    verdict: complete_disqualified_v854_musr_prospective_static
    addressed_by: 'In V854, Exp10147 (results/experiment_10147_v854_musr_prospective_energy.json, sha256:fe368a52f2bc3c4494cfe193735b98c9d2578fe25ac06f66157231b33f11b8f9)
      passed 9 of 10 gates cleanly (100.0% owned coverage across 458/458 statements, cold_replay exit 0, row_lint exit 0,
      test_label_access_count=0, evaluator_vault_unopened=true) and disqualified solely on verifier_check (METHODOLOGY_MISSING
      warn: Compute-bound artifact missing: duration_s. Methodology unverifiable.) because top-level duration_s was omitted.
      V855 requires top-level positive float duration_s > 0 in every task artifact and enforces owned unit tests verifying
      both duration_s > 0 passes and synthetic missing-duration_s fails closed under scripts/adversarial_verify.py --json.'
    retire_if_same_verdict: true
  - experiment_id: exp10126-mmlu-prospective-energy
    verdict: blocked_gate_check_failed
    addressed_by: In V852, Exp10126 was pre-gate skipped because upstream Exp10125 blocked on Exp10123's flag_count==0 verifier_check
      bug. Exp10135 runs on cleanly admitted Exp10134 (900 cais/mmlu items) and adds GeoCA (2604.27914) and TECP (2509.00461)
      conformal calibration on Pure-CAL240.
    retire_if_same_verdict: true
  - experiment_id: exp10055-ai2science-prospective-energy
    verdict: blocked_gate_check_failed
    addressed_by: In V847, Exp10055 did not run because Exp10048 blocked on the 3-char train SHA256 typo. Exp10062-Exp10068
      unblock admission and Exp10069 adds SCRC-I (2512.12844) and CTRC (2502.20285).
    retire_if_same_verdict: true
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
- id: exp10158-musr-decision-audit
  title: 'Exp10158: Authenticate Exp10157 static and retained Exp10148 online seals, open Exp10141 TAUR-Lab/MuSR sealed TEST90
    vault once (<10 MB compact JSON via sidecars, N=90, 10,000 paired bootstrap draws, seed=10141), and audit GAP-ORACLE-DISTINCT,
    combined_rich, symmetric CGM, CIC + SHIFT-JEV + GeoCA + TECP + CPR + full conformal suite, 3 narrative subtasks, 20-source
    transfer, and zero-runtime-confound shifted self-learning (cais/mmlu C2 vs RAGTruth/Summary C2)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.855
  deliverable: results/experiment_10158_v855_musr_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10155-contract
    artifact_field: v854_musr_admission_retained_score
    op: ==
    value: 1
  - upstream: exp10157-musr-prospective-energy
    artifact_field: musr_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp10155-contract
    artifact_field: v854_musr_online_retained_score
    op: ==
    value: 1
  prompt: 'CONTEXT:


    Exp10141 pre-sealed 300 unexposed TAUR-Lab/MuSR long-context narratives (99.67% >512 tokens, 3 subtasks: murder_mystery,
    object_placements, team_allocation, sealed TEST90 vault strictly unopened through Exp10145, Exp10146, Exp10148, and Exp10157).
    Exp10157 sealed all 31 static predictions (incl. CIC 2607.04430 and SHIFT-JEV 2610.34329) and retained Exp10148 sealed
    zero-runtime-confound shifted self-learning predictions (cais/mmlu C2 vs RAGTruth/Summary C2 -> MuSR C2 STREAM120 with
    COP/OCIRA/SHIFT-JEV shadows).


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/mmlu_decision_audit_10137.py (READ-ONLY)

    - scripts/experiments/experiment_10137_v853_mmlu_decision_audit.py (READ-ONLY)

    - tests/python/test_mmlu_decision_audit_10137.py (READ-ONLY)

    - results/experiment_10141_v853_musr_cohort_authority.json (READ-ONLY)

    - results/experiment_10148_v854_musr_shifted_self_learning.json (READ-ONLY)


    TASK:


    Authenticate Exp10157 static and retained Exp10148 online SHA256 seals before opening Exp10141''s sealed TAUR-Lab/MuSR
    TEST90 vault exactly once (N=90, 10,000 paired bootstrap draws, seed=10141). Create ONLY new V855-owned files (openspec/capabilities/v855-musr-decision-audit-10158/spec.md,
    musr_decision_audit_10158.py, experiment_10158_v855_musr_decision_audit.py, test_musr_decision_audit_10158.py). Audit
    standalone localized_contrastive_energy vs probability_length_rich (GAP-ORACLE-DISTINCT), combined_rich incremental fusion,
    symmetric CGM (cgm_semantic_energy vs cgm_prob_control), CIC (2607.04430), SHIFT-JEV (2610.34329), GeoCA, TECP, CPR, CompCRC,
    FST-CP, e-CRC, SLICE, 3 narrative subtask strata, 20-source zero-shot transfer, and shifted continuous self-learning (cais/mmlu
    C2 vs RAGTruth/Summary C2). Emit honest verdict_class (positive only if primary CI95 excludes 0 on both AUROC and Brier;
    otherwise null). Keep primary JSON strictly <10 MB via hashed sidecars.


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):


    - Gating checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified
    module (AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any pre-existing
    shared module.


    - Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure, and
    every timeout). health_run never changes a gate, verdict, or readiness score.


    - Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget
    is the sole timing gate).


    - Emit gate_policy = "current_milestone_only_v1", verdict_class (positive|circular_positive|null|blocked|disqualified|partial;
    never emit partial for external upstream blocks), per_unit_rows alongside rows, gate_check_summary, health_run, integer
    random_seed, sha256 reproducibility_checksum, positive finite float duration_s > 0, structured dict phase_timings_s (initialized
    at runner entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.855", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, positive finite float duration_s > 0, fail-closed rejection by scripts/adversarial_verify.py
    --json when duration_s is removed from a synthetic candidate payload, unified verifier_check across all four severity
    branches (clean -1, info-only 0 with flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn
    1, crit 2), scripts/verdict_row_consistency_lint.py --strict exit 0 on the final schema, direct imports from defining
    modules (strict mypy --strict clean), primary JSON <10 MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10158] phase=...", flush=True)`) at every phase boundary, before and after
    every subprocess, inside loops at <=60s intervals, and between <=200-line file chunks.

    2. Write spec.md (REQ-V855-MUSR-AUDIT-1..6, SCENARIO-V855-MUSR-AUDIT-1..6).

    3. Implement musr_decision_audit_10158.py, experiment_10158_v855_musr_decision_audit.py, and test_musr_decision_audit_10158.py
    (100.0% owned coverage, direct imports, positive float duration_s > 0 plus missing-duration_s fail-closed test, all 4
    verifier_check branches, strict row_lint, cold replay).

    4. Authenticate Exp10157 and Exp10148 seals, open Exp10141 TEST90 vault once, run 10,000-draw paired bootstrap (seed=10141),
    and write compact <10 MB JSON + hashed sidecars.

    5. Run owned gating checks, cold replay, bounded health_run (<=120s), and publish results/experiment_10158_v855_musr_decision_audit.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10158), task_id ("exp10158-musr-decision-audit"), milestone ("2026.12.855"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10158), reproducibility_checksum, duration_s, inference_substrate ("no_model_load_musr_sealed_test90_audit_v855"),
    inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model, generated_tokens (0), verifier_is_oracle
    (false), phase_timings_s, task_timestamps, task_clock_reference, runner_identity, health_run, musr_audit_complete_score,
    test_item_count (90), bootstrap_draws (10000), bootstrap_seed (10141), primary_comparison, combined_rich_comparison, cgm_comparison,
    cic_audit_summary, shift_jev_audit_summary, conformal_audit_summary, subtask_strata_summary, zero_shot_transfer_summary,
    shifted_self_learning_summary, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10158_v855_musr_decision_audit.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
  prior_failures:
  - &id022
    experiment_id: exp10149-musr-decision-audit
    verdict: blocked_gate_check_failed
    addressed_by: In V854, Exp10149 (sha256:dbe0d06751935e6594518a616af3e69be3499e8a2189a52b4098e359d417f9de) pre-gate blocked
      cleanly because Exp10147 omitted top-level duration_s (musr_static_predictions_ready_score=0), keeping Exp10141 TEST90
      strictly unopened. V855 closes Exp10147 cleanly in Exp10157 with positive float duration_s > 0 and missing-duration_s
      fail-closed unit tests before auditing sealed TEST90.
    retire_if_same_verdict: true
  - experiment_id: exp10128-mmlu-decision-audit
    verdict: blocked_gate_check_failed
    addressed_by: In V852, Exp10128 was pre-gate skipped because upstream Exp10125 blocked on Exp10123's flag_count==0 verifier_check
      bug, keeping Exp10118's TEST300 vault strictly unopened. Exp10137 authenticates Exp10135 and Exp10136 seals and opens
      official TEST300 once.
    retire_if_same_verdict: true
  - experiment_id: exp10057-ai2science-decision-audit
    verdict: blocked_gate_check_failed
    addressed_by: In V847, Exp10057 did not run because Exp10048 blocked on the 3-char train SHA256 typo. Exp10062-Exp10070
      unblock the sealed audit and Exp10071 adds SCRC-I, CTRC tail-risk, and Kotte feasibility floor.
    retire_if_same_verdict: true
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
- id: exp10159-musr-c2-complete-cost
  title: 'Exp10159: Measure 3rd-family native Zero-Shift Chunked-1024 (C2) complete-service cost on long-context TAUR-Lab/MuSR
    (100 TRAIN120 items, 600 GPU1 fwds across 3 fresh procs, mandatory <2s Real-Heads CPU Pre-Flight Parity vs Exp10157, 0.0
    drift, 1.0 parity, 3-family Amdahl vs Exp10106/Exp10138, updated 2607.16183/2506.15121/2602.15985 HW/Rust map)'
  phase: 2
  track: efficiency
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 28
  per_unit_rows: true
  milestone: 2026.12.855
  deliverable: results/experiment_10159_v855_musr_c2_complete_cost.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10155-contract
    artifact_field: v849_c2_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp10155-contract
    artifact_field: v854_musr_admission_retained_score
    op: ==
    value: 1
  - upstream: exp10157-musr-prospective-energy
    artifact_field: musr_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp10155-contract
    artifact_field: v854_musr_online_retained_score
    op: ==
    value: 1
  prompt: "CONTEXT:\n\nExp10106 (RAGTruth Data2txt, 4.141s mean, 2.423x Amdahl) and Exp10138 (cais/mmlu, 2.518s mean, 13.995x\
    \ Amdahl) qualified dual-family native Zero-Shift C2 complete-service costs. Neither measured >512-token multi-step narrative\
    \ reasoning. Exp10159 benchmarks Carnot's 3rd-family native Zero-Shift C2 complete-service cost on 100 long-context TAUR-Lab/MuSR\
    \ TRAIN120 items (600 live GPU1 forwards across 3 fresh processes, generated_tokens=0, CARNOT_LOGITS_RETENTION=hash_only)\
    \ with mandatory <2s Real-Heads CPU Pre-Flight Parity Test against actual Exp10157 fitted_heads.json BEFORE acquiring\
    \ GpuLease, and updates the Dec 2026 external hardware/Rust map (arXiv:2607.16183, 2506.15121, 2602.15985, KANEL\xC9,\
    \ Kani).\n\nEXISTING CODE TO READ FIRST:\n\n- python/carnot/reporting/mmlu_c2_complete_cost_10138.py (READ-ONLY)\n- scripts/experiments/experiment_10138_v853_mmlu_c2_complete_cost.py\
    \ (READ-ONLY)\n- tests/python/test_mmlu_c2_complete_cost_10138.py (READ-ONLY)\n- results/experiment_10146_v854_musr_admission.json\
    \ (READ-ONLY)\n\nTASK:\n\nMeasure native Zero-Shift Chunked-1024 (C2) complete-service cost on 100 TAUR-Lab/MuSR TRAIN120\
    \ items across 3 fresh GPU1 worker processes (CUDA_VISIBLE_DEVICES=1, exclusive GpuLease, 200 fwds per process = 600 total_live_forwards,\
    \ generated_tokens=0, CARNOT_LOGITS_RETENTION=hash_only, nested run_spec so zero TAUTOLOGY collision). Create ONLY new\
    \ V855-owned files (openspec/capabilities/v855-musr-c2-complete-cost-10159/spec.md, musr_c2_complete_cost_10159.py, experiment_10159_v855_musr_c2_complete_cost.py,\
    \ test_musr_c2_complete_cost_10159.py). Include a mandatory <2s Real-Heads CPU Pre-Flight Parity Test in owned unit tests\
    \ loading actual Exp10157 fitted_heads.json and scoring real Exp10146 TRAIN120[0] (asserting set(heads.keys()) <= set(designs.keys())\
    \ and <=1e-12 parity before GPU execution). Measure full-service latency (LLM forward + feature extraction + 31-head scoring\
    \ + online update + durable persistence), compute 3-family Amdahl ceiling vs Exp10106 and Exp10138, stamp milestone=\"\
    2026.12.855\" on every gpu_telemetry row, keep label_access_count=0 on TEST90, and unit-test BOTH completed model_load_no_generation\
    \ and blocked_no_run payloads against scripts/adversarial_verify.py --json.\n\nVALIDATION GATE POLICY (operator decision\
    \ 2026-11-30; gate_policy = current_milestone_only_v1):\n\n- Gating checks cover ONLY files created or modified by THIS\
    \ task plus existing tests that directly import a modified module (AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any pre-existing shared module.\n\n- Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run\
    \ (record what ran, every failure, and every timeout). health_run never changes a gate, verdict, or readiness score.\n\
    \n- Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply\
    \ budget is the sole timing gate).\n\n- Emit gate_policy = \"current_milestone_only_v1\", verdict_class (positive|circular_positive|null|blocked|disqualified|partial;\
    \ never emit partial for external upstream blocks), per_unit_rows alongside rows, gate_check_summary, health_run, integer\
    \ random_seed, sha256 reproducibility_checksum, positive finite float duration_s > 0, structured dict phase_timings_s\
    \ (initialized at runner entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle\
    \ = false.\n\nLIVENESS, CHUNKING, AND STE100 DISCIPLINE:\n\n- Flush a timestamped progress line (`print(..., flush=True)`)\
    \ at EVERY phase boundary, BEFORE and AFTER every minute-scale call (model load, inference, benchmark, pytest, cold replay,\
    \ cargo build, subprocess), and inside long loops at <=60s heartbeat intervals so no silence gap approaches 600s.\n\n\
    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single\
    \ tool call stalls.\n\n- Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed\
    \ sidecars.\n\n- Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit:\
    \ short active sentences, <=20 words per instruction, plain words, no emojis).\n\n- Owned unit tests MUST explicitly assert:\
    \ milestone == \"2026.12.855\", exact task_id, exact experiment_id, integer random_seed, sha256 reproducibility_checksum,\
    \ positive finite float duration_s > 0, fail-closed rejection by scripts/adversarial_verify.py --json when duration_s\
    \ is removed from a synthetic candidate payload, unified verifier_check across all four severity branches (clean -1, info-only\
    \ 0 with flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn 1, crit 2), scripts/verdict_row_consistency_lint.py\
    \ --strict exit 0 on the final schema, direct imports from defining modules (strict mypy --strict clean), primary JSON\
    \ <10 MB, and 100.0% owned statement coverage.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(\"[exp10159]\
    \ phase=...\", flush=True)`) at every phase boundary, before and after model load, each GPU worker process, pytest, and\
    \ cold replay, inside item loops at <=60s intervals, and between <=200-line file chunks.\n2. Write spec.md (REQ-V855-MUSR-COST-1..6,\
    \ SCENARIO-V855-MUSR-COST-1..6).\n3. Implement musr_c2_complete_cost_10159.py, experiment_10159_v855_musr_c2_complete_cost.py,\
    \ and test_musr_c2_complete_cost_10159.py (100.0% owned coverage, direct imports, mandatory <2s Real-Heads CPU Pre-Flight\
    \ Parity Test vs actual Exp10157 fitted_heads.json, duration_s > 0 plus missing-duration_s fail-closed test, completed\
    \ + blocked_no_run adversarial_verify tests, all 4 verifier_check branches, strict row_lint).\n4. Execute 3 fresh GPU1\
    \ worker processes (200 fwds each, 600 total, CARNOT_LOGITS_RETENTION=hash_only), verify 0.0 cross-process drift and 1.0\
    \ parity, and compute 3-family Amdahl ceiling plus external HW/Rust map (external leads only, zero local HW speedup claims).\n\
    5. Run owned gating checks, <30s CPU cold replay, bounded health_run (<=120s), and publish results/experiment_10159_v855_musr_c2_complete_cost.json.\n\
    \nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10159), task_id (\"exp10159-musr-c2-complete-cost\"), milestone (\"2026.12.855\"\
    ), gate_policy (\"current_milestone_only_v1\"), honest_verdict, verdict_class, random_seed (10159), reproducibility_checksum,\
    \ duration_s, inference_substrate (\"live_gpu1_frozen_gguf_chunked1024_complete_service_cost\"), inference_substrate_class\
    \ (\"model_load_no_generation\"), MODEL_SPECS ([\"unsloth/Qwen3.8-27B-GGUF\"]), target_model, generated_tokens (0), verifier_is_oracle\
    \ (false), phase_timings_s, task_timestamps, task_clock_reference, runner_identity, health_run, musr_c2_complete_cost_ready_score,\
    \ run_spec, total_live_forwards (600), cross_process_max_abs_diff, parity_pass_rate, mean_service_s, amdahl_ceiling, three_family_cost_comparison,\
    \ external_hw_rust_map, peak_vram_mb, gpu_telemetry, gpu_monitor_available, concurrent_model_count (1), runner_selection\
    \ (\"single_gpu_leased_gpu1\"), rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root}\
    \ && CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10159_v855_musr_c2_complete_cost.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
  prior_failures:
  - experiment_id: exp10150-musr-c2-complete-cost
    verdict: blocked_gate_check_failed
    addressed_by: In V854, Exp10150 (sha256:b18c69c430a104a1b32171a59e59edcd805371780873aaa9fa4f3815926c4fe4) pre-gate blocked
      cleanly with zero wasted GPU time because Exp10147 omitted top-level duration_s. V855 closes Exp10147 cleanly in Exp10157
      (duration_s > 0) and runs Exp10159 with mandatory <2s Real-Heads CPU Pre-Flight Parity Test against Exp10157 fitted_heads.json.
    retire_if_same_verdict: true
  - experiment_id: exp10092-ragtruth-data2txt-c2-complete-cost
    verdict: blocked_native_precondition_or_safety_deadline
    addressed_by: In V850, Exp10092 (sha256:7923adacca1d874a6b54a7290849b8d128ba193468d5b6d54e52578660d0d7b4) crashed on item
      0 with KeyError:'symmetric_cgm_probability_control' because mocked tests skipped real Exp10084 fitted_heads.json keys.
      Exp10106 enforces a mandatory <2s Real-Heads CPU Pre-Flight Parity Test against actual Exp10084 fitted_heads.json and
      Exp10083 TRAIN240[0] in unit tests and runner preflight BEFORE acquiring GpuLease.
    retire_if_same_verdict: true
  - experiment_id: exp10051-codeagent-native-service-cost
    verdict: complete_null_v847_codeagent_native_service_cost
    addressed_by: In V847, Exp10051 (sha256:13d8ea81e9e2e01f86bcb2f58b35963d14669abc183dc143539926a88ee285cd) completed all
      3 GPU1 processes (600 forwards in 1,680.3s, 0.0 drift, 7.77e-16 Rust parity, 100% coverage) and disqualified SOLELY
      on adversarial_verify.py TAUTOLOGY (requested_live_forwards=600 == total_live_forwards=600), with a slow 670.5s cold_replay.
      Exp10065 removes top-level requested_live_forwards (nested in run_spec), uses fast CPU sidecar cold_replay (<30s), and
      unit-tests the full-schema 600-forward payload against adversarial_verify.py expecting 0 flags.
    retire_if_same_verdict: true
  - experiment_id: exp10043-codeagent-cost-and-factorial-shift
    verdict: blocked_measurement_safety_deadline_incomplete_C2
    addressed_by: In V846, Exp10043 (sha256:2c284a2c9bdccff34ab45bdb12545fac327c83aae7cf5f2b30bbbddc135095ae) bundled 1,200
      live GPU1 forwards into one 3300s deadline (3 Code-Agent L_pad=1024 cost procs = 1,664.5s plus 3 TruthfulQA factorial
      cells = 1,489s+), stopping mid-cell C2 (145/200) and flagging SUBSTRATE_CLASS_MISMATCH. V847 decouples the two GPU1
      workloads into Exp10050 (complete 4-cell 2x2 factorial, 800 fwds ~1,905s) and Exp10051 (native Code-Agent cost, 600
      fwds ~1,665s), each >1,300s under 3300s, and unit-tests blocked_no_run on blocked_* paths.
    retire_if_same_verdict: true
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
- id: exp10160-musr-rust-parity
  title: 'Exp10160: Prove PAIRED_METRIC_COLLAPSE-free, ULP-tie-safe, Kani-disciplined zero-unsafe 31-head pure-Rust parity
    on TAUR-Lab/MuSR (300 items, <=1e-12 vs Exp10157 Python float64, 0 unsafe, strict row_lint unit tests on mixed 1e-14/0.0
    rows)'
  phase: 2
  track: rust_parity
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.855
  deliverable: results/experiment_10160_v855_musr_rust_parity.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10155-contract
    artifact_field: v854_musr_admission_retained_score
    op: ==
    value: 1
  - upstream: exp10157-musr-prospective-energy
    artifact_field: musr_static_predictions_ready_score
    op: ==
    value: 1
  prompt: 'CONTEXT:


    Exp10093 (RAGTruth Data2txt), Exp10120 (RAGTruth/Summary), Exp10121 (RAGTruth/QA), and Exp10139 (cais/mmlu, 5.68e-14,
    0 unsafe) proved PAIRED_METRIC_COLLAPSE-free zero-unsafe pure-Rust parity on four Zero-Shift C2 benchmarks. Exp10160 adds
    Carnot''s 5th Zero-Shift C2 pure-Rust parity binary for all 31 TAUR-Lab/MuSR item arms sealed in Exp10157 (incl. CIC 2607.04430
    and SHIFT-JEV 2610.34329 conformal decision policies) across all 300 admitted items from Exp10146.


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/mmlu_rust_parity_10139.py (READ-ONLY)

    - scripts/experiments/experiment_10139_v853_mmlu_rust_parity.py (READ-ONLY)

    - tests/python/test_mmlu_rust_parity_10139.py (READ-ONLY)

    - crates/carnot-core/src/bin/contrastive_energy_10139.rs (READ-ONLY)


    TASK:


    Implement a zero-unsafe, panic-free, Kani-disciplined pure-Rust binary (crates/carnot-core/src/bin/contrastive_energy_10160.rs)
    plus V855-owned Python harness and tests (openspec/capabilities/v855-musr-rust-parity-10160/spec.md, musr_rust_parity_10160.py,
    experiment_10160_v855_musr_rust_parity.py, test_musr_rust_parity_10160.py) verifying <=1e-12 numerical parity against
    Exp10157 float64 across all 300 TAUR-Lab/MuSR items and all 31 item heads (plus CIC, SHIFT-JEV, GeoCA, TECP, CPR, CompCRC,
    FST-CP, e-CRC, SLICE). Forbid substrings "score", "rate", "mean", and "delta" in per-row parity diff keys to prevent PAIRED_METRIC_COLLAPSE,
    and unit-test synthetic equal-ULP and mixed 1e-14/0.0 rows against both scripts/adversarial_verify.py --json and scripts/verdict_row_consistency_lint.py
    --strict. Run cargo build --release --bin contrastive_energy_10160, cargo clippy -p carnot-core --bin contrastive_energy_10160
    -- -D warnings, cargo fmt --check, and zero-unsafe AST check.


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):


    - Gating checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified
    module (AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any pre-existing
    shared module.


    - Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure, and
    every timeout). health_run never changes a gate, verdict, or readiness score.


    - Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget
    is the sole timing gate).


    - Emit gate_policy = "current_milestone_only_v1", verdict_class (positive|circular_positive|null|blocked|disqualified|partial;
    never emit partial for external upstream blocks), per_unit_rows alongside rows, gate_check_summary, health_run, integer
    random_seed, sha256 reproducibility_checksum, positive finite float duration_s > 0, structured dict phase_timings_s (initialized
    at runner entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.855", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, positive finite float duration_s > 0, fail-closed rejection by scripts/adversarial_verify.py
    --json when duration_s is removed from a synthetic candidate payload, unified verifier_check across all four severity
    branches (clean -1, info-only 0 with flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn
    1, crit 2), scripts/verdict_row_consistency_lint.py --strict exit 0 on the final schema, direct imports from defining
    modules (strict mypy --strict clean), primary JSON <10 MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10160] phase=...", flush=True)`) at every phase boundary, before and after
    cargo build, clippy, pytest, and cold replay, inside loops at <=60s intervals, and between <=200-line file chunks.

    2. Write spec.md (REQ-V855-MUSR-RUST-1..6, SCENARIO-V855-MUSR-RUST-1..6).

    3. Implement crates/carnot-core/src/bin/contrastive_energy_10160.rs (0 unsafe blocks, ULP-tie-safe, Kani-disciplined bounds
    checks), musr_rust_parity_10160.py, experiment_10160_v855_musr_rust_parity.py, and test_musr_rust_parity_10160.py (100.0%
    owned coverage, direct imports, positive float duration_s > 0 plus missing-duration_s fail-closed test, equal-ULP & mixed
    1e-14/0.0 row_lint/adversarial_verify tests, all 4 verifier_check branches).

    4. Build and run contrastive_energy_10160 across all 300 TAUR-Lab/MuSR items, verify <=1e-12 parity across all 31 heads
    and 0 unsafe blocks, and keep label_access_count=0 on TEST90.

    5. Run owned gating checks, cold replay, bounded health_run (<=120s), and publish results/experiment_10160_v855_musr_rust_parity.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10160), task_id ("exp10160-musr-rust-parity"), milestone ("2026.12.855"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10160), reproducibility_checksum, duration_s, inference_substrate ("no_model_load_musr_pure_rust_parity_v855"),
    inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model, generated_tokens (0), verifier_is_oracle
    (false), phase_timings_s, task_timestamps, task_clock_reference, runner_identity, health_run, musr_rust_parity_ready_score,
    head_count (31), item_count (300), max_abs_parity_diff_overall, unsafe_block_count (0), rust_binary_path, rust_binary_sha256,
    rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10160_v855_musr_rust_parity.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
  prior_failures:
  - experiment_id: exp10151-musr-rust-parity
    verdict: blocked_gate_check_failed
    addressed_by: In V854, Exp10151 (sha256:c0050fdd345174081fdb5eafa08ba7dfba4bdcf3fdf8f7fd0ed3848c50576522) pre-gate blocked
      cleanly because Exp10147 omitted top-level duration_s. V855 closes Exp10147 cleanly in Exp10157 (duration_s > 0) and
      runs Exp10160 zero-unsafe 31-head pure-Rust parity on TAUR-Lab/MuSR.
    retire_if_same_verdict: true
  - experiment_id: exp10107-ragtruth-summary-rust-parity
    verdict: complete_disqualified_v851_ragtruth_summary_rust_parity
    addressed_by: In V851, Exp10107 (results/experiment_10107_v851_ragtruth_summary_rust_parity.json, sha256:7a56b4602076fb304b36f500037bc49763a3f3c516a74c73f0e93b376b243979)
      passed 16 of 17 gates (cargo build/test/clippy/rustfmt, owned pytest, 100% owned coverage, cold replay, adversarial_verify,
      max_abs_parity_diff_overall=2.1316e-14, unsafe_block_count=0) and failed solely on row_lint (scripts/verdict_row_consistency_lint.py
      --strict, exit 1) with PAIRED_METRIC_COLLAPSE because per-row parity_summary named sibling float64 diff keys score (for
      SCoRE conformal) and token_scores, both matching _metric_like substring score when one was 1.42e-14 and the other was
      0.0. V852 renames all per-row parity diff keys to avoid score/rate/mean/delta substrings (sc_conformal_diff, tok_head_diff,
      prob_all_heads_diff, etc.) and adds a mandatory owned unit test running scripts/verdict_row_consistency_lint.py --strict
      on synthetic mixed 1e-14 and 0.0 rows (exit_code==0).
    retire_if_same_verdict: true
  - experiment_id: exp10072-ai2science-rust-parity
    verdict: complete_disqualified_v848_ai2science_rust_parity
    addressed_by: 'In V848, Exp10072 (sha256:459c860394d4161476cfb1bb5a6d1aca832274ef475808d86903ef38325e663b) passed 100%
      of its Kani-disciplined 26-head Rust parity checks (<=5.68e-14 across 900 ARC items, 0 unsafe, 100% coverage) and disqualified
      solely on CRITICAL: TAUTOLOGY because two top-level float64 ULP fields tied at 1.3322676295501878e-15. Exp10079 nests
      all per-component diffs inside parity_summary, emits only one top-level scalar (max_abs_parity_diff_overall), and unit-tests
      a synthetic equal-ULP payload against scripts/adversarial_verify.py --json asserting flag_count==0.'
    retire_if_same_verdict: true
  - experiment_id: exp10058-ai2science-rust-parity
    verdict: blocked_gate_check_failed
    addressed_by: In V847, Exp10058 did not run because Exp10048 blocked on the 3-char train SHA256 typo. Exp10062-Exp10069
      unblock Rust parity and Exp10072 adds Kani-disciplined SCRC-I/CTRC parity.
    retire_if_same_verdict: true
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
- id: exp10161-summ-long-logits-a
  title: 'Exp10161: Collect TAUTOLOGY-clean deterministic dual-pass Zero-Shift Chunked-1024 (C2) GPU1 logits for HaluEval/summarization-Long
    Shard A (nested shard_spec 0:300, 602 fwds, 30 raw .npy pairs, HalluField + TECP + rank-gap + SHIFT-JEV + 2605.18909 decoupling,
    CARNOT_LOGITS_RETENTION=hash_only, label_access_count=0)'
  phase: 3
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 26
  per_unit_rows: true
  milestone: 2026.12.855
  deliverable: results/experiment_10161_v855_summ_long_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10155-contract
    artifact_field: v849_c2_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp10155-contract
    artifact_field: v854_summ_long_cohort_retained_score
    op: ==
    value: 1
  prompt: 'CONTEXT:


    Exp10153 pre-sealed 600 strictly unexposed length-matched unique-document HaluEval/summarization-Long items (sha256:c122ccde527a26a0db984fa4ea88de2f7eba5b159132ebc5a4aa294261c55e8d,
    100.0% >512 tokens <=1022, answer_len_auroc=0.4801, 0 overlap vs 57 rosters, TRAIN240/CAL180/TEST180, two equal Zero-Shift
    C2 shards a=[0,300] sha256:40d1e4fa418a07b66432975d5515480fd37e222af7058aa542f7ca55b1398ab1 and b=[300,600] sha256:de6e2affa06e1d272dd39a1ac5d8a055163c38a5886aa8d45488aa121bd2f3f0,
    evaluator_vault_unopened=true). Exp10145 proved clean single-shard Zero-Shift C2 GPU1 collection (602 fwds, 0.0 spot-check
    diff, structured spot_check_max_abs_logit_error dict).


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/musr_logits_a_10145.py (READ-ONLY)

    - scripts/experiments/experiment_10145_v854_musr_logits_a.py (READ-ONLY)

    - tests/python/test_musr_logits_a_10145.py (READ-ONLY)

    - results/experiment_10153_v854_summ_long_cohort_authority.json (READ-ONLY)


    TASK:


    Collect deterministic dual-pass teacher-forced Zero-Shift C2 logits (CUDA_VISIBLE_DEVICES=1, exclusive GpuLease, generated_tokens=0)
    for HaluEval/summarization-Long Shard A (nested shard_spec with start=0, end=300, item_count=300, planned_forwards=602;
    NEVER emit top-level slice_start or slice_end). Create ONLY new V855-owned files (openspec/capabilities/v855-summ-long-logits-a-10161/spec.md,
    summ_long_logits_a_10161.py, experiment_10161_v855_summ_long_logits_a.py, test_summ_long_logits_a_10161.py). Run 2 spot-check
    forwards plus 600 shard forwards (total_live_forwards=602). Retain raw float32 .npy logit pairs ONLY for the 30 deterministic
    audit indices (every 10th item) needed by Exp10163 cold float64 recompute; set CARNOT_LOGITS_RETENTION=hash_only for all
    other items. Compute per-item HalluField (2509.10753), TECP (2509.00461), top-5 rank-gap (2612.12950), SHIFT-JEV (2610.34329),
    and thermodynamic-decoupling entropy-vs-energy features (2605.18909). Emit structured spot_check_max_abs_logit_error dict
    (measured, comparison, evidence_reference) and stamp milestone="2026.12.855" on every gpu_telemetry row. NEVER read evaluator_vault.json
    (label_access_count=0, evaluator_vault_unopened=true). Unit-test BOTH completed model_load_no_generation and blocked_no_run
    payloads against scripts/adversarial_verify.py --json.


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):


    - Gating checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified
    module (AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any pre-existing
    shared module.


    - Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure, and
    every timeout). health_run never changes a gate, verdict, or readiness score.


    - Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget
    is the sole timing gate).


    - Emit gate_policy = "current_milestone_only_v1", verdict_class (positive|circular_positive|null|blocked|disqualified|partial;
    never emit partial for external upstream blocks), per_unit_rows alongside rows, gate_check_summary, health_run, integer
    random_seed, sha256 reproducibility_checksum, positive finite float duration_s > 0, structured dict phase_timings_s (initialized
    at runner entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.855", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, positive finite float duration_s > 0, fail-closed rejection by scripts/adversarial_verify.py
    --json when duration_s is removed from a synthetic candidate payload, unified verifier_check across all four severity
    branches (clean -1, info-only 0 with flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn
    1, crit 2), scripts/verdict_row_consistency_lint.py --strict exit 0 on the final schema, direct imports from defining
    modules (strict mypy --strict clean), primary JSON <10 MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10161] phase=...", flush=True)`) at every phase boundary, before and after
    model load, spot-check, shard loop checkpoints (<=60s heartbeat), pytest, and cold replay, and between <=200-line file
    chunks.

    2. Write spec.md (REQ-V855-SUMMLONG-A-1..6, SCENARIO-V855-SUMMLONG-A-1..6).

    3. Implement summ_long_logits_a_10161.py, experiment_10161_v855_summ_long_logits_a.py, and test_summ_long_logits_a_10161.py
    (100.0% owned coverage, direct imports, positive float duration_s > 0 plus missing-duration_s fail-closed test, completed
    + blocked_no_run adversarial_verify tests, all 4 verifier_check branches, strict row_lint).

    4. Execute GPU1 Shard A (0:300, 602 fwds, 30 raw .npy pairs, CARNOT_LOGITS_RETENTION=hash_only, atomic sidecar resume),
    verify spot_check_max_abs_logit_error.measured == 0.0 and label_access_count == 0.

    5. Run owned gating checks, CPU cold replay, bounded health_run (<=120s), and publish results/experiment_10161_v855_summ_long_logits_a.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10161), task_id ("exp10161-summ-long-logits-a"), milestone ("2026.12.855"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10161), reproducibility_checksum, duration_s, inference_substrate ("live_gpu1_frozen_gguf_chunked1024_dual_teacher_forcing"),
    inference_substrate_class ("model_load_no_generation"), MODEL_SPECS (["unsloth/Qwen3.8-27B-GGUF"]), target_model, generated_tokens
    (0), verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference, runner_identity, health_run,
    summ_long_logits_a_ready_score, shard_spec, total_live_forwards (602), spot_check_max_abs_logit_error, raw_pair_count
    (30), logits_retention_mode ("hash_only_outside_30_raw_pairs"), label_access_count (0), evaluator_vault_unopened (true),
    gpu_telemetry, gpu_monitor_available, concurrent_model_count (1), runner_selection ("single_gpu_leased_gpu1"), shard_records_reference,
    rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10161_v855_summ_long_logits_a.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
  prior_failures:
  - experiment_id: exp10123-mmlu-logits-b
    verdict: complete_disqualified_v852_mmlu_logits_b
    addressed_by: 'In V852, Exp10123 (results/experiment_10123_v852_mmlu_logits_b.json, sha256:b89d27f2c6597d185a068f851036341c728778a58c3e256e0e77ffa59822580f)
      completed 100 percent of its 602 live GPU1 forwards (300:600), saved all 30 raw .npy pairs, achieved 0.0 spot-check
      and resume diff, 100.0 percent owned coverage, and passed 10 of 11 gates. It disqualified solely because python/carnot/reporting/mmlu_logits_b_10123.py:963-966
      appended ''and report["flag_count"] == 0'' on top of unified verifier_check(...), rejecting a single benign severity=''info''
      notice (max_severity=0, warning_count=0, critical_count=0) triggered by bare float spot_check_max_abs_logit_error=0.0.
      Exp10133 applies Error Lifecycle Step 6 mechanically: (1) emit structured dict spot_check_max_abs_logit_error={{measured,
      comparison, evidence_reference}} matching passed Shards A (Exp10122) and C (Exp10124); (2) invoke unified verifier_check(report,
      timed_out, exit_code) with NO extra flag_count==0 check; (3) assert in owned unit tests that an info-only report with
      flag_count=1, max_severity=0, warning_count=0, critical_count=0, exit_code=1 PASSES verifier_check; and (4) prove <=1e-12
      numerical parity against diagnostic Exp10123.'
    retire_if_same_verdict: true
  - experiment_id: exp10053-ai2science-logits-b
    verdict: blocked_gate_check_failed
    addressed_by: In V847, Exp10053 (sha256:ac55a1b052c14556bacee67d54db6b02b9cb9e3ad5645beed6341e080e6b29b5) pre-gate blocked
      solely on Exp10048's 3-char train parquet SHA256 typo. Exp10062 authenticates the programmatic on-disk digest and unblocks
      Exp10067.
    retire_if_same_verdict: true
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
    addressed_by: "In V839, Exp9943 (sha256:5af6605d505697a13a346604d6c9cd3c7e7bf4a644ee48967ff09ee86dd7176c) completed 100\
      \ percent of its GPU1 work cleanly (300 items, 600 forwards, 30 raw .npy pairs, spot_check_max_abs_logit_error=0.0,\
      \ 100 percent owned coverage, cold_replay passed) and disqualified SOLELY on verifier_check because V839 required exit_code==0\
      \ and flagged_count==0 while bit-exact 0.0 emits one severity='info' notice (max_severity=0, exit_code=1) \u2014 identical\
      \ to passed V838 Exp9929. Exp9955 enforces the unified V840 verifier_check predicate (accepting clean -1 and info-only\
      \ 0, failing closed on warn/crit) and verifies <=1e-12 cross-run parity against diagnostic Exp9943."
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
- id: exp10162-summ-long-logits-b
  title: 'Exp10162: Collect TAUTOLOGY-clean deterministic dual-pass Zero-Shift Chunked-1024 (C2) GPU1 logits for HaluEval/summarization-Long
    Shard B (nested shard_spec 300:600, 602 fwds, 30 raw .npy pairs, HalluField + TECP + rank-gap + SHIFT-JEV + 2605.18909
    decoupling, CARNOT_LOGITS_RETENTION=hash_only, label_access_count=0)'
  phase: 3
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 26
  per_unit_rows: true
  milestone: 2026.12.855
  deliverable: results/experiment_10162_v855_summ_long_logits_b.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10155-contract
    artifact_field: v849_c2_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp10155-contract
    artifact_field: v854_summ_long_cohort_retained_score
    op: ==
    value: 1
  prompt: 'CONTEXT:


    Exp10153 pre-sealed 600 strictly unexposed length-matched unique-document HaluEval/summarization-Long items (sha256:c122ccde527a26a0db984fa4ea88de2f7eba5b159132ebc5a4aa294261c55e8d,
    100.0% >512 tokens <=1022, Shard B b=[300,600] sha256:de6e2affa06e1d272dd39a1ac5d8a055163c38a5886aa8d45488aa121bd2f3f0,
    evaluator_vault_unopened=true). Exp10162 collects the second and final Zero-Shift C2 GPU1 shard (300:600) with identical
    feature extraction and strict TAUTOLOGY-free schema.


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/musr_logits_a_10145.py (READ-ONLY)

    - scripts/experiments/experiment_10145_v854_musr_logits_a.py (READ-ONLY)

    - tests/python/test_musr_logits_a_10145.py (READ-ONLY)

    - results/experiment_10153_v854_summ_long_cohort_authority.json (READ-ONLY)


    TASK:


    Collect deterministic dual-pass teacher-forced Zero-Shift C2 logits (CUDA_VISIBLE_DEVICES=1, exclusive GpuLease, generated_tokens=0)
    for HaluEval/summarization-Long Shard B (nested shard_spec with start=300, end=600, item_count=300, planned_forwards=602;
    NEVER emit top-level slice_start or slice_end). Create ONLY new V855-owned files (openspec/capabilities/v855-summ-long-logits-b-10162/spec.md,
    summ_long_logits_b_10162.py, experiment_10162_v855_summ_long_logits_b.py, test_summ_long_logits_b_10162.py). Run 2 spot-check
    forwards plus 600 shard forwards (total_live_forwards=602). Retain raw float32 .npy logit pairs ONLY for the 30 deterministic
    audit indices (every 10th item) needed by Exp10163 cold float64 recompute; set CARNOT_LOGITS_RETENTION=hash_only for all
    other items. Compute identical HalluField (2509.10753), TECP (2509.00461), top-5 rank-gap (2612.12950), SHIFT-JEV (2610.34329),
    and thermodynamic-decoupling features (2605.18909). Emit structured spot_check_max_abs_logit_error dict (measured, comparison,
    evidence_reference) and stamp milestone="2026.12.855" on every gpu_telemetry row. NEVER read evaluator_vault.json (label_access_count=0,
    evaluator_vault_unopened=true). Unit-test BOTH completed model_load_no_generation and blocked_no_run payloads against
    scripts/adversarial_verify.py --json.


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):


    - Gating checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified
    module (AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any pre-existing
    shared module.


    - Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure, and
    every timeout). health_run never changes a gate, verdict, or readiness score.


    - Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget
    is the sole timing gate).


    - Emit gate_policy = "current_milestone_only_v1", verdict_class (positive|circular_positive|null|blocked|disqualified|partial;
    never emit partial for external upstream blocks), per_unit_rows alongside rows, gate_check_summary, health_run, integer
    random_seed, sha256 reproducibility_checksum, positive finite float duration_s > 0, structured dict phase_timings_s (initialized
    at runner entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.855", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, positive finite float duration_s > 0, fail-closed rejection by scripts/adversarial_verify.py
    --json when duration_s is removed from a synthetic candidate payload, unified verifier_check across all four severity
    branches (clean -1, info-only 0 with flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn
    1, crit 2), scripts/verdict_row_consistency_lint.py --strict exit 0 on the final schema, direct imports from defining
    modules (strict mypy --strict clean), primary JSON <10 MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10162] phase=...", flush=True)`) at every phase boundary, before and after
    model load, spot-check, shard loop checkpoints (<=60s heartbeat), pytest, and cold replay, and between <=200-line file
    chunks.

    2. Write spec.md (REQ-V855-SUMMLONG-B-1..6, SCENARIO-V855-SUMMLONG-B-1..6).

    3. Implement summ_long_logits_b_10162.py, experiment_10162_v855_summ_long_logits_b.py, and test_summ_long_logits_b_10162.py
    (100.0% owned coverage, direct imports, positive float duration_s > 0 plus missing-duration_s fail-closed test, completed
    + blocked_no_run adversarial_verify tests, all 4 verifier_check branches, strict row_lint).

    4. Execute GPU1 Shard B (300:600, 602 fwds, 30 raw .npy pairs, CARNOT_LOGITS_RETENTION=hash_only, atomic sidecar resume),
    verify spot_check_max_abs_logit_error.measured == 0.0 and label_access_count == 0.

    5. Run owned gating checks, CPU cold replay, bounded health_run (<=120s), and publish results/experiment_10162_v855_summ_long_logits_b.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10162), task_id ("exp10162-summ-long-logits-b"), milestone ("2026.12.855"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10162), reproducibility_checksum, duration_s, inference_substrate ("live_gpu1_frozen_gguf_chunked1024_dual_teacher_forcing"),
    inference_substrate_class ("model_load_no_generation"), MODEL_SPECS (["unsloth/Qwen3.8-27B-GGUF"]), target_model, generated_tokens
    (0), verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference, runner_identity, health_run,
    summ_long_logits_b_ready_score, shard_spec, total_live_forwards (602), spot_check_max_abs_logit_error, raw_pair_count
    (30), logits_retention_mode ("hash_only_outside_30_raw_pairs"), label_access_count (0), evaluator_vault_unopened (true),
    gpu_telemetry, gpu_monitor_available, concurrent_model_count (1), runner_selection ("single_gpu_leased_gpu1"), shard_records_reference,
    rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10162_v855_summ_long_logits_b.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
  prior_failures:
  - experiment_id: exp10123-mmlu-logits-b
    verdict: complete_disqualified_v852_mmlu_logits_b
    addressed_by: 'In V852, Exp10123 (results/experiment_10123_v852_mmlu_logits_b.json, sha256:b89d27f2c6597d185a068f851036341c728778a58c3e256e0e77ffa59822580f)
      completed 100 percent of its 602 live GPU1 forwards (300:600), saved all 30 raw .npy pairs, achieved 0.0 spot-check
      and resume diff, 100.0 percent owned coverage, and passed 10 of 11 gates. It disqualified solely because python/carnot/reporting/mmlu_logits_b_10123.py:963-966
      appended ''and report["flag_count"] == 0'' on top of unified verifier_check(...), rejecting a single benign severity=''info''
      notice (max_severity=0, warning_count=0, critical_count=0) triggered by bare float spot_check_max_abs_logit_error=0.0.
      Exp10133 applies Error Lifecycle Step 6 mechanically: (1) emit structured dict spot_check_max_abs_logit_error={{measured,
      comparison, evidence_reference}} matching passed Shards A (Exp10122) and C (Exp10124); (2) invoke unified verifier_check(report,
      timed_out, exit_code) with NO extra flag_count==0 check; (3) assert in owned unit tests that an info-only report with
      flag_count=1, max_severity=0, warning_count=0, critical_count=0, exit_code=1 PASSES verifier_check; and (4) prove <=1e-12
      numerical parity against diagnostic Exp10123.'
    retire_if_same_verdict: true
  - experiment_id: exp10053-ai2science-logits-b
    verdict: blocked_gate_check_failed
    addressed_by: In V847, Exp10053 (sha256:ac55a1b052c14556bacee67d54db6b02b9cb9e3ad5645beed6341e080e6b29b5) pre-gate blocked
      solely on Exp10048's 3-char train parquet SHA256 typo. Exp10062 authenticates the programmatic on-disk digest and unblocks
      Exp10067.
    retire_if_same_verdict: true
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
    addressed_by: "In V839, Exp9943 (sha256:5af6605d505697a13a346604d6c9cd3c7e7bf4a644ee48967ff09ee86dd7176c) completed 100\
      \ percent of its GPU1 work cleanly (300 items, 600 forwards, 30 raw .npy pairs, spot_check_max_abs_logit_error=0.0,\
      \ 100 percent owned coverage, cold_replay passed) and disqualified SOLELY on verifier_check because V839 required exit_code==0\
      \ and flagged_count==0 while bit-exact 0.0 emits one severity='info' notice (max_severity=0, exit_code=1) \u2014 identical\
      \ to passed V838 Exp9929. Exp9955 enforces the unified V840 verifier_check predicate (accepting clean -1 and info-only\
      \ 0, failing closed on warn/crit) and verifies <=1e-12 cross-run parity against diagnostic Exp9943."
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
- id: exp10163-summ-long-admission
  title: 'Exp10163: Admit all 600 unexposed HaluEval/summarization-Long items from Exp10161/Exp10162 shards, cold-recompute
    60 raw .npy pairs in float64 (<=1e-12), derive HalluField + Fes + TECP + top-5 rank-gap + SHIFT-JEV + 2605.18909 thermodynamic-decoupling
    features, and publish hashed views (label_access_count=0)'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.855
  deliverable: results/experiment_10163_v855_summ_long_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10155-contract
    artifact_field: v854_summ_long_cohort_retained_score
    op: ==
    value: 1
  - upstream: exp10161-summ-long-logits-a
    artifact_field: summ_long_logits_a_ready_score
    op: ==
    value: 1
  - upstream: exp10162-summ-long-logits-b
    artifact_field: summ_long_logits_b_ready_score
    op: ==
    value: 1
  prompt: 'CONTEXT:


    Exp10153 sealed 600 unexposed HaluEval/summarization-Long items (TRAIN240/CAL180/TEST180, 100.0% >512 tokens, evaluator_vault_unopened=true).
    Exp10161 (Shard A 0:300) and Exp10162 (Shard B 300:600) collected all 1,204 Zero-Shift C2 GPU1 forwards and 60 raw float32
    .npy audit pairs. Exp10163 merges both shards, cold-recomputes all 60 raw .npy pairs in float64 (<=1e-12), derives all
    item features (incl. 2605.18909 thermodynamic-decoupling gap), and seals split views with label_access_count=0.


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/musr_admission_10146.py (READ-ONLY)

    - python/carnot/reporting/mmlu_admission_10134.py (READ-ONLY)

    - scripts/experiments/experiment_10146_v854_musr_admission.py (READ-ONLY)

    - tests/python/test_musr_admission_10146.py (READ-ONLY)


    TASK:


    Admit all 600 HaluEval/summarization-Long items combining Exp10161 (0:300) and Exp10162 (300:600) against Exp10153''s
    public roster and role seal as new V855-owned files only (openspec/capabilities/v855-summ-long-admission-10163/spec.md,
    summ_long_admission_10163.py, experiment_10163_v855_summ_long_admission.py, test_summ_long_admission_10163.py). Cold-recompute
    all 60 raw float32 .npy pairs in float64 (max_abs_diff <= 1e-12), derive HalluField (2509.10753), Fes proxy (2606.19404),
    TECP (2509.00461), top-5 rank-gap (2612.12950), SHIFT-JEV (2610.34329), and thermodynamic-decoupling features (2605.18909),
    verify zero duplicate item IDs and exact split counts (TRAIN240/CAL180/TEST180), NEVER read evaluator_vault.json (label_access_count=0,
    evaluator_vault_unopened=true), and publish SHA256-hashed split views.


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):


    - Gating checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified
    module (AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any pre-existing
    shared module.


    - Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure, and
    every timeout). health_run never changes a gate, verdict, or readiness score.


    - Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget
    is the sole timing gate).


    - Emit gate_policy = "current_milestone_only_v1", verdict_class (positive|circular_positive|null|blocked|disqualified|partial;
    never emit partial for external upstream blocks), per_unit_rows alongside rows, gate_check_summary, health_run, integer
    random_seed, sha256 reproducibility_checksum, positive finite float duration_s > 0, structured dict phase_timings_s (initialized
    at runner entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.855", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, positive finite float duration_s > 0, fail-closed rejection by scripts/adversarial_verify.py
    --json when duration_s is removed from a synthetic candidate payload, unified verifier_check across all four severity
    branches (clean -1, info-only 0 with flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn
    1, crit 2), scripts/verdict_row_consistency_lint.py --strict exit 0 on the final schema, direct imports from defining
    modules (strict mypy --strict clean), primary JSON <10 MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10163] phase=...", flush=True)`) at every phase boundary, before and after
    every subprocess, inside loops at <=60s intervals, and between <=200-line file chunks.

    2. Write spec.md (REQ-V855-SUMMLONG-ADMIT-1..6, SCENARIO-V855-SUMMLONG-ADMIT-1..6).

    3. Implement summ_long_admission_10163.py, experiment_10163_v855_summ_long_admission.py, and test_summ_long_admission_10163.py
    (100.0% owned coverage, direct imports, positive float duration_s > 0 plus missing-duration_s fail-closed test, all 4
    verifier_check branches, strict row_lint, cold replay).

    4. Merge Shards A and B, cold-recompute all 60 raw .npy pairs in float64 (<=1e-12), verify label_access_count=0 and evaluator_vault_unopened=true,
    and save hashed split views.

    5. Run owned gating checks, cold replay, bounded health_run (<=120s), and publish results/experiment_10163_v855_summ_long_admission.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10163), task_id ("exp10163-summ-long-admission"), milestone ("2026.12.855"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10163), reproducibility_checksum, duration_s, inference_substrate ("no_model_load_summ_long_admission_v855"),
    inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model, generated_tokens (0), verifier_is_oracle
    (false), phase_timings_s, task_timestamps, task_clock_reference, runner_identity, health_run, summ_long_admission_ready_score,
    admitted_item_count (600), split_counts, raw_pair_recompute_count (60), raw_pair_max_abs_diff, label_access_count (0),
    evaluator_vault_unopened (true), admitted_features_reference, view_references, raw_audit_reference, rows, per_unit_rows,
    owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10163_v855_summ_long_admission.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
  prior_failures:
  - experiment_id: exp10125-mmlu-admission
    verdict: blocked_gate_check_failed
    addressed_by: In V852, Exp10125 (results/experiment_10125_mmlu_admission.json, sha256:4bf713eacef990a9622cc35f0a3af67be46e9a3d7ecee2abbc85876037d2bfcc)
      pre-gate blocked solely on exp10123-mmlu-logits-b.mmlu_logits_b_ready_score==0.0 (from Exp10123's flag_count==0 verifier_check
      bug). Exp10134 combines retained passed Shards A (Exp10122) and C (Exp10124) with cleanly fixed Shard B (Exp10133) to
      admit all 900 cais/mmlu items.
    retire_if_same_verdict: true
  - experiment_id: exp10054-ai2science-admission
    verdict: blocked_gate_check_failed
    addressed_by: In V847, Exp10054 did not run because Exp10048 blocked on the 3-char train SHA256 typo, cascade-blocking
      Exp10052-Exp10053. Exp10062 fixes the digest programmatically and unblocks Exp10066-Exp10068.
    retire_if_same_verdict: true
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
- id: exp10164-summ-long-prospective-energy
  title: 'Exp10164: Fit and seal 32 prospective HaluEval/summarization-Long item arms (11 in-domain + 21 zero-shot incl. Exp10157
    MuSR C2 & Exp9894 HaluEval/summ C0) with CIC (2607.04430), SHIFT-JEV (2610.34329), GeoCA, TECP, CPR, CompCRC, & full conformal
    suite strictly on TRAIN240/CAL180 (test_label_access_count=0)'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.855
  deliverable: results/experiment_10164_v855_summ_long_prospective_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10163-summ-long-admission
    artifact_field: summ_long_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10155-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  - upstream: exp10157-musr-prospective-energy
    artifact_field: musr_static_predictions_ready_score
    op: ==
    value: 1
  - *id001
  - *id002
  - *id003
  - *id004
  - *id005
  - *id006
  - *id007
  - *id008
  - *id009
  - *id010
  - *id011
  - *id012
  - *id013
  - *id014
  - *id015
  - *id016
  - *id017
  - *id018
  - *id019
  - *id020
  prompt: 'CONTEXT:


    Exp10163 admitted all 600 unexposed HaluEval/summarization-Long items (TRAIN240/CAL180/TEST180, 100.0% >512 tokens, evaluator_vault_unopened=true).
    Exp10164 fulfills the Energy-Based Calibrated-Decision Training Floor strictly on TRAIN240/CAL180, sealing 32 prospective
    item arms (11 in-domain + 21 zero-shot transfer heads including Exp10157 TAUR-Lab/MuSR C2 and Exp9894 HaluEval/summarization
    C0 short-context twin) with CIC provable-alignment abstention (arXiv:2607.04430), SHIFT-JEV (2610.34329), GeoCA, TECP,
    CPR, CompCRC, and full conformal suite while preserving positive float duration_s > 0.


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/musr_prospective_energy_10147.py (READ-ONLY)

    - python/carnot/reporting/mmlu_prospective_energy_10135.py (READ-ONLY)

    - scripts/experiments/experiment_10147_v854_musr_prospective_energy.py (READ-ONLY)

    - results/experiment_10163_v855_summ_long_admission.json (READ-ONLY)


    TASK:


    Fit and seal all 32 prospective HaluEval/summarization-Long item arms strictly on Exp10163 TRAIN240/CAL180 (test_label_access_count=0,
    evaluator_vault_unopened=true) as new V855-owned files only (openspec/capabilities/v855-summ-long-prospective-energy-10164/spec.md,
    summ_long_prospective_energy_10164.py, experiment_10164_v855_summ_long_prospective_energy.py, test_summ_long_prospective_energy_10164.py).
    Include 11 in-domain arms (localized_contrastive_energy, probability_length_rich, combined_rich, cgm_semantic_energy,
    cgm_prob_control, hallufield_thermo_energy, touckan_energy, etc.) plus all 21 zero-shot transfer heads (Exp10157 MuSR
    + Exp10135 cais/mmlu through Exp9799 General, explicitly tracking Exp9894 HaluEval/summ C0 vs Exp10098 RAGTruth/Summary
    C2). Calibrate CIC (2607.04430), SHIFT-JEV (2610.34329), GeoCA, TECP, CPR, CompCRC, FST-CP, e-CRC, and SLICE strictly
    on Pure-CAL180. Emit positive finite float duration_s > 0 and publish SHA256-hashed fitted_heads.json and sealed_predictions.json.


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):


    - Gating checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified
    module (AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any pre-existing
    shared module.


    - Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure, and
    every timeout). health_run never changes a gate, verdict, or readiness score.


    - Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget
    is the sole timing gate).


    - Emit gate_policy = "current_milestone_only_v1", verdict_class (positive|circular_positive|null|blocked|disqualified|partial;
    never emit partial for external upstream blocks), per_unit_rows alongside rows, gate_check_summary, health_run, integer
    random_seed, sha256 reproducibility_checksum, positive finite float duration_s > 0, structured dict phase_timings_s (initialized
    at runner entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.855", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, positive finite float duration_s > 0, fail-closed rejection by scripts/adversarial_verify.py
    --json when duration_s is removed from a synthetic candidate payload, unified verifier_check across all four severity
    branches (clean -1, info-only 0 with flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn
    1, crit 2), scripts/verdict_row_consistency_lint.py --strict exit 0 on the final schema, direct imports from defining
    modules (strict mypy --strict clean), primary JSON <10 MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10164] phase=...", flush=True)`) at every phase boundary, before and after
    every subprocess, inside loops at <=60s intervals, and between <=200-line file chunks.

    2. Write spec.md (REQ-V855-SUMMLONG-STATIC-1..6, SCENARIO-V855-SUMMLONG-STATIC-1..6).

    3. Implement summ_long_prospective_energy_10164.py, experiment_10164_v855_summ_long_prospective_energy.py, and test_summ_long_prospective_energy_10164.py
    (100.0% owned coverage, direct imports, positive float duration_s > 0 plus synthetic missing-duration_s fail-closed test,
    all 4 verifier_check branches, strict row_lint, cold replay).

    4. Fit and seal all 32 arms strictly on TRAIN240/CAL180, verify test_label_access_count=0 and evaluator_vault_unopened=true,
    and write <10 MB primary JSON via sidecars.

    5. Run owned gating checks, cold replay, bounded health_run (<=120s), and publish results/experiment_10164_v855_summ_long_prospective_energy.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10164), task_id ("exp10164-summ-long-prospective-energy"), milestone ("2026.12.855"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class ("null"), random_seed (10164), reproducibility_checksum, duration_s, inference_substrate
    ("no_model_load_summ_long_prospective_static_v855"), inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model,
    generated_tokens (0), verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference, runner_identity,
    health_run, summ_long_static_predictions_ready_score, arm_count (32), in_domain_arm_count (11), zero_shot_transfer_arm_count
    (21), test_label_access_count (0), evaluator_vault_unopened (true), fitted_heads_reference, sealed_predictions_reference,
    cic_calibration_summary, shift_jev_calibration_summary, geoca_calibration_summary, tecp_calibration_summary, cpr_calibration_summary,
    conformal_policy_summary, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10164_v855_summ_long_prospective_energy.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
  prior_failures:
  - *id021
  - experiment_id: exp10126-mmlu-prospective-energy
    verdict: blocked_gate_check_failed
    addressed_by: In V852, Exp10126 was pre-gate skipped because upstream Exp10125 blocked on Exp10123's flag_count==0 verifier_check
      bug. Exp10135 runs on cleanly admitted Exp10134 (900 cais/mmlu items) and adds GeoCA (2604.27914) and TECP (2509.00461)
      conformal calibration on Pure-CAL240.
    retire_if_same_verdict: true
  - experiment_id: exp10055-ai2science-prospective-energy
    verdict: blocked_gate_check_failed
    addressed_by: In V847, Exp10055 did not run because Exp10048 blocked on the 3-char train SHA256 typo. Exp10062-Exp10068
      unblock admission and Exp10069 adds SCRC-I (2512.12844) and CTRC (2502.20285).
    retire_if_same_verdict: true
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
- id: exp10165-summ-long-shifted-self-learning
  title: 'Exp10165: Run TAUTOLOGY-clean causal delayed-block FR-11 shifted continuous self-learning (HaluEval/summ C0 <=512
    vs RAGTruth/Summary C2 >512 -> HaluEval/summ-Long C2 STREAM240) with KAN-CL, non-interfering KAN-Forgetting (2511.12828)
    / COP / OCIRA / SHIFT-JEV shadows (0.0 diff), and real E2E-020 exit-73 recovery (test_label_access_count=0)'
  phase: 3
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.855
  deliverable: results/experiment_10165_v855_summ_long_shifted_self_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10163-summ-long-admission
    artifact_field: summ_long_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10155-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  - upstream: exp10155-contract
    artifact_field: v835_summ_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10155-contract
    artifact_field: v850_ragtruth_summary_heads_retained_score
    op: ==
    value: 1
  prompt: 'CONTEXT:


    Exp10165 tests FR-11 continuous self-learning under a clean causal contrast on HaluEval/summarization-Long STREAM240 (4
    delayed blocks of 60 from Exp10163 TRAIN240, test_label_access_count=0, evaluator_vault_unopened=true): same-task cross-length/runtime
    prior (V835 Exp9894 HaluEval/summarization C0 <=512) vs same-runtime cross-family prior (V850 Exp10098 RAGTruth/Summary
    C2 >512). Adds a non-interfering KAN-Forgetting spline-retention shadow (arXiv:2511.12828, 0.0 diff) alongside COP (2512.07770),
    OCIRA (2511.04275), SHIFT-JEV (2610.34329), ExAUL, and GeoCA shadows, plus real E2E-020 exit-73 hard-exit crash recovery
    (0.0 diff).


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/musr_shifted_self_learning_10148.py (READ-ONLY)

    - scripts/experiments/experiment_10148_v854_musr_shifted_self_learning.py (READ-ONLY)

    - tests/python/test_musr_shifted_self_learning_10148.py (READ-ONLY)

    - results/experiment_10163_v855_summ_long_admission.json (READ-ONLY)


    TASK:


    Implement causal delayed-block FR-11 shifted continuous self-learning on Exp10163 HaluEval/summarization-Long STREAM240
    (4 blocks of 60) as new V855-owned files only (openspec/capabilities/v855-summ-long-shifted-self-learning-10165/spec.md,
    summ_long_shifted_self_learning_10165.py, experiment_10165_v855_summ_long_shifted_self_learning.py, test_summ_long_shifted_self_learning_10165.py).
    Compare KAN-CL warm-started from Exp9894 (HaluEval/summ C0) vs Exp10098 (RAGTruth/Summary C2) plus matched probability
    online control; attach strictly non-interfering shadows for KAN-Forgetting retention (2511.12828), COP (2512.07770), OCIRA
    (2511.04275), SHIFT-JEV (2610.34329), ExAUL, and GeoCA (verify 0.0 diff against unshadowed online state); verify real
    E2E-020 exit-73 subprocess crash recovery (0.0 diff); keep test_label_access_count=0 and evaluator_vault_unopened=true;
    and seal online predictions for Exp10166.


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):


    - Gating checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified
    module (AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any pre-existing
    shared module.


    - Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure, and
    every timeout). health_run never changes a gate, verdict, or readiness score.


    - Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget
    is the sole timing gate).


    - Emit gate_policy = "current_milestone_only_v1", verdict_class (positive|circular_positive|null|blocked|disqualified|partial;
    never emit partial for external upstream blocks), per_unit_rows alongside rows, gate_check_summary, health_run, integer
    random_seed, sha256 reproducibility_checksum, positive finite float duration_s > 0, structured dict phase_timings_s (initialized
    at runner entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.855", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, positive finite float duration_s > 0, fail-closed rejection by scripts/adversarial_verify.py
    --json when duration_s is removed from a synthetic candidate payload, unified verifier_check across all four severity
    branches (clean -1, info-only 0 with flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn
    1, crit 2), scripts/verdict_row_consistency_lint.py --strict exit 0 on the final schema, direct imports from defining
    modules (strict mypy --strict clean), primary JSON <10 MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10165] phase=...", flush=True)`) at every phase boundary, before and after
    every subprocess and E2E-020 recovery child, inside loops at <=60s intervals, and between <=200-line file chunks.

    2. Write spec.md (REQ-V855-SUMMLONG-ONLINE-1..6, SCENARIO-V855-SUMMLONG-ONLINE-1..6).

    3. Implement summ_long_shifted_self_learning_10165.py, experiment_10165_v855_summ_long_shifted_self_learning.py, and test_summ_long_shifted_self_learning_10165.py
    (100.0% owned coverage, direct imports, positive float duration_s > 0 plus missing-duration_s fail-closed test, all 4
    verifier_check branches, strict row_lint, cold replay).

    4. Execute STREAM240 delayed-block adaptation, verify 0.0 shadow interference and 0.0 E2E-020 exit-73 recovery diff, verify
    test_label_access_count=0, and seal online predictions.

    5. Run owned gating checks, cold replay, bounded health_run (<=120s), and publish results/experiment_10165_v855_summ_long_shifted_self_learning.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10165), task_id ("exp10165-summ-long-shifted-self-learning"), milestone ("2026.12.855"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class ("null"), random_seed (10165), reproducibility_checksum, duration_s, inference_substrate
    ("no_model_load_summ_long_shifted_online_v855"), inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model,
    generated_tokens (0), verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference, runner_identity,
    health_run, summ_long_online_predictions_ready_score, stream_item_count (240), block_count (4), shadow_interference_max_abs_diff
    (0.0), kan_forgetting_shadow_summary, e2e_020_recovery_max_abs_diff (0.0), test_label_access_count (0), evaluator_vault_unopened
    (true), online_heads_reference, online_predictions_reference, sealed_online_predictions_reference, rows, per_unit_rows,
    owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10165_v855_summ_long_shifted_self_learning.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
  prior_failures:
  - experiment_id: exp10127-mmlu-shifted-self-learning
    verdict: blocked_gate_check_failed
    addressed_by: In V852, Exp10127 was pre-gate skipped because upstream Exp10125 blocked on Exp10123's flag_count==0 verifier_check
      bug. Exp10136 runs on cleanly admitted Exp10134 (900 cais/mmlu items) and adds non-interfering ExAUL (2506.14067) and
      GeoCA (2604.27914) online shadows.
    retire_if_same_verdict: true
  - experiment_id: exp10056-ai2science-shifted-self-learning
    verdict: blocked_gate_check_failed
    addressed_by: In V847, Exp10056 did not run because Exp10048 blocked on the 3-char train SHA256 typo. Exp10062-Exp10068
      unblock admission and Exp10070 adds SCRC-I, CTRC, and CSA Ville e-process shadows.
    retire_if_same_verdict: true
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
- id: exp10166-summ-long-decision-audit
  title: 'Exp10166: Authenticate Exp10164/Exp10165 seals, open Exp10153 HaluEval/summarization-Long sealed TEST180 vault once
    (<10 MB compact JSON via sidecars, N=180, 10,000 paired bootstrap draws, seed=10153), and audit long-context >512-token
    replication of Carnot''s flagship +13.62pp V835 HaluEval/summarization win, combined_rich, symmetric CGM, CIC + SHIFT-JEV
    + 2605.18909 decoupling, length tertiles, 21-source transfer, and shifted self-learning'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.855
  deliverable: results/experiment_10166_v855_summ_long_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10163-summ-long-admission
    artifact_field: summ_long_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10164-summ-long-prospective-energy
    artifact_field: summ_long_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp10165-summ-long-shifted-self-learning
    artifact_field: summ_long_online_predictions_ready_score
    op: ==
    value: 1
  prompt: 'CONTEXT:


    In V835 (Exp9896), Carnot recorded its flagship oracle-distinct north-star win on short-context HaluEval/summarization
    (<=512 tokens, C0): standalone localized_contrastive_energy beat matched probability_length_rich by +13.62pp AUROC and
    +0.0582 Brier. Exp10153 pre-sealed 600 strictly unexposed length-matched >512-token HaluEval/summarization-Long documents
    (100.0% >512 tokens, answer_len_auroc=0.4801, 0 overlap vs 57 rosters, sealed TEST180 vault strictly unopened). Exp10164
    sealed all 32 static predictions and Exp10165 sealed shifted online predictions. Exp10166 opens TEST180 once to test whether
    Carnot''s flagship grounded-summarization win replicates at >512 tokens under Zero-Shift C2.


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/mmlu_decision_audit_10137.py (READ-ONLY)

    - scripts/experiments/experiment_10137_v853_mmlu_decision_audit.py (READ-ONLY)

    - tests/python/test_mmlu_decision_audit_10137.py (READ-ONLY)

    - results/experiment_10153_v854_summ_long_cohort_authority.json (READ-ONLY)


    TASK:


    Authenticate Exp10164 static and Exp10165 online SHA256 seals before opening Exp10153''s sealed HaluEval/summarization-Long
    TEST180 vault exactly once (N=180, 10,000 paired bootstrap draws, seed=10153). Create ONLY new V855-owned files (openspec/capabilities/v855-summ-long-decision-audit-10166/spec.md,
    summ_long_decision_audit_10166.py, experiment_10166_v855_summ_long_decision_audit.py, test_summ_long_decision_audit_10166.py).
    Audit standalone localized_contrastive_energy vs probability_length_rich (GAP-ORACLE-DISTINCT), combined_rich incremental
    fusion, symmetric CGM, CIC (2607.04430), SHIFT-JEV (2610.34329), thermodynamic-decoupling diagnostics (2605.18909), GeoCA,
    TECP, CPR, CompCRC, FST-CP, e-CRC, SLICE, length tertiles, 21-source zero-shot transfer (explicitly contrasting Exp9894
    HaluEval/summ C0 vs Exp10098 RAGTruth/Summary C2 vs Exp10157 MuSR C2), and shifted continuous self-learning. Emit honest
    verdict_class (positive only if primary CI95 excludes 0 on both AUROC and Brier; otherwise null). Keep primary JSON strictly
    <10 MB via hashed sidecars.


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):


    - Gating checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified
    module (AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any pre-existing
    shared module.


    - Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure, and
    every timeout). health_run never changes a gate, verdict, or readiness score.


    - Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget
    is the sole timing gate).


    - Emit gate_policy = "current_milestone_only_v1", verdict_class (positive|circular_positive|null|blocked|disqualified|partial;
    never emit partial for external upstream blocks), per_unit_rows alongside rows, gate_check_summary, health_run, integer
    random_seed, sha256 reproducibility_checksum, positive finite float duration_s > 0, structured dict phase_timings_s (initialized
    at runner entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.855", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, positive finite float duration_s > 0, fail-closed rejection by scripts/adversarial_verify.py
    --json when duration_s is removed from a synthetic candidate payload, unified verifier_check across all four severity
    branches (clean -1, info-only 0 with flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn
    1, crit 2), scripts/verdict_row_consistency_lint.py --strict exit 0 on the final schema, direct imports from defining
    modules (strict mypy --strict clean), primary JSON <10 MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10166] phase=...", flush=True)`) at every phase boundary, before and after
    every subprocess, inside loops at <=60s intervals, and between <=200-line file chunks.

    2. Write spec.md (REQ-V855-SUMMLONG-AUDIT-1..6, SCENARIO-V855-SUMMLONG-AUDIT-1..6).

    3. Implement summ_long_decision_audit_10166.py, experiment_10166_v855_summ_long_decision_audit.py, and test_summ_long_decision_audit_10166.py
    (100.0% owned coverage, direct imports, positive float duration_s > 0 plus missing-duration_s fail-closed test, all 4
    verifier_check branches, strict row_lint, cold replay).

    4. Authenticate Exp10164 and Exp10165 seals, open Exp10153 TEST180 vault once, run 10,000-draw paired bootstrap (seed=10153),
    and write compact <10 MB JSON + hashed sidecars.

    5. Run owned gating checks, cold replay, bounded health_run (<=120s), and publish results/experiment_10166_v855_summ_long_decision_audit.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10166), task_id ("exp10166-summ-long-decision-audit"), milestone ("2026.12.855"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10166), reproducibility_checksum, duration_s, inference_substrate ("no_model_load_summ_long_sealed_test180_audit_v855"),
    inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model, generated_tokens (0), verifier_is_oracle
    (false), phase_timings_s, task_timestamps, task_clock_reference, runner_identity, health_run, summ_long_audit_complete_score,
    test_item_count (180), bootstrap_draws (10000), bootstrap_seed (10153), primary_comparison, combined_rich_comparison,
    cgm_comparison, cic_audit_summary, shift_jev_audit_summary, thermo_decoupling_audit_summary, conformal_audit_summary,
    length_tertile_summary, zero_shot_transfer_summary, shifted_self_learning_summary, rows, per_unit_rows, owned_statement_coverage,
    gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10166_v855_summ_long_decision_audit.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
  prior_failures:
  - *id022
  - experiment_id: exp10128-mmlu-decision-audit
    verdict: blocked_gate_check_failed
    addressed_by: In V852, Exp10128 was pre-gate skipped because upstream Exp10125 blocked on Exp10123's flag_count==0 verifier_check
      bug, keeping Exp10118's TEST300 vault strictly unopened. Exp10137 authenticates Exp10135 and Exp10136 seals and opens
      official TEST300 once.
    retire_if_same_verdict: true
  - experiment_id: exp10057-ai2science-decision-audit
    verdict: blocked_gate_check_failed
    addressed_by: In V847, Exp10057 did not run because Exp10048 blocked on the 3-char train SHA256 typo. Exp10062-Exp10070
      unblock the sealed audit and Exp10071 adds SCRC-I, CTRC tail-risk, and Kotte feasibility floor.
    retire_if_same_verdict: true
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
- id: exp10167-twenty-two-benchmark-regime-synthesis
  title: 'Exp10167: Execute SHA256-authenticated, read-only 22-benchmark cross-domain, cross-length, cross-runtime (Exact
    C0 k=13 vs C3 k=3 vs Zero-Shift C2 k=6 across 4 independent families: RAGTruth, cais/mmlu, TAUR-Lab/MuSR, HaluEval/summarization-Long),
    severity (k=3), rank-gap/span (k=7), CGM (k=11), & combined_rich (k=20) synthesis (V828-V855, N=5,690 sealed TEST items,
    paired V835-vs-V855 short-vs-long HaluEval/summ contrast, 3 native C2 costs, 5 C2 Rust parities, label_access_count=0)'
  phase: 4
  track: synthesis
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.855
  deliverable: results/experiment_10167_v855_twenty_two_benchmark_regime_synthesis.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10155-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  - upstream: exp10155-contract
    artifact_field: v851_c2_complete_cost_retained_score
    op: ==
    value: 1
  - upstream: exp10155-contract
    artifact_field: v853_mmlu_c2_complete_cost_retained_score
    op: ==
    value: 1
  - upstream: exp10155-contract
    artifact_field: v850_ragtruth_data2txt_rust_parity_retained_score
    op: ==
    value: 1
  - upstream: exp10155-contract
    artifact_field: v852_ragtruth_summary_rust_parity_retained_score
    op: ==
    value: 1
  - upstream: exp10155-contract
    artifact_field: v852_ragtruth_qa_rust_parity_retained_score
    op: ==
    value: 1
  - upstream: exp10155-contract
    artifact_field: v853_mmlu_rust_parity_retained_score
    op: ==
    value: 1
  - upstream: exp10158-musr-decision-audit
    artifact_field: musr_audit_complete_score
    op: ==
    value: 1
  - upstream: exp10159-musr-c2-complete-cost
    artifact_field: musr_c2_complete_cost_ready_score
    op: ==
    value: 1
  - upstream: exp10160-musr-rust-parity
    artifact_field: musr_rust_parity_ready_score
    op: ==
    value: 1
  - upstream: exp10166-summ-long-decision-audit
    artifact_field: summ_long_audit_complete_score
    op: ==
    value: 1
  prompt: "CONTEXT:\n\nExp10140 synthesized 20 sealed benchmarks (N=5,420; C0 k=13 / C3 k=3 / C2 k=4 across 2 families), confirming\
    \ combined_rich (+1.02pp AUROC / +0.0052 Brier, k=18) and CGM (+4.13pp AUROC / +0.0067 Brier, k=9) with CI95 excluding\
    \ zero. V855 adds two long-context Zero-Shift C2 audits \u2014 Exp10158 (TAUR-Lab/MuSR, N=90) and Exp10166 (HaluEval/summarization-Long,\
    \ N=180) \u2014 plus Exp10159 (3rd-family native MuSR C2 cost) and Exp10160 (5th C2 pure-Rust parity binary, 31 heads).\
    \ Exp10167 executes the read-only SHA256-authenticated 22-benchmark synthesis (V828-V855, N=5,690, exact C0 k=13 / C3\
    \ k=3 / C2 k=6 across 4 families, label_access_count=0) including the paired short-vs-long HaluEval/summarization (Exp9896\
    \ C0 <=512 vs Exp10166 C2 >512) replication contrast.\n\nEXISTING CODE TO READ FIRST:\n\n- python/carnot/reporting/twenty_benchmark_regime_synthesis_10140.py\
    \ (READ-ONLY)\n- scripts/experiments/experiment_10140_v853_twenty_benchmark_regime_synthesis.py (READ-ONLY)\n- tests/python/test_v853_twenty_benchmark_regime_synthesis_10140.py\
    \ (READ-ONLY)\n- results/experiment_10140_v853_twenty_benchmark_regime_synthesis.json (READ-ONLY)\n\nTASK:\n\nExecute\
    \ the read-only SHA256-authenticated 22-benchmark synthesis (V828-V855, N=5,690 sealed TEST items, label_access_count=0)\
    \ as new V855-owned files only (openspec/capabilities/v855-twenty-two-benchmark-synthesis-10167/spec.md, twenty_two_benchmark_regime_synthesis_10167.py,\
    \ experiment_10167_v855_twenty_two_benchmark_regime_synthesis.py, test_v855_twenty_two_benchmark_regime_synthesis_10167.py).\
    \ Authenticate all 22 published sealed audit JSONs, compute DerSimonian-Laird random-effects meta-analyses across all\
    \ 22 benchmarks (standalone, combined_rich k=20, symmetric CGM k=11, severity k=3, span/rank-gap k=7, exact runtime counts\
    \ C0=13 / C3=3 / C2=6 with runtime_count_discrepancy=null), compute the paired short-vs-long HaluEval/summarization replication\
    \ contrast (Exp9896 vs Exp10166), integrate all 3 native C2 complete-service costs (Exp10106, Exp10138, Exp10159) and\
    \ all 5 C2 pure-Rust parity binaries (Exp10093, Exp10120, Exp10121, Exp10139, Exp10160), and preserve honest verdict_class=\"\
    null\" (descriptive meta-synthesis, not a new primary significance claim). Keep primary JSON strictly <10 MB via hashed\
    \ sidecars.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):\n\n- Gating\
    \ checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified module\
    \ (AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any pre-existing shared\
    \ module.\n\n- Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every\
    \ failure, and every timeout). health_run never changes a gate, verdict, or readiness score.\n\n- Wall-clock timing is\
    \ a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget is the sole timing\
    \ gate).\n\n- Emit gate_policy = \"current_milestone_only_v1\", verdict_class (positive|circular_positive|null|blocked|disqualified|partial;\
    \ never emit partial for external upstream blocks), per_unit_rows alongside rows, gate_check_summary, health_run, integer\
    \ random_seed, sha256 reproducibility_checksum, positive finite float duration_s > 0, structured dict phase_timings_s\
    \ (initialized at runner entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle\
    \ = false.\n\nLIVENESS, CHUNKING, AND STE100 DISCIPLINE:\n\n- Flush a timestamped progress line (`print(..., flush=True)`)\
    \ at EVERY phase boundary, BEFORE and AFTER every minute-scale call (model load, inference, benchmark, pytest, cold replay,\
    \ cargo build, subprocess), and inside long loops at <=60s heartbeat intervals so no silence gap approaches 600s.\n\n\
    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single\
    \ tool call stalls.\n\n- Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed\
    \ sidecars.\n\n- Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit:\
    \ short active sentences, <=20 words per instruction, plain words, no emojis).\n\n- Owned unit tests MUST explicitly assert:\
    \ milestone == \"2026.12.855\", exact task_id, exact experiment_id, integer random_seed, sha256 reproducibility_checksum,\
    \ positive finite float duration_s > 0, fail-closed rejection by scripts/adversarial_verify.py --json when duration_s\
    \ is removed from a synthetic candidate payload, unified verifier_check across all four severity branches (clean -1, info-only\
    \ 0 with flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn 1, crit 2), scripts/verdict_row_consistency_lint.py\
    \ --strict exit 0 on the final schema, direct imports from defining modules (strict mypy --strict clean), primary JSON\
    \ <10 MB, and 100.0% owned statement coverage.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(\"[exp10167]\
    \ phase=...\", flush=True)`) at every phase boundary, before and after every subprocess, inside loops at <=60s intervals,\
    \ and between <=200-line file chunks.\n2. Write spec.md (REQ-V855-SYNTH-1..6, SCENARIO-V855-SYNTH-1..6).\n3. Implement\
    \ twenty_two_benchmark_regime_synthesis_10167.py, experiment_10167_v855_twenty_two_benchmark_regime_synthesis.py, and\
    \ test_v855_twenty_two_benchmark_regime_synthesis_10167.py (100.0% owned coverage, direct imports, positive float duration_s\
    \ > 0 plus missing-duration_s fail-closed test, all 4 verifier_check branches, strict row_lint, cold replay).\n4. Authenticate\
    \ all 22 sealed audit JSONs, 3 native C2 costs, and 5 C2 Rust parity binaries, run DerSimonian-Laird meta-analyses and\
    \ paired short-vs-long contrast, verify label_access_count=0, and write <10 MB JSON + hashed sidecars.\n5. Run owned gating\
    \ checks, cold replay, bounded health_run (<=120s), and publish results/experiment_10167_v855_twenty_two_benchmark_regime_synthesis.json.\n\
    \nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10167), task_id (\"exp10167-twenty-two-benchmark-regime-synthesis\"), milestone\
    \ (\"2026.12.855\"), gate_policy (\"current_milestone_only_v1\"), honest_verdict, verdict_class (\"null\"), random_seed\
    \ (10167), reproducibility_checksum, duration_s, inference_substrate (\"no_model_load_v855_sealed_aggregate_synthesis\"\
    ), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]), target_model, generated_tokens (0), verifier_is_oracle\
    \ (false), phase_timings_s, task_timestamps, task_clock_reference, runner_identity, health_run, twenty_two_benchmark_synthesis_ready_score,\
    \ benchmark_count (22), total_sealed_test_items (5690), runtime_counts, runtime_count_discrepancy (null), standalone_meta_summary,\
    \ combined_rich_meta_summary, cgm_meta_summary, paired_summ_short_vs_long_contrast, three_family_c2_cost_summary, five_binary_c2_rust_parity_summary,\
    \ label_access_count (0), rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10167_v855_twenty_two_benchmark_regime_synthesis.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
  prior_failures:
  - experiment_id: exp10152-twenty-one-benchmark-regime-synthesis
    verdict: blocked_gate_check_failed
    addressed_by: In V854, Exp10152 pre-emptively skipped because Exp10149, Exp10150, and Exp10151 pre-gate blocked on Exp10147
      missing top-level duration_s. V855 closes MuSR end-to-end (Exp10157-Exp10160), executes pre-sealed HaluEval/summarization-Long
      (Exp10161-Exp10166), and synthesizes all 22 benchmarks (N=5,690).
    retire_if_same_verdict: true
  - experiment_id: exp10129-twenty-benchmark-regime-synthesis
    verdict: blocked_gate_check_failed
    addressed_by: In V852, Exp10129 was pre-gate skipped because upstream Exp10128 blocked on Exp10125/Exp10123's flag_count==0
      verifier_check bug. Exp10140 runs after Exp10137 closes the sealed cais/mmlu TEST300 audit, Exp10138 closes second-family
      native C2 cost, and Exp10139 closes cais/mmlu 30-head Rust parity.
    retire_if_same_verdict: true
  - experiment_id: exp10101-eighteen-benchmark-regime-synthesis
    verdict: blocked_gate_check_failed
    addressed_by: In V850, Exp10101 (sha256:ade01b7df5013a95e9fde3f6a27205e0a60424b8c96aba1d08ee0dcfd860ae82) was pre-gate
      blocked by Exp10092.c2_complete_cost_ready_score==0. Exp10115 gates on fixed Exp10106 (with mandatory <2s Real-Heads
      CPU Pre-Flight Parity Test) and synthesizes all 19 benchmarks (V828-V851, N=5,120, including both Exp10100 RAGTruth/Summary
      and Exp10114 RAGTruth/QA).
    retire_if_same_verdict: true
  - experiment_id: exp10059-sixteen-benchmark-regime-synthesis
    verdict: blocked_gate_check_failed
    addressed_by: In V847, Exp10059 did not run because Exp10048 blocked on the 3-char train SHA256 typo and Exp10050/Exp10051
      hit TAUTOLOGY. Exp10062, Exp10064, Exp10065, and Exp10071 fix all three upstream gates.
    retire_if_same_verdict: true
  - experiment_id: exp10045-fifteen-benchmark-regime-synthesis
    verdict: blocked_gate_check_failed
    addressed_by: In V846, Exp10045 pre-gate blocked on exp10043.causal_factorial_shift_ready_score == 0. V847 decouples Exp10050
      (complete 4-cell 2x2 factorial) and Exp10051 (Code-Agent native cost) with >1,300s safety margin each and upgrades Exp10059
      to all 16 sealed benchmarks (N=4,580).
    retire_if_same_verdict: true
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
- id: exp10168-capstone
  title: 'Exp10168: Unconditionally reconcile all 14 V855 outcomes (Exp10155-Exp10168), recompute stable G1-G4 publication
    gate, preserve V789-V854 lineage read-only (historical_lineage_count=66), integrate Exp10156 Victris v56, Exp10158 MuSR
    TEST90 audit, Exp10159 3rd-family native MuSR C2 cost, Exp10160 31-head MuSR Rust parity, Exp10166 HaluEval/summarization-Long
    TEST180 audit, and Exp10167 22-benchmark synthesis (N=5,690), assert exact identity & duration_s > 0, enforce <10 MB primary
    JSON, and freeze honest V856 continuation boundaries'
  phase: 4
  track: capstone
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 10
  per_unit_rows: true
  milestone: 2026.12.855
  deliverable: results/experiment_10168_v855_capstone.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prompt: 'CONTEXT:


    V854 capstone Exp10154 (sha256:3bba51bf3fe31e74244b801a8021de60a7d3683a169f03fd8c968bf7beb0aef7) passed reconciliation_ready_score=1
    (G1-G4 all true, historical_lineage_count=65) with verdict_class="blocked". Exp10168 unconditionally reconciles all 14
    V855 outcomes (Exp10155-Exp10168), preserves V789-V854 lineage read-only (historical_lineage_count=66), recomputes G1-G4
    via scripts/publication_gate.py --json, and freezes honest V856 continuation boundaries (including HaluEval/summarization-Long
    32-head pure-Rust parity, 4th-family native C2 service cost, and 23rd unexposed authority).


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/v854_capstone.py (READ-ONLY)

    - python/carnot/reporting/v854_capstone_evidence.py (READ-ONLY)

    - scripts/experiments/experiment_10154_v854_capstone.py (READ-ONLY)

    - tests/python/test_v854_capstone_10154.py (READ-ONLY)

    - openspec/change-proposals/v854-capstone-inputs.json (READ-ONLY)


    TASK:


    Unconditionally reconcile all 14 V855 outcomes (Exp10155-Exp10168) as new V855-owned files only (openspec/capabilities/v855-capstone-10168/spec.md,
    openspec/change-proposals/v855-capstone-inputs.json, v855_capstone_evidence.py, v855_capstone.py, experiment_10168_v855_capstone.py,
    test_v855_capstone_10168.py). Preserve V789-V854 lineage read-only (historical_lineage_count=66), recompute stable G1-G4
    via scripts/publication_gate.py --json, integrate Exp10156 Victris v56, Exp10158 MuSR TEST90 audit, Exp10159 3rd-family
    MuSR C2 cost, Exp10160 31-head MuSR Rust parity, Exp10166 HaluEval/summarization-Long TEST180 audit, and Exp10167 22-benchmark
    synthesis (N=5,690), and freeze honest V856 continuation boundaries. Emit verdict_class="blocked" (never partial) if external
    upstreams blocked; emit verdict_class="positive" when all 14 outcomes authenticate cleanly.


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):


    - Gating checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified
    module (AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any pre-existing
    shared module.


    - Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure, and
    every timeout). health_run never changes a gate, verdict, or readiness score.


    - Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget
    is the sole timing gate).


    - Emit gate_policy = "current_milestone_only_v1", verdict_class (positive|circular_positive|null|blocked|disqualified|partial;
    never emit partial for external upstream blocks), per_unit_rows alongside rows, gate_check_summary, health_run, integer
    random_seed, sha256 reproducibility_checksum, positive finite float duration_s > 0, structured dict phase_timings_s (initialized
    at runner entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.855", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, positive finite float duration_s > 0, fail-closed rejection by scripts/adversarial_verify.py
    --json when duration_s is removed from a synthetic candidate payload, unified verifier_check across all four severity
    branches (clean -1, info-only 0 with flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn
    1, crit 2), scripts/verdict_row_consistency_lint.py --strict exit 0 on the final schema, direct imports from defining
    modules (strict mypy --strict clean), primary JSON <10 MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10168] phase=...", flush=True)`) at every phase boundary, before and after
    every subprocess, inside loops at <=60s intervals, and between <=200-line file chunks.

    2. Write spec.md (REQ-V855-CAPSTONE-1..6, SCENARIO-V855-CAPSTONE-1..6) and v855-capstone-inputs.json pinning V854 Exp10154.

    3. Implement v855_capstone_evidence.py, v855_capstone.py, experiment_10168_v855_capstone.py, and test_v855_capstone_10168.py
    (100.0% owned coverage, direct imports, positive float duration_s > 0 plus missing-duration_s fail-closed test, all 4
    verifier_check branches, strict row_lint).

    4. Run scripts/publication_gate.py --json, authenticate all 14 V855 outcomes, verify identity_issues=[], and write <10
    MB JSON.

    5. Run owned gating checks, cold replay, bounded health_run (<=180s), and publish results/experiment_10168_v855_capstone.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10168), task_id ("exp10168-capstone"), milestone ("2026.12.855"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10168), reproducibility_checksum, duration_s, inference_substrate ("no_model_load_v855_capstone"),
    inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model, generated_tokens (0), verifier_is_oracle
    (false), phase_timings_s, task_timestamps, task_clock_reference, runner_identity, health_run, reconciliation_ready_score,
    g1, g2, g3, g4, paper_ready, unmet_gates, historical_lineage_count (66), identity_issues, victris_summary, musr_science_summary,
    musr_c2_cost_summary, musr_rust_parity_summary, summ_long_science_summary, twenty_two_benchmark_synthesis_summary, continuation_decisions,
    outcome_rows, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10168_v855_capstone.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
  prior_failures:
  - experiment_id: exp10154-capstone
    verdict: blocked_v854_upstream_reconciliation
    addressed_by: In V854, Exp10154 (sha256:3bba51bf3fe31e74244b801a8021de60a7d3683a169f03fd8c968bf7beb0aef7) passed reconciliation_ready_score=1
      with verdict_class=blocked because Exp10147 omitted top-level duration_s and cascade-blocked Exp10149-Exp10152. V855
      enforces positive float duration_s > 0 and synthetic missing-duration_s fail-closed unit tests across all 14 tasks so
      every upstream completes cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp10130-capstone
    verdict: blocked_v852_upstream_reconciliation
    addressed_by: In V852, Exp10130 (results/experiment_10130_v852_capstone.json, sha256:70c83e940df32a7e7cd256894de7898a730f0c6e2f804a0273c196c7bf9a8f67)
      passed all owned gates cleanly (reconciliation_ready_score=1, G1-G4 all true, unmet_gates=[], historical_lineage_count=63)
      and reported verdict_class=blocked solely because Exp10123 disqualified on mmlu_logits_b_10123.py:963-966's extra flag_count==0
      check, pre-gate blocking Exp10125-Exp10129. V853 retains passed Exp10118/Exp10120/Exp10121/Exp10122/Exp10124 directly,
      fixes Shard B mechanically in Exp10133, completes cais/mmlu + native C2 cost + 30-head Rust parity + 20-benchmark synthesis
      + MuSR pre-seal, and reconciles all 12 outcomes cleanly in Exp10142.
    retire_if_same_verdict: true
  - experiment_id: exp10116-capstone
    verdict: blocked_v851_upstream_reconciliation
    addressed_by: In V851, Exp10116 (results/experiment_10116_v851_capstone.json, sha256:1e39cdd96a5d3ba514c99d4c7a66c87de8539905f82b708061faf498b91d6ec2)
      passed all owned gates cleanly (reconciliation_ready_score=1, G1-G4 all true, unmet_gates=[], historical_lineage_count=62,
      identity_issues=[]) and reported verdict_class=blocked solely because Exp10107 failed row_lint PAIRED_METRIC_COLLAPSE.
      V852 fixes the row_lint key-naming collision mechanically in Exp10120 and Exp10121 before Exp10130 reconciles all 14
      outcomes.
    retire_if_same_verdict: true
  - experiment_id: exp10102-capstone
    verdict: blocked_v850_upstream_reconciliation
    addressed_by: In V850, Exp10102 (sha256:f9fb918ea24de4d081d1672ffe5d847a57e0f1d39bcdb69280ac854a45eaf931) passed all owned
      gates and emitted verdict_class='blocked' solely because Exp10092 crashed on a mocked-out head-key mismatch and cascade-blocked
      Exp10101. Exp10106 fixes that mechanically via a mandatory <2s Real-Heads CPU Pre-Flight Parity Test before GpuLease,
      unblocking Exp10115 and clean 14/14 V851 reconciliation.
    retire_if_same_verdict: true
  - experiment_id: exp10074-capstone
    verdict: blocked_v848_upstream_reconciliation
    addressed_by: In V848, Exp10074 (sha256:3b9fd71e713dfd1acf6ddb36edd3daba41d707007358def52fdacbb3a0a02c88) passed reconciliation_ready_score=1
      (G1-G4 all true, unmet_gates=[], identity_issues=[], historical_lineage_count=59) and emitted blocked_v848_upstream_reconciliation
      solely because Exp10072 disqualified on a float64 ULP-tie TAUTOLOGY. V849 Exp10079 closes Exp10072 cleanly, and Exp10088
      unconditionally reconciles all 14 V849 outcomes (historical_lineage_count=60).
    retire_if_same_verdict: true
  - experiment_id: exp10060-capstone
    verdict: blocked_v847_upstream_reconciliation
    addressed_by: In V847, Exp10060 (sha256:c65cce10e396f44183fa4e0cb9994c8fb564ffb78e32a57157e164749a7c29e9) passed administrative
      reconciliation cleanly (reconciliation_ready_score=1, G1-G4 all true) and emitted blocked_v847_upstream_reconciliation
      because Exp10048 blocked on the 3-char train digest typo and Exp10050/Exp10051 hit TAUTOLOGY. V848 fixes all three root
      causes programmatically before running Exp10074.
    retire_if_same_verdict: true
  - experiment_id: exp10046-capstone
    verdict: blocked_v846_upstream_reconciliation
    addressed_by: In V846, Exp10046 passed reconciliation_ready_score=1 cleanly with verdict_class='blocked' because Exp10043
      timed out and pre-gate blocked Exp10045. V847 decouples Exp10050/Exp10051, adds 100%-official-3-split ARC-Challenge
      in 2 fast 450-item shards, and reconciles all 14 tasks.
    retire_if_same_verdict: true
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
```
