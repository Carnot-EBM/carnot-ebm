# Carnot Research Roadmap v854: V853 Clean 12/12 Retained Assets (Triple Runtimes C0/C3/C2, Dual Native C2 Costs Exp10106/Exp10138, Four C2 Rust Parities Exp10093/10120/10121/10139, Unopened TAUR-Lab/MuSR Authority Exp10141, & 20-Source Transfer Heads Exp10135-Exp9799), TAUR-Lab/MuSR Long-Context Zero-Shift C2 Execution (Single Shard 0:300, 300-Item Admission, 31-Arm Prospective Energy + SHIFT-JEV 2610.34329 + GeoCA + TECP + CPR), Zero-Runtime-Confound Shifted Self-Learning (cais/mmlu C2 vs RAGTruth/Summary C2 -> MuSR C2 STREAM120 with COP 2512.07770 & OCIRA 2511.04275 Shadows), Sealed TEST90 Audit, 3rd-Family Native C2 Complete-Service Cost (MuSR Long-Context + 2610.03972/2602.05595 Map), Zero-Unsafe 31-Head Pure-Rust Parity (MuSR), Landmark 21-Benchmark 3-Family-C2 Synthesis (V828-V854, N=5,510, Exact C0 k=13 / C3 k=3 / C2 k=5), Pre-Sealed 22nd Unexposed Long-Context Authority (HaluEval/summarization-Long, 600 Length-Neutral Items, 100% >512 Tokens, 0 Overlap vs 57 Rosters), and Victris v55 (SHIFT-JEV / COP / OCIRA / MetaEBM)

**Milestone:** 2026.12.854
**Created:** 2026-12-12 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.12.853 (`experiments_completed=12` in `results/operational_retro_2026_12_853.json`, `sha256:ef0bba008fc895ae79bd5a982f55c035965b44ada00e494e9a88f13825e5c911`, `96.4 min` total). All twelve tasks (`Exp10131`–`Exp10142`) passed cleanly under `gate_policy = current_milestone_only_v1` with zero failures, zero adversarial flags, and `identity_issues=[]`: `Exp10131` contract (`sha256:e52818659dcdb7837fdc83a5bd4c505dc5bc1c4ae0106ee0add42374e21c5c93`), `Exp10132` Victris `v54_exp10132` (`sha256:b5c0a77df61b30b57eececb9cf4f85ddd08d0c7494967230c641a1e9caa56858`, `max_tick_ms=2.3853`, offline `null`), `Exp10133` clean `cais/mmlu` Zero-Shift `C2` Shard B (`sha256:2441f5109c68ec9ded4e01724d2044597a4e5f3674f89824e80e8daf7c190f3d`), `Exp10134`–`Exp10137` `cais/mmlu` admission + 30-arm seal + shifted self-learning + official `TEST300` audit (`sha256:b50d24794431aab24d02a02c098daa0364d5da1987c9ee099db9977dbfdf1044`, honest `null`, `kan_cl_from_mmlupro` `+9.90pp` over `kan_cl_from_ragtruth_qa`), `Exp10138` second-family native `cais/mmlu C2` complete-service cost (`sha256:b58b490a26a6fa7b7ce192efd210d06a84dfea6dcf4d12adedd29ccf6e93e21d`, `0.0` drift, `1.0` parity, `2.518s` mean, `13.995x` Amdahl, `16,746 MB` peak VRAM), `Exp10139` zero-unsafe 30-head `cais/mmlu` pure-Rust parity (`sha256:1fa269387aef99533d9a1eba10f222a248267c1d043c2ff161dc283bf8a4d922`, `5.68e-14`, `0` unsafe), `Exp10140` landmark 20-benchmark synthesis (`sha256:7ba489cd3b713ef21af8694d2af2b2172e413e73f0cdd688679ddab715cf2ea3`, `N=5,420`, `combined_rich` `+1.02pp` AUROC / `+0.0052` Brier, `CGM` `+4.13pp` AUROC / `+0.0067` Brier), `Exp10141` pre-sealed unopened `TAUR-Lab/MuSR` cohort authority (`sha256:e83212d35dc17da3dcfad12e3d44f6a23e7b6b426806c303627d13e181f8a564`, `300` unique narratives, `99.67%` >512 tokens, `0` overlap vs 56 rosters, `evaluator_vault_unopened=true`), and `Exp10142` capstone (`sha256:518b86fd569447a552e8294801b8c4e4d1d05f7a7d7a309e8f15de792055b00f`, `reconciliation_ready_score=1`, `G1–G4` all `true`, `unmet_gates=[]`, `historical_lineage_count=64`).
**Execution contract:** Exactly **12 tasks, Exp10143 through Exp10154**, in the order below, across **four phases**. The full embedded YAML contract below equals `research-roadmap-next.yaml` byte for byte, including prompts, gates, and model metadata.

The [V853 preserved queue](research-roadmap-v853-queue-preserved-20261212.yaml) (`sha256:e38013ecb62c5ef939be8e9b30d3d6662099e9576af1c3263e3c81e41967b5f8`) and [V853 preserved design](research-roadmap-v853-preserved-20261212.md) (`sha256:c21bfa0516a70e78ce0683daec5c7e56ae49c05cce08199051197781279bdb14`) are saved byte for byte alongside `openspec/change-proposals/v853-contract-inputs.json` (`sha256:ef4cf04b01f35c9694f12123298c803033161a0c7a1970deb07831e71906b833`), `openspec/change-proposals/v853-capstone-inputs.json` (`sha256:4193090121176e6fce13be94373d4749b285659dd2b7777263bbf898469d3120`), `results/operational_retro_2026_12_853.json` (`sha256:ef0bba008fc895ae79bd5a982f55c035965b44ada00e494e9a88f13825e5c911`), and all V853 artifacts (`Exp10131`–`Exp10142`). The active queue (`research-roadmap.yaml`), conductor (`scripts/research_conductor.py`), completion archive, and exclusion manifest stay unchanged.

## What V853 proved and why V854 advances the north star

| Experiment / Milestone | Observed outcome | What it does not establish |
|---|---|---|
| V853 Clean 12/12 Execution & `cais/mmlu` Closure (`Exp10133`–`Exp10137`) | **ALL 12 TASKS PASSED WITH ZERO FLAGS:** `Exp10133` fixed V852 Shard B cleanly; `Exp10137` (`cais/mmlu` `TEST300`, `N=300`) recorded an honest `null` (`-2.52pp` standalone, `-1.90pp` `combined_rich`, `+3.42pp` `CGM`), while online `kan_cl_from_mmlupro` beat `kan_cl_from_ragtruth_qa` by `+9.90pp` AUROC (`+0.0520` Brier). | `Zero-Shift C2` still spans only 2 dataset families (`RAGTruth` and `cais/mmlu`) and lacks a long-context multi-step narrative reasoning evaluation. V854 executes `Exp10141`'s pre-sealed `TAUR-Lab/MuSR` (`99.67%` >512 tokens) as Carnot's 3rd `C2` family (`Exp10145`–`Exp10149`). |
| V853 Second-Family Native `C2` Cost & Rust Parity (`Exp10138`, `Exp10139`) | **DUAL-FAMILY `C2` COST & 4-BINARY RUST PARITY QUALIFIED:** `Exp10138` (`cais/mmlu`, `0.0` drift, `1.0` parity, `2.518s` mean, `13.995x` Amdahl) contrasted cleanly with `Exp10106` (`RAGTruth Data2txt`, `4.141s` mean, `2.423x` Amdahl); `Exp10139` proved 30-head zero-unsafe Rust parity (`5.68e-14`, `0` unsafe). | Neither cost authority measured >512-token long-context narrative reasoning, and `TAUR-Lab/MuSR` 31-head Rust parity remains owed once `Exp10147` seals. V854 closes both in `Exp10150` and `Exp10151`. |
| V853 20-Benchmark Synthesis & Pre-Sealed `MuSR` (`Exp10140`, `Exp10141`, `Exp10142`) | **20 BENCHMARKS (`N=5,420`) & UNOPENED `MuSR` READY:** `Exp10140` confirmed `combined_rich` (`+1.02pp` AUROC / `+0.0052` Brier, `k=18`) and `CGM` (`+4.13pp` AUROC / `+0.0067` Brier, `k=9`) with `CI95` excluding zero; `Exp10141` pre-sealed `TAUR-Lab/MuSR` (`300` narratives, `0` overlap vs 56 rosters); `Exp10142` passed capstone (`G1–G4` all `true`). | V854 executes `MuSR` end-to-end, extends synthesis to 21 benchmarks (`N=5,510`, 3 `C2` families) in `Exp10152`, and pre-seals Carnot's 22nd authority (`HaluEval/summarization-Long`, `600` length-neutral >512-token documents, `0` overlap vs 57 rosters) in `Exp10153` to test V835's `+13.62pp` win at >512 tokens in V855. |

## Three biggest gaps between current state and PRD

1. **FR-12 / North Star (Execute Pre-Sealed `TAUR-Lab/MuSR` Long-Context `Zero-Shift C2` Audit + 21-Benchmark 3-Family-`C2` Synthesis `N=5,510` + Pre-Seal `HaluEval/summarization-Long`):** `Exp10145`–`Exp10149` execute `Exp10141`'s unopened `TAUR-Lab/MuSR` cohort (`300` unique narratives, `99.67%` >512 tokens) under `Zero-Shift C2` with `SHIFT-JEV` (`2610.34329`), `GeoCA`, `TECP`, `CPR`, and 20-source zero-shot transfer; `Exp10152` extends synthesis to 21 benchmarks (`N=5,510`, `C0 k=13 / C3 k=3 / C2 k=5` across 3 families); and `Exp10153` pre-seals `HaluEval/summarization-Long` (`600` length-neutral 513..1024-token documents, `0` overlap vs 57 rosters) ready for V855.
2. **FR-05 / FR-08 / NFR-01 / NFR-02 (3rd-Family Long-Context Native `C2` Complete-Service Cost + Zero-Unsafe 31-Head Pure-Rust Parity on `TAUR-Lab/MuSR`):** `Exp10150` measures native `Zero-Shift C2` complete-service cost on `TAUR-Lab/MuSR` (`600` GPU1 forwards across 3 fresh processes, mandatory `<2s` Real-Heads CPU Pre-Flight Parity Test vs `Exp10147`, `0.0` drift, `1.0` parity) alongside `Exp10106` (`RAGTruth Data2txt`) and `Exp10138` (`cais/mmlu`). `Exp10151` proves `PAIRED_METRIC_COLLAPSE`-free, ULP-tie-safe, `Kani`-disciplined zero-unsafe 31-head pure-Rust parity on `TAUR-Lab/MuSR` (`<=1e-12`, `0` unsafe).
3. **FR-11 (Zero-Runtime-Confound Shifted Continuous Self-Learning with `COP` / `OCIRA` / `SHIFT-JEV` Shadows + Victris `v55_exp10144`):** `Exp10148` compares two same-runtime `Zero-Shift C2` priors (`V853 cais/mmlu C2` reasoning MCQA vs `V850 RAGTruth/Summary C2` >512-token narrative synthesis) onto `TAUR-Lab/MuSR C2 STREAM120` with `KAN-CL`, non-interfering `COP` (`2512.07770`) / `OCIRA` (`2511.04275`) / `SHIFT-JEV` (`2610.34329`) / `ExAUL` / `GeoCA` shadows (`0.0` diff), and real E2E-020 exit-73 recovery. `Exp10144` advances Victris to generation 55 (`v55_exp10144`).

The November 7 north star stays the oracle-distinct verifier. ARC-AGI-3 stays opportunistic and is not scheduled in V854. Generator weights stay frozen.

## Research recorded before experiment design

The V854 scan in [research-references.md](../../research-references.md) checks all eight primary arXiv topics and all six secondary channels on 2026-12-12 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| *SHIFT-JEV: Monitoring, Certified Abstention, and Continual Adaptation under Shift* ([`arXiv:2610.34329`](https://arxiv.org/abs/2610.34329), Oct 2026) | Operationalized as frozen logit-consistency Learn-then-Test abstention (`shift_jev_abstention`) on `Pure-CAL90` (`Exp10147`/`Exp10149`/`Exp10151`), non-interfering online drift shadow (`Exp10148`), and Victris `v55` guard (`Exp10144`) | Explicit disclosure: frozen dual-pass logit space only (`generated_tokens=0`); zero generator edits |
| *Distribution-informed Online Conformal Prediction (`COP`)* ([`arXiv:2512.07770`](https://arxiv.org/abs/2512.07770), Dec 2025) & *Online Conformal Inference with Retrospective Adjustment (`OCIRA`)* ([`arXiv:2511.04275`](https://arxiv.org/abs/2511.04275), Nov 2025) | Operationalized as strictly non-interfering online conformal shadows (`cop_online_conformal`, `ocira_retro_conformal`, `0.0` diff) in `Exp10148` delayed-block `STREAM120` and active Victris `v55` guards (`Exp10144`) | Shadow only in `Exp10148` (`0.0` interference); offline local proxies in `Exp10144` |
| *Metacognitive Reasoning in Energy-Based Models* ([`arXiv:2610.00399`](https://arxiv.org/abs/2610.00399), Sept 2026) & *Distributional EBMs for Structured Reasoning* (`2605.18871`, May 2026) | Anchors Victris `v55` energy-budget guard (`Exp10144`) and frames `Exp10147`–`Exp10149` structured narrative abstention on `TAUR-Lab/MuSR` | Frozen dual-pass teacher-forced scoring (`generated_tokens=0`); no latent generation |
| *Probabilistic Algorithms for Ising Machines* ([`arXiv:2610.03972`](https://arxiv.org/abs/2610.03972), Oct 2026), *Controllable Analog Ising Machine* ([`arXiv:2602.05595`](https://arxiv.org/abs/2602.05595), Feb 2026), `model-checking/kani`, `kan-rust`, `KANELÉ`, Extropic `Z1`/`THRML`, Logical Intelligence `Kona` | Anchors `Exp10151`'s zero-unsafe `Kani`-disciplined 31-head Rust binary and updates `Exp10150`/`Exp10152`'s Dec 2026 external hardware/Rust map | External leads only; zero local FPGA, ASIC, NPU, or TSU speedup claims; zero `unsafe` Rust blocks |

## Architecture

```mermaid
flowchart TD
  O["Retained 30 passed scientific assets: Exp9774 C0 + Exp9981 C3 + Exp10078 C2 + Exp10106/10138 C2 costs + Exp10093/10120/10121/10139 C2 Rust parities + Exp10141 unopened TAUR-Lab/MuSR authority + 20 transfer head authorities (Exp10135-Exp9799) + 20 sealed audits"]
  P["Validation Gate Policy (current_milestone_only_v1) + Unified Info-Only verifier_check + Structured spot_check Dict + Zero Brace Leaks + PAIRED_METRIC_COLLAPSE-Free Row-Lint + <10MB Primary JSON"]
  C["Exp10143: V854 12-task contract, V780-V853 isolation, read-only historical_contract_inputs.py, retain 30 passed upstream assets + 20 sealed audits"]
  V["Exp10144: Victris v55 SHIFT-JEV (2610.34329), COP (2512.07770), OCIRA (2511.04275), MetaEBM (2610.00399), 55-Gen Conformal Elo"]
  SA["Exp10145: TAUR-Lab/MuSR Zero-Shift C2 Single Shard (nested shard_spec 0:300, 602 GPU1 fwds, 30 raw .npy pairs, hash_only retention, label_access_count=0)"]
  M["Exp10146: Admit all 300 TAUR-Lab/MuSR items (30-pair float64 <=1e-12, HalluField + Fes + TECP + Rank-Gap + SHIFT-JEV features, label_access_count=0)"]
  S["Exp10147: 31 prospective TAUR-Lab/MuSR item arms (11 in-domain + 20 zero-shot incl. cais/mmlu) + SHIFT-JEV + GeoCA + TECP + CPR + full conformal suite"]
  L["Exp10148: Zero-Runtime-Confound FR-11 Shifted Self-Learning (cais/mmlu C2 vs RAGTruth/Summary C2 -> MuSR C2 STREAM120, KAN-CL, COP/OCIRA/SHIFT-JEV shadows 0.0 diff, E2E-020 exit-73)"]
  E["Exp10149: One-Shot Sealed TAUR-Lab/MuSR TEST90 Audit (<10 MB compact, N=90, 10k bootstrap, seed=10141) + SHIFT-JEV/GeoCA/TECP/CPR + 3 Subtasks + 20-Source Transfer"]
  K["Exp10150: 3rd-Family Native Zero-Shift C2 Complete-Service Cost on long-context MuSR (3 fresh GPU1 procs, 600 fwds, <2s Real-Heads Pre-Flight Parity vs Exp10147, 3-family Amdahl)"]
  R["Exp10151: Clean PAIRED_METRIC_COLLAPSE-Free Kani-Disciplined 31-Head Pure-Rust Parity on TAUR-Lab/MuSR (300 items, <=1e-12, 0 unsafe)"]
  X["Exp10152: Landmark 21-Benchmark 3-Family-C2 Synthesis (V828-V854, N=5,510, Exact C0 k=13 / C3 k=3 / C2 k=5 across 3 families, 3 C2 costs, 5 C2 Rust parities)"]
  U["Exp10153: Pre-Seal 22nd Unexposed Long-Context Authority HaluEval/summarization-Long (600 length-neutral 513..1024-tok docs, 0 overlap vs 57 rosters, 2x300 C2 shards, unopened for V855)"]
  Z["Exp10154: Unconditional 12-Outcome V854 Capstone Reconciliation (milestone==2026.12.854, G1-G4, V789-V853 lineage count 65, V855 boundaries)"]
  P --> C
  O --> C
  C --> SA --> M
  C -. "retained Exp10141 MuSR" .-> M
  M --> S --> E
  M --> L --> E
  C -. "20 transfer head authorities" .-> S
  C -. "cais/mmlu C2 & RAGTruth/Summary C2" .-> L
  M --> K
  S --> K
  L --> K
  C -. "retained C2 runtime" .-> K
  M --> R
  S --> R
  C --> X
  E --> X
  K --> X
  R --> X
  C --> U
  V --> Z
  E --> Z
  K --> Z
  R --> Z
  X --> Z
  U --> Z
  C --> Z
```

Labels stay strictly outside model inputs. `Exp10141` keeps `TAUR-Lab/MuSR` `TEST90` labels unopened through `Exp10145`–`Exp10148`, `Exp10150`, and `Exp10151`; `Exp10149` opens `TEST90` once after authenticating `Exp10147` and `Exp10148` seals; `Exp10152` reads only published audit/cost/parity JSONs with `label_access_count=0`; and `Exp10153` seals `HaluEval/summarization-Long` with `evaluator_vault_unopened=true`. Both GPU tasks (`Exp10145` and `Exp10150`) run teacher-forced forward passes and generate zero tokens.

## Phase 1 — Read-Only V854 Contract Retaining 30 Passed Assets and Victris v55 (`Exp10143`–`Exp10144`)

`Exp10143` qualifies the 12-task V854 (`2026.12.854`) contract, isolates V780–V853 data-driven in `v854-contract-inputs.json` without modifying `historical_contract_inputs.py`, and directly retains all 30 passed upstream scientific assets (`Exp9774` `C0`, `Exp9981` `C3`, `Exp10078` `Zero-Shift C2`, `Exp10106`/`Exp10138` native `C2` costs, `Exp10093`/`Exp10120`/`Exp10121`/`Exp10139` `C2` pure-Rust parities, `Exp10141` unopened `TAUR-Lab/MuSR` cohort authority, and all 20 transfer head authorities `Exp10135`–`Exp9799`) plus all 20 prior sealed audits, `Exp10140` synthesis, and `Exp10142` lineage.

`Exp10144` advances FR-11 continuous self-learning in Victris from `v54_exp10132` to generation 55 (`v55_exp10144`) with `SHIFT-JEV` (`2610.34329`), `COP` (`2512.07770`), `OCIRA` (`2511.04275`), `Metacognitive EBM` (`2610.00399`), and 55-generation Conformal Elo under the external 1000 ms reply budget only.

## Phase 2 — `TAUR-Lab/MuSR` Zero-Shift `C2` Single-Shard Logits & 300-Item Admission (`Exp10145`–`Exp10146`)

`Exp10145` collects the complete single Zero-Shift `C2` GPU1 shard for `Exp10141`'s `TAUR-Lab/MuSR` cohort (`nested shard_spec 0:300`, `602` GPU1 forwards, `30` raw `.npy` pairs + `CARNOT_LOGITS_RETENTION=hash_only` for non-raw items, structured `spot_check_max_abs_logit_error` dict, unified info-only `verifier_check`, `0.0` spot-check/resume diff, `label_access_count=0`, `evaluator_vault_unopened=true`).

`Exp10146` admits all `300` unexposed `TAUR-Lab/MuSR` items, cold-recomputes all `30` raw `.npy` pairs in float64 (`<=1e-12`), derives `HalluField` (`2509.10753`), `Fes` proxy (`2606.19404`), `TECP` (`2509.00461`), top-5 rank-gap (`2612.12950`), and `SHIFT-JEV` consistency features (`2610.34329`) with `label_access_count=0`, and publishes hashed views.

## Phase 3 — `TAUR-Lab/MuSR` 31-Arm Prospective Energy + `SHIFT-JEV`, Zero-Runtime-Confound Shifted Self-Learning (`COP`/`OCIRA`), Sealed `TEST90` Audit, 3rd-Family Native `C2` Cost, & 31-Head Pure-Rust Parity (`Exp10147`–`Exp10151`)

`Exp10147` fulfills the `Energy-Based Calibrated-Decision Training Floor` strictly on `TRAIN120/CAL90`, sealing 31 prospective `TAUR-Lab/MuSR` item arms (11 in-domain + 20 zero-shot incl. `Exp10135` `cais/mmlu`) with `SHIFT-JEV` (`2610.34329`), `GeoCA`, `TECP`, `CPR`, `CompCRC`, and the full conformal suite.

`Exp10148` runs TAUTOLOGY-clean causal delayed-block FR-11 shifted continuous self-learning free of runtime confounds (`V853 cais/mmlu C2` vs `V850 RAGTruth/Summary C2 -> TAUR-Lab/MuSR Zero-Shift C2 STREAM120`, 4 blocks of 30) with `KAN-CL`, non-interfering `COP` (`2512.07770`) / `OCIRA` (`2511.04275`) / `SHIFT-JEV` (`2610.34329`) / `ExAUL` / `GeoCA` shadows (`0.0` diff), and real E2E-020 exit-73 recovery (`0.0` diff).

`Exp10149` authenticates `Exp10147` and `Exp10148` seals before opening `Exp10141`'s sealed `TEST90` vault once (`N=90`, 10,000 draws, `seed=10141`, strictly `<10 MB` primary JSON via sidecars).

`Exp10150` measures Carnot's 3rd-family native Zero-Shift `C2` complete-service cost on long-context `TAUR-Lab/MuSR` (`100` `TRAIN120` items, `600` GPU1 forwards across 3 fresh processes, mandatory `<2s` Real-Heads CPU Pre-Flight Parity Test against actual `Exp10147` `fitted_heads.json`, `0.0` drift, `1.0` parity, 3-family Amdahl ceiling vs `Exp10106` & `Exp10138`, updated Dec 2026 HW/Rust map).

`Exp10151` proves `PAIRED_METRIC_COLLAPSE`-free, ULP-tie-safe, `Kani`-disciplined zero-unsafe 31-head pure-Rust parity on `TAUR-Lab/MuSR` (`crates/carnot-core/src/bin/contrastive_energy_10151.rs`, `300` items, `<=1e-12`, `0` unsafe, strict `row_lint` unit tests on mixed `1e-14`/`0.0` rows).

## Phase 4 — Landmark 21-Benchmark 3-Family-`C2` Synthesis (`N=5,510`), Pre-Sealed 22nd Unexposed Long-Context Authority (`HaluEval/summarization-Long`), and Unconditional V854 Capstone (`Exp10152`–`Exp10154`)

`Exp10152` executes the read-only, SHA256-authenticated **21-benchmark cross-domain, cross-runtime (`C0 k=13` vs `C3 k=3` vs `Zero-Shift C2 k=5` across 3 independent families: `RAGTruth`, `cais/mmlu`, `TAUR-Lab/MuSR`, `runtime_count_discrepancy=null`), severity (`k=3`), rank-gap/span (`k=7`), `CGM` (`k=10`), & `combined_rich` (`k=19`) synthesis (`V828`–`V854`, `N=5,510`)** integrating ALL THREE native `C2` service costs (`Exp10106` + `Exp10138` + `Exp10150`) and ALL FIVE `C2` pure-Rust parity binaries (`Exp10093`, `Exp10120`, `Exp10121`, `Exp10139`, `Exp10151`).

`Exp10153` pre-seals `600` strictly unexposed length-matched unique-document `HaluEval/summarization-Long` items (`513..1024` tokens, `100.0%` >512 tokens, `|tok(right)-tok(hallu)| <= 8`, `paired_ans_len_auroc ~ 0.506`, `0` overlap vs all `57` V823–V853 retained rosters including `MuSR`, `TRAIN240/CAL180/TEST180`, 2 equal `300`-item Zero-Shift `C2` shards, `evaluator_vault_unopened=true`), ready for V855's long-context replication of Carnot's flagship `+13.62pp` V835 `HaluEval/summarization` win.

`Exp10154` unconditionally reconciles all 12 V854 outcomes (`Exp10143`–`Exp10154`), recomputes stable G1–G4 via `scripts/publication_gate.py --json`, preserves V789–V853 lineage read-only (`historical_lineage_count=65`), integrates `Exp10144`/`Exp10149`/`Exp10150`/`Exp10151`/`Exp10152`/`Exp10153`, and freezes honest continuation boundaries for V855.

## Complete cost and hardware requirements

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 24-thread / 125 GiB host: current-milestone gating checks first under `current_milestone_only_v1` with `historical_contract_inputs.py` read-only, direct-import strict `mypy`, AST import inspection, unified info-only `verifier_check`, and `verdict_row_consistency_lint.py --strict`, then bounded non-blocking `health_run`; 30-pair float64 recompute, 31-arm fitting, 10,000-draw paired bootstrap, 21-benchmark DerSimonian-Laird synthesis, 57-roster `HaluEval/summarization-Long` shingle scan, real E2E-020 exit-73 recovery, and owned Rust `cargo build --release`/`test`/`clippy`. |
| Private disk | At least 10 GiB free for 30 fresh Zero-Shift `C2` `TAUR-Lab/MuSR` `.npy` pairs (`CARNOT_LOGITS_RETENTION=hash_only` for all other items), native `C2` service-cost logs, hashed sidecars, Rust build artifacts, and `HaluEval/summarization-Long` cohort receipts. |
| Dual RTX 3090 24 GB (GPU1) | Verify CUDA offload under exclusive `GpuLease`. Only TWO right-sized GPU1 tasks (`Exp10145` `TAUR-Lab/MuSR` single shard, `602` fwds `~22–26m`; `Exp10150` native `TAUR-Lab/MuSR C2` complete-service cost, `600` fwds across 3 fresh processes `~24–28m`; `CUDA_VISIBLE_DEVICES=1`, `generated_tokens=0`) stay >1,300s below the 3300s safety deadline and log task-linked `gpu_telemetry` stamped `milestone="2026.12.854"`, `gpu_monitor_available`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, and structured dict `phase_timings_s`. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`, `architecture=qwen35`, `sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169`); pin GGUF, embedded tokenizer, and `libggml-*.so` hashes; `generated_tokens=0` across both GPU tasks (`Exp10145`, `Exp10150`). |
| Victris `arena-sim` wheel | Optional local wheel; absent wheel qualifies `Exp10144` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`). |
| KV260 / PolarFire / GateMate / Wishlist | Preserve existing KV260 `k_max<=5`, PolarFire Linux CPU, and unchanged GateMate JTAG blocker. `2610.03972`, `2602.05595`, `EnerGNN` (`2610.33930`), `KANELÉ` (`2512.12850`), `FunKANLite` (`2609.36134`), Extropic `Z1`/`Torx`/`Thermalizers`/`THRML`, Logical Intelligence `Kona`, NPU, and larger FPGAs stay external leads with zero local speedup claims. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at each phase boundary, before and after minute-scale calls, and inside long loops (`<=60s` heartbeat) so every silence gap stays below 600 seconds. Files over 200 lines must be written in chunks of at most 200 lines with progress messages between calls. Every task prompt contains ONLY placeholders `project_root` and `date` (zero raw brace literals). Each task stops measurement by 3300 seconds, reserving 1200 seconds for verification and 300 seconds for publication within the 4800-second hard cap. Every task obeys `gate_policy = current_milestone_only_v1`, keeps `historical_contract_inputs.py` unmodified, imports helpers directly from defining modules for strict `mypy`, uses AST import inspection, explicitly asserts `milestone=="2026.12.854"`, exact `task_id`, exact `experiment_id`, integer `random_seed`, `sha256` `reproducibility_checksum`, primary JSON `<10 MB`, `verdict_row_consistency_lint.py --strict` exit 0, and all four severity branches of unified `verifier_check` (explicitly asserting info-only `flag_count=1, max_severity=0, warning_count=0, critical_count=0, exit_code=1` PASSES with no `flag_count==0` override) in owned tests, initializes fine-grained execution phase clocks strictly at runner entry, emits explicit `target_model` provenance, structured dict `phase_timings_s`, `task_timestamps`, `task_clock_reference`, and `runner_identity`, and records required field `health_run`. Both GPU tasks (`Exp10145`, `Exp10150`) nest planned budgets inside `shard_spec`/`run_spec`, emit structured `spot_check_max_abs_logit_error` dicts, set `CARNOT_LOGITS_RETENTION=hash_only` outside the 30 raw audit pairs, assert `row["milestone"]=="2026.12.854"` on every `gpu_telemetry` row, and unit-test BOTH completed `model_load_no_generation` and `blocked_*` `blocked_no_run` payloads against `scripts/adversarial_verify.py --json`. `Exp10151` forbids `"score"`, `"rate"`, `"mean"`, and `"delta"` substrings in per-row parity diff keys and unit-tests synthetic equal-ULP and mixed `1e-14`/`0.0` rows against both `adversarial_verify.py --json` and `verdict_row_consistency_lint.py --strict`.

`Exp10143` (contract) uses Claude Opus (`max_turns=100`). Formulaic `Exp10145` (`MuSR` single shard), `Exp10146` (`MuSR` 300-item admission), `Exp10150` (native `MuSR C2` complete-service cost), and `Exp10151` (`MuSR` 31-head Rust parity) use Codex `gpt-6.1-sol`. Victris v55, prospective static/20-source transfer, zero-runtime-confound shifted self-learning, sealed `TEST90` audit, landmark 21-benchmark synthesis, `HaluEval/summarization-Long` cohort authority, and capstone reconciliation (`Exp10144`, `Exp10147`, `Exp10148`, `Exp10149`, `Exp10152`, `Exp10153`, `Exp10154`, each `max_turns=50`) use Claude Sonnet. Both GPU tasks declare `unsloth/Qwen3.8-27B-GGUF` with `model_load_no_generation` (`generated_tokens=0`); all ten CPU tasks declare `no_model_load` and `MODEL_SPECS: []` with explicit `target_model`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp10143`, `Exp10144`, and `Exp10154` have no structured upstream gate.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp10143-contract | None; authenticate own inputs |
| exp10144-victris-shiftjev-cop-ocira-metaebm | None; authenticate own inputs |
| exp10145-musr-logits-a | exp10143-contract.v849_c2_runtime_retained_score; exp10143-contract.v853_musr_cohort_retained_score |
| exp10146-musr-admission | exp10143-contract.v853_musr_cohort_retained_score; exp10145-musr-logits-a.musr_logits_a_ready_score |
| exp10147-musr-prospective-energy | exp10146-musr-admission.musr_admission_ready_score; exp10143-contract.static_methods_ready_score; exp10143-contract.v853_mmlu_heads_retained_score; exp10143-contract.v851_ragtruth_qa_heads_retained_score; exp10143-contract.v850_ragtruth_summary_heads_retained_score; exp10143-contract.v849_ragtruth_data2txt_heads_retained_score; exp10143-contract.v848_ai2science_heads_retained_score; exp10143-contract.v846_codeagent_heads_retained_score; exp10143-contract.v845_truthfulqa_heads_retained_score; exp10143-contract.v844_wiki_heads_retained_score; exp10143-contract.v842_acl_heads_retained_score; exp10143-contract.v840_mmlupro_heads_retained_score; exp10143-contract.v838_nlifever_heads_retained_score; exp10143-contract.v837_tool_heads_retained_score; exp10143-contract.v836_readme_heads_retained_score; exp10143-contract.v835_summ_heads_retained_score; exp10143-contract.v834_gsmplus_heads_retained_score; exp10143-contract.v833_prmbench_heads_retained_score; exp10143-contract.v831_fever_heads_retained_score; exp10143-contract.v830_qa_heads_retained_score; exp10143-contract.v829_dialogue_heads_retained_score; exp10143-contract.v828_general_heads_retained_score |
| exp10148-musr-shifted-self-learning | exp10146-musr-admission.musr_admission_ready_score; exp10143-contract.online_methods_ready_score; exp10143-contract.v853_mmlu_heads_retained_score; exp10143-contract.v850_ragtruth_summary_heads_retained_score |
| exp10149-musr-decision-audit | exp10146-musr-admission.musr_admission_ready_score; exp10147-musr-prospective-energy.musr_static_predictions_ready_score; exp10148-musr-shifted-self-learning.musr_online_predictions_ready_score |
| exp10150-musr-c2-complete-cost | exp10143-contract.v849_c2_runtime_retained_score; exp10146-musr-admission.musr_admission_ready_score; exp10147-musr-prospective-energy.musr_static_predictions_ready_score; exp10148-musr-shifted-self-learning.musr_online_predictions_ready_score |
| exp10151-musr-rust-parity | exp10146-musr-admission.musr_admission_ready_score; exp10147-musr-prospective-energy.musr_static_predictions_ready_score |
| exp10152-twenty-one-benchmark-regime-synthesis | exp10143-contract.contract_ready_score; exp10143-contract.v851_c2_complete_cost_retained_score; exp10143-contract.v853_mmlu_c2_complete_cost_retained_score; exp10143-contract.v850_ragtruth_data2txt_rust_parity_retained_score; exp10143-contract.v852_ragtruth_summary_rust_parity_retained_score; exp10143-contract.v852_ragtruth_qa_rust_parity_retained_score; exp10143-contract.v853_mmlu_rust_parity_retained_score; exp10149-musr-decision-audit.musr_audit_complete_score; exp10150-musr-c2-complete-cost.musr_c2_complete_cost_ready_score; exp10151-musr-rust-parity.musr_rust_parity_ready_score |
| exp10153-summ-long-cohort-authority | exp10143-contract.contract_ready_score |
| exp10154-capstone | None; authenticate own inputs |

## Task contract

Exactly 12 tasks, Exp10143 through Exp10154, in this exact order. Each path is a distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp10143-contract | results/experiment_10143_v854_contract.json |
| 2 | 1 | exp10144-victris-shiftjev-cop-ocira-metaebm | results/experiment_10144_v854_victris_shiftjev_cop_ocira_metaebm.json |
| 3 | 2 | exp10145-musr-logits-a | results/experiment_10145_v854_musr_logits_a.json |
| 4 | 2 | exp10146-musr-admission | results/experiment_10146_v854_musr_admission.json |
| 5 | 3 | exp10147-musr-prospective-energy | results/experiment_10147_v854_musr_prospective_energy.json |
| 6 | 3 | exp10148-musr-shifted-self-learning | results/experiment_10148_v854_musr_shifted_self_learning.json |
| 7 | 3 | exp10149-musr-decision-audit | results/experiment_10149_v854_musr_decision_audit.json |
| 8 | 3 | exp10150-musr-c2-complete-cost | results/experiment_10150_v854_musr_c2_complete_cost.json |
| 9 | 3 | exp10151-musr-rust-parity | results/experiment_10151_v854_musr_rust_parity.json |
| 10 | 4 | exp10152-twenty-one-benchmark-regime-synthesis | results/experiment_10152_v854_twenty_one_benchmark_regime_synthesis.json |
| 11 | 4 | exp10153-summ-long-cohort-authority | results/experiment_10153_v854_summ_long_cohort_authority.json |
| 12 | 4 | exp10154-capstone | results/experiment_10154_v854_capstone.json |

## Embedded execution YAML contract

```yaml
milestone: 2026.12.854
milestone_title: V853 Clean 12/12 Retained Assets (Triple Runtimes C0/C3/C2, Dual Native C2 Costs Exp10106/Exp10138, Four
  C2 Rust Parities Exp10093/10120/10121/10139, Unopened TAUR-Lab/MuSR Authority Exp10141, & 20-Source Transfer Heads Exp10135-Exp9799),
  TAUR-Lab/MuSR Long-Context Zero-Shift C2 Execution (Single Shard 0:300, 300-Item Admission, 31-Arm Prospective Energy +
  SHIFT-JEV 2610.34329 + GeoCA + TECP + CPR), Zero-Runtime-Confound Shifted Self-Learning (cais/mmlu C2 vs RAGTruth/Summary
  C2 -> MuSR C2 STREAM120 with COP 2512.07770 & OCIRA 2511.04275 Shadows), Sealed TEST90 Audit, 3rd-Family Native C2 Complete-Service
  Cost (MuSR Long-Context + 2610.03972/2602.05595 Map), Zero-Unsafe 31-Head Pure-Rust Parity (MuSR), Landmark 21-Benchmark
  3-Family-C2 Synthesis (V828-V854, N=5,510, Exact C0 k=13 / C3 k=3 / C2 k=5), Pre-Sealed 22nd Unexposed Long-Context Authority
  (HaluEval/summarization-Long, 600 Length-Neutral Items, 100% >512 Tokens, 0 Overlap vs 57 Rosters), and Victris v55 (SHIFT-JEV
  / COP / OCIRA / MetaEBM)
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp10143-contract
  title: 'Exp10143: Qualify 12-task V854 contract with read-only historical_contract_inputs.py (V780-V853 isolation), programmatic
    on-disk SHA256 pins, info-only verifier_check & PAIRED_METRIC_COLLAPSE-free guards, and retain 30 passed upstream scientific
    assets (Exp9774 C0 + Exp9981 C3 + Exp10078 Zero-Shift C2 + Exp10106/Exp10138 native C2 costs + Exp10093/Exp10120/Exp10121/Exp10139
    C2 Rust parities + Exp10141 unopened TAUR-Lab/MuSR authority + all 20 transfer head authorities Exp10135-Exp9799) plus
    all 20 sealed audits, Exp10140 synthesis, and V853 Exp10142 lineage'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.854
  deliverable: results/experiment_10143_v854_contract.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  prompt: 'CONTEXT:


    V853 (2026.12.853) executed all 12 tasks cleanly in 96.4 min (results/operational_retro_2026_12_853.json, sha256:ef0bba008fc895ae79bd5a982f55c035965b44ada00e494e9a88f13825e5c911)
    with zero failures, zero adversarial flags, and identity_issues=[]: Exp10131 contract (sha256:e52818659dcdb7837fdc83a5bd4c505dc5bc1c4ae0106ee0add42374e21c5c93),
    Exp10132 Victris v54 (sha256:b5c0a77df61b30b57eececb9cf4f85ddd08d0c7494967230c641a1e9caa56858, max_tick_ms=2.3853), Exp10133
    cais/mmlu Shard B (sha256:2441f5109c68ec9ded4e01724d2044597a4e5f3674f89824e80e8daf7c190f3d), Exp10134 cais/mmlu 900-item
    admission (sha256:a377a70c915d1a252f8b3e3c58c969b2d319660e9c0c23b0eb0263bfdff685f8), Exp10135 cais/mmlu 30-arm static
    seal (sha256:4910146d0d50548e7c0da07fac104a6c0159d293094d565009dfb7128f382070), Exp10136 cais/mmlu shifted self-learning
    (sha256:9fba5a97c16f06f76060f6db096bb0ee55ff23cc9273993652bdc739fcbf4adc), Exp10137 cais/mmlu official TEST300 audit (sha256:b50d24794431aab24d02a02c098daa0364d5da1987c9ee099db9977dbfdf1044,
    honest null), Exp10138 cais/mmlu native C2 complete-service cost (sha256:b58b490a26a6fa7b7ce192efd210d06a84dfea6dcf4d12adedd29ccf6e93e21d,
    0.0 drift, 1.0 parity, 2.518s mean, 13.995x Amdahl), Exp10139 cais/mmlu 30-head pure-Rust parity (sha256:1fa269387aef99533d9a1eba10f222a248267c1d043c2ff161dc283bf8a4d922,
    5.68e-14, 0 unsafe), Exp10140 20-benchmark synthesis (sha256:7ba489cd3b713ef21af8694d2af2b2172e413e73f0cdd688679ddab715cf2ea3,
    N=5420, combined_rich +1.02pp / +0.0052 Brier, CGM +4.13pp / +0.0067 Brier), Exp10141 unopened TAUR-Lab/MuSR 300-item
    long-context cohort authority (sha256:e83212d35dc17da3dcfad12e3d44f6a23e7b6b426806c303627d13e181f8a564, 99.67% >512 tok,
    0 overlap vs 56 rosters, evaluator_vault_unopened=true), and Exp10142 V853 capstone (sha256:518b86fd569447a552e8294801b8c4e4d1d05f7a7d7a309e8f15de792055b00f,
    G1-G4 all true, historical_lineage_count=64). Preserved V853 files: research-roadmap-v853-preserved-20261212.md (sha256:c21bfa0516a70e78ce0683daec5c7e56ae49c05cce08199051197781279bdb14),
    research-roadmap-v853-queue-preserved-20261212.yaml (sha256:e38013ecb62c5ef939be8e9b30d3d6662099e9576af1c3263e3c81e41967b5f8),
    v853-contract-inputs.json (sha256:ef4cf04b01f35c9694f12123298c803033161a0c7a1970deb07831e71906b833), v853-capstone-inputs.json
    (sha256:4193090121176e6fce13be94373d4749b285659dd2b7777263bbf898469d3120).


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/v853_contract.py (READ-ONLY)

    - python/carnot/reporting/v853_contract_evidence.py (READ-ONLY)

    - scripts/experiments/experiment_10131_v853_contract.py (READ-ONLY)

    - tests/python/test_v853_contract_10131.py (READ-ONLY)

    - openspec/change-proposals/v853-contract-inputs.json (READ-ONLY)


    TASK:


    Qualify the 12-task V854 (Exp10143-Exp10154) contract, isolate V780-V853 in openspec/change-proposals/v854-contract-inputs.json
    without touching historical_contract_inputs.py, and retain all 30 passed upstream scientific assets (3 runtimes C0/C3/C2
    + 2 native C2 service costs Exp10106/Exp10138 + 4 C2 Rust parities Exp10093/Exp10120/Exp10121/Exp10139 + unopened TAUR-Lab/MuSR
    cohort authority Exp10141 + all 20 transfer head authorities Exp10135 cais/mmlu through Exp9799 General) plus all 20 prior
    sealed audits, Exp10140 20-benchmark synthesis, and V853 Exp10132/Exp10142 lineage. Create ONLY new V854-owned files (openspec/capabilities/v854-contract-10143/spec.md,
    v854-contract-inputs.json, v854_contract.py, v854_contract_evidence.py, experiment_10143_v854_contract.py, test_v854_contract_10143.py).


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
    random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s (initialized at runner entry), task_timestamps,
    task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.854", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, unified verifier_check across all four severity branches (clean -1, info-only 0 with
    flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn 1, crit 2), scripts/verdict_row_consistency_lint.py
    --strict exit 0 on the final schema, direct imports from defining modules (strict mypy --strict clean), primary JSON <10
    MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10143] phase=...", flush=True)`) at every phase boundary, before and after
    every minute-scale subprocess, inside loops at <=60s intervals, and between <=200-line file chunks.

    2. Verify exact byte-for-byte parity between active V854 YAML and openspec/change-proposals/research-roadmap-vNEXT.md
    for all 12 tasks, and verify every prompt uses only placeholders project_root and date.

    3. Write spec.md (REQ-V854-CONTRACT-1..6, SCENARIO-V854-CONTRACT-1..6) and v854-contract-inputs.json pinning V780-V853
    and all 30 retained scientific assets plus all 20 sealed audits.

    4. Implement v854_contract_evidence.py, v854_contract.py, experiment_10143_v854_contract.py, and test_v854_contract_10143.py
    (100.0% owned coverage, direct imports, all 4 verifier_check branches incl. info-only flag_count==1 passing, row_lint
    strict exit 0, cold replay).

    5. Run owned gating checks, bounded post-gate health_run (<=300s), and publish results/experiment_10143_v854_contract.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10143), task_id ("exp10143-contract"), milestone ("2026.12.854"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10143), reproducibility_checksum, inference_substrate, inference_substrate_class
    ("no_model_load"), MODEL_SPECS ([]), target_model, verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, health_run, contract_ready_score, replay_authority_ready_score, source_ready_score, static_methods_ready_score,
    online_methods_ready_score, v826_runtime_retained_score, v842_pad1024_runtime_retained_score, v849_c2_runtime_retained_score,
    v851_c2_complete_cost_retained_score, v853_mmlu_c2_complete_cost_retained_score, v850_ragtruth_data2txt_rust_parity_retained_score,
    v852_ragtruth_summary_rust_parity_retained_score, v852_ragtruth_qa_rust_parity_retained_score, v853_mmlu_rust_parity_retained_score,
    v853_musr_cohort_retained_score, v853_mmlu_heads_retained_score, v851_ragtruth_qa_heads_retained_score, v850_ragtruth_summary_heads_retained_score,
    v849_ragtruth_data2txt_heads_retained_score, v848_ai2science_heads_retained_score, v846_codeagent_heads_retained_score,
    v845_truthfulqa_heads_retained_score, v844_wiki_heads_retained_score, v842_acl_heads_retained_score, v840_mmlupro_heads_retained_score,
    v838_nlifever_heads_retained_score, v837_tool_heads_retained_score, v836_readme_heads_retained_score, v835_summ_heads_retained_score,
    v834_gsmplus_heads_retained_score, v833_prmbench_heads_retained_score, v831_fever_heads_retained_score, v830_qa_heads_retained_score,
    v829_dialogue_heads_retained_score, v828_general_heads_retained_score, sealed_twenty_audit_references, full_task_objects,
    rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10143_v854_contract.py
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
- id: exp10144-victris-shiftjev-cop-ocira-metaebm
  title: 'Exp10144: Advance Victris FR-11 self-learning to v55_exp10144 adding SHIFT-JEV certified shift abstention (arXiv:2610.34329),
    COP distribution-informed online conformal (arXiv:2512.07770), OCIRA retrospective conformal adjustment (arXiv:2511.04275),
    Metacognitive EBM budget guard (arXiv:2610.00399), and 55-gen Conformal Elo under external 1000 ms reply budget only'
  phase: 1
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 8
  per_unit_rows: true
  milestone: 2026.12.854
  deliverable: results/experiment_10144_v854_victris_shiftjev_cop_ocira_metaebm.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prompt: 'CONTEXT:


    V853 Exp10132 qualified Victris generation 54 (v54_exp10132, sha256:b5c0a77df61b30b57eececb9cf4f85ddd08d0c7494967230c641a1e9caa56858,
    max_tick_ms=2.3853, offline null, external 1000 ms reply budget passed). V854 advances continuous FR-11 self-learning
    to generation 55 (v55_exp10144) integrating four verified 2025-2026 arXiv leads recorded in research-references.md: SHIFT-JEV
    (arXiv:2610.34329), COP (arXiv:2512.07770), OCIRA (arXiv:2511.04275), and Metacognitive EBM (arXiv:2610.00399).


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/victris_v54_10132.py (READ-ONLY)

    - scripts/experiments/experiment_10132_v853_victris_geoca_exaul_tecp_energnn.py (READ-ONLY)

    - tests/python/test_victris_v54_10132.py (READ-ONLY)


    TASK:


    Implement generation 55 Victris (v55_exp10144) as new V854-owned files only (openspec/capabilities/v854-victris-10144/spec.md,
    victris_v55_10144.py, experiment_10144_v854_victris_shiftjev_cop_ocira_metaebm.py, test_victris_v55_10144.py). Add deterministic
    local proxy guards for SHIFT-JEV, COP, OCIRA, and Metacognitive EBM, extend Conformal Elo and archive history to 55 generations
    (v1_exp9258 through v55_exp10144), enforce only the external 1000 ms reply budget gate, and preserve honest offline null
    (verdict_class="null", heldout_matches_played=0) when arena-sim wheel is absent.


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
    random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s (initialized at runner entry), task_timestamps,
    task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.854", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, unified verifier_check across all four severity branches (clean -1, info-only 0 with
    flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn 1, crit 2), scripts/verdict_row_consistency_lint.py
    --strict exit 0 on the final schema, direct imports from defining modules (strict mypy --strict clean), primary JSON <10
    MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10144] phase=...", flush=True)`) at every phase boundary, before and after
    every minute-scale subprocess, inside loops at <=60s intervals, and between <=200-line file chunks.

    2. Write spec.md (REQ-V854-VICTRIS-1..5, SCENARIO-V854-VICTRIS-1..5) disclosing proxy scope and offline null limits.

    3. Implement victris_v55_10144.py and experiment_10144_v854_victris_shiftjev_cop_ocira_metaebm.py in <=200-line chunks.

    4. Write test_victris_v55_10144.py covering all 4 verifier_check branches, strict row_lint, 55 generations, external 1000
    ms budget, and 100.0% owned coverage.

    5. Run owned gating checks, cold replay, bounded health_run (<=120s), and publish results/experiment_10144_v854_victris_shiftjev_cop_ocira_metaebm.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10144), task_id ("exp10144-victris-shiftjev-cop-ocira-metaebm"), milestone ("2026.12.854"), gate_policy
    ("current_milestone_only_v1"), honest_verdict, verdict_class ("null"), random_seed (10144), reproducibility_checksum,
    inference_substrate ("no_model_load_victris_v55"), inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model,
    generated_tokens (0), verifier_is_oracle (false), generation (55), generation_count (55), archive_versions, victris_v55_ready_score,
    external_reply_budget_ms (1000), external_1000ms_budget_passed, max_tick_ms, arena_sim_installed, arena_strength_established,
    heldout_matches_played, shift_jev_guard_summary, cop_guard_summary, ocira_guard_summary, metaebm_guard_summary, conformal_elo_summary,
    phase_timings_s, task_timestamps, task_clock_reference, runner_identity, health_run, rows, per_unit_rows, owned_statement_coverage,
    gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10144_v854_victris_shiftjev_cop_ocira_metaebm.py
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
- id: exp10145-musr-logits-a
  title: 'Exp10145: Collect TAUTOLOGY-clean deterministic dual-pass Zero-Shift Chunked-1024 (C2) logits for TAUR-Lab/MuSR
    complete single shard (nested shard_spec 0:300, 602 GPU1 fwds, 30 raw .npy pairs, HalluField + TECP + top-5 rank-gap,
    CARNOT_LOGITS_RETENTION=hash_only, structured spot_check dict, unified info-only verifier_check, label_access_count=0)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 25
  per_unit_rows: true
  milestone: 2026.12.854
  deliverable: results/experiment_10145_v854_musr_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10143-contract
    artifact_field: v849_c2_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v853_musr_cohort_retained_score
    op: ==
    value: 1
  prompt: 'CONTEXT:


    Exp10141 pre-sealed 300 strictly unexposed unique-narrative TAUR-Lab/MuSR items (sha256:e83212d35dc17da3dcfad12e3d44f6a23e7b6b426806c303627d13e181f8a564,
    99.67% >512 tokens <=1022, TRAIN120/CAL90/TEST90, single Zero-Shift C2 shard a=[0,300], evaluator_vault_unopened=true,
    public_roster sha256:675d41b00390b86bfb4ce40cce642b291436ce4b4ac98d09e07a5289e2035867). Exp10078 qualified the Zero-Shift
    C2 runtime (L_pad=1024, n_batch=512, 0.0 diff). Exp10133 proved clean Shard B collection with structured spot_check_max_abs_logit_error
    dict and unified info-only verifier_check without any flag_count==0 override.


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/mmlu_logits_b_10133.py (READ-ONLY)

    - scripts/experiments/experiment_10133_v853_mmlu_logits_b.py (READ-ONLY)

    - tests/python/test_mmlu_logits_b_10133.py (READ-ONLY)

    - results/experiment_10141_v853_musr_cohort_authority.json (READ-ONLY)


    TASK:


    Collect deterministic dual-pass teacher-forced Zero-Shift C2 logits (CUDA_VISIBLE_DEVICES=1, exclusive GpuLease, generated_tokens=0)
    for all 300 public TAUR-Lab/MuSR items in one shard (nested shard_spec with start=0, end=300, item_count=300, planned_forwards=602;
    NEVER emit top-level slice_start or slice_end). Run 2 spot-check forwards plus 600 shard forwards (total_live_forwards=602).
    Retain full raw float32 .npy logit pairs ONLY for the 30 deterministic audit indices (every 10th item) needed by Exp10146
    cold float64 recompute; set CARNOT_LOGITS_RETENTION=hash_only for all other items so disk usage stays bounded. Compute
    per-item HalluField thermo-stability statistics (arXiv:2509.10753), TECP token-entropy statistics (arXiv:2509.00461),
    top-5 rank-gap statistics (arXiv:2612.12950), and SHIFT-JEV logit-margin/consistency features (arXiv:2610.34329). Emit
    structured spot_check_max_abs_logit_error dict (keys measured, comparison, evidence_reference) and stamp milestone="2026.12.854"
    on every gpu_telemetry row. NEVER read evaluator_vault.json (label_access_count=0, evaluator_vault_unopened=true). Unit-test
    BOTH completed model_load_no_generation and blocked_no_run payloads against scripts/adversarial_verify.py --json, and
    unit-test info-only flag_count=1/max_severity=0 passing.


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
    random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s (initialized at runner entry), task_timestamps,
    task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.854", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, unified verifier_check across all four severity branches (clean -1, info-only 0 with
    flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn 1, crit 2), scripts/verdict_row_consistency_lint.py
    --strict exit 0 on the final schema, direct imports from defining modules (strict mypy --strict clean), primary JSON <10
    MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10145] phase=...", flush=True)`) at every phase boundary, before and after
    model load and every subprocess, every <=25 items or <=60s inside the GPU1 loop, and between <=200-line file chunks.

    2. Write openspec/capabilities/v854-musr-logits-a-10145/spec.md (REQ-V854-MUSR-LOGITS-1..6, SCENARIO-V854-MUSR-LOGITS-1..6).

    3. Implement musr_logits_a_10145.py, experiment_10145_v854_musr_logits_a.py, and test_musr_logits_a_10145.py (100.0% owned
    coverage, unified info-only verifier_check without flag_count==0 override, nested shard_spec, structured spot_check dict,
    blocked_no_run test).

    4. Run live GPU1 Zero-Shift C2 collection (602 fwds, atomic sidecar checkpoint resume parity 0.0, spot-check diff 0.0,
    CARNOT_LOGITS_RETENTION=hash_only outside the 30 raw .npy audit pairs).

    5. Run owned gating checks, bounded post-gate health_run (<=120s), and publish results/experiment_10145_v854_musr_logits_a.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10145), task_id ("exp10145-musr-logits-a"), milestone ("2026.12.854"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10145), reproducibility_checksum, inference_substrate ("live_gpu1_frozen_gguf_chunked1024_dual_teacher_forcing"),
    inference_substrate_class ("model_load_no_generation"), MODEL_SPECS (["unsloth/Qwen3.8-27B-GGUF"]), target_model, generated_tokens
    (0), label_access_count (0), evaluator_vault_unopened (true), verifier_is_oracle (false), phase_timings_s, task_timestamps,
    task_clock_reference, runner_identity, health_run, musr_logits_a_ready_score, shard_spec, total_live_forwards (602), spot_check_max_abs_logit_error,
    checkpoint_resume_max_abs_diff, gpu_telemetry, gpu_monitor_available, concurrent_model_count (1), runner_selection ("single_gpu_leased_gpu1"),
    shard_output_reference, raw_npy_manifest_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10145_v854_musr_logits_a.py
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
- id: exp10146-musr-admission
  title: 'Exp10146: Admit all 300 unexposed TAUR-Lab/MuSR long-context items from Exp10145 single shard, cold-recompute 30
    raw .npy pairs in float64 (<=1e-12), derive HalluField (2509.10753), Fes proxy (2606.19404), TECP (2509.00461), top-5
    rank-gap (2612.12950), and SHIFT-JEV consistency features (2610.34329) with label_access_count=0'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 10
  per_unit_rows: true
  milestone: 2026.12.854
  deliverable: results/experiment_10146_v854_musr_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10143-contract
    artifact_field: v853_musr_cohort_retained_score
    op: ==
    value: 1
  - upstream: exp10145-musr-logits-a
    artifact_field: musr_logits_a_ready_score
    op: ==
    value: 1
  prompt: 'CONTEXT:


    Exp10141 sealed 300 unique-narrative TAUR-Lab/MuSR items (TRAIN120/CAL90/TEST90, 99.67% >512 tokens, evaluator_vault_unopened=true).
    Exp10145 collected deterministic Zero-Shift C2 logits and 30 raw float32 .npy audit pairs across all 300 items.


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/mmlu_admission_10134.py (READ-ONLY)

    - scripts/experiments/experiment_10134_v853_mmlu_admission.py (READ-ONLY)

    - tests/python/test_mmlu_admission_10134.py (READ-ONLY)

    - results/experiment_10141_v853_musr_cohort_authority.json (READ-ONLY)

    - results/experiment_10145_v854_musr_logits_a.json (READ-ONLY)


    TASK:


    Authenticate Exp10141 and Exp10145 SHA256 references, admit all 300 TAUR-Lab/MuSR items, cold-recompute all 30 raw .npy
    pairs in float64 verifying <=1e-12 max abs error, derive HalluField thermo-stability features (2509.10753), Fes spectral/entropy
    proxy (2606.19404, explicitly disclosing frozen logit space with attention_spectra_used=false), TECP token-entropy (2509.00461),
    top-5 rank-gap (2612.12950), and SHIFT-JEV consistency features (2610.34329), and publish hashed TRAIN120/CAL90/TEST90
    feature views with label_access_count=0 and evaluator_vault_unopened=true.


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
    random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s (initialized at runner entry), task_timestamps,
    task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.854", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, unified verifier_check across all four severity branches (clean -1, info-only 0 with
    flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn 1, crit 2), scripts/verdict_row_consistency_lint.py
    --strict exit 0 on the final schema, direct imports from defining modules (strict mypy --strict clean), primary JSON <10
    MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10146] phase=...", flush=True)`) at every phase boundary, before and after
    every subprocess, inside loops at <=60s intervals, and between <=200-line file chunks.

    2. Write openspec/capabilities/v854-musr-admission-10146/spec.md (REQ-V854-MUSR-ADMIT-1..5, SCENARIO-V854-MUSR-ADMIT-1..5).

    3. Implement musr_admission_10146.py, experiment_10146_v854_musr_admission.py, and test_musr_admission_10146.py (100.0%
    owned coverage).

    4. Run 30-pair float64 cold recompute (<=1e-12), verify 300/300 coverage (TRAIN120/CAL90/TEST90), and write hashed sidecars.

    5. Run owned gating checks, cold replay, bounded health_run (<=120s), and publish results/experiment_10146_v854_musr_admission.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10146), task_id ("exp10146-musr-admission"), milestone ("2026.12.854"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10146), reproducibility_checksum, inference_substrate ("cpu_authenticated_frozen_logits_float64_reduction"),
    inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model, generated_tokens (0), label_access_count
    (0), evaluator_vault_unopened (true), verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, health_run, musr_admission_ready_score, admitted_item_count (300), raw_pair_recompute_count (30), raw_pair_max_abs_error,
    admitted_features_reference, hallufield_feature_summary, fes_proxy_feature_summary, tecp_feature_summary, shift_jev_feature_summary,
    rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10146_v854_musr_admission.py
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
- id: exp10147-musr-prospective-energy
  title: 'Exp10147: Fit and seal 31 prospective TAUR-Lab/MuSR item arms (11 in-domain incl. HalluField + 20 zero-shot transfer
    heads Exp10135 cais/mmlu through Exp9799 General) strictly on TRAIN120/CAL90 with SHIFT-JEV (2610.34329), GeoCA (2604.27914),
    TECP (2509.00461), CPR (2605.08077), CompCRC, and Pure-CAL90 FST-CP before TEST90 access'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 10
  per_unit_rows: true
  milestone: 2026.12.854
  deliverable: results/experiment_10147_v854_musr_prospective_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10146-musr-admission
    artifact_field: musr_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v853_mmlu_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v851_ragtruth_qa_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v850_ragtruth_summary_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v849_ragtruth_data2txt_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v848_ai2science_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v846_codeagent_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v845_truthfulqa_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v844_wiki_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v842_acl_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v840_mmlupro_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v838_nlifever_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v837_tool_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v836_readme_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v835_summ_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v834_gsmplus_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v833_prmbench_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v831_fever_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v830_qa_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v829_dialogue_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v828_general_heads_retained_score
    op: ==
    value: 1
  prompt: 'CONTEXT:


    Exp10146 admitted all 300 TAUR-Lab/MuSR items (TRAIN120/CAL90/TEST90, 99.67% >512 tokens, evaluator_vault_unopened=true).
    This task fulfills CLAUDE.md Energy-Based Calibrated-Decision Training Floor strictly on TRAIN120/CAL90, sealing all 31
    prospective arms (11 in-domain + 20 zero-shot transfer heads including V853 Exp10135 cais/mmlu) before Exp10149 opens
    TEST90.


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/mmlu_prospective_energy_10135.py (READ-ONLY)

    - scripts/experiments/experiment_10135_v853_mmlu_prospective_energy.py (READ-ONLY)

    - tests/python/test_mmlu_prospective_energy_10135.py (READ-ONLY)

    - results/experiment_10146_v854_musr_admission.json (READ-ONLY)


    TASK:


    Fit 11 in-domain calibrated decision heads strictly on TRAIN120 (localized_contrastive_energy, probability_length_rich,
    combined_rich, legacy_raw_energy, cgm_semantic_energy, cgm_prob_control, touckan_energy, spilled_energy_control, rank_gap_energy,
    hallufield_thermo_energy, fes_proxy_energy) and evaluate 20 frozen zero-shot transfer heads (Exp10135 cais/mmlu through
    Exp9799 General, zero refitting) for 31 total arms. Calibrate SHIFT-JEV certified abstention (arXiv:2610.34329, Learn-then-Test
    threshold selection on Pure-CAL90), GeoCA (2604.27914), TECP (2509.00461), CPR (2605.08077), CompCRC (2611.11114), SCoRE,
    SCOPE, SCRC-I, BB-CRC, BCEA, Betting e-CRC, SLICE, and Pure-CAL90 FST-CP strictly on CAL90. Keep TEST90 labels strictly
    unopened (evaluator_vault_unopened=true). Seal fitted_heads.json and sealed_predictions.json with SHA256 digests.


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
    random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s (initialized at runner entry), task_timestamps,
    task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.854", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, unified verifier_check across all four severity branches (clean -1, info-only 0 with
    flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn 1, crit 2), scripts/verdict_row_consistency_lint.py
    --strict exit 0 on the final schema, direct imports from defining modules (strict mypy --strict clean), primary JSON <10
    MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10147] phase=...", flush=True)`) at every phase boundary, before and after
    every subprocess, inside loops at <=60s intervals, and between <=200-line file chunks.

    2. Write openspec/capabilities/v854-musr-prospective-10147/spec.md (REQ-V854-MUSR-PROSP-1..5, SCENARIO-V854-MUSR-PROSP-1..5).

    3. Implement musr_prospective_energy_10147.py, experiment_10147_v854_musr_prospective_energy.py, and test_musr_prospective_energy_10147.py
    (100.0% owned coverage, strict zero TEST90 access).

    4. Fit 11 in-domain heads on TRAIN120, apply 20 frozen transfer heads, calibrate SHIFT-JEV/GeoCA/TECP/CPR/full conformal
    suite on Pure-CAL90, and write SHA256-sealed fitted_heads and predictions.

    5. Run owned gating checks, cold replay, bounded health_run (<=120s), and publish results/experiment_10147_v854_musr_prospective_energy.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10147), task_id ("exp10147-musr-prospective-energy"), milestone ("2026.12.854"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10147), reproducibility_checksum, inference_substrate ("cpu_fitted_selectors_on_authenticated_frozen_logits"),
    inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model, generated_tokens (0), evaluator_vault_unopened
    (true), verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference, runner_identity, health_run,
    musr_static_predictions_ready_score, arm_count (31), in_domain_arm_count (11), zero_shot_transfer_arm_count (20), fitted_heads_reference,
    sealed_predictions_reference, shift_jev_calibration_summary, geoca_calibration_summary, tecp_calibration_summary, cpr_calibration_summary,
    conformal_policy_summary, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10147_v854_musr_prospective_energy.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
  prior_failures:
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
- id: exp10148-musr-shifted-self-learning
  title: 'Exp10148: Run TAUTOLOGY-clean causal delayed-block FR-11 shifted continuous self-learning with ZERO runtime confound
    (V853 cais/mmlu Zero-Shift C2 reasoning MCQA prior vs V850 RAGTruth/Summary Zero-Shift C2 long-context narrative prior
    -> TAUR-Lab/MuSR Zero-Shift C2 STREAM120, 4 blocks of 30) with KAN-CL (2605.12306), non-interfering COP (2512.07770) /
    OCIRA (2511.04275) / SHIFT-JEV (2610.34329) / ExAUL / GeoCA shadows (0.0 diff), and real E2E-020 exit-73 recovery'
  phase: 3
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 8
  per_unit_rows: true
  milestone: 2026.12.854
  deliverable: results/experiment_10148_v854_musr_shifted_self_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10146-musr-admission
    artifact_field: musr_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v853_mmlu_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v850_ragtruth_summary_heads_retained_score
    op: ==
    value: 1
  prompt: 'CONTEXT:


    V853 Exp10136 compared same-domain cross-runtime MMLU-Pro C0 vs cross-domain same-runtime RAGTruth/QA C2 onto cais/mmlu
    C2. Now Carnot has BOTH a reasoning-MCQA C2 prior (V853 Exp10135 cais/mmlu Zero-Shift C2) AND a long-context >512-token
    narrative-synthesis C2 prior (V850 Exp10098 RAGTruth/Summary Zero-Shift C2). Comparing those two priors onto TAUR-Lab/MuSR
    Zero-Shift C2 STREAM120 (120 items = 4 delayed blocks of 30) cleanly disentangles task structure (reasoning MCQA) from
    long-context narrative format (>512 tokens) with ZERO runtime confound.


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/mmlu_shifted_self_learning_10136.py (READ-ONLY)

    - scripts/experiments/experiment_10136_v853_mmlu_shifted_self_learning.py (READ-ONLY)

    - tests/python/test_mmlu_shifted_self_learning_10136.py (READ-ONLY)

    - results/experiment_10146_v854_musr_admission.json (READ-ONLY)


    TASK:


    Run deterministic causal delayed-block FR-11 shifted continuous self-learning on TAUR-Lab/MuSR TRAIN120 (STREAM120: 4
    blocks of 30) comparing V853 cais/mmlu C2 prior vs V850 RAGTruth/Summary C2 prior across frozen, KAN-CL (2605.12306),
    spline-refit, and matched probability controls. Attach five strictly non-interfering online diagnostic shadows (shadow_interference_max_abs_diff=0.0):
    COP distribution-informed online conformal (arXiv:2512.07770), OCIRA retrospective conformal adjustment (arXiv:2511.04275),
    SHIFT-JEV drift-triggered abstention (arXiv:2610.34329), ExAUL (2506.14067), and GeoCA (2604.27914). Verify real E2E-020
    process-restart recovery (forced exit code 73 mid-stream with 0.0 recovery diff). Keep TEST90 strictly unopened (evaluator_vault_unopened=true)
    and seal online predictions with SHA256 digests.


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
    random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s (initialized at runner entry), task_timestamps,
    task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.854", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, unified verifier_check across all four severity branches (clean -1, info-only 0 with
    flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn 1, crit 2), scripts/verdict_row_consistency_lint.py
    --strict exit 0 on the final schema, direct imports from defining modules (strict mypy --strict clean), primary JSON <10
    MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10148] phase=...", flush=True)`) at every phase boundary, before and after
    every subprocess, inside block loops, and between <=200-line file chunks.

    2. Write openspec/capabilities/v854-musr-shifted-self-learning-10148/spec.md (REQ-V854-MUSR-SL-1..5, SCENARIO-V854-MUSR-SL-1..5).

    3. Implement musr_shifted_self_learning_10148.py, experiment_10148_v854_musr_shifted_self_learning.py, and test_musr_shifted_self_learning_10148.py
    (100.0% owned coverage, 0.0 shadow interference, E2E-020 exit-73 test).

    4. Run STREAM120 (4 blocks of 30) with both C2 priors, verify E2E-020 exit-73 recovery (0.0 diff), and seal TEST90 predictions.

    5. Run owned gating checks, cold replay, bounded health_run (<=120s), and publish results/experiment_10148_v854_musr_shifted_self_learning.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10148), task_id ("exp10148-musr-shifted-self-learning"), milestone ("2026.12.854"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class ("null"), random_seed (10148), reproducibility_checksum, inference_substrate ("deterministic_cpu_cached_logit_spline_adaptation"),
    inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model, generated_tokens (0), evaluator_vault_unopened
    (true), verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference, runner_identity, health_run,
    musr_online_predictions_ready_score, stream_item_count (120), block_count (4), shadow_interference_max_abs_diff (0.0),
    e2e_020_recovery_exit_code (73), e2e_020_recovery_max_abs_diff (0.0), cop_shadow_summary, ocira_shadow_summary, shift_jev_shadow_summary,
    exaul_shadow_summary, geoca_shadow_summary, sealed_online_predictions_reference, rows, per_unit_rows, owned_statement_coverage,
    gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10148_v854_musr_shifted_self_learning.py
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
- id: exp10149-musr-decision-audit
  title: 'Exp10149: Authenticate Exp10147/Exp10148 seals, open Exp10141 TAUR-Lab/MuSR sealed TEST90 vault once (<10 MB compact
    primary JSON via sidecars, N=90, 10,000 paired bootstrap draws, seed=10141), audit GAP-ORACLE-DISTINCT, combined_rich
    fusion, symmetric CGM, HalluField, Fes proxy, SHIFT-JEV (2610.34329) + GeoCA + TECP + CPR, 3 subtask strata (team_allocation
    / object_placements / murder_mystery), 20-source transfer, and zero-runtime-confound self-learning'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.854
  deliverable: results/experiment_10149_v854_musr_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10146-musr-admission
    artifact_field: musr_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10147-musr-prospective-energy
    artifact_field: musr_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp10148-musr-shifted-self-learning
    artifact_field: musr_online_predictions_ready_score
    op: ==
    value: 1
  prompt: 'CONTEXT:


    Exp10141 sealed TAUR-Lab/MuSR TEST90 (90 balanced narratives: team_allocation=72, object_placements=12, murder_mystery=6;
    99.67% >512 tokens; evaluator_vault sha256:d76b8acb7ec69579dccef3a9662d8affd935297548d6f5e157cdb3fec79ea2b1). Exp10147
    sealed all 31 static arms and conformal policies; Exp10148 sealed all zero-runtime-confound online arms before label access.


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/mmlu_decision_audit_10137.py (READ-ONLY)

    - scripts/experiments/experiment_10137_v853_mmlu_decision_audit.py (READ-ONLY)

    - tests/python/test_mmlu_decision_audit_10137.py (READ-ONLY)

    - results/experiment_10147_v854_musr_prospective_energy.json (READ-ONLY)

    - results/experiment_10148_v854_musr_shifted_self_learning.json (READ-ONLY)


    TASK:


    Authenticate Exp10147 and Exp10148 SHA256 seals first, record monotonic timestamp, then open Exp10141 TEST90 evaluator
    vault exactly once (test90_label_open_count=1, N=90). Run 10,000 paired bootstrap draws (seed=10141) with Holm multiplicity
    control across all 31 static arms and online arms. Audit primary GAP-ORACLE-DISTINCT (localized_contrastive_energy vs
    probability_length_rich), combined_rich incremental energy fusion, symmetric CGM (cgm_semantic_energy vs cgm_prob_control),
    HalluField (2509.10753), Fes proxy (2606.19404), SHIFT-JEV (2610.34329) / GeoCA / TECP / CPR / CompCRC / full conformal
    suite, 3 subtask strata (team_allocation, object_placements, murder_mystery), 20-source zero-shot transfer matrix (comparing
    cais/mmlu C2 vs RAGTruth/Summary C2 vs MMLU-Pro C0 vs ARC-Challenge C0), and zero-runtime-confound shifted self-learning.
    Report honest null unless CI95 excludes 0 in the target direction on both AUROC and Brier. Keep primary JSON strictly
    <10 MB via SHA256 sidecars.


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
    random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s (initialized at runner entry), task_timestamps,
    task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.854", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, unified verifier_check across all four severity branches (clean -1, info-only 0 with
    flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn 1, crit 2), scripts/verdict_row_consistency_lint.py
    --strict exit 0 on the final schema, direct imports from defining modules (strict mypy --strict clean), primary JSON <10
    MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10149] phase=...", flush=True)`) at every phase boundary, before and after
    bootstrap/subprocess calls, inside loops at <=60s intervals, and between <=200-line file chunks.

    2. Write openspec/capabilities/v854-musr-decision-audit-10149/spec.md (REQ-V854-MUSR-AUDIT-1..5, SCENARIO-V854-MUSR-AUDIT-1..5).

    3. Implement musr_decision_audit_10149.py, experiment_10149_v854_musr_decision_audit.py, and test_musr_decision_audit_10149.py
    (100.0% owned coverage, strict seal-before-open ordering check, honest null discipline).

    4. Authenticate seals, open TEST90 once, run 10,000-draw paired bootstrap (seed=10141), and store full tables in SHA256
    sidecars.

    5. Run owned gating checks, cold replay, bounded health_run (<=120s), and publish results/experiment_10149_v854_musr_decision_audit.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10149), task_id ("exp10149-musr-decision-audit"), milestone ("2026.12.854"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10149), reproducibility_checksum, inference_substrate ("deterministic_cpu_sealed_prediction_reduction"),
    inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model, generated_tokens (0), verifier_is_oracle
    (false), seals_authenticated_before_label_open (true), evaluator_vault_opened (true), test90_label_open_count (1), test_item_count
    (90), bootstrap_draws (10000), bootstrap_seed (10141), phase_timings_s, task_timestamps, task_clock_reference, runner_identity,
    health_run, musr_audit_complete_score, primary_gap_oracle_distinct_summary, combined_rich_fusion_summary, secondary_cgm_summary,
    hallufield_thermo_summary, fes_proxy_summary, subtask_stratification_summary, shift_jev_conformal_summary, geoca_conformal_summary,
    tecp_conformal_summary, cpr_conformal_summary, static_arm_metrics, online_arm_metrics, twenty_source_transfer_summary,
    rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10149_v854_musr_decision_audit.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
  prior_failures:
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
- id: exp10150-musr-c2-complete-cost
  title: 'Exp10150: Measure 3rd-family native Zero-Shift Chunked-1024 (C2) complete-service cost on long-context TAUR-Lab/MuSR
    TRAIN120 (100 items, 99.7% >512 tokens, 600 GPU1 fwds across 3 fresh procs, mandatory <2s Real-Heads CPU Pre-Flight Parity
    Test vs Exp10147, 0.0 drift, 1.0 parity, 3-family Amdahl vs Exp10106 & Exp10138, and Dec 2026 external HW/Rust map incl.
    2610.03972 / 2602.05595 / 2610.00399)'
  phase: 3
  track: efficiency
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 28
  per_unit_rows: true
  milestone: 2026.12.854
  deliverable: results/experiment_10150_v854_musr_c2_complete_cost.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10143-contract
    artifact_field: v849_c2_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp10146-musr-admission
    artifact_field: musr_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10147-musr-prospective-energy
    artifact_field: musr_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp10148-musr-shifted-self-learning
    artifact_field: musr_online_predictions_ready_score
    op: ==
    value: 1
  prompt: 'CONTEXT:


    Exp10106 measured native Zero-Shift C2 complete-service cost on RAGTruth Data2txt (4.141s mean, 2.423x Amdahl) and Exp10138
    measured it on short-response cais/mmlu MCQA (2.518s mean, 13.995x Amdahl, 0.0 drift, 1.0 parity, 16,746 MB peak VRAM).
    Neither benchmark measured >512-token long-context narrative reasoning. TAUR-Lab/MuSR (99.67% >512 tokens) provides Carnot''s
    third independent Zero-Shift C2 family for complete-service cost profiling.


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/mmlu_c2_complete_cost_10138.py (READ-ONLY)

    - scripts/experiments/experiment_10138_v853_mmlu_c2_complete_cost.py (READ-ONLY)

    - tests/python/test_mmlu_c2_complete_cost_10138.py (READ-ONLY)

    - results/experiment_10106_v851_ragtruth_data2txt_c2_complete_cost.json (READ-ONLY)

    - results/experiment_10138_v853_mmlu_c2_complete_cost.json (READ-ONLY)


    TASK:


    Measure native Zero-Shift C2 complete-service cost on the first 100 public TAUR-Lab/MuSR TRAIN120 items across 3 fresh
    GPU1 processes (600 live forwards, generated_tokens=0, CUDA_VISIBLE_DEVICES=1, exclusive GpuLease, CARNOT_LOGITS_RETENTION=hash_only,
    label_access_count=0, evaluator_vault_opened=false). Include a mandatory <2s Real-Heads CPU Pre-Flight Parity Test in
    owned unit tests loading actual Exp10147 fitted_heads.json (all 31 head keys) and scoring real Exp10146 TRAIN120[0] with
    <=1e-12 parity BEFORE acquiring GpuLease. Nest planned budgets inside run_spec (never emit top-level requested_live_forwards),
    emit structured spot_check_max_abs_logit_error dict, verify 0.0 cross-process drift and 1.0 decision parity, include adaptation
    replay from Exp10148, compare 3-family Amdahl ceilings (Exp10106 Data2txt vs Exp10138 MMLU vs Exp10150 MuSR), and update
    the Dec 2026 external hardware/Rust operation map (2610.03972, 2602.05595, 2610.00399, EnerGNN 2610.33930, KANELÉ, Extropic
    Z1/THRML, Logical Intelligence Kona; zero local hardware speedup claims). Keep all timing descriptive only.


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
    random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s (initialized at runner entry), task_timestamps,
    task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.854", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, unified verifier_check across all four severity branches (clean -1, info-only 0 with
    flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn 1, crit 2), scripts/verdict_row_consistency_lint.py
    --strict exit 0 on the final schema, direct imports from defining modules (strict mypy --strict clean), primary JSON <10
    MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10150] phase=...", flush=True)`) at every phase boundary, before and after
    every process launch/model load/subprocess, every <=20 items or <=60s inside GPU1 loops, and between <=200-line file chunks.

    2. Write openspec/capabilities/v854-musr-c2-complete-cost-10150/spec.md (REQ-V854-MUSR-COST-1..6, SCENARIO-V854-MUSR-COST-1..6).

    3. Implement musr_c2_complete_cost_10150.py, experiment_10150_v854_musr_c2_complete_cost.py, and test_musr_c2_complete_cost_10150.py
    (100.0% owned coverage, <2s Real-Heads Pre-Flight Parity Test vs Exp10147, nested run_spec, structured spot_check dict,
    completed and blocked_no_run adversarial_verify tests).

    4. Run 3 fresh GPU1 processes (600 live fwds, CARNOT_LOGITS_RETENTION=hash_only, 0.0 drift, 1.0 parity, GPU telemetry
    stamped milestone="2026.12.854"), plus adaptation replay and 3-family Amdahl synthesis.

    5. Run owned gating checks, cold replay (<30s CPU), bounded health_run (<=120s), and publish results/experiment_10150_v854_musr_c2_complete_cost.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10150), task_id ("exp10150-musr-c2-complete-cost"), milestone ("2026.12.854"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10150), reproducibility_checksum, inference_substrate ("live_gpu1_frozen_gguf_pad1024_dual_teacher_forcing"),
    inference_substrate_class ("model_load_no_generation"), MODEL_SPECS (["unsloth/Qwen3.8-27B-GGUF"]), target_model, generated_tokens
    (0), label_access_count (0), evaluator_vault_opened (false), verifier_is_oracle (false), phase_timings_s, task_timestamps,
    task_clock_reference, runner_identity, health_run, musr_c2_complete_cost_ready_score, c2_complete_cost_ready_score, service_cost_ready_score,
    adaptation_cost_ready_score, cost_inventory_ready_score, real_heads_preflight_parity_passed (true), run_spec, total_live_forwards
    (600), cross_process_max_abs_drift (0.0), native_decision_parity_rate (1.0), max_abs_head_prob_diff, complete_service_cost_summary,
    amdahl_ceiling_summary, three_family_c2_amdahl_comparison, gpu_memory_summary, gpu_telemetry, gpu_monitor_available, concurrent_model_count
    (1), runner_selection, external_hw_rust_map, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10150_v854_musr_c2_complete_cost.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
  prior_failures:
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
- id: exp10151-musr-rust-parity
  title: 'Exp10151: Prove PAIRED_METRIC_COLLAPSE-free, ULP-tie-safe, Kani-disciplined zero-unsafe 31-head pure-Rust parity
    on TAUR-Lab/MuSR (crates/carnot-core/src/bin/contrastive_energy_10151.rs, 300 items, <=1e-12, 0 unsafe, SHIFT-JEV + GeoCA
    + TECP + CPR conformal parity, strict row_lint unit tests on mixed 1e-14/0.0 rows)'
  phase: 3
  track: rust_parity
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 10
  per_unit_rows: true
  milestone: 2026.12.854
  deliverable: results/experiment_10151_v854_musr_rust_parity.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10146-musr-admission
    artifact_field: musr_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10147-musr-prospective-energy
    artifact_field: musr_static_predictions_ready_score
    op: ==
    value: 1
  prompt: 'CONTEXT:


    Exp10093 (RAGTruth Data2txt), Exp10120 (RAGTruth/Summary), Exp10121 (RAGTruth/QA), and Exp10139 (cais/mmlu 30-head, 5.68e-14,
    0 unsafe) proved PAIRED_METRIC_COLLAPSE-free zero-unsafe pure-Rust parity across all four prior C2 authorities. Exp10151
    closes pure-Rust parity for Carnot''s fifth C2 authority (TAUR-Lab/MuSR, 31 heads, 300 items).


    EXISTING CODE TO READ FIRST:


    - crates/carnot-core/src/bin/contrastive_energy_10139.rs (READ-ONLY)

    - python/carnot/reporting/mmlu_rust_parity_10139.py (READ-ONLY)

    - scripts/experiments/experiment_10139_v853_mmlu_rust_parity.py (READ-ONLY)

    - tests/python/test_mmlu_rust_parity_10139.py (READ-ONLY)


    TASK:


    Create crates/carnot-core/src/bin/contrastive_energy_10151.rs (zero unsafe blocks, panic-free Kani-disciplined finite-float
    checks, ULP-tie-safe sorting) plus Python harness musr_rust_parity_10151.py, experiment_10151_v854_musr_rust_parity.py,
    and test_musr_rust_parity_10151.py. Verify <=1e-12 max abs parity diff across all 31 heads and 300 TAUR-Lab/MuSR items
    (including SHIFT-JEV, GeoCA, TECP, and CPR decision thresholds, decision_agreement_rate=1.0, label_access_count=0, evaluator_vault_unopened=true).
    Forbid substrings score, rate, mean, and delta in per-row parity diff keys so PAIRED_METRIC_COLLAPSE never triggers, and
    unit-test synthetic equal-ULP and mixed 1e-14/0.0 rows against both adversarial_verify.py --json and verdict_row_consistency_lint.py
    --strict. Run cargo fmt --check, cargo clippy -D warnings, cargo test, and cargo build --release strictly for the owned
    binary.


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
    random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s (initialized at runner entry), task_timestamps,
    task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.854", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, unified verifier_check across all four severity branches (clean -1, info-only 0 with
    flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn 1, crit 2), scripts/verdict_row_consistency_lint.py
    --strict exit 0 on the final schema, direct imports from defining modules (strict mypy --strict clean), primary JSON <10
    MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10151] phase=...", flush=True)`) at every phase boundary, before and after
    cargo build/test/clippy and pytest calls, and between <=200-line file chunks.

    2. Write openspec/capabilities/v854-musr-rust-parity-10151/spec.md (REQ-V854-MUSR-RUST-1..5, SCENARIO-V854-MUSR-RUST-1..5).

    3. Implement crates/carnot-core/src/bin/contrastive_energy_10151.rs (0 unsafe blocks) and verify cargo fmt/clippy/test/release.

    4. Implement musr_rust_parity_10151.py, experiment_10151_v854_musr_rust_parity.py, and test_musr_rust_parity_10151.py
    (100.0% owned coverage, mixed 1e-14/0.0 strict row_lint tests).

    5. Run full 300-item 31-head Python-vs-Rust parity (<=1e-12, 1.0 agreement), owned checks, cold replay, bounded health_run
    (<=120s), and publish results/experiment_10151_v854_musr_rust_parity.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10151), task_id ("exp10151-musr-rust-parity"), milestone ("2026.12.854"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10151), reproducibility_checksum, inference_substrate ("independent_python_and_safe_rust_float64_cpu_replay"),
    inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model, generated_tokens (0), label_access_count
    (0), evaluator_vault_unopened (true), verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, health_run, musr_rust_parity_ready_score, item_count (300), head_count (31), unsafe_block_count (0),
    max_abs_parity_diff_overall, parity_summary, decision_agreement_rate (1.0), python_batch_s, native_process_s, kani_discipline_summary,
    rust_binary_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10151_v854_musr_rust_parity.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
  prior_failures:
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
- id: exp10152-twenty-one-benchmark-regime-synthesis
  title: 'Exp10152: Execute SHA256-authenticated, read-only Landmark 21-Benchmark Zero-Singleton Cross-Domain, Cross-Runtime
    (Exact C0 k=13 vs C3 k=3 vs Zero-Shift C2 k=5 across 3 Independent Families: RAGTruth, cais/mmlu, TAUR-Lab/MuSR), 3-Family
    Native C2 Cost (Exp10106 + Exp10138 + Exp10150), 5-Binary C2 Rust Parity (Exp10093/10120/10121/10139/10151), CGM (k=10),
    & combined_rich (k=19) Synthesis (V828-V854, N=5,510, label_access_count=0)'
  phase: 4
  track: synthesis
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 10
  per_unit_rows: true
  milestone: 2026.12.854
  deliverable: results/experiment_10152_v854_twenty_one_benchmark_regime_synthesis.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10143-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v851_c2_complete_cost_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v853_mmlu_c2_complete_cost_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v850_ragtruth_data2txt_rust_parity_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v852_ragtruth_summary_rust_parity_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v852_ragtruth_qa_rust_parity_retained_score
    op: ==
    value: 1
  - upstream: exp10143-contract
    artifact_field: v853_mmlu_rust_parity_retained_score
    op: ==
    value: 1
  - upstream: exp10149-musr-decision-audit
    artifact_field: musr_audit_complete_score
    op: ==
    value: 1
  - upstream: exp10150-musr-c2-complete-cost
    artifact_field: musr_c2_complete_cost_ready_score
    op: ==
    value: 1
  - upstream: exp10151-musr-rust-parity
    artifact_field: musr_rust_parity_ready_score
    op: ==
    value: 1
  prompt: 'CONTEXT:


    V853 Exp10140 synthesized 20 sealed benchmarks (N=5,420, C0 k=13 / C3 k=3 / C2 k=4 across 2 families) showing combined_rich
    (+1.02pp AUROC / +0.0052 Brier, k=18) and CGM (+4.13pp AUROC / +0.0067 Brier, k=9) positive with CI95 excluding zero while
    standalone stayed -0.98pp null. Adding Exp10149 TAUR-Lab/MuSR TEST90 (N=90), Exp10150 3rd-family long-context C2 cost,
    and Exp10151 31-head Rust parity completes a 21-benchmark synthesis (N=5,510) spanning 3 independent Zero-Shift C2 dataset
    families (RAGTruth, cais/mmlu, TAUR-Lab/MuSR).


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/twenty_benchmark_regime_synthesis_10140.py (READ-ONLY)

    - scripts/experiments/experiment_10140_v853_twenty_benchmark_regime_synthesis.py (READ-ONLY)

    - tests/python/test_twenty_benchmark_regime_synthesis_10140.py (READ-ONLY)

    - results/experiment_10140_v853_twenty_benchmark_regime_synthesis.json (READ-ONLY)


    TASK:


    Execute a strictly read-only, SHA256-authenticated 21-benchmark synthesis (V828-V854, N=5,510 sealed TEST items, label_access_count=0,
    evaluator_vault_opened=false, aggregation_only=true). Compute DerSimonian-Laird random-effects meta-analyses for standalone
    energy (k=21), combined_rich incremental fusion (k=19), symmetric CGM (k=10), Mycelium regime stratification (zero singletons;
    step/expert reasoning k=6 with MuSR), exact runtime strata (C0 k=13 / C3 k=3 / C2 k=5 across 3 families, runtime_count_discrepancy=null),
    severity (k=3), span/rank-gap (k=7), 21x21 transfer matrix, 3-family native C2 cost synthesis (Exp10106 Data2txt + Exp10138
    MMLU + Exp10150 MuSR), 5-binary C2 Rust parity synthesis (Exp10093/10120/10121/10139/10151, 0 unsafe total), and leave-one-out
    sensitivity. Preserve all honest nulls, dependent-cohort caveats, and claim limits. Keep primary JSON strictly <10 MB
    via SHA256 evidence sidecar.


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
    random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s (initialized at runner entry), task_timestamps,
    task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.854", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, unified verifier_check across all four severity branches (clean -1, info-only 0 with
    flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn 1, crit 2), scripts/verdict_row_consistency_lint.py
    --strict exit 0 on the final schema, direct imports from defining modules (strict mypy --strict clean), primary JSON <10
    MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10152] phase=...", flush=True)`) at every phase boundary, before and after
    every subprocess, inside loops at <=60s intervals, and between <=200-line file chunks.

    2. Write openspec/capabilities/v854-twenty-one-benchmark-synthesis-10152/spec.md (REQ-V854-SYNTH-1..5, SCENARIO-V854-SYNTH-1..5).

    3. Implement twenty_one_benchmark_regime_synthesis_10152.py, experiment_10152_v854_twenty_one_benchmark_regime_synthesis.py,
    and test_twenty_one_benchmark_regime_synthesis_10152.py (100.0% owned coverage, zero vault access, exact runtime counts).

    4. Authenticate all 21 sealed audits, 3 native C2 costs, and 5 C2 Rust parities; write evidence sidecar and primary JSON
    (<10 MB).

    5. Run owned gating checks, cold replay, bounded health_run (<=120s), and publish results/experiment_10152_v854_twenty_one_benchmark_regime_synthesis.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10152), task_id ("exp10152-twenty-one-benchmark-regime-synthesis"), milestone ("2026.12.854"), gate_policy
    ("current_milestone_only_v1"), honest_verdict, verdict_class ("null"), random_seed (10152), reproducibility_checksum,
    inference_substrate ("no_model_load_v854_sealed_aggregate_synthesis"), inference_substrate_class ("no_model_load"), MODEL_SPECS
    ([]), target_model, generated_tokens (0), label_access_count (0), evaluator_vault_opened (false), aggregation_only (true),
    verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference, runner_identity, health_run, twenty_one_benchmark_synthesis_ready_score,
    benchmark_count (21), total_sealed_test_items (5510), c2_dataset_family_count (3), c2_dataset_families, singleton_mycelium_strata_count
    (0), singleton_runtime_strata_count (0), runtime_stratum_counts, runtime_count_discrepancy (null), standalone_meta_summary,
    combined_rich_meta_summary, cgm_meta_summary, mycelium_regime_stratification, severity_meta_summary, span_localization_meta_summary,
    twenty_one_by_twenty_one_transfer_reference, native_c2_cost_comparison_summary, rust_parity_integration_summary, external_hw_rust_map,
    rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10152_v854_twenty_one_benchmark_regime_synthesis.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
  prior_failures:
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
- id: exp10153-summ-long-cohort-authority
  title: 'Exp10153: Pre-seal 600 strictly unexposed length-matched unique-document HaluEval/summarization-Long items (513..1024
    tokens, 100.0% >512 tokens, |tok(right)-tok(hallu)| <= 8, paired_ans_len_auroc ~ 0.506, 0 overlap vs all 57 V823-V853
    retained rosters incl. MuSR, TRAIN240/CAL180/TEST180, 2 equal 300-item Zero-Shift C2 shards, evaluator_vault_unopened=true
    ready for V855 long-context replication of Carnot''s +13.62pp V835 win)'
  phase: 4
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 10
  per_unit_rows: true
  milestone: 2026.12.854
  deliverable: results/experiment_10153_v854_summ_long_cohort_authority.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10143-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  prompt: 'CONTEXT:


    V835 Exp9896 (HaluEval/summarization <=512 tokens, C0) delivered Carnot''s strongest oracle-distinct north-star win (+13.62pp
    AUROC, +0.0582 Brier, combined_rich 0.9224), while RAGTruth/Summary (C2, >512 tokens) was an honest null. Direct on-disk
    verification of cached HaluEval/summarization (data-00000-of-00001.parquet, sha256:cd76d30208ac70446426a7f124c00c62c5e257077e46455f3e928cf888ae48cf)
    with frozen unsloth/Qwen3.8-27B-GGUF (vocab_only=True, add_bos=False) and exact 12-word shingle scanning across all 57
    V823-V853 retained rosters (2,968,154 shingles including Exp10141 MuSR) confirmed 797 strictly unexposed unique documents
    with 513 <= min(lr, lh) and max(lr, lh) <= 1022 and |tok(right)-tok(hallu)| <= 8 (paired_ans_len_auroc=0.5058, 0 overlap).


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/musr_cohort_authority_10141.py (READ-ONLY)

    - python/carnot/reporting/summ_cohort_authority_9888.py (READ-ONLY)

    - scripts/experiments/experiment_10141_v853_musr_cohort_authority.py (READ-ONLY)

    - tests/python/test_musr_cohort_authority_10141.py (READ-ONLY)


    TASK:


    Pre-seal Carnot''s 22nd unexposed authority (HaluEval/summarization-Long) strictly unopened (evaluator_vault_unopened=true,
    forward_passes=0, generated_tokens=0, scientific_efficacy_measured=false) ready for V855 Zero-Shift C2 execution. Authenticate
    cached data-00000-of-00001.parquet (sha256:cd76d30208ac70446426a7f124c00c62c5e257077e46455f3e928cf888ae48cf) and frozen
    Qwen3.8-27B GGUF (vocab_only=True). Deduplicate by normalized document, scan exact 12-word shingles against all 57 V823-V853
    retained public rosters (prior_authorities = (*MUSR_PRIOR, 10141), excluding any overlap), require 512 < min(lr, lh),
    max(lr, lh) <= 1024, and |tok(right_summary) - tok(hallucinated_summary)| <= 8 (using exact V835 templates Document/Summary),
    and use Range-Checked Eligibility (admitting cleanly when eligible_count >= 600, NEVER brittle exact equality). Deterministically
    select 600 unique documents with seed=10153, assign exactly one balanced class per unique document (300 faith / 300 hallu)
    across TRAIN240 (120/120), CAL180 (90/90), and TEST180 (90/90), partition into 2 equal Zero-Shift C2 shards (a=[0,300],
    b=[300,600]), seal public roster and roles BEFORE writing the private evaluator vault, and verify outside-checkout cold
    replay without vault reads.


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
    random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s (initialized at runner entry), task_timestamps,
    task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.854", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, unified verifier_check across all four severity branches (clean -1, info-only 0 with
    flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn 1, crit 2), scripts/verdict_row_consistency_lint.py
    --strict exit 0 on the final schema, direct imports from defining modules (strict mypy --strict clean), primary JSON <10
    MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10153] phase=...", flush=True)`) at every phase boundary, before and after
    tokenizer load/57-roster scan/subprocess calls, inside loops at <=60s intervals, and between <=200-line file chunks.

    2. Write openspec/capabilities/v854-summ-long-cohort-authority-10153/spec.md (REQ-V854-SUMMLONG-1..5, SCENARIO-V854-SUMMLONG-1..5).

    3. Implement summ_long_cohort_authority_10153.py, experiment_10153_v854_summ_long_cohort_authority.py, and test_summ_long_cohort_authority_10153.py
    (100.0% owned coverage, range-checked eligibility, 57-roster scan).

    4. Run authority sealing (0 overlap vs 57 rosters, 100.0% >512 tokens, answer_len_auroc ~ 0.50, 2x300 shards, vault unopened).

    5. Run owned gating checks, outside-checkout cold replay, bounded health_run (<=120s), and publish results/experiment_10153_v854_summ_long_cohort_authority.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10153), task_id ("exp10153-summ-long-cohort-authority"), milestone ("2026.12.854"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10153), reproducibility_checksum, inference_substrate ("authenticated_gguf_vocabulary_only"),
    inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model, verifier_is_oracle (false), forward_passes
    (0), generated_tokens (0), phase_timings_s, task_timestamps, task_clock_reference, runner_identity, health_run, summ_long_cohort_authority_ready_score,
    total_item_count (600), unique_document_count (600), gt512_fraction (1.0), role_class_counts, answer_len_auroc, prompt_len_auroc,
    prior_rosters_checked (57), prior_exposure_overlap_count (0), shard_boundaries, public_roster_reference, shard_roster_reference,
    role_seal_reference, evaluator_vault_reference, evaluator_vault_unopened (true), pretraining_exposure_status ("unknown"),
    rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10153_v854_summ_long_cohort_authority.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
  prior_failures:
  - experiment_id: exp10048-ai2science-cohort-authority
    verdict: 'blocked: source bytes differ from the approved digest'
    addressed_by: In V847, Exp10048 (sha256:d116f027f53e695eaa3dadb67e07f0a863b0e5faf1b44bbca0cea26007cd80a7) passed test
      and validation digests and blocked solely because the V847 prompt hand-transcribed 55c6 instead of 916c in train-00000-of-00001.parquet.
      Exp10062 injects all three digests programmatically from disk (train sha256:e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb).
    retire_if_same_verdict: true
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
  - experiment_id: exp2823
    verdict: flagged_adversarial_fabricated_95us
    addressed_by: In 2026.05.267, exp2823 was fabricated under gemini-cli in 95 microseconds with no real model or dataset
      run; ops/exclusion_manifest.yaml explicitly marked it 'Honest re-run under codex/claude pending'. Exp10020 runs deterministically
      under Claude/Python on authenticated cached truthful_qa/generation/validation-00000-of-00001.parquet (sha256:dfb1004b8ab83b22e8e476c76d5ac6074ff35c43946a724e810de3d83c3e21a5)
      with frozen Qwen3.8-27B vocab_only tokenization, outside-checkout cold replay, 100.0 percent owned statement coverage,
      and unified adversarial_verify.
    retire_if_same_verdict: true
- id: exp10154-capstone
  title: 'Exp10154: Unconditionally reconcile all 12 V854 outcomes (Exp10143-Exp10154), recompute stable G1-G4 publication
    gate, preserve V789-V853 lineage read-only (historical_lineage_count=65), integrate Exp10144 Victris v55, Exp10149 TAUR-Lab/MuSR
    TEST90 audit, Exp10150 3rd-family native MuSR C2 cost, Exp10151 31-head MuSR Rust parity, Exp10152 21-benchmark 3-family-C2
    synthesis (N=5,510), and Exp10153 pre-sealed HaluEval/summarization-Long authority, assert exact milestone/task_id/seed
    identity, enforce <10 MB primary JSON, and freeze honest V855 continuation boundaries'
  phase: 4
  track: capstone
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 10
  per_unit_rows: true
  milestone: 2026.12.854
  deliverable: results/experiment_10154_v854_capstone.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prompt: 'CONTEXT:


    V853 Exp10142 passed capstone cleanly (sha256:518b86fd569447a552e8294801b8c4e4d1d05f7a7d7a309e8f15de792055b00f, reconciliation_ready_score=1,
    G1-G4 all true, unmet_gates=[], historical_lineage_count=64, identity_issues=[]). Exp10154 unconditionally reconciles
    all 12 V854 outcomes (Exp10143-Exp10154) regardless of upstream pass/null/block.


    EXISTING CODE TO READ FIRST:


    - python/carnot/reporting/v853_capstone.py (READ-ONLY)

    - python/carnot/reporting/v853_capstone_evidence.py (READ-ONLY)

    - scripts/experiments/experiment_10142_v853_capstone.py (READ-ONLY)

    - tests/python/test_v853_capstone_10142.py (READ-ONLY)

    - openspec/change-proposals/v853-capstone-inputs.json (READ-ONLY)


    TASK:


    Implement V854 unconditional 12-outcome capstone reconciliation in new V854-owned files only (openspec/capabilities/v854-capstone-10154/spec.md,
    v854-capstone-inputs.json, v854_capstone_evidence.py, v854_capstone.py, experiment_10154_v854_capstone.py, test_v854_capstone_10154.py).
    Authenticate all 12 V854 artifacts and their exact producer identity fields (milestone=="2026.12.854", task_id, experiment_id,
    random_seed), preserve V789-V853 lineage read-only (historical_lineage_count=65), recompute stable G1-G4 via scripts/publication_gate.py
    --json, integrate Exp10144 Victris v55, Exp10149 MuSR TEST90 audit, Exp10150 3rd-family MuSR C2 cost, Exp10151 31-head
    MuSR Rust parity, Exp10152 21-benchmark synthesis (N=5,510), and Exp10153 pre-sealed HaluEval/summarization-Long authority,
    and freeze honest V855 continuation boundaries. Emit verdict_class="blocked" (never partial) if external upstreams blocked;
    emit verdict_class="positive" when all 12 outcomes authenticate cleanly.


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
    random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s (initialized at runner entry), task_timestamps,
    task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:


    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference, benchmark, pytest, cold replay, cargo build, subprocess), and inside long loops at <=60s
    heartbeat intervals so no silence gap approaches 600s.


    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes so no single
    tool call stalls.


    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via SHA256-hashed sidecars.


    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).


    - Owned unit tests MUST explicitly assert: milestone == "2026.12.854", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, unified verifier_check across all four severity branches (clean -1, info-only 0 with
    flag_count>=1 and exit_code==1 MUST PASS without any flag_count==0 override, warn 1, crit 2), scripts/verdict_row_consistency_lint.py
    --strict exit 0 on the final schema, direct imports from defining modules (strict mypy --strict clean), primary JSON <10
    MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print("[exp10154] phase=...", flush=True)`) at every phase boundary, before and after
    every subprocess, inside loops at <=60s intervals, and between <=200-line file chunks.

    2. Write spec.md (REQ-V854-CAPSTONE-1..6, SCENARIO-V854-CAPSTONE-1..6) and v854-capstone-inputs.json pinning V853 Exp10142.

    3. Implement v854_capstone_evidence.py, v854_capstone.py, experiment_10154_v854_capstone.py, and test_v854_capstone_10154.py
    (100.0% owned coverage, direct imports, all 4 verifier_check branches, strict row_lint).

    4. Run scripts/publication_gate.py --json, authenticate all 12 V854 outcomes, verify identity_issues=[], and write <10
    MB JSON.

    5. Run owned gating checks, cold replay, bounded health_run (<=180s), and publish results/experiment_10154_v854_capstone.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10154), task_id ("exp10154-capstone"), milestone ("2026.12.854"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10154), reproducibility_checksum, inference_substrate ("no_model_load_v854_capstone"),
    inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model, generated_tokens (0), verifier_is_oracle
    (false), phase_timings_s, task_timestamps, task_clock_reference, runner_identity, health_run, reconciliation_ready_score,
    g1, g2, g3, g4, paper_ready, unmet_gates, historical_lineage_count (65), identity_issues, victris_summary, musr_science_summary,
    musr_c2_cost_summary, musr_rust_parity_summary, twenty_one_benchmark_synthesis_summary, summ_long_authority_summary, continuation_decisions,
    outcome_rows, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10154_v854_capstone.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
  prior_failures:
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
