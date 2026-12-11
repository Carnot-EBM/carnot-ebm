# Carnot Research Roadmap v849: V848 Retained Dual Runtimes (Exp9774 L_pad=512 C0 & Exp9981 L_pad=1024 C3) & 16-Source Transfer Heads (Exp10069 ARC-Challenge through Exp9799 General), First Zero-Shift Unified Chunked-1024 GPU1 Runtime Qualification (C2: L_pad=1024 n_batch=512 + C2 vs C3 CPU fp32 Reference Audit [Detent 2611.10611 / TBIK 2511.17826]), Clean ULP-Tie-Safe Closure of V848 Exp10072 ARC-Challenge 26-Head Pure-Rust Parity (Kani 2607.01504), Third-Provenance-Family Long-Form Span & Severity Authority (RAGTruth Data2txt, 600 Balanced Items, 99.8% >512 Tokens, 0 Overlap, Evident vs Subtle Severity [2612.11636]), 3-Shard Zero-Shift C2 Logits & 600-Item Admission, Sealed TEST180 Audit with Severity-CTRC (2612.11636/2502.20285) + CFC-PAC (2603.27403) + CAELUM (2611.10738) + SCRC-I + BB-CRC + BCEA + Betting e-CRC + SLICE + 3-Way Span-FDR (e-BH/Smoothed-CT/CiteGuard) + combined_rich Fusion, Cross-Runtime Shifted Self-Learning (HaluEval/summ C0 vs Wikipedia C3 -> RAGTruth Data2txt C2), 17-Benchmark Cross-Runtime & Severity Synthesis (V828-V849, N=4,760), and Victris v50 (Detent / Severity / CFC-PAC / CAELUM)

**Milestone:** 2026.12.849
**Created:** 2026-12-11 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.12.848 (`experiments_completed=14` in `results/operational_retro_2026_12_848.json`, `sha256:2d621424a6be85a9da5fbb1d33347caa07138a7cd179e7e4d92e2b36359755d0`, `134.8 min` total). Thirteen of fourteen tasks passed cleanly under `gate_policy = current_milestone_only_v1`: `Exp10061` contract (`sha256:981156f9a7ce2cfbe6d44e99138d75393331da567a544c1d8da59fc0df816f1a`), `Exp10062` `ARC-Challenge` cohort authority (`sha256:f04d7fe78f6c3868627f4a03781d383be7036a14b9aa014e5301c33f1ab42510`), `Exp10063` Victris `v49_exp10063` (`sha256:c3bdb2cb84eebd394afad16324aa90b8b0da6ef99ced87fc9f60ce637f66d77c`, `max_tick_ms=1.1611`, offline `null`), `Exp10064` 4-cell 2x2 causal factorial (`sha256:619fa995f9dc2c953a38c9cc68e531f7f51be5193b78ff3c48bbb5a35ca7417f`, proving `C0==C1==C2` to `0.0` vs `C3` `+15.8917` logit shift), `Exp10065` native `L_pad=1024` Code-Agent cost (`sha256:3a5580c2a50def6b8d6564cb1f425351c597101eca60b937da2f4a32e6ef7184`, `0.0` drift, `100%` parity, `2.087x` Amdahl ceiling), `Exp10066`–`Exp10068` shards & 900-item admission (`sha256:8575ff6facb7a29624adf5741b951aa84c9b0e4296bb347fb26124f95a52bdbe`), `Exp10069` 26-head seal (`sha256:2a1fefb839291ac0407fc0f1aa5b19919fe569c1e5c9483cdd784f96788c7c24`), `Exp10070` shifted self-learning (`sha256:cafe30ca3c9080fcf5f721a16dfdf8f864338079300f5163ef07a016772258d`), `Exp10071` official `ARC-Challenge` `TEST300` audit (`sha256:b7cad23677e633f83d871c4bed50f9cf1069dc9f36cbbbdbcee0a1029b998386`, honest `null`, `CGM` `+6.80pp` AUROC win), `Exp10073` 16-benchmark synthesis (`sha256:bae276b244a01ef24d8f9ab3504f58f5a2c053b7114ffeb92d6b57d2b778c82b`, `N=4,580`, zero singleton *Mycelium* strata, `combined_rich` `+1.32pp` AUROC / `+0.0068` Brier, `CGM` `+6.39pp` AUROC), and `Exp10074` capstone (`sha256:3b9fd71e713dfd1acf6ddb36edd3daba41d707007358def52fdacbb3a0a02c88`, `G1–G4` all `true`, `unmet_gates=[]`, `historical_lineage_count=59`, `identity_issues=[]`). Sole V848 failure: `Exp10072` (`sha256:459c860394d4161476cfb1bb5a6d1aca832274ef475808d86903ef38325e663b`) passed 100% of its `Kani`-disciplined 26-head pure-Rust parity work (`<=5.68e-14`, `0` unsafe, `100.0%` coverage) and flagged `CRITICAL: TAUTOLOGY` solely because two top-level float64 ULP fields tied at `1.3322676295501878e-15`.
**Execution contract:** Exactly **14 tasks, Exp10075 through Exp10088**, in the order below, across **four phases**. The full embedded YAML contract below equals `research-roadmap-next.yaml` byte for byte, including prompts, gates, and model metadata.

The [V848 preserved queue](research-roadmap-v848-queue-preserved-20261211.yaml) (`sha256:cc11ed4148897a920f9797652fa5ba62dac9d7723ddd82d8abb2c18c69ecddd5`) and [V848 preserved design](research-roadmap-v848-preserved-20261211.md) (`sha256:c9444ace5df00f3224439b45988cb1ae6837280d36fa401afa3b287696eca96b`) are saved byte for byte alongside `openspec/change-proposals/v848-contract-inputs.json` (`sha256:8f0b5c3f2bdfadeacf9d43bd3f1bb488d088ccf31ca9fc4c6ed3cee8b3b72256`), `openspec/change-proposals/v848-capstone-inputs.json` (`sha256:adebd4006395f8aeda58f087922dad5390ac6987028101181ceb330f419acd03`), `results/operational_retro_2026_12_848.json` (`sha256:2d621424a6be85a9da5fbb1d33347caa07138a7cd179e7e4d92e2b36359755d0`), and all V848 artifacts (`Exp10061`–`Exp10074`). The active queue (`research-roadmap.yaml`), conductor (`scripts/research_conductor.py`), completion archive, and exclusion manifest stay unchanged.

## What V848 proved and why V849 advances the north star

| Experiment / Milestone | Observed outcome | What it does not establish |
|---|---|---|
| V848 4-Cell 2x2 Causal Factorial (`Exp10064`) | **ZERO-SHIFT CHUNKED-1024 PROVEN ON SHORT ITEMS:** Across 100 matched `TruthfulQA` items (`0.0` drift vs `Exp10029`), `C0=(512,512) == C1=(512,1024) == C2=(1024,512)` to exact `0.0` logit/energy/prob diff, while ONLY `C3=(1024,1024)` shifted `+15.8917` logits and `0.2176` conformal score. | `C2` was tested only on short (`<=71`-token) items and never compared head-to-head against `C3` on CPU fp32 ground truth for real `>512`-token sequences. V849 `Exp10078` qualifies `C2` on `>512`-token sequences and runs the `C2` vs `C3` CPU fp32 ground-truth audit. |
| V848 `ARC-Challenge` 100%-Official-3-Split Audit & 16-Benchmark Synthesis (`Exp10062`, `Exp10066`–`Exp10071`, `Exp10073`) | **ZERO SINGLETON STRATA & META-EFFECTS CONFIRMED (`N=4,580`):** Closed final *Mycelium* singleton (`Expert/Science MCQA k=1 -> 2`). Confirmed `combined_rich` incremental energy fusion (`+1.32pp` AUROC / `+0.0068` Brier, `k=14`) and symmetric `CGM` (`+6.39pp` AUROC / `+0.0081` Brier, `k=5`, 5/5 wins including `+6.80pp` on `ARC-Challenge`), while standalone energy stayed honest `-0.81pp` null. | All grounded long-form and span corpora still come from only two families (`HaluEval`, `lettucedetect`), all `L_pad=1024` runs used the shifted `C3` kernel, and binary labels did not weight hallucination severity (`arXiv:2612.11636`). V849 `Exp10076`/`Exp10080`–`Exp10087` open a third independent provenance family (`RAGTruth Data2txt`, 600 items, `99.8%` >512 tokens, human spans + `Evident` vs `Subtle` severity) under Zero-Shift `C2`. |
| V848 `Exp10072` Pure-Rust Parity (Sole Failure) & Operational Catches (`Exp10065`, `Exp10071`) | `Exp10072` proved `<=5.68e-14` parity across 900 items and 26 heads with `0` unsafe blocks and disqualified solely on a top-level float64 ULP tie (`1.3322676295501878e-15`). `Exp10065` passed native cost (`0.0` drift, `2.087x` Amdahl) with a stale nested telemetry milestone string; `Exp10071` wrote a `47.4 MB` primary JSON. | `ARC-Challenge` 26-head pure-Rust parity remained unqualified in `Exp10074`. V849 `Exp10079` closes `Exp10072` cleanly via nested `parity_summary`, a single top-level scalar, and a synthetic equal-ULP `adversarial_verify` unit test; V849 enforces `<10 MB` primary JSONs and exact milestone identity on every `gpu_telemetry` row. |

## Three biggest gaps between current state and PRD

1. **FR-12 / Systems Causal Rigor (Qualify Carnot's First Zero-Shift Unified Chunked-1024 Runtime `C2` & Pin `C2` vs `C3` Against CPU fp32 Ground Truth):** `Exp10078` qualifies `C2 = (L_pad=1024, n_batch=512, n_ubatch=512, n_ctx=2048)` (`Detent` `arXiv:2611.10611` + `Exp10064`) on real `>512`-token sequences (`0/200` canary glitches, `0.0` 3-process/dual-pass parity, `0.0` cross-runtime parity vs `Exp9774` `C0`, AND head-to-head `C2` vs `C3` against CPU fp32 reference on `>512`-token sequences).
2. **FR-12 / North Star (Third Independent Provenance Family `RAGTruth Data2txt` Long-Form Span & Severity Benchmark under Zero-Shift `C2`, Plus 17-Benchmark Synthesis `N=4,760`):** `Exp10076` and `Exp10080`–`Exp10086` seal and audit `600` unexposed balanced unique-source `RAGTruth Data2txt` items (`TRAIN240/CAL180/TEST180`, 3x200 shards, `99.8%` >512 tokens, `0` overlap vs all 31 V823–V848 rosters) with human character spans and `Evident` vs `Subtle` severity annotations (`arXiv:2612.11636`), `CFC-PAC` (`2603.27403`), `CAELUM` (`2611.10738`), Severity-`CTRC`, `SCRC-I`, `BB-CRC`, `BCEA`, Betting `e-CRC`, `SLICE`, `FST-CP`, and 3-way Span-FDR (`e-BH`/`Smoothed-CT`/`CiteGuard`). `Exp10087` synthesizes all **17 benchmarks (`N=4,760`)** across `C0`/`C3`/`C2` runtimes and independent provenance families.
3. **FR-05 / FR-08 / FR-11 (Mechanical Closure of `Exp10072` ULP-Tie `TAUTOLOGY` + Cross-Runtime Continuous Self-Learning + Victris `v50_exp10077`):** `Exp10079` cleanly closes `ARC-Challenge` 26-head `Kani`-disciplined zero-unsafe pure-Rust parity (`0` unsafe, nested `parity_summary`, synthetic ULP-tie unit test). `Exp10077` advances Victris to generation 50 (`v50_exp10077`: `Detent`, Severity-Weighted Risk, `CFC-PAC`, `CAELUM`). `Exp10085` runs cross-runtime FR-11 shifted continuous self-learning (`HaluEval/summ C0` vs `Wikipedia C3 -> RAGTruth Data2txt C2 STREAM240`, `KAN-CL`, E2E-020 exit-73 recovery).

The November 7 north star stays the oracle-distinct verifier. ARC-AGI-3 stays opportunistic and is not scheduled in V849. Generator weights stay frozen.

## Research recorded before experiment design

The V849 scan in [research-references.md](../../research-references.md) checks all eight primary arXiv topics and all six secondary channels on 2026-12-11 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| *Detent: Batch-Invariant LLM Serving and RL Rollouts at Near-Stock Speed* ([`arXiv:2611.10611`](https://arxiv.org/abs/2611.10611), Nov 2026) + `TBIK` (`2511.17826`) + `BlockLock` (`2611.06977`) | Explains `Exp10064`'s `C2==C0` discovery; anchors `Exp10078` Zero-Shift Unified Chunked-1024 (`C2`) qualification + `C2` vs `C3` CPU fp32 reference audit, `Exp10077` (`v50_exp10077`) kernel-pin guard, and `Exp10087` cross-runtime synthesis | `label_access_count=0`, `generated_tokens=0`, frozen weights; establishes numerical invariance without claiming target coverage guarantee |
| *Many Benign Errors are Better than A Few Severe Ones: Evaluating Hallucination Severity* ([`arXiv:2612.11636`](https://arxiv.org/abs/2612.11636), Ramprasad et al., Dec 7, 2026) + `CTRC` (`2502.20285`) | Operationalized on `RAGTruth Data2txt`'s human `Evident` vs `Subtle` span severity tags via Severity-Weighted `CTRC` CVaR and severity-stratified audit (`Exp10076`, `Exp10084`, `Exp10086`, `Exp10087`); active controller in `Exp10077` and non-interfering shadow in `Exp10085` | Calibrated strictly on `Pure-CAL180`; zero `TEST180` threshold tuning; `0.0` shadow interference diff in `Exp10085` |
| *Conditional Factuality Controlled LLMs with Generalization Certificates (`CFC`/`CFC-PAC`)* ([`arXiv:2603.27403`](https://arxiv.org/abs/2603.27403)) & *Matchability-Aware Conformal Prediction (`CAELUM`)* ([`arXiv:2611.10738`](https://arxiv.org/abs/2611.10738)) | Feature-conditional conformal thresholds (`CFC-PAC`) and matchability/epistemic-aleatoric score decomposition (`CAELUM`) evaluated alongside `SCRC-I`/`BB-CRC`/`BCEA`/`e-CRC`/`SLICE`/`FST-CP` (`Exp10083`–`Exp10087`) and active in `Exp10077` | Frozen dual-pass teacher-forced logits only (`generated_tokens=0`); offline `null` in `Exp10077` if `arena-sim` wheel is absent |
| *Kani: A Model Checker for Rust* ([`arXiv:2607.01504`](https://arxiv.org/abs/2607.01504)), `KANELÉ` (`2512.12850`), `2602.02056`, `KANHard`, `srigas/jaxKAN`, Extropic `Z1`/`THRML`, Logical Intelligence `Kona`/`Aleph` | Clean ULP-tie-safe `Kani`-disciplined zero-unsafe 26-head pure-Rust closure (`Exp10079`); external hardware/solver context in `Exp10078`/`Exp10087` | External leads only; zero local FPGA, ASIC, NPU, or TSU speedup claims; zero `unsafe` Rust |

## Architecture

```mermaid
flowchart TD
  O["Retained 18 passed scientific assets: Exp9774 C0 + Exp9981 C3 + all 16 transfer head authorities (Exp10069 ARC-Challenge through Exp9799 General) + 16 sealed audits + Exp10064 + Exp10065 + Exp10068 + Exp10070 + Exp10073 + Exp10063 + Exp10074"]
  P["Validation Gate Policy (current_milestone_only_v1) + Programmatic On-Disk SHA256 + Nested parity_summary/run_spec/shard_spec Anti-TAUTOLOGY + <10MB Primary JSON + Telemetry Milestone Guard"]
  C["Exp10075: V849 14-task contract, V780-V848 isolation, read-only historical_contract_inputs.py, retain 18 passed upstream assets + 16 sealed audits"]
  A["Exp10076: Seal 600 unexposed RAGTruth Data2txt items (99.8% >512 tok, 0 overlap vs 31 rosters, TRAIN240/CAL180/TEST180, 3x200 shards, human spans + Evident/Subtle severity vault)"]
  V["Exp10077: Victris v50 Detent Guard (2611.10611), Severity Risk (2612.11636), CFC-PAC (2603.27403), CAELUM (2611.10738), 50-Gen Conformal Elo"]
  R2["Exp10078: Qualify Carnot's First Zero-Shift Unified Chunked-1024 GPU1 Runtime (C2: L_pad=1024 n_batch=512) + C2 vs C3 CPU fp32 Ground-Truth Reference Audit"]
  RC["Exp10079: Clean ULP-Tie-Safe Closure of V848 Exp10072 ARC-Challenge 26-Head Pure-Rust Parity (nested parity_summary, Kani-disciplined, <=1e-12, 0 unsafe)"]
  SA["Exp10080: RAGTruth Data2txt Zero-Shift C2 Shard A (nested shard_spec 0:200, 402 GPU1 fwds, 20 .npy pairs, UTF-8 token traces)"]
  SB["Exp10081: RAGTruth Data2txt Zero-Shift C2 Shard B (nested shard_spec 200:400, 402 GPU1 fwds, 20 .npy pairs, UTF-8 token traces)"]
  SC["Exp10082: RAGTruth Data2txt Zero-Shift C2 Shard C (nested shard_spec 400:600, 402 GPU1 fwds, 20 .npy pairs, UTF-8 token traces)"]
  M["Exp10083: Admit all 600 RAGTruth Data2txt items + 60-pair float64 cold recompute (<=1e-12) + CGM/Semantic/Spilled/CAELUM/Yamada-Arase features (label_access_count=0)"]
  S["Exp10084: 27 prospective RAGTruth Data2txt item heads (10 in-domain + 17 zero-shot from 16 authorities) + 3 token/span heads + Severity-CTRC + CFC-PAC + CAELUM + SCRC-I/BB-CRC/BCEA/e-CRC/SLICE/FST-CP + 3-Way Span-FDR"]
  L["Exp10085: Cross-Runtime FR-11 Shifted Self-Learning (HaluEval/summ C0 vs Wikipedia C3 -> RAGTruth Data2txt C2 STREAM240, KAN-CL, shadows 0.0 diff, E2E-020 exit-73 recovery)"]
  E["Exp10086: One-Shot Sealed RAGTruth Data2txt TEST180 Audit (<10 MB compact, N=180, 10k bootstrap, seed=10076) + Severity Evident vs Subtle + 3-Way Span-FDR + 16-Source C0-vs-C3 Transfer"]
  X["Exp10087: Dedicated 17-Benchmark Cross-Domain, Cross-Runtime (C0 vs C3 vs Zero-Shift C2), Severity & Energy-Fusion Synthesis (V828-V849, N=4,760, zero singletons, 17x17 transfer)"]
  Z["Exp10088: Unconditional 14-Outcome V849 Capstone Reconciliation (milestone==2026.12.849, G1-G4, V789-V848 lineage count 60, V850 boundaries)"]
  P --> C
  O --> C
  C --> A
  C --> R2
  A --> R2
  C --> RC
  R2 --> SA
  R2 --> SB
  R2 --> SC
  A --> SA
  A --> SB
  A --> SC
  A --> M
  SA --> M
  SB --> M
  SC --> M
  M --> S --> E
  M --> L --> E
  C -. "static & 16-source transfer authorities" .-> S
  C -. "online & Summ C0 / Wiki C3 authorities" .-> L
  C --> X
  R2 --> X
  E --> X
  R2 --> Z
  RC --> Z
  E --> Z
  X --> Z
  V --> Z
  C --> Z
```

Labels stay strictly outside model inputs. `Exp10076` seals `RAGTruth Data2txt` `TRAIN240/CAL180/TEST180` roles before evaluator vault materialization; `Exp10078`–`Exp10085` keep all `TEST` vaults strictly unopened; `Exp10086` opens `TEST180` labels, spans, and severity tags once after authenticating `Exp10084` and `Exp10085` seals; and `Exp10087` reads only published sealed audit JSONs plus `Exp10029`/`Exp10064`/`Exp10065`/`Exp10078` with `label_access_count=0`. All four GPU tasks (`Exp10078`, `Exp10080`, `Exp10081`, `Exp10082`) run teacher-forced forward passes and generate zero tokens.

## Phase 1 — Read-Only V849 Contract, Third-Family `RAGTruth Data2txt` Cohort Authority, and Victris v50 (`Exp10075`–`Exp10077`)

`Exp10075` qualifies the 14-task V849 (`2026.12.849`) contract, isolates V780–V848 data-driven in `v849-contract-inputs.json` without modifying `historical_contract_inputs.py`, directly retains all 18 passed upstream scientific assets (`Exp9774` `C0`, `Exp9981` `C3`, plus all 16 passed transfer head authorities `Exp10069` `ARC-Challenge` through `Exp9799` `General`) plus all 16 prior sealed audits, `Exp10064`, `Exp10065`, `Exp10068`, `Exp10070`, `Exp10073`, `Exp10063`, and `Exp10074` while keeping V848 `Exp10072` strictly diagnostic-only.

`Exp10076` seals `600` strictly unexposed unique-source balanced `RAGTruth Data2txt` items (`<=1024` `Qwen3.8-27B` tokens, `~99.8%` >512 tokens, `0` 12-word shingle overlap vs all 31 V823–V848 rosters including `Exp9750` and `Exp10062`, Range-Checked All-Eligible-Official-Holdout Rule admitting all clean official `test` sources into `TEST180`, `TRAIN240/CAL180/TEST180`, 3 equal `200`-item shards, sealed `TEST180` span and `Evident` vs `Subtle` severity vault), opening Carnot's third independent grounded long-form provenance family.

`Exp10077` advances FR-11 continuous self-learning in Victris from `v49_exp10063` to milestone generation 50 (`v50_exp10077`) with `Detent` kernel-pin invariance guard (`2611.10611`), Severity-Weighted Risk controller (`2612.11636`), `CFC-PAC` feature-conditional thresholds (`2603.27403`), `CAELUM` matchability-aware abstention (`2611.10738`), and 50-generation Conformal Elo under the external 1000 ms reply budget only.

## Phase 2 — Zero-Shift Unified Chunked-1024 Runtime (`C2`), `Exp10072` Pure-Rust Closure, and 3-Shard `C2` `RAGTruth Data2txt` Logits & Admission (`Exp10078`–`Exp10083`)

`Exp10078` qualifies Carnot's first Zero-Shift Unified Chunked-1024 GPU1 runtime (`C2`: `L_pad=1024, n_batch=512, n_ubatch=512, n_ctx=2048`, `Detent` `2611.10611` + `Exp10064`), proving `0/200` long-sequence canary glitches, `0.0` 3-process/dual-pass parity, `0.0` cross-runtime parity vs `Exp9774` `C0`, and executing a causal head-to-head `C2` vs `C3` CPU fp32 ground-truth reference audit on real `>512`-token `RAGTruth Data2txt` `TRAIN240` items.

`Exp10079` cleanly closes V848's sole failure (`Exp10072` ULP-tie `TAUTOLOGY`) with `Kani`-disciplined (`2607.01504`), panic-free, zero-unsafe `crates/carnot-core/src/bin/contrastive_energy_10079.rs` (FR-05/FR-08/NFR-01/NFR-02), nesting all per-component diffs inside `parity_summary`, emitting one top-level scalar (`max_abs_parity_diff_overall`), and unit-testing synthetic equal-ULP (`1.3322676295501878e-15`) payloads against `scripts/adversarial_verify.py --json` (`flag_count==0`).

`Exp10080`, `Exp10081`, and `Exp10082` collect nested-`shard_spec` TAUTOLOGY-clean Zero-Shift `C2` GPU1 shards (`0:200`, `200:400`, `400:600`; `402` live forwards and `20` raw `.npy` pairs per shard + UTF-8 byte-offset token traces, `0.0` spot-check error, sidecar atomic resume `0.0` diff, `label_access_count=0`). `Exp10083` admits all `600` items, cold-recomputes all `60` raw `.npy` pairs in float64 (`<=1e-12`), derives all features including `CAELUM` matchability proxies with `label_access_count=0`, and publishes hashed static/online views.

## Phase 3 — `RAGTruth Data2txt` 27-Head Prospective Static & 16-Source Transfer + Severity/Span-FDR, Cross-Runtime Shifted Self-Learning (`C0` vs `C3 -> C2`), and Sealed `TEST180` Audit (`Exp10084`–`Exp10086`)

`Exp10084` fulfills the `Energy-Based Calibrated-Decision Training Floor` strictly on `TRAIN240/CAL180`, sealing 27 prospective item arms (10 in-domain + 17 unchanged zero-shot heads from all 16 retained authorities) plus 3 token/span heads with Severity-Weighted `CTRC` (`2612.11636`/`2502.20285`), `CFC-PAC` (`2603.27403`), `CAELUM` (`2611.10738`), `SCRC-I`, `BB-CRC`/`RBWA-CRC`, `BCEA` 3-way, Betting `e-CRC`, `SLICE`, `Pure-CAL180` `FST-CP`, and 3-way Span-FDR (`Betting e-BH` vs `Smoothed-CT` vs `CiteGuard`).

`Exp10085` runs TAUTOLOGY-clean cross-runtime delayed-block FR-11 shifted continuous self-learning (`V835 HaluEval/summ C0` vs `V844 lettucedetect-wikipedia C3 -> RAGTruth Data2txt Zero-Shift C2 STREAM240`, 8 blocks of 30) testing whether Zero-Shift `C2` eliminates `C0 -> 1024` transfer shift, with `KAN-CL`, non-interfering diagnostic shadows (`0.0` diff), and real E2E-020 exit-73 crash recovery (`0.0` diff).

`Exp10086` authenticates `Exp10084` and `Exp10085` seals before opening `Exp10076`'s `TEST180` vault once (`N=180`, 10,000 draws, `seed=10076`, strictly `<10 MB` primary JSON via hashed sidecars), auditing Third-Family `GAP-ORACLE-DISTINCT`, `combined_rich` fusion, symmetric `CGM`, `Evident` vs `Subtle` hallucination severity (`2612.11636`), `CFC-PAC`, `CAELUM`, `SCRC-I`/`CTRC`/`BB-CRC`/`BCEA`/`e-CRC`/`SLICE`/`FST-CP`, 3-way Span-FDR, 16-source `C0`-vs-`C3` transfer onto `C2`, and shifted self-learning.

## Phase 4 — Dedicated 17-Benchmark Cross-Runtime & Severity Synthesis (`N=4,760`) and Unconditional V849 Capstone (`Exp10087`–`Exp10088`)

`Exp10087` executes a dedicated, pure-CPU, read-only, SHA256-authenticated **17-benchmark cross-domain, cross-runtime (`C0` vs `C3` vs `Zero-Shift C2`), severity-aware & incremental energy-fusion synthesis (`V828`–`V849`, `N=4,760` sealed `TEST` items)** integrating `Exp10086` (`RAGTruth Data2txt`, third provenance family, `span k=5`, `CGM k=6`, `combined_rich k=15`) and `Exp10078` (`C2` vs `C3` CPU fp32 ground-truth audit), maintaining zero singleton *Mycelium* strata, leave-one-out sensitivity, and the 17x17 transfer matrix with `label_access_count=0`.

`Exp10088` unconditionally reconciles all 14 V849 outcomes (`Exp10075`–`Exp10088`), recomputes stable G1–G4 via `scripts/publication_gate.py --json`, preserves V789–V848 lineage read-only (`historical_lineage_count=60`), integrates `Exp10077`, `Exp10078`, `Exp10079`, `Exp10086`, and `Exp10087`, asserts `milestone == "2026.12.849"`, exact `task_id`, and integer `random_seed` on every row, enforces `<10 MB` primary JSON via hashed sidecars, and freezes honest continuation boundaries for V850 (`RAGTruth Data2txt` native Zero-Shift `C2` complete-service cost and 27-head + 3-token-head pure-Rust parity).

## Complete cost and hardware requirements

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 24-thread / 125 GiB host: current-milestone gating checks first under `current_milestone_only_v1` with `historical_contract_inputs.py` read-only, direct-import strict `mypy`, and AST import inspection, then bounded non-blocking `health_run`; 16 CPU fp32 long-sequence reference forwards (`Exp10078`), 60-pair float64 recompute, 27-arm + 3-token-head fitting, 10,000-draw paired bootstrap, 17-benchmark DerSimonian-Laird meta-synthesis, real E2E-020 exit-73 recovery, and owned Rust `cargo build --release`/`test`/`clippy`. |
| Private disk | At least 15 GiB free for 60 fresh Zero-Shift `C2` `RAGTruth Data2txt` raw dual-pass `.npy` logit pairs, `C2` runtime qualification sidecars, compact checkpoint sidecars, hashed artifacts, Rust build artifacts, and logs. |
| Dual RTX 3090 24 GB (GPU1) | Verify CUDA offload under exclusive `GpuLease`. Four right-sized GPU1 tasks (`Exp10078` `C2` runtime qual ~332 GPU1 fwds + 16 CPU fp32 refs `~20m`, `Exp10080`–`Exp10082` `RAGTruth Data2txt` Shards A/B/C `402` fwds `~12–18m` each; `CUDA_VISIBLE_DEVICES=1`, `generated_tokens=0`) stay >1,500s below the 3300s safety deadline and log task-linked `gpu_telemetry` (every row stamped `milestone="2026.12.849"`), `gpu_monitor_available`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, and structured dict `phase_timings_s`. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`, `architecture=qwen35`, `sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169`); pin GGUF, embedded tokenizer, and `libggml-*.so` hashes; `generated_tokens=0` across all four GPU tasks (`Exp10078`, `Exp10080`–`Exp10082`). |
| Victris `arena-sim` wheel | Optional local wheel; absent wheel qualifies `Exp10077` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`). |
| KV260 / PolarFire / GateMate / Wishlist | Preserve existing KV260 `k_max<=5`, PolarFire Linux CPU, and unchanged GateMate JTAG blocker. `Detent`, `TBIK`, `Kani`, `KANELÉ`, `2602.02056`, `KANHard`, `srigas/jaxKAN`, Extropic `Z1`/`THRML`, Logical Intelligence `Kona`/`Aleph`, NPU, and larger FPGAs stay external leads with zero local speedup claims. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at each phase boundary, before and after minute-scale calls, and inside long loops (`<=60s` heartbeat) so every silence gap stays below 600 seconds. Files over 200 lines must be written in chunks of at most 200 lines with progress messages between calls. Each task stops measurement by 3300 seconds, reserving 1200 seconds for verification and 300 seconds for publication within the 4800-second hard cap. Every task obeys `gate_policy = current_milestone_only_v1`, keeps `historical_contract_inputs.py` unmodified, imports helpers directly from defining modules for strict `mypy`, uses AST import inspection, explicitly asserts `milestone=="2026.12.849"`, exact `task_id`, exact `experiment_id`, integer `random_seed`, `sha256` `reproducibility_checksum`, primary JSON `<10 MB`, and all four severity branches of unified `verifier_check` in owned tests, initializes fine-grained execution phase clocks strictly at runner entry, emits explicit `target_model` provenance, structured dict `phase_timings_s`, `task_timestamps`, `task_clock_reference`, and `runner_identity`, and records required field `health_run`. Every GPU task (`Exp10078`, `Exp10080`–`Exp10082`) nests planned budgets inside `run_spec`/`shard_spec` (forbidding duplicate top-level scalar counts), asserts `row["milestone"]=="2026.12.849"` on every `gpu_telemetry` row, and unit-tests BOTH its full-schema completed `model_load_no_generation` payload (`flag_count==0`) and its `blocked_*` `blocked_no_run` payload against `scripts/adversarial_verify.py --json`. `Exp10079` nests per-component float64 parity diffs inside `parity_summary`, emits one top-level parity scalar (`max_abs_parity_diff_overall`), and unit-tests synthetic equal-ULP (`1.3322676295501878e-15`) payloads against `scripts/adversarial_verify.py --json` (`flag_count==0`).

`Exp10075` (contract) uses Claude Opus (`max_turns=100`). Formulaic `Exp10079` (`ARC-Challenge` Rust parity closure), `Exp10080`–`Exp10082` (`RAGTruth Data2txt` Shards A/B/C), and `Exp10083` (600-item admission) use Codex `gpt-6.1-sol`. `RAGTruth Data2txt` cohort authority, Victris v50, Zero-Shift `C2` runtime qualification, prospective static/16-source transfer, cross-runtime shifted self-learning, sealed `TEST180` audit, dedicated 17-benchmark synthesis, and capstone reconciliation (`Exp10076`, `Exp10077`, `Exp10078`, `Exp10084`, `Exp10085`, `Exp10086`, `Exp10087`, `Exp10088`, each `max_turns=50`) use Claude Sonnet. All four GPU tasks declare `unsloth/Qwen3.8-27B-GGUF` with `model_load_no_generation` (`generated_tokens=0`); all ten CPU tasks declare `no_model_load` and `MODEL_SPECS: []` with explicit `target_model`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp10075`, `Exp10077`, and `Exp10088` have no structured upstream gate.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp10075-contract | None; authenticate own inputs |
| exp10076-ragtruth-data2txt-cohort-authority | exp10075-contract.contract_ready_score |
| exp10077-victris-detent-severity-cfc-caelum | None; authenticate own inputs |
| exp10078-zero-shift-chunked1024-runtime | exp10075-contract.v826_runtime_retained_score; exp10075-contract.v842_pad1024_runtime_retained_score; exp10076-ragtruth-data2txt-cohort-authority.ragtruth_data2txt_cohort_authority_ready_score |
| exp10079-ai2science-rust-parity-closure | exp10075-contract.v848_ai2science_admission_retained_score; exp10075-contract.v848_ai2science_heads_retained_score |
| exp10080-ragtruth-data2txt-logits-a | exp10078-zero-shift-chunked1024-runtime.zero_shift_chunked1024_runtime_ready_score; exp10076-ragtruth-data2txt-cohort-authority.ragtruth_data2txt_cohort_authority_ready_score |
| exp10081-ragtruth-data2txt-logits-b | exp10078-zero-shift-chunked1024-runtime.zero_shift_chunked1024_runtime_ready_score; exp10076-ragtruth-data2txt-cohort-authority.ragtruth_data2txt_cohort_authority_ready_score |
| exp10082-ragtruth-data2txt-logits-c | exp10078-zero-shift-chunked1024-runtime.zero_shift_chunked1024_runtime_ready_score; exp10076-ragtruth-data2txt-cohort-authority.ragtruth_data2txt_cohort_authority_ready_score |
| exp10083-ragtruth-data2txt-admission | exp10076-ragtruth-data2txt-cohort-authority.ragtruth_data2txt_cohort_authority_ready_score; exp10080-ragtruth-data2txt-logits-a.ragtruth_data2txt_logits_a_ready_score; exp10081-ragtruth-data2txt-logits-b.ragtruth_data2txt_logits_b_ready_score; exp10082-ragtruth-data2txt-logits-c.ragtruth_data2txt_logits_c_ready_score |
| exp10084-ragtruth-data2txt-prospective-energy | exp10083-ragtruth-data2txt-admission.ragtruth_data2txt_admission_ready_score; exp10075-contract.static_methods_ready_score; exp10075-contract.v848_ai2science_heads_retained_score; exp10075-contract.v846_codeagent_heads_retained_score; exp10075-contract.v845_truthfulqa_heads_retained_score; exp10075-contract.v844_wiki_heads_retained_score; exp10075-contract.v842_acl_heads_retained_score; exp10075-contract.v840_mmlupro_heads_retained_score; exp10075-contract.v838_nlifever_heads_retained_score; exp10075-contract.v837_tool_heads_retained_score; exp10075-contract.v836_readme_heads_retained_score; exp10075-contract.v835_summ_heads_retained_score; exp10075-contract.v834_gsmplus_heads_retained_score; exp10075-contract.v833_prmbench_heads_retained_score; exp10075-contract.v831_fever_heads_retained_score; exp10075-contract.v830_qa_heads_retained_score; exp10075-contract.v829_dialogue_heads_retained_score; exp10075-contract.v828_general_heads_retained_score |
| exp10085-ragtruth-data2txt-shifted-self-learning | exp10083-ragtruth-data2txt-admission.ragtruth_data2txt_admission_ready_score; exp10075-contract.online_methods_ready_score; exp10075-contract.v835_summ_heads_retained_score; exp10075-contract.v844_wiki_heads_retained_score |
| exp10086-ragtruth-data2txt-decision-audit | exp10083-ragtruth-data2txt-admission.ragtruth_data2txt_admission_ready_score; exp10084-ragtruth-data2txt-prospective-energy.ragtruth_data2txt_static_predictions_ready_score; exp10085-ragtruth-data2txt-shifted-self-learning.ragtruth_data2txt_online_predictions_ready_score |
| exp10087-seventeen-benchmark-regime-synthesis | exp10075-contract.contract_ready_score; exp10078-zero-shift-chunked1024-runtime.zero_shift_chunked1024_runtime_ready_score; exp10086-ragtruth-data2txt-decision-audit.ragtruth_data2txt_audit_complete_score |
| exp10088-capstone | None; authenticate own inputs |

## Task contract

Exactly 14 tasks, Exp10075 through Exp10088, in this exact order. Each path is a distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp10075-contract | results/experiment_10075_v849_contract.json |
| 2 | 1 | exp10076-ragtruth-data2txt-cohort-authority | results/experiment_10076_v849_ragtruth_data2txt_cohort_authority.json |
| 3 | 1 | exp10077-victris-detent-severity-cfc-caelum | results/experiment_10077_v849_victris_detent_severity_cfc_caelum.json |
| 4 | 2 | exp10078-zero-shift-chunked1024-runtime | results/experiment_10078_v849_zero_shift_chunked1024_runtime.json |
| 5 | 2 | exp10079-ai2science-rust-parity-closure | results/experiment_10079_v849_ai2science_rust_parity_closure.json |
| 6 | 2 | exp10080-ragtruth-data2txt-logits-a | results/experiment_10080_v849_ragtruth_data2txt_logits_a.json |
| 7 | 2 | exp10081-ragtruth-data2txt-logits-b | results/experiment_10081_v849_ragtruth_data2txt_logits_b.json |
| 8 | 2 | exp10082-ragtruth-data2txt-logits-c | results/experiment_10082_v849_ragtruth_data2txt_logits_c.json |
| 9 | 2 | exp10083-ragtruth-data2txt-admission | results/experiment_10083_v849_ragtruth_data2txt_admission.json |
| 10 | 3 | exp10084-ragtruth-data2txt-prospective-energy | results/experiment_10084_v849_ragtruth_data2txt_prospective_energy.json |
| 11 | 3 | exp10085-ragtruth-data2txt-shifted-self-learning | results/experiment_10085_v849_ragtruth_data2txt_shifted_self_learning.json |
| 12 | 3 | exp10086-ragtruth-data2txt-decision-audit | results/experiment_10086_v849_ragtruth_data2txt_decision_audit.json |
| 13 | 4 | exp10087-seventeen-benchmark-regime-synthesis | results/experiment_10087_v849_seventeen_benchmark_regime_synthesis.json |
| 14 | 4 | exp10088-capstone | results/experiment_10088_v849_capstone.json |

## Embedded execution YAML contract

```yaml
milestone: 2026.12.849
milestone_title: 'V848 Retained Dual Runtimes (Exp9774 L_pad=512 C0 & Exp9981 L_pad=1024 C3) & 16-Source Transfer Heads (Exp10069
  ARC-Challenge through Exp9799 General), First Zero-Shift Unified Chunked-1024 GPU1 Runtime Qualification (C2: L_pad=1024
  n_batch=512 + C2 vs C3 CPU fp32 Reference Audit [Detent 2611.10611 / TBIK 2511.17826]), Clean ULP-Tie-Safe Closure of V848
  Exp10072 ARC-Challenge 26-Head Pure-Rust Parity (Kani 2607.01504), Third-Provenance-Family Long-Form Span & Severity Authority
  (RAGTruth Data2txt, 600 Balanced Items, 99.8% >512 Tokens, 0 Overlap, Evident vs Subtle Severity [2612.11636]), 3-Shard
  Zero-Shift C2 Logits & 600-Item Admission, Sealed TEST180 Audit with Severity-CTRC (2612.11636/2502.20285) + CFC-PAC (2603.27403)
  + CAELUM (2611.10738) + SCRC-I + BB-CRC + BCEA + Betting e-CRC + SLICE + 3-Way Span-FDR (e-BH/Smoothed-CT/CiteGuard) + combined_rich
  Fusion, Cross-Runtime Shifted Self-Learning (HaluEval/summ C0 vs Wikipedia C3 -> RAGTruth Data2txt C2), 17-Benchmark Cross-Runtime
  & Severity Synthesis (V828-V849, N=4,760), and Victris v50 (Detent / Severity / CFC-PAC / CAELUM)'
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp10075-contract
  title: 'Exp10075: Qualify 14-task V849 contract with read-only historical_contract_inputs.py (V780-V848 isolation), programmatic
    on-disk SHA256 pins, nested-parity/run_spec/shard_spec anti-TAUTOLOGY & <10 MB primary-JSON guards, telemetry milestone
    identity checks, unified verifier_check, explicit random_seed/checksum, and retain 18 passed upstream scientific assets
    (Exp9774 C0 + Exp9981 C3 + all 16 passed transfer head authorities Exp10069 ARC-Challenge through Exp9799 General) plus
    all 16 sealed audits, Exp10064 4-cell factorial, Exp10065 Code-Agent cost, Exp10068 ARC admission, Exp10070 ARC online,
    Exp10073 16-benchmark synthesis, Exp10063 Victris v49, and V848 Exp10074 lineage'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.849
  deliverable: results/experiment_10075_v849_contract.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  prompt: 'CONTEXT:

    V848 (2026.12.848) completed 14 experiments in 134.8 min (results/operational_retro_2026_12_848.json, sha256:2d621424a6be85a9da5fbb1d33347caa07138a7cd179e7e4d92e2b36359755d0):

    - Thirteen of fourteen tasks passed cleanly under current_milestone_only_v1: Exp10061 contract (sha256:981156f9a7ce2cfbe6d44e99138d75393331da567a544c1d8da59fc0df816f1a),
    Exp10062 ARC-Challenge cohort (sha256:f04d7fe78f6c3868627f4a03781d383be7036a14b9aa014e5301c33f1ab42510), Exp10063 Victris
    v49 (sha256:c3bdb2cb84eebd394afad16324aa90b8b0da6ef99ced87fc9f60ce637f66d77c), Exp10064 4-cell 2x2 causal factorial (sha256:619fa995f9dc2c953a38c9cc68e531f7f51be5193b78ff3c48bbb5a35ca7417f,
    proving C0==C1==C2 to 0.0 vs C3 +15.8917 logit shift), Exp10065 Code-Agent native cost (sha256:3a5580c2a50def6b8d6564cb1f425351c597101eca60b937da2f4a32e6ef7184,
    0.0 drift, 100% parity, 2.087x Amdahl ceiling), Exp10066-Exp10068 ARC shards & 900-item admission (sha256:8575ff6facb7a29624adf5741b951aa84c9b0e4296bb347fb26124f95a52bdbe),
    Exp10069 26-head seal (sha256:2a1fefb839291ac0407fc0f1aa5b19919fe569c1e5c9483cdd784f96788c7c24), Exp10070 ARC shifted
    self-learning (sha256:cafe30ca3c9080fcf5f721a16dfdf8f864338079300f5163ef07a016772258d), Exp10071 official ARC TEST300
    audit (sha256:b7cad23677e633f83d871c4bed50f9cf1069dc9f36cbbbdbcee0a1029b998386, honest null, CGM +6.80pp AUROC win), Exp10073
    16-benchmark synthesis (sha256:bae276b244a01ef24d8f9ab3504f58f5a2c053b7114ffeb92d6b57d2b778c82b, N=4,580, zero singleton
    Mycelium strata, combined_rich +1.32pp AUROC / +0.0068 Brier, CGM +6.39pp AUROC), and Exp10074 capstone (sha256:3b9fd71e713dfd1acf6ddb36edd3daba41d707007358def52fdacbb3a0a02c88,
    G1-G4 all true, unmet_gates=[], historical_lineage_count=59, identity_issues=[]).

    - Sole diagnostic-only V848 failure (closed in V849 Exp10079): Exp10072 (sha256:459c860394d4161476cfb1bb5a6d1aca832274ef475808d86903ef38325e663b)
    passed 100% of its Kani-disciplined 26-head Rust parity work (<=5.68e-14, 0 unsafe, 100% coverage) and flagged CRITICAL:
    TAUTOLOGY solely because two top-level float64 ULP fields tied at 1.3322676295501878e-15.


    Preserved V848 assets on disk:

    - openspec/change-proposals/research-roadmap-v848-preserved-20261211.md (sha256:c9444ace5df00f3224439b45988cb1ae6837280d36fa401afa3b287696eca96b)

    - openspec/change-proposals/research-roadmap-v848-queue-preserved-20261211.yaml (sha256:cc11ed4148897a920f9797652fa5ba62dac9d7723ddd82d8abb2c18c69ecddd5)

    - openspec/change-proposals/v848-contract-inputs.json (sha256:8f0b5c3f2bdfadeacf9d43bd3f1bb488d088ccf31ca9fc4c6ed3cee8b3b72256)

    - openspec/change-proposals/v848-capstone-inputs.json (sha256:adebd4006395f8aeda58f087922dad5390ac6987028101181ceb330f419acd03)


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/v848_contract.py (READ-ONLY passed V848 reference)

    - python/carnot/reporting/v848_contract_evidence.py (READ-ONLY passed V848 reference)

    - scripts/experiments/experiment_10061_v848_contract.py (READ-ONLY)

    - tests/python/test_v848_contract_10061.py (READ-ONLY)

    - openspec/change-proposals/v848-contract-inputs.json (READ-ONLY)


    TASK:

    Qualify the 14-task V849 (2026.12.849, Exp10075-Exp10088) contract, isolate V780-V848 data-driven in openspec/change-proposals/v849-contract-inputs.json
    without modifying python/carnot/reporting/historical_contract_inputs.py, and directly retain all 18 passed upstream scientific
    assets (Exp9774 L_pad=512 C0 runtime + Exp9981 L_pad=1024 C3 runtime + all 16 passed transfer head authorities Exp10069
    ARC-Challenge through Exp9799 General) plus all 16 prior sealed audits (Exp9801 through Exp10071), Exp10064 4-cell factorial,
    Exp10065 Code-Agent native cost, Exp10068 ARC admission, Exp10070 ARC online, Exp10073 16-benchmark synthesis, Exp10063
    Victris v49, and V848 Exp10074 lineage while keeping disqualified V848 Exp10072 strictly diagnostic-only.


    Create ONLY new V849-owned files:

    - openspec/capabilities/v849-contract-10075/spec.md

    - openspec/change-proposals/v849-contract-inputs.json

    - python/carnot/reporting/v849_contract.py

    - python/carnot/reporting/v849_contract_evidence.py

    - scripts/experiments/experiment_10075_v849_contract.py

    - tests/python/test_v849_contract_10075.py


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):

    - Gating checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified
    module (AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any pre-existing
    shared module.

    - Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure, and
    every timeout). health_run never changes a gate, verdict, or readiness score.

    - Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget
    is the sole timing gate).

    - Emit gate_policy = "current_milestone_only_v1", verdict_class (one of positive|circular_positive|null|blocked|disqualified|partial;
    never emit partial for external upstream blocks), per_unit_rows alongside rows, gate_check_summary, health_run, integer
    random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s (initialized at runner entry), task_timestamps,
    task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:

    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call, and inside loops at <=60s heartbeat intervals so no silence gap approaches 600s.

    - Write any file over ~200 lines in chunks of <=200 lines with a flushed progress message between writes.

    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON strictly <10 MB via hashed sidecars.

    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).

    - Owned unit tests MUST explicitly assert: milestone == "2026.12.849", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, unified verifier_check across all four severity branches (clean -1, info-only 0, warn
    1, crit 2), direct imports (strict mypy --strict clean), primary JSON <10 MB, and 100.0% owned statement coverage.


    CONCRETE STEPS:

    1. Emit a flushed progress line (`print("[exp10075] phase=...", flush=True)`) at every phase boundary, before and after
    every minute-scale subprocess, and between every <=200-line file-write chunk.

    2. Read the V848 contract references and verify exact byte-for-byte parity between the active V849 YAML and openspec/change-proposals/research-roadmap-vNEXT.md
    for all 14 ordered task objects (Exp10075-Exp10088).

    3. Write openspec/capabilities/v849-contract-10075/spec.md (REQ-V849-CONTRACT-1..6, SCENARIO-V849-CONTRACT-1..6) and openspec/change-proposals/v849-contract-inputs.json
    isolating V780-V848 hashes and authenticating all 18 retained passed upstream assets + 16 sealed audits + Exp10064 + Exp10065
    + Exp10068 + Exp10070 + Exp10073 + Exp10063 + Exp10074 (marking V848 Exp10072 strictly diagnostic-only).

    4. Implement python/carnot/reporting/v849_contract_evidence.py, python/carnot/reporting/v849_contract.py, and scripts/experiments/experiment_10075_v849_contract.py
    keeping historical_contract_inputs.py untouched. Verify every V849 task''s gated_on field matches its upstream prompt''s
    REQUIRED ARTIFACT FIELDS.

    5. Write tests/python/test_v849_contract_10075.py covering 100.0% of owned statements, milestone/task_id/experiment_id/random_seed/reproducibility_checksum
    assertions, all 4 severity branches of unified verifier_check, primary JSON <10 MB, and outside-checkout cold replay.

    6. Run owned gating checks (AST importer check, pytest with 100.0% owned coverage, ruff check/format, mypy --strict, scripts/check_spec_coverage.py,
    outside-checkout cold replay, scripts/adversarial_verify.py --json, scripts/verdict_row_consistency_lint.py), run bounded
    post-gate non-blocking health_run (<=300s), and publish results/experiment_10075_v849_contract.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10075), task_id ("exp10075-contract"), milestone ("2026.12.849"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10075), reproducibility_checksum, inference_substrate, inference_substrate_class
    ("no_model_load"), MODEL_SPECS ([]), target_model, verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, health_run, contract_ready_score, replay_authority_ready_score, source_ready_score, static_methods_ready_score,
    online_methods_ready_score, v826_runtime_retained_score, v842_pad1024_runtime_retained_score, v848_ai2science_admission_retained_score,
    v848_ai2science_heads_retained_score, v846_codeagent_heads_retained_score, v845_truthfulqa_heads_retained_score, v844_wiki_heads_retained_score,
    v842_acl_heads_retained_score, v840_mmlupro_heads_retained_score, v838_nlifever_heads_retained_score, v837_tool_heads_retained_score,
    v836_readme_heads_retained_score, v835_summ_heads_retained_score, v834_gsmplus_heads_retained_score, v833_prmbench_heads_retained_score,
    v831_fever_heads_retained_score, v830_qa_heads_retained_score, v829_dialogue_heads_retained_score, v828_general_heads_retained_score,
    sealed_sixteen_audit_references, diagnostic_v848_references, full_task_objects, rows, per_unit_rows, owned_statement_coverage,
    gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10075_v849_contract.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.

    '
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
- id: exp10076-ragtruth-data2txt-cohort-authority
  title: 'Exp10076: Seal 600 strictly unexposed unique-source balanced RAGTruth Data2txt items (<=1024 Qwen3.8-27B tokens,
    ~99.8% >512 tokens, 0 12-word shingle overlap vs all 31 V823-V848 rosters incl. Exp9750 & Exp10062, Range-Checked All-Eligible-Official-Holdout
    Rule admitting all clean official test sources + disjoint train sources into TEST180, TRAIN240/CAL180/TEST180, 3 equal
    200-item shards, human character spans & Evident vs Subtle severity vault [2612.11636]) opening Carnot''s third independent
    grounded long-form provenance family'
  phase: 1
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.849
  deliverable: results/experiment_10076_v849_ragtruth_data2txt_cohort_authority.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10075-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  prompt: 'CONTEXT:

    V848 Exp10073 (N=4,580, 16 benchmarks) established zero singleton Mycelium strata and confirmed combined_rich (+1.32pp
    AUROC / +0.0068 Brier, k=14) and symmetric CGM (+6.39pp AUROC / +0.0081 Brier, k=5). Limitation #1 remains: all grounded
    long-form and span-labeled corpora come from only two families (HaluEval and lettucedetect).

    RAGTruth (ACL 2024, data/ragtruth/) supplies a third independent provenance family of real multi-LLM outputs (gpt-4-0613,
    mistral-7B-instruct, gpt-3.5-turbo-0613, llama-2-*) with human character-level hallucination spans AND explicit Evident
    vs Subtle severity annotations (operationalizing arXiv:2612.11636, Ramprasad et al., Dec 7, 2026).

    Exact on-disk source digests:

    - data/ragtruth/source_info.jsonl (sha256:0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b)

    - data/ragtruth/response.jsonl (sha256:e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073)

    - Frozen Qwen3.8-27B GGUF vocab_only tokenizer (sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169)

    Direct on-disk tokenization and 12-word shingle scanning against all 31 authoritative V823-V848 rosters (2,026,420 shingles,
    including Exp9750 and Exp10062) verified 624 strictly unexposed unique-source Data2txt candidates <=1024 tokens (34 clean
    official test sources + 590 clean train sources, 99.82% >512 tokens, ans_auc~0.47, ctx_auc~0.52, zero overlap).


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/ai2science_cohort_authority_10062.py (READ-ONLY passed V848 reference)

    - python/carnot/reporting/codeagent_cohort_authority_10034.py (READ-ONLY passed V846 span & Range-Checked Official-Holdout
    reference)

    - python/carnot/reporting/acl_cohort_authority_9980.py (READ-ONLY passed V842 span-labeled L_pad=1024 reference)


    TASK:

    Seal 600 strictly unexposed unique-source balanced RAGTruth Data2txt items (<=1024 Qwen3.8-27B tokens; quality=="good";
    0 12-word shingle overlap vs all 31 authoritative V823-V848 rosters including Exp9750 and Exp10062; deterministic 1-response-per-unique-source
    balanced selection using seed=10076 with closest-length pairing across available responses; Range-Checked All-Eligible-Official-Holdout
    Rule asserting 25 <= n_official_test <= 60 and admitting ALL clean official test sources + disjoint train sources into
    balanced TEST180 [90H+90F]; strictly disjoint train sources for TRAIN240 [120H+120F] and CAL180 [90H+90F]; 3 equal 200-item
    shards a=[0,200], b=[200,400], c=[400,600]). Store public prompt/token/role/source_model/source_split fields in public_roster.json
    and seal ground-truth binary labels, character-level hallucination spans, and Evident vs Subtle severity tags inside the
    strictly unopened TEST180 evaluator vault.


    Create ONLY new V849-owned files:

    - openspec/capabilities/v849-ragtruth-data2txt-cohort-authority-10076/spec.md

    - python/carnot/reporting/ragtruth_data2txt_cohort_authority_10076.py

    - scripts/experiments/experiment_10076_v849_ragtruth_data2txt_cohort_authority.py

    - tests/python/test_v849_ragtruth_data2txt_cohort_authority_10076.py


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):

    - Gating checks cover ONLY files created or modified by THIS task plus direct importers (AST inspection). Never modify
    historical_contract_inputs.py or shared modules.

    - Older suites run ONLY in a bounded non-blocking health_run. Wall-clock timing is reported only (never asserted).

    - Emit gate_policy = "current_milestone_only_v1", verdict_class, per_unit_rows alongside rows, gate_check_summary, health_run,
    random_seed (10076), sha256 reproducibility_checksum, structured dict phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:

    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call, and inside loops at <=60s heartbeat intervals.

    - Write any file over ~200 lines in chunks of <=200 lines with a progress message between writes. Keep primary JSON <10
    MB via hashed sidecars. Write all new prose in STE100-spirit.

    - Owned tests MUST assert milestone == "2026.12.849", exact task_id, exact experiment_id, integer random_seed, sha256
    reproducibility_checksum, all 4 severity branches of verifier_check, strict mypy --strict clean, primary JSON <10 MB,
    and 100.0% owned coverage.


    CONCRETE STEPS:

    1. Emit a flushed progress line (`print("[exp10076] phase=...", flush=True)`) at every phase boundary, before and after
    every minute-scale call, and between every <=200-line file-write chunk.

    2. Write openspec/capabilities/v849-ragtruth-data2txt-cohort-authority-10076/spec.md (REQ-V849-RAGTRUTH-COHORT-1..6, SCENARIO-V849-RAGTRUTH-COHORT-1..6).

    3. Implement python/carnot/reporting/ragtruth_data2txt_cohort_authority_10076.py authenticating both RAGTruth JSONL digests
    and frozen GGUF vocab_only digest, running exact 12-word shingle exclusion against all 31 authoritative V823-V848 rosters
    (PRIOR = (*AI2_PRIOR, 10062)), enforcing the Range-Checked All-Eligible-Official-Holdout Rule (25 <= n_official_test <=
    60), verifying character-span bounds and Evident vs Subtle severity tags, and writing public_roster.json + strictly unopened
    TEST180 evaluator vault.

    4. Implement scripts/experiments/experiment_10076_v849_ragtruth_data2txt_cohort_authority.py and tests/python/test_v849_ragtruth_data2txt_cohort_authority_10076.py
    testing Range-Checked boundaries (24/25/34/60/61), digest mismatch fail-closed, 0 overlap, span/severity integrity, milestone/seed/checksum,
    all 4 branches of verifier_check, primary JSON <10 MB, and outside-checkout cold replay (100.0% owned coverage).

    5. Run all owned gating checks (AST importer, pytest 100.0% coverage, ruff, mypy --strict, spec coverage, cold replay,
    adversarial_verify --json, verdict_row_consistency_lint), run bounded post-gate health_run (<=300s), and publish results/experiment_10076_v849_ragtruth_data2txt_cohort_authority.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10076), task_id ("exp10076-ragtruth-data2txt-cohort-authority"), milestone ("2026.12.849"), gate_policy
    ("current_milestone_only_v1"), honest_verdict, verdict_class, random_seed (10076), reproducibility_checksum, inference_substrate,
    inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model, verifier_is_oracle (false), phase_timings_s,
    task_timestamps, task_clock_reference, runner_identity, health_run, ragtruth_data2txt_cohort_authority_ready_score, total_item_count
    (600), role_counts, official_test_admitted_count, prior_exposure_overlap_count (0), gt512_fraction, answer_len_auroc,
    ctx_len_auroc, severity_stratum_counts, public_roster_reference, evaluator_vault_reference, evaluator_vault_unopened (true),
    rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10076_v849_ragtruth_data2txt_cohort_authority.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.

    '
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
- id: exp10077-victris-detent-severity-cfc-caelum
  title: 'Exp10077: Advance Victris FR-11 continuous self-learning from v49_exp10063 to milestone generation 50 (v50_exp10077)
    with Detent Kernel-Pin Invariance Guard (arXiv:2611.10611), Severity-Weighted Risk Controller (arXiv:2612.11636), CFC-PAC
    Feature-Conditional Threshold Controller (arXiv:2603.27403), CAELUM Matchability-Aware Abstention (arXiv:2611.10738),
    and 50-generation Conformal Elo under the external 1000 ms reply budget only'
  phase: 1
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.849
  deliverable: results/experiment_10077_v849_victris_detent_severity_cfc_caelum.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prompt: 'CONTEXT:

    V848 Exp10063 (sha256:c3bdb2cb84eebd394afad16324aa90b8b0da6ef99ced87fc9f60ce637f66d77c) qualified Victris v49_exp10063
    cleanly (max_tick_ms=1.1611, external 1000 ms reply budget passed, offline null when arena-sim wheel is absent).

    V849 advances Victris FR-11 continuous self-learning to milestone generation 50 (v50_exp10077) incorporating four verified
    2026 papers: Detent kernel-pin invariance (arXiv:2611.10611), Severity-Weighted Hallucination Risk (arXiv:2612.11636,
    Dec 7, 2026), CFC-PAC feature-conditional conformal factuality (arXiv:2603.27403), and CAELUM matchability-aware abstention
    (arXiv:2611.10738).


    EXISTING CODE TO READ FIRST:

    - python/carnot/games/victris_scrc_ctrc_tbik_10063.py (READ-ONLY passed V848 reference)

    - scripts/experiments/experiment_10063_v848_victris_scrc_ctrc_tbik.py (READ-ONLY)

    - tests/python/test_victris_scrc_ctrc_tbik_10063.py (READ-ONLY)


    TASK:

    Advance Victris from v49_exp10063 to v50_exp10077 with four deterministic, bounded controllers: (1) Detent kernel-pin
    invariance guard (verifies pinned dispatch configuration before accepting replay trajectories); (2) Severity-weighted
    risk controller weighting Implausibility x Impact severe errors above benign slips; (3) CFC-PAC feature-conditional quantile
    threshold controller with finite-sample PAC shrinkage; (4) CAELUM matchability-aware abstention separating aleatoric vs
    epistemic risk. Preserve 50-generation Conformal Elo tracking. Only the external 1000 ms reply budget is a timing gate;
    declare verdict_class="null" offline if arena-sim is absent (never claim arena strength offline).


    Create ONLY new V849-owned files:

    - openspec/capabilities/v849-victris-v50-10077/spec.md

    - python/carnot/games/victris_detent_severity_cfc_caelum_10077.py

    - scripts/experiments/experiment_10077_v849_victris_detent_severity_cfc_caelum.py

    - tests/python/test_victris_detent_severity_cfc_caelum_10077.py


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):

    - Gating checks cover ONLY files created or modified by THIS task plus direct importers (AST inspection). Never modify
    historical_contract_inputs.py or shared modules.

    - Older suites run ONLY in a bounded non-blocking health_run. External 1000 ms Victris reply budget is the sole timing
    gate.

    - Emit gate_policy = "current_milestone_only_v1", verdict_class, per_unit_rows alongside rows, gate_check_summary, health_run,
    random_seed (10077), sha256 reproducibility_checksum, structured dict phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:

    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call, and inside loops at <=60s heartbeat intervals.

    - Write any file over ~200 lines in chunks of <=200 lines with a progress message between writes. Keep primary JSON <10
    MB via hashed sidecars. Write all new prose in STE100-spirit.

    - Owned tests MUST assert milestone == "2026.12.849", exact task_id, exact experiment_id, integer random_seed, sha256
    reproducibility_checksum, all 4 severity branches of verifier_check, strict mypy --strict clean, primary JSON <10 MB,
    and 100.0% owned coverage.


    CONCRETE STEPS:

    1. Emit a flushed progress line (`print("[exp10077] phase=...", flush=True)`) at every phase boundary, before and after
    every minute-scale subprocess, and between every <=200-line file-write chunk.

    2. Write openspec/capabilities/v849-victris-v50-10077/spec.md (REQ-V849-VICTRIS-1..6, SCENARIO-V849-VICTRIS-1..6).

    3. Implement python/carnot/games/victris_detent_severity_cfc_caelum_10077.py and scripts/experiments/experiment_10077_v849_victris_detent_severity_cfc_caelum.py
    authenticating Exp10063 lineage and implementing all four v50 controllers + 50-gen Conformal Elo under the external 1000
    ms reply budget.

    4. Write tests/python/test_victris_detent_severity_cfc_caelum_10077.py achieving 100.0% owned coverage, verifying all
    4 controllers, external 1000 ms reply gate, honest offline null boundary, milestone/seed/checksum, all 4 severity branches
    of verifier_check, primary JSON <10 MB, and cold replay.

    5. Run all owned gating checks (AST importer, pytest 100.0% coverage, ruff, mypy --strict, spec coverage, cold replay,
    adversarial_verify --json, verdict_row_consistency_lint), run bounded post-gate health_run (<=300s), and publish results/experiment_10077_v849_victris_detent_severity_cfc_caelum.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10077), task_id ("exp10077-victris-detent-severity-cfc-caelum"), milestone ("2026.12.849"), gate_policy
    ("current_milestone_only_v1"), honest_verdict, verdict_class, random_seed (10077), reproducibility_checksum, inference_substrate,
    inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model, verifier_is_oracle (false), phase_timings_s,
    task_timestamps, task_clock_reference, runner_identity, health_run, victris_v50_ready_score, generation (50), external_reply_budget_ms
    (1000), external_1000ms_budget_passed, max_tick_ms, arena_sim_installed, heldout_matches_played, rows, per_unit_rows,
    owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10077_v849_victris_detent_severity_cfc_caelum.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.

    '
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
- id: exp10078-zero-shift-chunked1024-runtime
  title: 'Exp10078: Qualify Carnot''s FIRST Zero-Shift Unified Chunked-1024 GPU1 Runtime (C2: gpu1_fa_fp32_nographs_lp1024_nb512,
    L_pad=1024, n_batch=512, n_ubatch=512, n_ctx=2048 [Detent 2611.10611 / Exp10064]): prove 0/200 long-sequence canary glitches,
    0.0 3-process/pad/dual-pass parity, 0.0 cross-runtime logit parity vs retained Exp9774 C0=(512,512) on <=512 items, AND
    execute a causal head-to-head C2 vs C3=(1024,1024) CPU fp32 ground-truth reference audit on real >512-token RAGTruth Data2txt
    TRAIN240 sequences (label_access_count=0, generated_tokens=0)'
  phase: 2
  track: infrastructure
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 28
  per_unit_rows: true
  milestone: 2026.12.849
  deliverable: results/experiment_10078_v849_zero_shift_chunked1024_runtime.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10075-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp10075-contract
    artifact_field: v842_pad1024_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp10076-ragtruth-data2txt-cohort-authority
    artifact_field: ragtruth_data2txt_cohort_authority_ready_score
    op: ==
    value: 1
  prompt: 'CONTEXT:

    V848 Exp10064 (sha256:619fa995f9dc2c953a38c9cc68e531f7f51be5193b78ff3c48bbb5a35ca7417f, causal_factorial_shift_ready_score=1.0)
    proved on 100 matched TruthfulQA items that C0=(L_pad=512, n_batch=512), C1=(512, 1024), and C2=(1024, 512) agree to EXACT
    0.0 max_abs_logit_diff, while ONLY C3=(1024, 1024) (used by Exp9981 on ACL/Wiki/Code-Agent) shifts by +15.8917 logits
    and 0.2176 conformal probability.

    Detent (arXiv:2611.10611, Nov 2026) explains why: pinning kernel-selection parameters at n_batch=512 keeps FlashAttention
    reduction trees bitwise invariant across padded sequence lengths.

    However, Exp10064 only tested C2 on short (<=71-token) items. We have NOT yet qualified C2=(L_pad=1024, n_batch=512, n_ubatch=512,
    n_ctx=2048) on true >512-token sequences OR compared C2 vs C3 against CPU fp32 ground truth on long (>512-token) sequences.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/pad1024_runtime_determinism_9981.py (READ-ONLY passed V842 L_pad=1024 runtime qualification
    reference)

    - python/carnot/reporting/causal_factorial_pad_vs_batch_10064.py (READ-ONLY passed V848 C2 chunked-512 eval helper)

    - python/carnot/reporting/pad512_runtime_runner_9774.py (READ-ONLY passed V826 C0 runtime reference)


    TASK:

    Qualify Carnot''s first Zero-Shift Unified Chunked-1024 GPU1 runtime (C2: gpu1_fa_fp32_nographs_lp1024_nb512, flash_attn=True,
    n_ctx=2048, L_pad=1024, n_batch=512, n_ubatch=512, CUDA_VISIBLE_DEVICES=1 under exclusive GpuLease, frozen unsloth/Qwen3.8-27B-GGUF
    sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169, generated_tokens=0, label_access_count=0):

    1. Long-sequence canary stability: run 100 unique >512-token RAGTruth Data2txt TRAIN240 items dual-pass (200 live GPU1
    forwards) verifying 0/200 NaN/Inf/glitch outputs, oom_count=0, and explicit GPU1 VRAM telemetry (every telemetry row must
    assert milestone=="2026.12.849").

    2. 3-process repeatability & dual-pass isolation: run 10 >512-token TRAIN240 items across 3 fresh GPU1 subprocesses (60
    live forwards) verifying max_abs_3proc_diff==0.0 and dual_pass_isolation_diff==0.0.

    3. Cross-runtime zero-shift proof vs retained Exp9774 C0=(512,512): run 10 short <=512-token canary items (from Exp10062/Exp10020
    public TRAIN prompts, label_access_count=0) under BOTH C2=(1024,512) and C0=(512,512) (40 live forwards), verifying max_abs_c2_vs_c0_diff==0.0.

    4. Causal C2 vs C3 CPU fp32 ground-truth reference audit on real >512-token sequences: take 8 >512-token TRAIN240 items
    (16 forwards each on C2 GPU1, C3 GPU1, and CPU fp32 reference), measuring pooled Pearson r, top1_token_agreement, and
    max_abs_logit_diff vs CPU fp32 for BOTH C2 and C3, plus direct C2 vs C3 diff on long >512 sequences. Require C2 pooled
    CPU r >= 0.99.

    Keep planned forward budgets strictly nested inside run_spec (forbid duplicate top-level counts to prevent TAUTOLOGY).
    Unit-test BOTH the full-schema completed model_load_no_generation payload (flag_count==0) AND the blocked_no_run payload
    against scripts/adversarial_verify.py --json. Keep outside-checkout cold_replay pure CPU (<30s) verifying hashed sidecars.


    Create ONLY new V849-owned files:

    - openspec/capabilities/v849-zero-shift-chunked1024-runtime-10078/spec.md

    - python/carnot/reporting/zero_shift_chunked1024_runtime_10078.py

    - scripts/experiments/experiment_10078_v849_zero_shift_chunked1024_runtime.py

    - tests/python/test_v849_zero_shift_chunked1024_runtime_10078.py


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):

    - Gating checks cover ONLY files created or modified by THIS task plus direct importers (AST inspection). Never modify
    historical_contract_inputs.py or shared modules.

    - Older suites run ONLY in a bounded non-blocking health_run. Wall-clock timing is reported only (never asserted).

    - Emit gate_policy = "current_milestone_only_v1", verdict_class, per_unit_rows alongside rows, gate_check_summary, health_run,
    random_seed (10078), sha256 reproducibility_checksum, structured dict phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:

    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference cell, CPU reference, pytest, cold replay), and inside loops at <=60s heartbeat intervals.

    - Write any file over ~200 lines in chunks of <=200 lines with a progress message between writes. Stop measurement by
    3300s within the 4800s hard cap. Keep primary JSON <10 MB via hashed sidecars. Write all new prose in STE100-spirit.

    - Owned tests MUST assert milestone == "2026.12.849", exact task_id, exact experiment_id, integer random_seed, sha256
    reproducibility_checksum, every gpu_telemetry row has milestone == "2026.12.849", all 4 severity branches of verifier_check,
    strict mypy --strict clean, primary JSON <10 MB, and 100.0% owned coverage.


    CONCRETE STEPS:

    1. Emit a flushed progress line (`print("[exp10078] phase=...", flush=True)`) at every phase boundary, before and after
    model loads and every forward loop (heartbeat <=60s), and between every <=200-line file-write chunk.

    2. Write openspec/capabilities/v849-zero-shift-chunked1024-runtime-10078/spec.md (REQ-V849-C2-RUNTIME-1..6, SCENARIO-V849-C2-RUNTIME-1..6).

    3. Implement python/carnot/reporting/zero_shift_chunked1024_runtime_10078.py and scripts/experiments/experiment_10078_v849_zero_shift_chunked1024_runtime.py
    running all four qualification checks under exclusive GpuLease on GPU1 with nested run_spec, hashed sidecars (<10 MB primary
    JSON), and task-linked gpu_telemetry (every row stamped milestone="2026.12.849").

    4. Write tests/python/test_v849_zero_shift_chunked1024_runtime_10078.py covering 100.0% owned statements, synthetic adversarial_verify
    tests for BOTH completed (model_load_no_generation, flag_count==0) and blocked (blocked_no_run) payloads, telemetry milestone
    identity assertion, all 4 severity branches of verifier_check, primary JSON <10 MB, and fast CPU cold replay.

    5. Execute live GPU1 qualification, run all owned gating checks (AST importer, pytest 100.0% coverage, ruff, mypy --strict,
    spec coverage, cold replay, adversarial_verify --json, verdict_row_consistency_lint), run bounded post-gate health_run
    (<=300s), and publish results/experiment_10078_v849_zero_shift_chunked1024_runtime.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10078), task_id ("exp10078-zero-shift-chunked1024-runtime"), milestone ("2026.12.849"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10078), reproducibility_checksum, inference_substrate, inference_substrate_class
    ("model_load_no_generation"), MODEL_SPECS (["unsloth/Qwen3.8-27B-GGUF"]), target_model, generated_tokens (0), label_access_count
    (0), verifier_is_oracle (false), run_spec, total_live_forwards, gpu_monitor_available, concurrent_model_count (1), runner_selection
    ("single_gpu_leased_gpu1"), gpu_telemetry, phase_timings_s, task_timestamps, task_clock_reference, runner_identity, health_run,
    zero_shift_chunked1024_runtime_ready_score, dual_pass_isolation_ready_score, canary_glitch_count (0), oom_count (0), parity_summary,
    cpu_fp32_reference_c2_vs_c3_summary, qualified_runtime_config, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10078_v849_zero_shift_chunked1024_runtime.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.

    '
  prior_failures:
  - experiment_id: exp9967-pad1024-runtime-determinism
    verdict: blocked_gate_check_failed
    addressed_by: In V841, Exp9967 (sha256:a5e8e08e678428f5634ee9815a5e3028eab5c2b9aef1038cbbb69e4879f09b01) was cleanly pre-gate
      blocked before GPU execution because upstream Exp9966 returned acl_cohort_authority_ready_score=0 solely on its brittle
      len(official) != 78 check (actual measured eligible official test rows = 79). Exp9980 fixes Exp9966 via the Range-Checked
      All-Eligible-Official-Holdout Rule, unblocking Exp9981 cleanly.
    retire_if_same_verdict: true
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
- id: exp10079-ai2science-rust-parity-closure
  title: 'Exp10079: Cleanly close V848''s sole failure (Exp10072 ULP-tie TAUTOLOGY) with Kani-disciplined (2607.01504), panic-free,
    zero-unsafe pure-Rust ARC-Challenge 26-head + SCRC-I/CTRC/BB-CRC/BCEA/e-CRC/SLICE/FST-CP parity in crates/carnot-core/src/bin/contrastive_energy_10079.rs
    (nested parity_summary, single top-level scalar max_abs_parity_diff_overall, synthetic equal-ULP adversarial_verify unit
    test, <=1e-12 parity on 900 items, 0 unsafe)'
  phase: 2
  track: rust_parity
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.849
  deliverable: results/experiment_10079_v849_ai2science_rust_parity_closure.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10075-contract
    artifact_field: v848_ai2science_admission_retained_score
    op: ==
    value: 1
  - upstream: exp10075-contract
    artifact_field: v848_ai2science_heads_retained_score
    op: ==
    value: 1
  prompt: "CONTEXT:\nV848 Exp10072 (sha256:459c860394d4161476cfb1bb5a6d1aca832274ef475808d86903ef38325e663b) was the sole\
    \ V848 failure. Its Rust binary passed every numerical and safety check across all 900 admitted ARC-Challenge items (Exp10068\
    \ sha256:8575ff6facb7a29624adf5741b951aa84c9b0e4296bb347fb26124f95a52bdbe) and 26 frozen heads (Exp10069 sha256:2a1fefb839291ac0407fc0f1aa5b19919fe569c1e5c9483cdd784f96788c7c24)\
    \ with 0 unsafe blocks and 100.0% owned coverage. It disqualified solely on adversarial_verify.py CRITICAL: TAUTOLOGY\
    \ because two top-level float64 ULP fields tied at 6*eps (max_abs_bbcrc_bcea_diff=1.3322676295501878e-15 and max_abs_prob_diff_all_heads=1.3322676295501878e-15).\n\
    \nEXISTING CODE TO READ FIRST:\n- crates/carnot-core/src/bin/contrastive_energy_10072.rs (READ-ONLY diagnostic reference\
    \ \u2014 do NOT modify)\n- python/carnot/reporting/ai2science_rust_parity_10072.py (READ-ONLY diagnostic reference \u2014\
    \ do NOT modify)\n- tests/python/test_v848_ai2science_rust_parity_10072.py (READ-ONLY)\n\nTASK:\nImplement Kani-disciplined\
    \ (arXiv:2607.01504: panic-free checked indexing, finite-float guards, zero unwrap/expect in scoring paths), zero-unsafe\
    \ pure-Rust parity in crates/carnot-core/src/bin/contrastive_energy_10079.rs scoring all 900 admitted ARC-Challenge items\
    \ (Exp10068) across all 26 frozen heads (Exp10069) plus SCRC-I, CTRC, BB-CRC/RBWA-CRC, BCEA, Betting e-CRC, SLICE, and\
    \ Pure-CAL240 FST-CP (<=1e-12 float64 parity, 100% decision agreement, 0 unsafe, test_label_access_count=0).\nMECHANICAL\
    \ ANTI-TAUTOLOGY PREVENTION (Error Lifecycle Step 6):\n- Store ALL per-component float64 parity diffs (prob_all_heads,\
    \ scrc_ctrc, bbcrc_bcea, ecrc_slice, fst_cp) strictly inside nested dict parity_summary.\n- Emit ONLY ONE top-level parity\
    \ scalar: max_abs_parity_diff_overall.\n- Never emit duplicate top-level diff or count fields.\n- Include an owned unit\
    \ test constructing a synthetic full-schema payload where nested parity_summary fields all tie at 1.3322676295501878e-15\
    \ and asserting scripts/adversarial_verify.py --json returns flag_count==0.\n\nCreate ONLY new V849-owned files:\n- openspec/capabilities/v849-ai2science-rust-parity-closure-10079/spec.md\n\
    - crates/carnot-core/src/bin/contrastive_energy_10079.rs\n- python/carnot/reporting/ai2science_rust_parity_closure_10079.py\n\
    - scripts/experiments/experiment_10079_v849_ai2science_rust_parity_closure.py\n- tests/python/test_v849_ai2science_rust_parity_closure_10079.py\n\
    \nVALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):\n- Gating checks cover\
    \ ONLY files created or modified by THIS task plus direct importers (AST inspection). Never modify historical_contract_inputs.py,\
    \ Cargo.toml, or shared modules.\n- Older suites run ONLY in a bounded non-blocking health_run. Wall-clock timing is reported\
    \ only (never asserted).\n- Emit gate_policy = \"current_milestone_only_v1\", verdict_class, per_unit_rows alongside rows,\
    \ gate_check_summary, health_run, random_seed (10079), sha256 reproducibility_checksum, structured dict phase_timings_s,\
    \ task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.\n\nLIVENESS, CHUNKING,\
    \ AND STE100 DISCIPLINE:\n- Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE\
    \ and AFTER cargo build/test/clippy and pytest/cold replay, and inside loops at <=60s heartbeat intervals.\n- Write any\
    \ file over ~200 lines in chunks of <=200 lines with a progress message between writes. Keep primary JSON <10 MB via hashed\
    \ sidecars. Write all new prose in STE100-spirit.\n- Owned tests MUST assert milestone == \"2026.12.849\", exact task_id,\
    \ exact experiment_id, integer random_seed, sha256 reproducibility_checksum, all 4 severity branches of verifier_check,\
    \ strict mypy --strict clean, primary JSON <10 MB, and 100.0% owned coverage.\n\nCONCRETE STEPS:\n1. Emit a flushed progress\
    \ line (`print(\"[exp10079] phase=...\", flush=True)`) at every phase boundary, before and after cargo build/test/clippy\
    \ and pytest/cold replay, and between every <=200-line file-write chunk.\n2. Write openspec/capabilities/v849-ai2science-rust-parity-closure-10079/spec.md\
    \ (REQ-V849-AI2SCIENCE-RUST-1..6, SCENARIO-V849-AI2SCIENCE-RUST-1..6).\n3. Implement crates/carnot-core/src/bin/contrastive_energy_10079.rs\
    \ (0 unsafe, panic-free checked indexing, passes cargo build --release, cargo test, cargo clippy -D warnings, rustfmt\
    \ --check) plus python/carnot/reporting/ai2science_rust_parity_closure_10079.py and scripts/experiments/experiment_10079_v849_ai2science_rust_parity_closure.py\
    \ with nested parity_summary and single top-level max_abs_parity_diff_overall.\n4. Write tests/python/test_v849_ai2science_rust_parity_closure_10079.py\
    \ covering 100.0% owned statements, synthetic equal-ULP (1.3322676295501878e-15) adversarial_verify test (flag_count==0),\
    \ zero-unsafe lexical scan, milestone/seed/checksum, all 4 branches of verifier_check, primary JSON <10 MB, and outside-checkout\
    \ cold replay.\n5. Run all owned Rust and Python gating checks (cargo build/test/clippy/rustfmt, safety_scan, AST importer,\
    \ pytest 100.0% coverage, ruff, mypy --strict, spec coverage, cold replay, adversarial_verify --json, verdict_row_consistency_lint),\
    \ run bounded post-gate health_run (<=300s), and publish results/experiment_10079_v849_ai2science_rust_parity_closure.json.\n\
    \nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10079), task_id (\"exp10079-ai2science-rust-parity-closure\"), milestone (\"\
    2026.12.849\"), gate_policy (\"current_milestone_only_v1\"), honest_verdict, verdict_class, random_seed (10079), reproducibility_checksum,\
    \ inference_substrate, inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]), target_model, generated_tokens\
    \ (0), test_label_access_count (0), verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference,\
    \ runner_identity, health_run, ai2science_rust_parity_closure_ready_score, item_count (900), head_count (26), unsafe_block_count\
    \ (0), max_abs_parity_diff_overall, parity_summary, decision_agreement_rate (1.0), rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10079_v849_ai2science_rust_parity_closure.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.\n"
  prior_failures:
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
- id: exp10080-ragtruth-data2txt-logits-a
  title: 'Exp10080: Collect TAUTOLOGY-clean deterministic dual-pass Zero-Shift Chunked-1024 (C2: L_pad=1024, n_batch=512,
    n_ubatch=512) frozen Qwen3.8-27B GPU1 logits + UTF-8 byte-offset token traces for RAGTruth Data2txt Shard A (nested shard_spec
    0:200, 200 items, 400 collection + 2 spot-check = 402 live forwards, 20 raw .npy pairs, sidecar atomic resume 0.0 diff,
    0.0 spot-check error, label_access_count=0, generated_tokens=0)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 24
  per_unit_rows: true
  milestone: 2026.12.849
  deliverable: results/experiment_10080_v849_ragtruth_data2txt_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10078-zero-shift-chunked1024-runtime
    artifact_field: zero_shift_chunked1024_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp10076-ragtruth-data2txt-cohort-authority
    artifact_field: ragtruth_data2txt_cohort_authority_ready_score
    op: ==
    value: 1
  prompt: 'CONTEXT:

    Exp10076 sealed 600 unexposed span- and severity-labeled RAGTruth Data2txt items (3 equal 200-item shards). Exp10078 qualified
    Carnot''s Zero-Shift Unified Chunked-1024 GPU1 runtime (C2: L_pad=1024, n_batch=512, n_ubatch=512, n_ctx=2048, flash_attn=True).

    This task collects Shard A (items 0:200) using the qualified Zero-Shift C2 runtime on GPU1 (CUDA_VISIBLE_DEVICES=1 under
    exclusive GpuLease, frozen unsloth/Qwen3.8-27B-GGUF sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169,
    generated_tokens=0, label_access_count=0).


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/codeagent_logits_shard_10036.py (READ-ONLY passed V846 L_pad=1024 UTF-8 token-trace shard reference)

    - python/carnot/reporting/ai2science_logits_shard_10066.py (READ-ONLY passed V848 nested shard_spec anti-TAUTOLOGY reference)

    - python/carnot/reporting/zero_shift_chunked1024_runtime_10078.py (READ-ONLY V849 C2 runtime loader)


    TASK:

    Collect deterministic dual-pass (conditional + unconditional) Zero-Shift C2 (L_pad=1024, n_batch=512, n_ubatch=512, n_ctx=2048)
    GPU1 logits and per-answer-token UTF-8 byte-offset traces for all 200 items in RAGTruth Data2txt Shard A (nested shard_spec
    0:200, 400 collection + 2 spot-check = 402 live forwards, 20 raw float32 .npy logit pairs saved every 10th item, sidecar
    atomic checkpoint resume proving 0.0 diff, 0.0 spot-check max abs logit error, label_access_count=0, generated_tokens=0).
    Never open Exp10076''s TEST180 evaluator vault.

    ANTI-TAUTOLOGY & TELEMETRY DISCIPLINE:

    - Place slice bounds and planned counts strictly inside nested shard_spec (NEVER top-level slice_start, slice_end, shard_item_count,
    or requested_live_forwards).

    - Stamp every gpu_telemetry row with milestone="2026.12.849" and assert it in owned tests.

    - Unit-test synthetic payloads for all three slice ranges (0:200, 200:400, 400:600) AND blocked_no_run against scripts/adversarial_verify.py
    --json asserting flag_count==0.


    Create ONLY new V849-owned files:

    - openspec/capabilities/v849-ragtruth-data2txt-logits-a-10080/spec.md

    - python/carnot/reporting/ragtruth_data2txt_logits_a_10080.py

    - scripts/experiments/experiment_10080_v849_ragtruth_data2txt_logits_a.py

    - tests/python/test_v849_ragtruth_data2txt_logits_a_10080.py


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):

    - Gating checks cover ONLY files created or modified by THIS task plus direct importers (AST inspection). Never modify
    historical_contract_inputs.py or shared modules.

    - Older suites run ONLY in a bounded non-blocking health_run. Wall-clock timing is reported only (never asserted).

    - Emit gate_policy = "current_milestone_only_v1", verdict_class, per_unit_rows alongside rows, gate_check_summary, health_run,
    random_seed (10080), sha256 reproducibility_checksum, structured dict phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:

    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER model load, every
    10 items inside the forward loop (heartbeat <=60s), and between <=200-line file-write chunks.

    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON <10 MB via hashed sidecars. Write all new prose
    in STE100-spirit.

    - Owned tests MUST assert milestone == "2026.12.849", exact task_id, exact experiment_id, integer random_seed, sha256
    reproducibility_checksum, telemetry milestone == "2026.12.849", all 4 severity branches of verifier_check, strict mypy
    --strict clean, primary JSON <10 MB, and 100.0% owned coverage.


    CONCRETE STEPS:

    1. Emit a flushed progress line (`print("[exp10080] phase=...", flush=True)`) at every phase boundary, before and after
    model load, every 10 items inside the forward loop (heartbeat <=60s), and between every <=200-line file-write chunk.

    2. Write openspec/capabilities/v849-ragtruth-data2txt-logits-a-10080/spec.md (REQ-V849-RAG-SHARDA-1..6, SCENARIO-V849-RAG-SHARDA-1..6).

    3. Implement python/carnot/reporting/ragtruth_data2txt_logits_a_10080.py and scripts/experiments/experiment_10080_v849_ragtruth_data2txt_logits_a.py
    using Exp10078''s C2 chunked-512 forward path, recording UTF-8 byte-offset token traces, saving 20 raw .npy pairs, verifying
    atomic sidecar resume (0.0 diff) and 2 spot-check repeats (0.0 diff), keeping primary JSON <10 MB.

    4. Write tests/python/test_v849_ragtruth_data2txt_logits_a_10080.py covering 100.0% owned statements, synthetic adversarial_verify
    tests across all 3 slice ranges (0:200, 200:400, 400:600) plus blocked_no_run, telemetry milestone check, all 4 severity
    branches of verifier_check, primary JSON <10 MB, and fast CPU cold replay.

    5. Execute live GPU1 collection, run all owned gating checks (AST importer, pytest 100.0% coverage, ruff, mypy --strict,
    spec coverage, cold replay, adversarial_verify --json, verdict_row_consistency_lint), run bounded post-gate health_run
    (<=300s), and publish results/experiment_10080_v849_ragtruth_data2txt_logits_a.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10080), task_id ("exp10080-ragtruth-data2txt-logits-a"), milestone ("2026.12.849"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10080), reproducibility_checksum, inference_substrate, inference_substrate_class
    ("model_load_no_generation"), MODEL_SPECS (["unsloth/Qwen3.8-27B-GGUF"]), target_model, generated_tokens (0), label_access_count
    (0), verifier_is_oracle (false), shard_spec, total_live_forwards (402), raw_archive_pair_count (20), spot_check_max_abs_logit_error
    (0.0), checkpoint_resume_max_abs_diff (0.0), gpu_monitor_available, concurrent_model_count (1), runner_selection ("single_gpu_leased_gpu1"),
    gpu_telemetry, phase_timings_s, task_timestamps, task_clock_reference, runner_identity, health_run, ragtruth_data2txt_logits_a_ready_score,
    shard_features_reference, token_traces_reference, raw_archive_manifest_reference, rows, per_unit_rows, owned_statement_coverage,
    gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10080_v849_ragtruth_data2txt_logits_a.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.

    '
  prior_failures:
  - experiment_id: exp10052-ai2science-logits-a
    verdict: blocked_gate_check_failed
    addressed_by: In V847, Exp10052 (sha256:f246b3b054bda961a2fc08b635eff6f8b1fdc68c5b5fee7e33bfa20264f78b0c) pre-gate blocked
      solely on Exp10048's 3-char train parquet SHA256 typo. Exp10062 authenticates the programmatic on-disk digest and unblocks
      Exp10066.
    retire_if_same_verdict: true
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
    addressed_by: "In V839, Exp9942 (sha256:02c41b3b7999911e95ce07d22158c817cdaf2671069c0e87e56bcade133b5862) completed 100\
      \ percent of its GPU1 work cleanly (300 items, 600 forwards, 30 raw .npy pairs, spot_check_max_abs_logit_error=0.0,\
      \ 100 percent owned coverage, cold_replay passed) and disqualified SOLELY on verifier_check because V839 required exit_code==0\
      \ and flagged_count==0 while bit-exact 0.0 emits one severity='info' notice (max_severity=0, exit_code=1) \u2014 identical\
      \ to passed V838 Exp9929. Exp9954 enforces the unified V840 verifier_check predicate (accepting clean -1 and info-only\
      \ 0, failing closed on warn/crit) and verifies <=1e-12 cross-run parity against diagnostic Exp9942."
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
- id: exp10081-ragtruth-data2txt-logits-b
  title: 'Exp10081: Collect TAUTOLOGY-clean deterministic dual-pass Zero-Shift Chunked-1024 (C2: L_pad=1024, n_batch=512,
    n_ubatch=512) frozen Qwen3.8-27B GPU1 logits + UTF-8 byte-offset token traces for RAGTruth Data2txt Shard B (nested shard_spec
    200:400, 200 items, 400 collection + 2 spot-check = 402 live forwards, 20 raw .npy pairs, sidecar atomic resume 0.0 diff,
    0.0 spot-check error, label_access_count=0, generated_tokens=0)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 24
  per_unit_rows: true
  milestone: 2026.12.849
  deliverable: results/experiment_10081_v849_ragtruth_data2txt_logits_b.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10078-zero-shift-chunked1024-runtime
    artifact_field: zero_shift_chunked1024_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp10076-ragtruth-data2txt-cohort-authority
    artifact_field: ragtruth_data2txt_cohort_authority_ready_score
    op: ==
    value: 1
  prompt: 'CONTEXT:

    Exp10076 sealed 600 unexposed span- and severity-labeled RAGTruth Data2txt items (3 equal 200-item shards). Exp10078 qualified
    Carnot''s Zero-Shift Unified Chunked-1024 GPU1 runtime (C2: L_pad=1024, n_batch=512, n_ubatch=512, n_ctx=2048, flash_attn=True).

    This task collects Shard B (items 200:400) using the qualified Zero-Shift C2 runtime on GPU1 (CUDA_VISIBLE_DEVICES=1 under
    exclusive GpuLease, frozen unsloth/Qwen3.8-27B-GGUF sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169,
    generated_tokens=0, label_access_count=0).


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/ragtruth_data2txt_logits_a_10080.py (READ-ONLY V849 Shard A reference)

    - python/carnot/reporting/ai2science_logits_shard_10066.py (READ-ONLY passed V848 nested shard_spec anti-TAUTOLOGY reference)

    - python/carnot/reporting/zero_shift_chunked1024_runtime_10078.py (READ-ONLY V849 C2 runtime loader)


    TASK:

    Collect deterministic dual-pass (conditional + unconditional) Zero-Shift C2 (L_pad=1024, n_batch=512, n_ubatch=512, n_ctx=2048)
    GPU1 logits and per-answer-token UTF-8 byte-offset traces for all 200 items in RAGTruth Data2txt Shard B (nested shard_spec
    200:400, 400 collection + 2 spot-check = 402 live forwards, 20 raw float32 .npy logit pairs saved every 10th item, sidecar
    atomic checkpoint resume proving 0.0 diff, 0.0 spot-check max abs logit error, label_access_count=0, generated_tokens=0).
    Never open Exp10076''s TEST180 evaluator vault.

    ANTI-TAUTOLOGY & TELEMETRY DISCIPLINE:

    - Place slice bounds and planned counts strictly inside nested shard_spec (NEVER top-level slice_start, slice_end, shard_item_count,
    or requested_live_forwards).

    - Stamp every gpu_telemetry row with milestone="2026.12.849" and assert it in owned tests.

    - Unit-test synthetic payloads for all three slice ranges (0:200, 200:400, 400:600) AND blocked_no_run against scripts/adversarial_verify.py
    --json asserting flag_count==0.


    Create ONLY new V849-owned files:

    - openspec/capabilities/v849-ragtruth-data2txt-logits-b-10081/spec.md

    - python/carnot/reporting/ragtruth_data2txt_logits_b_10081.py

    - scripts/experiments/experiment_10081_v849_ragtruth_data2txt_logits_b.py

    - tests/python/test_v849_ragtruth_data2txt_logits_b_10081.py


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):

    - Gating checks cover ONLY files created or modified by THIS task plus direct importers (AST inspection). Never modify
    historical_contract_inputs.py or shared modules.

    - Older suites run ONLY in a bounded non-blocking health_run. Wall-clock timing is reported only (never asserted).

    - Emit gate_policy = "current_milestone_only_v1", verdict_class, per_unit_rows alongside rows, gate_check_summary, health_run,
    random_seed (10081), sha256 reproducibility_checksum, structured dict phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:

    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER model load, every
    10 items inside the forward loop (heartbeat <=60s), and between <=200-line file-write chunks.

    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON <10 MB via hashed sidecars. Write all new prose
    in STE100-spirit.

    - Owned tests MUST assert milestone == "2026.12.849", exact task_id, exact experiment_id, integer random_seed, sha256
    reproducibility_checksum, telemetry milestone == "2026.12.849", all 4 severity branches of verifier_check, strict mypy
    --strict clean, primary JSON <10 MB, and 100.0% owned coverage.


    CONCRETE STEPS:

    1. Emit a flushed progress line (`print("[exp10081] phase=...", flush=True)`) at every phase boundary, before and after
    model load, every 10 items inside the forward loop (heartbeat <=60s), and between every <=200-line file-write chunk.

    2. Write openspec/capabilities/v849-ragtruth-data2txt-logits-b-10081/spec.md (REQ-V849-RAG-SHARDB-1..6, SCENARIO-V849-RAG-SHARDB-1..6).

    3. Implement python/carnot/reporting/ragtruth_data2txt_logits_b_10081.py and scripts/experiments/experiment_10081_v849_ragtruth_data2txt_logits_b.py
    using Exp10078''s C2 chunked-512 forward path, recording UTF-8 byte-offset token traces, saving 20 raw .npy pairs, verifying
    atomic sidecar resume (0.0 diff) and 2 spot-check repeats (0.0 diff), keeping primary JSON <10 MB.

    4. Write tests/python/test_v849_ragtruth_data2txt_logits_b_10081.py covering 100.0% owned statements, synthetic adversarial_verify
    tests across all 3 slice ranges (0:200, 200:400, 400:600) plus blocked_no_run, telemetry milestone check, all 4 severity
    branches of verifier_check, primary JSON <10 MB, and fast CPU cold replay.

    5. Execute live GPU1 collection, run all owned gating checks (AST importer, pytest 100.0% coverage, ruff, mypy --strict,
    spec coverage, cold replay, adversarial_verify --json, verdict_row_consistency_lint), run bounded post-gate health_run
    (<=300s), and publish results/experiment_10081_v849_ragtruth_data2txt_logits_b.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10081), task_id ("exp10081-ragtruth-data2txt-logits-b"), milestone ("2026.12.849"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10081), reproducibility_checksum, inference_substrate, inference_substrate_class
    ("model_load_no_generation"), MODEL_SPECS (["unsloth/Qwen3.8-27B-GGUF"]), target_model, generated_tokens (0), label_access_count
    (0), verifier_is_oracle (false), shard_spec, total_live_forwards (402), raw_archive_pair_count (20), spot_check_max_abs_logit_error
    (0.0), checkpoint_resume_max_abs_diff (0.0), gpu_monitor_available, concurrent_model_count (1), runner_selection ("single_gpu_leased_gpu1"),
    gpu_telemetry, phase_timings_s, task_timestamps, task_clock_reference, runner_identity, health_run, ragtruth_data2txt_logits_b_ready_score,
    shard_features_reference, token_traces_reference, raw_archive_manifest_reference, rows, per_unit_rows, owned_statement_coverage,
    gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10081_v849_ragtruth_data2txt_logits_b.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.

    '
  prior_failures: &id001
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
- id: exp10082-ragtruth-data2txt-logits-c
  title: 'Exp10082: Collect TAUTOLOGY-clean deterministic dual-pass Zero-Shift Chunked-1024 (C2: L_pad=1024, n_batch=512,
    n_ubatch=512) frozen Qwen3.8-27B GPU1 logits + UTF-8 byte-offset token traces for RAGTruth Data2txt Shard C (nested shard_spec
    400:600, 200 items, 400 collection + 2 spot-check = 402 live forwards, 20 raw .npy pairs, sidecar atomic resume 0.0 diff,
    0.0 spot-check error, label_access_count=0, generated_tokens=0)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 24
  per_unit_rows: true
  milestone: 2026.12.849
  deliverable: results/experiment_10082_v849_ragtruth_data2txt_logits_c.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10078-zero-shift-chunked1024-runtime
    artifact_field: zero_shift_chunked1024_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp10076-ragtruth-data2txt-cohort-authority
    artifact_field: ragtruth_data2txt_cohort_authority_ready_score
    op: ==
    value: 1
  prompt: 'CONTEXT:

    Exp10076 sealed 600 unexposed span- and severity-labeled RAGTruth Data2txt items (3 equal 200-item shards). Exp10078 qualified
    Carnot''s Zero-Shift Unified Chunked-1024 GPU1 runtime (C2: L_pad=1024, n_batch=512, n_ubatch=512, n_ctx=2048, flash_attn=True).

    This task collects Shard C (items 400:600) using the qualified Zero-Shift C2 runtime on GPU1 (CUDA_VISIBLE_DEVICES=1 under
    exclusive GpuLease, frozen unsloth/Qwen3.8-27B-GGUF sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169,
    generated_tokens=0, label_access_count=0).


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/ragtruth_data2txt_logits_a_10080.py (READ-ONLY V849 Shard A reference)

    - python/carnot/reporting/ai2science_logits_shard_10066.py (READ-ONLY passed V848 nested shard_spec anti-TAUTOLOGY reference)

    - python/carnot/reporting/zero_shift_chunked1024_runtime_10078.py (READ-ONLY V849 C2 runtime loader)


    TASK:

    Collect deterministic dual-pass (conditional + unconditional) Zero-Shift C2 (L_pad=1024, n_batch=512, n_ubatch=512, n_ctx=2048)
    GPU1 logits and per-answer-token UTF-8 byte-offset traces for all 200 items in RAGTruth Data2txt Shard C (nested shard_spec
    400:600, 400 collection + 2 spot-check = 402 live forwards, 20 raw float32 .npy logit pairs saved every 10th item, sidecar
    atomic checkpoint resume proving 0.0 diff, 0.0 spot-check max abs logit error, label_access_count=0, generated_tokens=0).
    Never open Exp10076''s TEST180 evaluator vault.

    ANTI-TAUTOLOGY & TELEMETRY DISCIPLINE:

    - Place slice bounds and planned counts strictly inside nested shard_spec (NEVER top-level slice_start, slice_end, shard_item_count,
    or requested_live_forwards).

    - Stamp every gpu_telemetry row with milestone="2026.12.849" and assert it in owned tests.

    - Unit-test synthetic payloads for all three slice ranges (0:200, 200:400, 400:600) AND blocked_no_run against scripts/adversarial_verify.py
    --json asserting flag_count==0.


    Create ONLY new V849-owned files:

    - openspec/capabilities/v849-ragtruth-data2txt-logits-c-10082/spec.md

    - python/carnot/reporting/ragtruth_data2txt_logits_c_10082.py

    - scripts/experiments/experiment_10082_v849_ragtruth_data2txt_logits_c.py

    - tests/python/test_v849_ragtruth_data2txt_logits_c_10082.py


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):

    - Gating checks cover ONLY files created or modified by THIS task plus direct importers (AST inspection). Never modify
    historical_contract_inputs.py or shared modules.

    - Older suites run ONLY in a bounded non-blocking health_run. Wall-clock timing is reported only (never asserted).

    - Emit gate_policy = "current_milestone_only_v1", verdict_class, per_unit_rows alongside rows, gate_check_summary, health_run,
    random_seed (10082), sha256 reproducibility_checksum, structured dict phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:

    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER model load, every
    10 items inside the forward loop (heartbeat <=60s), and between <=200-line file-write chunks.

    - Stop measurement by 3300s within the 4800s hard cap. Keep primary JSON <10 MB via hashed sidecars. Write all new prose
    in STE100-spirit.

    - Owned tests MUST assert milestone == "2026.12.849", exact task_id, exact experiment_id, integer random_seed, sha256
    reproducibility_checksum, telemetry milestone == "2026.12.849", all 4 severity branches of verifier_check, strict mypy
    --strict clean, primary JSON <10 MB, and 100.0% owned coverage.


    CONCRETE STEPS:

    1. Emit a flushed progress line (`print("[exp10082] phase=...", flush=True)`) at every phase boundary, before and after
    model load, every 10 items inside the forward loop (heartbeat <=60s), and between every <=200-line file-write chunk.

    2. Write openspec/capabilities/v849-ragtruth-data2txt-logits-c-10082/spec.md (REQ-V849-RAG-SHARDC-1..6, SCENARIO-V849-RAG-SHARDC-1..6).

    3. Implement python/carnot/reporting/ragtruth_data2txt_logits_c_10082.py and scripts/experiments/experiment_10082_v849_ragtruth_data2txt_logits_c.py
    using Exp10078''s C2 chunked-512 forward path, recording UTF-8 byte-offset token traces, saving 20 raw .npy pairs, verifying
    atomic sidecar resume (0.0 diff) and 2 spot-check repeats (0.0 diff), keeping primary JSON <10 MB.

    4. Write tests/python/test_v849_ragtruth_data2txt_logits_c_10082.py covering 100.0% owned statements, synthetic adversarial_verify
    tests across all 3 slice ranges (0:200, 200:400, 400:600) plus blocked_no_run, telemetry milestone check, all 4 severity
    branches of verifier_check, primary JSON <10 MB, and fast CPU cold replay.

    5. Execute live GPU1 collection, run all owned gating checks (AST importer, pytest 100.0% coverage, ruff, mypy --strict,
    spec coverage, cold replay, adversarial_verify --json, verdict_row_consistency_lint), run bounded post-gate health_run
    (<=300s), and publish results/experiment_10082_v849_ragtruth_data2txt_logits_c.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10082), task_id ("exp10082-ragtruth-data2txt-logits-c"), milestone ("2026.12.849"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10082), reproducibility_checksum, inference_substrate, inference_substrate_class
    ("model_load_no_generation"), MODEL_SPECS (["unsloth/Qwen3.8-27B-GGUF"]), target_model, generated_tokens (0), label_access_count
    (0), verifier_is_oracle (false), shard_spec, total_live_forwards (402), raw_archive_pair_count (20), spot_check_max_abs_logit_error
    (0.0), checkpoint_resume_max_abs_diff (0.0), gpu_monitor_available, concurrent_model_count (1), runner_selection ("single_gpu_leased_gpu1"),
    gpu_telemetry, phase_timings_s, task_timestamps, task_clock_reference, runner_identity, health_run, ragtruth_data2txt_logits_c_ready_score,
    shard_features_reference, token_traces_reference, raw_archive_manifest_reference, rows, per_unit_rows, owned_statement_coverage,
    gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10082_v849_ragtruth_data2txt_logits_c.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.

    '
  prior_failures: *id001
- id: exp10083-ragtruth-data2txt-admission
  title: 'Exp10083: Admit all 600 unexposed span- & severity-labeled RAGTruth Data2txt Zero-Shift C2 items across Shards A/B/C
    (Exp10080-Exp10082), cold-recompute all 60 raw .npy pairs in float64 (diff<=1e-12), derive symmetric CGM + Semantic/Spilled/
    CORTEX/GURI/SHARS/PACE/Yamada-Arase/CAELUM-matchability features & UTF-8 token traces with zero label access, and publish
    hashed static/online views'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.849
  deliverable: results/experiment_10083_v849_ragtruth_data2txt_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10076-ragtruth-data2txt-cohort-authority
    artifact_field: ragtruth_data2txt_cohort_authority_ready_score
    op: ==
    value: 1
  - upstream: exp10080-ragtruth-data2txt-logits-a
    artifact_field: ragtruth_data2txt_logits_a_ready_score
    op: ==
    value: 1
  - upstream: exp10081-ragtruth-data2txt-logits-b
    artifact_field: ragtruth_data2txt_logits_b_ready_score
    op: ==
    value: 1
  - upstream: exp10082-ragtruth-data2txt-logits-c
    artifact_field: ragtruth_data2txt_logits_c_ready_score
    op: ==
    value: 1
  prompt: 'CONTEXT:

    Exp10080-Exp10082 collected deterministic dual-pass Zero-Shift C2 (L_pad=1024, n_batch=512) GPU1 logits and UTF-8 byte-offset
    token traces for all 600 RAGTruth Data2txt items sealed in Exp10076.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/codeagent_admission_10039.py (READ-ONLY passed V846 span + token-trace admission reference)

    - python/carnot/reporting/ai2science_admission_10068.py (READ-ONLY passed V848 admission reference)


    TASK:

    Authenticate Exp10076 and Exp10080-Exp10082, admit all 600 unique-source RAGTruth Data2txt items (0 missing, 0 duplicates,
    label_access_count=0, TEST180 vault strictly unopened), cold-recompute all 60 raw .npy logit pairs in float64 verifying
    max_abs_recompute_diff<=1e-12, derive all item-level features (localized contrastive energy, probability/length controls,
    symmetric CGM semantic vs prob features, Semantic-Energy, Spilled-Energy, CORTEX, GURI, SHARS, PACE, Yamada-Arase input
    predictability, CAELUM epistemic-aleatoric matchability proxies [2611.10738]) plus UTF-8 byte-offset token traces, and
    publish hashed static and online view sidecars (<10 MB primary JSON).


    Create ONLY new V849-owned files:

    - openspec/capabilities/v849-ragtruth-data2txt-admission-10083/spec.md

    - python/carnot/reporting/ragtruth_data2txt_admission_10083.py

    - scripts/experiments/experiment_10083_v849_ragtruth_data2txt_admission.py

    - tests/python/test_v849_ragtruth_data2txt_admission_10083.py


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):

    - Gating checks cover ONLY files created or modified by THIS task plus direct importers (AST inspection). Never modify
    historical_contract_inputs.py or shared modules.

    - Older suites run ONLY in a bounded non-blocking health_run. Wall-clock timing is reported only (never asserted).

    - Emit gate_policy = "current_milestone_only_v1", verdict_class, per_unit_rows alongside rows, gate_check_summary, health_run,
    random_seed (10083), sha256 reproducibility_checksum, structured dict phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:

    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER raw .npy cold
    recomputation and subprocesses, and between <=200-line file-write chunks.

    - Keep primary JSON <10 MB via hashed sidecars. Write all new prose in STE100-spirit.

    - Owned tests MUST assert milestone == "2026.12.849", exact task_id, exact experiment_id, integer random_seed, sha256
    reproducibility_checksum, all 4 severity branches of verifier_check, strict mypy --strict clean, primary JSON <10 MB,
    and 100.0% owned coverage.


    CONCRETE STEPS:

    1. Emit a flushed progress line (`print("[exp10083] phase=...", flush=True)`) at every phase boundary, before and after
    raw .npy cold recomputation and subprocesses, and between every <=200-line file-write chunk.

    2. Write openspec/capabilities/v849-ragtruth-data2txt-admission-10083/spec.md (REQ-V849-RAG-ADMIT-1..6, SCENARIO-V849-RAG-ADMIT-1..6).

    3. Implement python/carnot/reporting/ragtruth_data2txt_admission_10083.py and scripts/experiments/experiment_10083_v849_ragtruth_data2txt_admission.py
    authenticating all 4 upstream artifacts, cold-recomputing all 60 .npy pairs in float64 (<=1e-12), verifying UTF-8 token-trace
    byte alignment, and writing hashed static/online view sidecars.

    4. Write tests/python/test_v849_ragtruth_data2txt_admission_10083.py covering 100.0% owned statements, milestone/seed/checksum,
    all 4 severity branches of verifier_check, primary JSON <10 MB, and outside-checkout cold replay.

    5. Run all owned gating checks (AST importer, pytest 100.0% coverage, ruff, mypy --strict, spec coverage, cold replay,
    adversarial_verify --json, verdict_row_consistency_lint), run bounded post-gate health_run (<=300s), and publish results/experiment_10083_v849_ragtruth_data2txt_admission.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10083), task_id ("exp10083-ragtruth-data2txt-admission"), milestone ("2026.12.849"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10083), reproducibility_checksum, inference_substrate, inference_substrate_class
    ("no_model_load"), MODEL_SPECS ([]), target_model, generated_tokens (0), label_access_count (0), evaluator_vault_unopened
    (true), verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference, runner_identity, health_run,
    ragtruth_data2txt_admission_ready_score, admitted_item_count (600), recomputed_raw_pair_count (60), max_abs_recompute_diff,
    static_view_reference, online_view_reference, token_trace_view_reference, rows, per_unit_rows, owned_statement_coverage,
    gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10083_v849_ragtruth_data2txt_admission.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.

    '
  prior_failures:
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
- id: exp10084-ragtruth-data2txt-prospective-energy
  title: 'Exp10084: Fit and seal 27 prospective RAGTruth Data2txt item arms (10 in-domain incl. localized_contrastive_energy,
    probability_length_rich, combined_rich, symmetric cgm_semantic_energy vs cgm_prob_control, touckan_energy [2610.29909],
    kan_tsl_energy, svgp_kan_energy, legacy_raw_energy, length_only + 17 unchanged zero-shot heads from all 16 retained authorities
    Exp10069 ARC-Challenge through Exp9799 General) plus 3 token/span heads on TRAIN240/CAL180 with Severity-Weighted CTRC
    (2612.11636/2502.20285), CFC-PAC (2603.27403), CAELUM (2611.10738), SCRC-I (2512.12844), BB-CRC/RBWA-CRC (2509.23007),
    BCEA (2606.16667), Betting e-CRC (2606.29054), SLICE (2610.13855), Pure-CAL180 FST-CP, and 3-Way Span-FDR (e-BH/Smoothed-CT/CiteGuard)'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 16
  per_unit_rows: true
  milestone: 2026.12.849
  deliverable: results/experiment_10084_v849_ragtruth_data2txt_prospective_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10083-ragtruth-data2txt-admission
    artifact_field: ragtruth_data2txt_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10075-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  - upstream: exp10075-contract
    artifact_field: v848_ai2science_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10075-contract
    artifact_field: v846_codeagent_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10075-contract
    artifact_field: v845_truthfulqa_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10075-contract
    artifact_field: v844_wiki_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10075-contract
    artifact_field: v842_acl_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10075-contract
    artifact_field: v840_mmlupro_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10075-contract
    artifact_field: v838_nlifever_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10075-contract
    artifact_field: v837_tool_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10075-contract
    artifact_field: v836_readme_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10075-contract
    artifact_field: v835_summ_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10075-contract
    artifact_field: v834_gsmplus_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10075-contract
    artifact_field: v833_prmbench_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10075-contract
    artifact_field: v831_fever_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10075-contract
    artifact_field: v830_qa_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10075-contract
    artifact_field: v829_dialogue_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10075-contract
    artifact_field: v828_general_heads_retained_score
    op: ==
    value: 1
  prompt: 'CONTEXT:

    Exp10083 admitted all 600 Zero-Shift C2 RAGTruth Data2txt items (TRAIN240/CAL180/TEST180) with UTF-8 token traces and
    zero TEST180 label access.

    This task fulfills the CLAUDE.md Energy-Based Calibrated-Decision Training Floor strictly on TRAIN240/CAL180 without touching
    TEST180 labels or spans.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/ai2science_prospective_energy_10069.py (READ-ONLY passed V848 SCRC-I/CTRC/BB-CRC/BCEA/e-CRC/SLICE
    reference)

    - python/carnot/reporting/codeagent_prospective_energy_10040.py (READ-ONLY passed V846 token/span & Betting e-BH/Smoothed-CT/CiteGuard
    reference)


    TASK:

    Fit and cryptographically seal all 27 prospective RAGTruth Data2txt item arms (10 in-domain + 17 unchanged zero-shot heads
    from all 16 retained authorities Exp10069 ARC-Challenge through Exp9799 General) plus 3 token/span heads (token_contrastive_energy,
    token_prob_entropy, token_combined) strictly on TRAIN240/CAL180 with TEST180 labels and spans strictly unopened (test_label_access_count=0).
    Calibrate strictly on Pure-CAL180: (1) Severity-Weighted CTRC upper-tail CVaR (arXiv:2612.11636 / 2502.20285, weighting
    Evident errors 2.0 vs Subtle errors 1.0); (2) CFC-PAC feature-conditional conformal thresholds (arXiv:2603.27403); (3)
    CAELUM matchability-aware abstention scores (arXiv:2611.10738); (4) SCRC-I (2512.12844), BB-CRC/RBWA-CRC (2509.23007),
    BCEA 3-way (2606.16667), Betting e-CRC + Kotte feasibility floor (2606.29054), SLICE (2610.13855), and Pure-CAL180 FST-CP
    (n_min=29); (5) 3-way Span-FDR (Betting e-BH [2509.13130] vs Smoothed-CT [2611.27315] vs discrete CiteGuard). Offload
    fitted_heads and sealed TEST180 predictions to hashed sidecars (<10 MB primary JSON).


    Create ONLY new V849-owned files:

    - openspec/capabilities/v849-ragtruth-data2txt-prospective-energy-10084/spec.md

    - python/carnot/reporting/ragtruth_data2txt_prospective_energy_10084.py

    - scripts/experiments/experiment_10084_v849_ragtruth_data2txt_prospective_energy.py

    - tests/python/test_v849_ragtruth_data2txt_prospective_energy_10084.py


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):

    - Gating checks cover ONLY files created or modified by THIS task plus direct importers (AST inspection). Never modify
    historical_contract_inputs.py or shared modules.

    - Older suites run ONLY in a bounded non-blocking health_run. Wall-clock timing is reported only (never asserted).

    - Emit gate_policy = "current_milestone_only_v1", verdict_class, per_unit_rows alongside rows, gate_check_summary, health_run,
    random_seed (10084), sha256 reproducibility_checksum, structured dict phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:

    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER fitting/calibration
    and subprocesses, and between <=200-line file-write chunks.

    - Keep primary JSON <10 MB via hashed sidecars. Write all new prose in STE100-spirit.

    - Owned tests MUST assert milestone == "2026.12.849", exact task_id, exact experiment_id, integer random_seed, sha256
    reproducibility_checksum, all 4 severity branches of verifier_check, strict mypy --strict clean, primary JSON <10 MB,
    and 100.0% owned coverage.


    CONCRETE STEPS:

    1. Emit a flushed progress line (`print("[exp10084] phase=...", flush=True)`) at every phase boundary, before and after
    model fitting/calibration and subprocesses, and between every <=200-line file-write chunk.

    2. Write openspec/capabilities/v849-ragtruth-data2txt-prospective-energy-10084/spec.md (REQ-V849-RAG-STATIC-1..6, SCENARIO-V849-RAG-STATIC-1..6).

    3. Implement python/carnot/reporting/ragtruth_data2txt_prospective_energy_10084.py and scripts/experiments/experiment_10084_v849_ragtruth_data2txt_prospective_energy.py
    authenticating Exp10083 and all 16 retained head authorities, fitting all 27 item heads + 3 token/span heads on TRAIN240,
    calibrating all conformal/severity/span-FDR rules on Pure-CAL180, and sealing TEST180 predictions.

    4. Write tests/python/test_v849_ragtruth_data2txt_prospective_energy_10084.py covering 100.0% owned statements, zero TEST180
    label access, milestone/seed/checksum, all 4 severity branches of verifier_check, primary JSON <10 MB, and outside-checkout
    cold replay.

    5. Run all owned gating checks (AST importer, pytest 100.0% coverage, ruff, mypy --strict, spec coverage, cold replay,
    adversarial_verify --json, verdict_row_consistency_lint), run bounded post-gate health_run (<=300s), and publish results/experiment_10084_v849_ragtruth_data2txt_prospective_energy.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10084), task_id ("exp10084-ragtruth-data2txt-prospective-energy"), milestone ("2026.12.849"), gate_policy
    ("current_milestone_only_v1"), honest_verdict, verdict_class, random_seed (10084), reproducibility_checksum, inference_substrate,
    inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model, generated_tokens (0), test_label_access_count
    (0), evaluator_vault_unopened (true), verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, health_run, ragtruth_data2txt_static_predictions_ready_score, head_count (27), token_head_count (3),
    fitted_heads_reference, static_predictions_reference, prediction_seal_reference, rows, per_unit_rows, owned_statement_coverage,
    gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10084_v849_ragtruth_data2txt_prospective_energy.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.

    '
  prior_failures:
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
- id: exp10085-ragtruth-data2txt-shifted-self-learning
  title: 'Exp10085: Run TAUTOLOGY-clean cross-runtime FR-11 shifted continuous self-learning (V835 HaluEval/summ L_pad=512
    C0 prior vs V844 lettucedetect-wikipedia L_pad=1024 C3 prior -> RAGTruth Data2txt Zero-Shift C2 STREAM240, 8 delayed blocks
    of 30) testing whether Zero-Shift C2 eliminates C0->1024 runtime shift, with KAN-CL (2605.12306), non-interfering CFC-PAC/CAELUM/
    Severity-CTRC/SCRC-I/CSA/BB-CRC/BCEA/SLICE/e-GAI/CARE/PACE shadows (0.0 diff), and real E2E-020 exit-73 recovery (0.0
    diff)'
  phase: 3
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 16
  per_unit_rows: true
  milestone: 2026.12.849
  deliverable: results/experiment_10085_v849_ragtruth_data2txt_shifted_self_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10083-ragtruth-data2txt-admission
    artifact_field: ragtruth_data2txt_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10075-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  - upstream: exp10075-contract
    artifact_field: v835_summ_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10075-contract
    artifact_field: v844_wiki_heads_retained_score
    op: ==
    value: 1
  prompt: 'CONTEXT:

    Exp10064 proved C2=(1024,512) has 0.0 logit shift vs C0=(512,512) while C3=(1024,1024) has a +15.8917 logit shift. Exp10083
    admitted 600 Zero-Shift C2 RAGTruth Data2txt items (STREAM240 from TRAIN240, strictly disjoint from unopened TEST180).

    This FR-11 continuous self-learning experiment directly compares transferring a C0 (L_pad=512) grounded synthesis prior
    (V835 HaluEval/summ) vs a C3 (L_pad=1024) grounded synthesis prior (V844 lettucedetect-wikipedia) onto the Zero-Shift
    C2 RAGTruth Data2txt stream.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/ai2science_shifted_self_learning_10070.py (READ-ONLY passed V848 FR-11 shifted learning reference)

    - python/carnot/reporting/codeagent_shifted_self_learning_10041.py (READ-ONLY passed V846 cross-length learning reference)


    TASK:

    Run TAUTOLOGY-clean causal delayed-block FR-11 shifted continuous self-learning over RAGTruth Data2txt STREAM240 (8 delayed
    blocks of 30 items from TRAIN240; predict before feedback; TEST180 vault strictly unopened, test_label_access_count=0)
    from TWO priors: V835 HaluEval/summ (L_pad=512 C0) and V844 lettucedetect-wikipedia (L_pad=1024 C3). Track frozen priors,
    KAN-CL (2605.12306) continual spline adaptation, spline refit, and matched online probability/length controls; run non-interfering
    diagnostic shadows (CFC-PAC, CAELUM, Severity-CTRC, SCRC-I, CSA, BB-CRC, BCEA, SLICE, e-GAI, CARE, PACE) proving 0.0 interference
    diff; execute real E2E-020 crash-resume recovery (child exits 73 mid-stream, resumes from atomic checkpoint proving 0.0
    diff); seal final adapted heads for Exp10086.


    Create ONLY new V849-owned files:

    - openspec/capabilities/v849-ragtruth-data2txt-shifted-self-learning-10085/spec.md

    - python/carnot/reporting/ragtruth_data2txt_shifted_self_learning_10085.py

    - scripts/experiments/experiment_10085_v849_ragtruth_data2txt_shifted_self_learning.py

    - tests/python/test_v849_ragtruth_data2txt_shifted_self_learning_10085.py


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):

    - Gating checks cover ONLY files created or modified by THIS task plus direct importers (AST inspection). Never modify
    historical_contract_inputs.py or shared modules.

    - Older suites run ONLY in a bounded non-blocking health_run. Wall-clock timing is reported only (never asserted).

    - Emit gate_policy = "current_milestone_only_v1", verdict_class, per_unit_rows alongside rows, gate_check_summary, health_run,
    random_seed (10085), sha256 reproducibility_checksum, structured dict phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:

    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER stream blocks
    and E2E-020 subprocesses, and between <=200-line file-write chunks.

    - Keep primary JSON <10 MB via hashed sidecars. Write all new prose in STE100-spirit.

    - Owned tests MUST assert milestone == "2026.12.849", exact task_id, exact experiment_id, integer random_seed, sha256
    reproducibility_checksum, all 4 severity branches of verifier_check, strict mypy --strict clean, primary JSON <10 MB,
    and 100.0% owned coverage.


    CONCRETE STEPS:

    1. Emit a flushed progress line (`print("[exp10085] phase=...", flush=True)`) at every phase boundary, before and after
    online stream blocks and E2E-020 recovery subprocesses, and between every <=200-line file-write chunk.

    2. Write openspec/capabilities/v849-ragtruth-data2txt-shifted-self-learning-10085/spec.md (REQ-V849-RAG-ONLINE-1..6, SCENARIO-V849-RAG-ONLINE-1..6).

    3. Implement python/carnot/reporting/ragtruth_data2txt_shifted_self_learning_10085.py and scripts/experiments/experiment_10085_v849_ragtruth_data2txt_shifted_self_learning.py
    running both prior trajectories, proving 0.0 shadow interference and 0.0 E2E-020 exit-73 recovery diff, and sealing online
    TEST180 predictions.

    4. Write tests/python/test_v849_ragtruth_data2txt_shifted_self_learning_10085.py covering 100.0% owned statements, zero
    TEST180 label access, milestone/seed/checksum, all 4 severity branches of verifier_check, primary JSON <10 MB, and outside-checkout
    cold replay.

    5. Run all owned gating checks (AST importer, pytest 100.0% coverage, ruff, mypy --strict, spec coverage, cold replay,
    adversarial_verify --json, verdict_row_consistency_lint), run bounded post-gate health_run (<=300s), and publish results/experiment_10085_v849_ragtruth_data2txt_shifted_self_learning.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10085), task_id ("exp10085-ragtruth-data2txt-shifted-self-learning"), milestone ("2026.12.849"), gate_policy
    ("current_milestone_only_v1"), honest_verdict, verdict_class, random_seed (10085), reproducibility_checksum, inference_substrate,
    inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model, generated_tokens (0), test_label_access_count
    (0), evaluator_vault_unopened (true), verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, health_run, ragtruth_data2txt_online_predictions_ready_score, stream_item_count (240), shadow_interference_max_abs_diff
    (0.0), e2e_020_recovery_exit_code (73), e2e_020_recovery_max_abs_diff (0.0), online_predictions_reference, online_seal_reference,
    rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10085_v849_ragtruth_data2txt_shifted_self_learning.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.

    '
  prior_failures:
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
- id: exp10086-ragtruth-data2txt-decision-audit
  title: 'Exp10086: Authenticate Exp10084/Exp10085 seals, open Exp10076 RAGTruth Data2txt TEST180 labels, human spans & Evident
    vs Subtle severity vault once (N=180, 10,000 paired bootstrap draws, seed=10076, strictly <10 MB primary JSON via hashed
    sidecars), auditing Third-Family GAP-ORACLE-DISTINCT, combined_rich fusion, symmetric CGM, Evident vs Subtle Severity
    & Severity-CTRC (2612.11636/2502.20285), CFC-PAC (2603.27403), CAELUM (2611.10738), SCRC-I/BB-CRC/BCEA/e-CRC/SLICE/FST-CP,
    3-way Span-FDR (e-BH/Smoothed-CT/CiteGuard), official-vs-train strata, 16-source C0-vs-C3 transfer onto Zero-Shift C2,
    and shifted learning'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 16
  per_unit_rows: true
  milestone: 2026.12.849
  deliverable: results/experiment_10086_v849_ragtruth_data2txt_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10083-ragtruth-data2txt-admission
    artifact_field: ragtruth_data2txt_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10084-ragtruth-data2txt-prospective-energy
    artifact_field: ragtruth_data2txt_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp10085-ragtruth-data2txt-shifted-self-learning
    artifact_field: ragtruth_data2txt_online_predictions_ready_score
    op: ==
    value: 1
  prompt: 'CONTEXT:

    Exp10084 and Exp10085 sealed all 27 static item arms, 3 token/span arms, and cross-runtime online self-learning predictions
    on RAGTruth Data2txt without ever touching Exp10076''s TEST180 evaluator vault.

    In V848, Exp10071 wrote a 47.4 MB primary JSON by inlining bulky per-arm/per-draw conformal tables. Exp10086 enforces
    a strict <10 MB primary JSON cap by offloading detailed per-arm conformal/span/bootstrap tables to hashed sidecars.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/ai2science_decision_audit_10071.py (READ-ONLY passed V848 SCRC-I/CTRC/BB-CRC/BCEA/e-CRC audit
    reference)

    - python/carnot/reporting/codeagent_decision_audit_10042.py (READ-ONLY passed V846 token/span & 3-way Span-FDR reference)


    TASK:

    Authenticate Exp10083, Exp10084, and Exp10085 seals BEFORE opening Exp10076''s RAGTruth Data2txt TEST180 evaluator vault
    once (N=180, 10,000 paired bootstrap draws, seed=10076; record monotonic timestamps proving seal authentication strictly
    precedes label opening). Audit: (1) primary GAP-ORACLE-DISTINCT (localized_contrastive_energy vs probability_length_rich,
    joint AUROC & Brier CI95 excluding 0 required for positive; secondary tests cannot rescue primary); (2) incremental energy
    fusion (combined_rich vs probability_length_rich); (3) symmetric CGM (cgm_semantic_energy vs cgm_prob_control); (4) Evident
    vs Subtle hallucination severity strata and Severity-Weighted CTRC (arXiv:2612.11636 / 2502.20285); (5) CFC-PAC (2603.27403),
    CAELUM (2611.10738), SCRC-I, BB-CRC/RBWA-CRC, BCEA 3-way, Betting e-CRC + Kotte feasibility floor, SLICE, and Pure-CAL180
    FST-CP; (6) token/span localization & 3-way Span-FDR (Betting e-BH vs Smoothed-CT vs CiteGuard); (7) official-test vs
    disjoint-train strata, source-model strata, TRACT length tertiles, 16-source zero-shot transfer (contrasting C0 vs C3
    priors on Zero-Shift C2!), and shifted self-learning. Enforce primary JSON strictly <10 MB via hashed sidecars.


    Create ONLY new V849-owned files:

    - openspec/capabilities/v849-ragtruth-data2txt-decision-audit-10086/spec.md

    - python/carnot/reporting/ragtruth_data2txt_decision_audit_10086.py

    - scripts/experiments/experiment_10086_v849_ragtruth_data2txt_decision_audit.py

    - tests/python/test_v849_ragtruth_data2txt_decision_audit_10086.py


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):

    - Gating checks cover ONLY files created or modified by THIS task plus direct importers (AST inspection). Never modify
    historical_contract_inputs.py or shared modules.

    - Older suites run ONLY in a bounded non-blocking health_run. Wall-clock timing is reported only (never asserted).

    - Emit gate_policy = "current_milestone_only_v1", verdict_class, per_unit_rows alongside rows, gate_check_summary, health_run,
    random_seed (10086), sha256 reproducibility_checksum, structured dict phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:

    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER bootstrap/span
    computation and subprocesses, and between <=200-line file-write chunks.

    - Keep primary JSON strictly <10 MB via hashed sidecars. Write all new prose in STE100-spirit.

    - Owned tests MUST assert milestone == "2026.12.849", exact task_id, exact experiment_id, integer random_seed, sha256
    reproducibility_checksum, all 4 severity branches of verifier_check, strict mypy --strict clean, primary JSON <10 MB,
    and 100.0% owned coverage.


    CONCRETE STEPS:

    1. Emit a flushed progress line (`print("[exp10086] phase=...", flush=True)`) at every phase boundary, before and after
    bootstrap/span computation and subprocesses, and between every <=200-line file-write chunk.

    2. Write openspec/capabilities/v849-ragtruth-data2txt-decision-audit-10086/spec.md (REQ-V849-RAG-AUDIT-1..6, SCENARIO-V849-RAG-AUDIT-1..6).

    3. Implement python/carnot/reporting/ragtruth_data2txt_decision_audit_10086.py and scripts/experiments/experiment_10086_v849_ragtruth_data2txt_decision_audit.py
    authenticating seals first, opening TEST180 once, running 10,000 paired bootstrap draws with Holm-Bonferroni multiplicity
    on secondary contrasts, offloading bulky per-arm tables to hashed sidecars so primary JSON <10 MB.

    4. Write tests/python/test_v849_ragtruth_data2txt_decision_audit_10086.py covering 100.0% owned statements, seal-before-open
    ordering, primary JSON <10 MB assertion, milestone/seed/checksum, all 4 severity branches of verifier_check, and outside-checkout
    cold replay.

    5. Run all owned gating checks (AST importer, pytest 100.0% coverage, ruff, mypy --strict, spec coverage, cold replay,
    adversarial_verify --json, verdict_row_consistency_lint), run bounded post-gate health_run (<=300s), and publish results/experiment_10086_v849_ragtruth_data2txt_decision_audit.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10086), task_id ("exp10086-ragtruth-data2txt-decision-audit"), milestone ("2026.12.849"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10086), reproducibility_checksum, inference_substrate, inference_substrate_class
    ("no_model_load"), MODEL_SPECS ([]), target_model, generated_tokens (0), verifier_is_oracle (false), seals_authenticated_before_label_open
    (true), evaluator_vault_opened (true), test180_label_open_count (1), test_item_count (180), bootstrap_draws (10000), bootstrap_seed
    (10076), phase_timings_s, task_timestamps, task_clock_reference, runner_identity, health_run, ragtruth_data2txt_audit_complete_score,
    primary_gap_oracle_distinct_summary, combined_rich_fusion_summary, secondary_cgm_summary, severity_evident_vs_subtle_summary,
    token_span_and_fdr_summary, conformal_certification_summary, sixteen_source_transfer_summary, shifted_self_learning_audit_summary,
    compact_sidecar_references, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10086_v849_ragtruth_data2txt_decision_audit.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.

    '
  prior_failures:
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
- id: exp10087-seventeen-benchmark-regime-synthesis
  title: 'Exp10087: Execute SHA256-authenticated, read-only 17-benchmark cross-domain, cross-runtime (C0 L_pad=512 k=13 vs
    C3 L_pad=1024 k=3 vs Zero-Shift C2 k=1), severity-aware & incremental energy-fusion synthesis (V828-V849, N=4,760 sealed
    TEST items, label_access_count=0): integrate Exp10086 RAGTruth Data2txt (third independent provenance family, span k=5,
    CGM k=6, combined_rich k=15, Evident vs Subtle Severity-CTRC) & Exp10078 Zero-Shift C2 vs C3 CPU fp32 ground-truth reference
    audit, update Mycelium strata (zero singletons), leave-one-out sensitivity, and 17x17 transfer matrix'
  phase: 4
  track: synthesis
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.849
  deliverable: results/experiment_10087_v849_seventeen_benchmark_regime_synthesis.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10075-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  - upstream: exp10078-zero-shift-chunked1024-runtime
    artifact_field: zero_shift_chunked1024_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp10086-ragtruth-data2txt-decision-audit
    artifact_field: ragtruth_data2txt_audit_complete_score
    op: ==
    value: 1
  prompt: 'CONTEXT:

    V848 Exp10073 (sha256:bae276b244a01ef24d8f9ab3504f58f5a2c053b7114ffeb92d6b57d2b778c82b) synthesized all 16 benchmarks
    (N=4,580, zero singleton Mycelium strata). V849 adds Carnot''s 17th sealed benchmark (Exp10086 RAGTruth Data2txt, N=180,
    opening a third independent grounded provenance family with human spans and Evident vs Subtle severity) executed on Carnot''s
    first Zero-Shift Unified Chunked-1024 runtime (Exp10078 C2, including its causal C2 vs C3 CPU fp32 reference audit).


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/sixteen_benchmark_regime_synthesis_10073.py (READ-ONLY passed V848 16-benchmark synthesis reference)

    - scripts/experiments/experiment_10073_v848_sixteen_benchmark_regime_synthesis.py (READ-ONLY)


    TASK:

    Execute a strictly read-only, SHA256-authenticated, pure-CPU 17-benchmark meta-synthesis (V828-V849, N=4,760 sealed TEST
    items, label_access_count=0, evaluator_vault_opened=false): (1) DerSimonian-Laird random-effects meta-analyses for primary
    standalone localized_contrastive_energy (k=17), combined_rich incremental energy fusion (k=15), and symmetric CGM (k=6);
    (2) Mycelium typology & independent-provenance-family stratification (HaluEval vs lettucedetect vs RAGTruth vs FEVER/Math/MCQA,
    zero singleton strata); (3) Cross-runtime regime audit (C0 L_pad=512 k=13 vs C3 L_pad=1024 k=3 vs Zero-Shift C2 k=1) integrating
    Exp10064 4-cell factorial and Exp10078 C2 vs C3 CPU fp32 ground-truth audit; (4) 5-corpus Span-FDR synthesis (README,
    ACL, Wiki, Code-Agent, RAGTruth-Data2txt) and Severity-Aware CTRC/CFC-PAC/CAELUM/SCRC-I/BB-CRC/BCEA/e-CRC/FST-CP frontier;
    (5) leave-one-benchmark-out sensitivity and 17x17 transfer matrix. Offload large evidence tables to hashed sidecar (<10
    MB primary JSON).


    Create ONLY new V849-owned files:

    - openspec/capabilities/v849-seventeen-benchmark-regime-synthesis-10087/spec.md

    - python/carnot/reporting/seventeen_benchmark_regime_synthesis_10087.py

    - scripts/experiments/experiment_10087_v849_seventeen_benchmark_regime_synthesis.py

    - tests/python/test_v849_seventeen_benchmark_regime_synthesis_10087.py


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):

    - Gating checks cover ONLY files created or modified by THIS task plus direct importers (AST inspection). Never modify
    historical_contract_inputs.py or shared modules.

    - Older suites run ONLY in a bounded non-blocking health_run. Wall-clock timing is reported only (never asserted).

    - Emit gate_policy = "current_milestone_only_v1", verdict_class, per_unit_rows alongside rows, gate_check_summary, health_run,
    random_seed (10087), sha256 reproducibility_checksum, structured dict phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:

    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER meta-synthesis
    and subprocesses, and between <=200-line file-write chunks.

    - Keep primary JSON strictly <10 MB via hashed sidecars. Write all new prose in STE100-spirit.

    - Owned tests MUST assert milestone == "2026.12.849", exact task_id, exact experiment_id, integer random_seed, sha256
    reproducibility_checksum, all 4 severity branches of verifier_check, strict mypy --strict clean, primary JSON <10 MB,
    and 100.0% owned coverage.


    CONCRETE STEPS:

    1. Emit a flushed progress line (`print("[exp10087] phase=...", flush=True)`) at every phase boundary, before and after
    meta-synthesis and subprocesses, and between every <=200-line file-write chunk.

    2. Write openspec/capabilities/v849-seventeen-benchmark-regime-synthesis-10087/spec.md (REQ-V849-SYNTH17-1..6, SCENARIO-V849-SYNTH17-1..6).

    3. Implement python/carnot/reporting/seventeen_benchmark_regime_synthesis_10087.py and scripts/experiments/experiment_10087_v849_seventeen_benchmark_regime_synthesis.py
    authenticating all 17 sealed audit JSONs plus Exp10029, Exp10064, Exp10065, and Exp10078, computing all random-effects
    pools, provenance strata, runtime/factorial integrations, leave-one-out sensitivity, and 17x17 transfer matrix.

    4. Write tests/python/test_v849_seventeen_benchmark_regime_synthesis_10087.py covering 100.0% owned statements, zero label
    access, milestone/seed/checksum, all 4 severity branches of verifier_check, primary JSON <10 MB, and outside-checkout
    cold replay.

    5. Run all owned gating checks (AST importer, pytest 100.0% coverage, ruff, mypy --strict, spec coverage, cold replay,
    adversarial_verify --json, verdict_row_consistency_lint), run bounded post-gate health_run (<=300s), and publish results/experiment_10087_v849_seventeen_benchmark_regime_synthesis.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10087), task_id ("exp10087-seventeen-benchmark-regime-synthesis"), milestone ("2026.12.849"), gate_policy
    ("current_milestone_only_v1"), honest_verdict, verdict_class, random_seed (10087), reproducibility_checksum, inference_substrate,
    inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model, generated_tokens (0), label_access_count
    (0), evaluator_vault_opened (false), verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, health_run, seventeen_benchmark_synthesis_ready_score, benchmark_count (17), total_sealed_test_items
    (4760), singleton_mycelium_strata_count (0), primary_pooled_summary, combined_rich_fusion_meta_summary, secondary_cgm_pooled_summary,
    mycelium_regime_stratification, cross_runtime_c0_c2_c3_summary, span_and_severity_synthesis, transfer_matrix_17x17_summary,
    scientific_limitations, sidecar_references, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10087_v849_seventeen_benchmark_regime_synthesis.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.

    '
  prior_failures:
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
- id: exp10088-capstone
  title: 'Exp10088: Unconditionally reconcile all 14 V849 outcomes (Exp10075-Exp10088), recompute stable G1-G4 via scripts/publication_gate.py
    --json, preserve V789-V848 lineage read-only (60 milestones), integrate Zero-Shift Chunked-1024 C2 runtime qualification
    & CPU fp32 audit (Exp10078), clean ARC-Challenge 26-head pure-Rust parity closure (Exp10079), RAGTruth Data2txt third-family
    span & severity audit (Exp10086), 17-benchmark synthesis (Exp10087, N=4,760), and Victris v50 (Exp10077), assert milestone==2026.12.849,
    task_id & integer random_seed on every row, keep primary JSON <10 MB, and freeze honest continuation boundaries for V850
    (RAGTruth Data2txt native C2 complete-service cost & 27-head pure-Rust parity)'
  phase: 4
  track: capstone
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.849
  deliverable: results/experiment_10088_v849_capstone.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prompt: 'CONTEXT:

    V849 executed up to 14 tasks (Exp10075-Exp10088) advancing Zero-Shift Unified Chunked-1024 C2 runtime qualification (Exp10078),
    clean closure of V848 Exp10072 ARC-Challenge pure-Rust parity (Exp10079), third-provenance-family RAGTruth Data2txt span
    & severity verification (Exp10076, Exp10080-Exp10086), 17-benchmark synthesis (Exp10087, N=4,760), and Victris v50 (Exp10077).

    This capstone has NO upstream gate and runs unconditionally. If any upstream task blocked or disqualified, declare verdict_class="blocked"
    (NEVER "partial") and record exact upstream blockers in gate_check_summary.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/v848_capstone.py (READ-ONLY passed V848 capstone reference)

    - scripts/experiments/experiment_10074_v848_capstone.py (READ-ONLY)

    - tests/python/test_v848_capstone_10074.py (READ-ONLY)

    - openspec/change-proposals/v848-capstone-inputs.json (READ-ONLY)


    TASK:

    Unconditionally reconcile all 14 V849 outcomes (Exp10075-Exp10088), preserve V789-V848 lineage read-only in openspec/change-proposals/v849-capstone-inputs.json
    (historical_lineage_count=60, keeping historical_contract_inputs.py untouched), invoke scripts/publication_gate.py --json
    to emit stable G1-G4 and paper_ready (never publication_blocker_count), assert milestone=="2026.12.849", exact task_id,
    and integer random_seed on every V849 row (identity_issues=[]), enforce <10 MB primary JSON via compact hashed sidecars,
    and freeze honest continuation boundaries for V850 (RAGTruth Data2txt native Zero-Shift C2 complete-service cost + 27-head/3-token-head
    pure-Rust parity).


    Create ONLY new V849-owned files:

    - openspec/capabilities/v849-capstone-10088/spec.md

    - openspec/change-proposals/v849-capstone-inputs.json

    - python/carnot/reporting/v849_capstone.py

    - scripts/experiments/experiment_10088_v849_capstone.py

    - tests/python/test_v849_capstone_10088.py


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):

    - Gating checks cover ONLY files created or modified by THIS task plus direct importers (AST inspection). Never modify
    historical_contract_inputs.py or shared modules.

    - Older suites run ONLY in a bounded non-blocking health_run. Wall-clock timing is reported only (never asserted).

    - Emit gate_policy = "current_milestone_only_v1", verdict_class, per_unit_rows alongside rows, gate_check_summary, health_run,
    random_seed (10088), sha256 reproducibility_checksum, structured dict phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:

    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER publication_gate.py
    and pytest/cold replay, and between <=200-line file-write chunks.

    - Keep primary JSON strictly <10 MB via hashed sidecars. Write all new prose in STE100-spirit.

    - Owned tests MUST assert milestone == "2026.12.849", exact task_id, exact experiment_id, integer random_seed, sha256
    reproducibility_checksum, all 4 severity branches of verifier_check, strict mypy --strict clean, primary JSON <10 MB,
    and 100.0% owned coverage.


    CONCRETE STEPS:

    1. Emit a flushed progress line (`print("[exp10088] phase=...", flush=True)`) at every phase boundary, before and after
    publication_gate.py and pytest/cold replay, and between every <=200-line file-write chunk.

    2. Write openspec/capabilities/v849-capstone-10088/spec.md (REQ-V849-CAPSTONE-1..6, SCENARIO-V849-CAPSTONE-1..6) and openspec/change-proposals/v849-capstone-inputs.json
    preserving V789-V848 lineage read-only (60 milestones).

    3. Implement python/carnot/reporting/v849_capstone.py and scripts/experiments/experiment_10088_v849_capstone.py authenticating
    all 14 V849 outcomes, recomputing G1-G4 via scripts/publication_gate.py --json, checking identity_issues, keeping primary
    JSON <10 MB via sidecars, and freezing V850 continuation boundaries.

    4. Write tests/python/test_v849_capstone_10088.py covering 100.0% owned statements, blocked-not-partial upstream failure
    semantics, milestone/seed/checksum, all 4 severity branches of verifier_check, primary JSON <10 MB, and outside-checkout
    cold replay.

    5. Run all owned gating checks (AST importer, pytest 100.0% coverage, ruff, mypy --strict, spec coverage, cold replay,
    adversarial_verify --json, verdict_row_consistency_lint), run bounded post-gate health_run (<=300s), and publish results/experiment_10088_v849_capstone.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10088), task_id ("exp10088-capstone"), milestone ("2026.12.849"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10088), reproducibility_checksum, inference_substrate, inference_substrate_class
    ("no_model_load"), MODEL_SPECS ([]), target_model, generated_tokens (0), verifier_is_oracle (false), phase_timings_s,
    task_timestamps, task_clock_reference, runner_identity, health_run, reconciliation_ready_score, g1, g2, g3, g4, paper_ready,
    unmet_gates, historical_lineage_count (60), identity_issues, zero_shift_c2_runtime_summary, ai2science_rust_parity_closure_summary,
    ragtruth_data2txt_science_summary, seventeen_benchmark_synthesis_summary, victris_summary, continuation_decisions, outcome_rows,
    rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10088_v849_capstone.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.

    '
  prior_failures:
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
