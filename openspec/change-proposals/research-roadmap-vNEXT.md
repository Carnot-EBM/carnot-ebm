# Carnot Research Roadmap v811: LPT-Scheduled 41-Shard Contract, Three-Residual Exp9564 Union Remediation, Complete V811 Validation Union, Victris v12 Optimal Alternating Regret & PCP/ACR, and PCP/Audit-Certified Human Energy Decisions

**Milestone:** 2026.11.811
**Created:** 2026-11-29 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.11.810, complete (4 tasks executed — `Exp9563`, `Exp9564`, `Exp9566`, `Exp9576`; `Exp9563` passed ALL 37/37 consumer shards and `contract_ready_score=1`, `Exp9564` cut `shard_target_corpus` from `1800.67s` to `587.24s` and achieved 100% owned/modified coverage while surfacing three exact scheduling/budget residuals, `Exp9566` qualified Victris `v11_exp9566` offline, `Exp9576` reconciled all 14 outcomes; `Exp9565` pre-gate blocked on `Exp9564`, and `Exp9567`–`Exp9575` cascade-skipped).
**Execution contract:** Exactly **14 tasks, Exp9577 through Exp9590**, in the order below, across **four phases**. The full embedded YAML contract below equals `research-roadmap-next.yaml`, including prompts, gates, and model metadata.

The [V810 preserved queue](research-roadmap-v810-queue-preserved-20261129.yaml) (`sha256:708a4a32723ddbf3931805a66c35478f6480efc5ed01a1c5cc6cb3be2c1c6e71`) and [V810 preserved design](research-roadmap-v810-preserved-20261129.md) (`sha256:2d1cfe7d2d9e39c39625234a87467e78fa68e031acbf8de1e28a43625f084f6e`) are saved byte for byte alongside [v810-contract-inputs.json](v810-contract-inputs.json) (`sha256:c6a7bb3d91850d47a920da19654fd1b979bb34931618eebeffc750b6410dfd1d`), [v810-capstone-inputs.json](v810-capstone-inputs.json) (`sha256:40858c2c93bc3e5142464bd863ebcd036f5dfc0709c8df6c3cf8610588e68042`), and the preserved V790 through V809 archives. The active queue (`research-roadmap.yaml`), conductor (`scripts/research_conductor.py`), completion archive, and exclusion manifest stay unchanged.

## What V810 proved (`Exp9563` 37/37 GREEN, `Exp9564` cut `shard_target_corpus` to `587.24s`, exact 3 scheduling/budget residuals diagnosed for V811)

| Experiment / Milestone | Observed outcome | What it does not establish |
|---|---|---|
| LPT-scheduled 37-shard contract (`Exp9563`, `results/experiment_9563_v810_contract.json`, `sha256:47f5a6e8515eb59ddf74a474ac6e32c9783c5114f3c8e0d2fffae2f0c07bbb42`) | **COMPLETE POSITIVE (`contract_ready_score=1`, `replay_authority_ready_score=1`, `verdict_class=positive`).** Passed ALL 37 of 37 consumer shards (27 LPT `parallel_coverage` reporting shards + 10 `serial_no_trace` Victris shards), 2,966/2,966 gate checks (`0` failed), 100.0 percent owned coverage including CLI pre-flight, and compact `<10 MB` primary JSON (`4,908,132` bytes). | Contract and replay authority only; does not establish full validation union readiness or human-panel science. |
| Four-defect Exp9551 union remediation (`Exp9564`, `results/experiment_9564_v810_union_remediation.json`, `sha256:626bd1eb597a0d8d931c7eeb157092c09fe8cb84cd1a6a05a3aedaaa4b2d18e4`) | **CUT `shard_target_corpus` TO `587.24s` (`union_remediation_ready_score=0`, `verdict_class=disqualified`, `93,508` bytes).** Reached 100.0 percent owned and modified coverage (`0` missing, `0` excluded), passed `shard_target_corpus` (`587.24s` vs `1800.67s` timeout), and exited `0` on `historical_module_2` (`416.08s`) and all four split heavy contract halves. Disqualified on exactly three scheduling/budget residuals: (1) `test_v788_capstone_9268.py::test_private_real_cli` hit 60s `terminal_checks` timeout under simultaneous 764k-file `shard_target_corpus` I/O contention; (2) `v810_union_remediation.py:343` wrongly checked whole-function `<180s` instead of per-subprocess timeout on `historical_module_2` (`267.18s`, 10/10 passed); (3) an imbalanced heavy-node swap put `480s` of runtime into `v809_contract_b` (`957.27s`, 32/32 passed vs `<900s` cap). | Blocked `Exp9565` and `Exp9567`–`Exp9575`; does not invalidate `Exp9563`, `Exp9566`, or `v788_corpus_prefilter.py` lossless speedup. |
| Complete V810 validation union (`Exp9565`, `results/experiment_9565_forward_qualification.json`, `sha256:5bae8239e18495bcb999727d77e5805c2451ae70f558f0ac3e84c00f626adc0a`) | **PRE-GATE BLOCKED (`blocked_gate_check_failed`)** on `exp9564-union-remediation.union_remediation_ready_score==0`. | No full-union execution occurred in V810. |
| Victris `v11_exp9566` (`Exp9566`, `results/experiment_9566_v810_victris_constrained_rm.json`, `sha256:e512c262a19538c71a8213ea2157d6acc03bce4b8e2ade179a8633f09b3500d7`) | **QUALIFIED OFFLINE (`victris_v11_ready_score=1`, `verdict_class=null`).** Built `python/carnot/victris/constrained_rm.py` (`981 + 10` statements at 100.0 percent coverage, `<5.0 ms/tick` GC-guarded timing, 11-gen Conformal Elo). | `arena_sim_installed=false`, `heldout_matches_played=0`; no live opponent win-rate claim without the authenticated wheel. |
| `Exp9567`–`Exp9575` | Cascade-skipped (`blocked_upstream_retired`) behind `Exp9565`. | No frozen `unsloth/Qwen3.8-27B-GGUF` logits or human-panel energy results yet. |
| V810 Capstone (`Exp9576`, `results/experiment_9576_v810_capstone.json`, `sha256:33d0755394001b832d0fa99872b9b008e092de318d47aeb37d929d443434ac63`) | **RECONCILED (`reconciliation_ready_score=1`, `verdict_class=blocked`, `6,783,601` bytes).** Authenticated all 14 V810 outcomes, preserved V789–V809 lineage, verified stable historical FoVer G1–G4 (`paper_ready=true`, `unmet_gates=[]`), and kept `current_science_paper_ready=false`. | Administrative reconciliation only; `GAP-ORACLE-DISTINCT` and `GAP-DETECTOR-AUROC-4208` stay open. |

## Three biggest gaps between current state and PRD

1. **FR-12: an oracle-distinct factual verifier.** `Exp9563` passed all 37/37 shards (`contract_ready_score=1`), and `Exp9564` already landed the 3x lossless `scan_corpus` speedup (`shard_target_corpus` `587.24s`). Only three exact scheduling/budget residuals in `Exp9564` stood between the project and the frozen `unsloth/Qwen3.8-27B-GGUF` human-panel benchmark. `Exp9578` closes all three directly (three-lane post-corpus low-contention CLI lane, honest `historical_module_2` multi-subprocess budget, and balanced opposite-half heavy contracts), letting `Exp9579` clear `forward_validation_ready_score=1` and immediately run `Exp9581`–`Exp9588`.
2. **FR-06/FR-11: autonomous continuous self-learning.** Victris `v11_exp9566` is qualified offline, while horizon-independent $O(\log d)$ alternating regret, nuisance-feature-robust energy-weighted conformal cost control, audit-certified online update routing, and online future-loss gain on human factual errors stay open. V811 advances both: `Exp9580` upgrades Victris to `v12_exp9580` with Optimal Alternating Regret (`2608.24731`), Pooled Cost Projection (`OpenReview 2026`), and Audit-Certified Conformal Routing (`OpenReview 2026`); `Exp9587` runs the frozen six-arm delayed learner (`Exp9132`) with E2E-020 hard-exit recovery plus non-interfering `ACR`, `PCP`, and `2606.29054` CRC-feasibility shadows.
3. **FR-05/FR-08/NFR-01: reproducible, affordable whole-service execution.** `Exp9577` scales LPT-scheduled contract qualification to 41 balanced shards (30 parallel reporting + 11 serial no-trace Victris) under `<10 MB` sidecars and the `<15s` pre-flight CLI coverage gate. `Exp9578`–`Exp9579` apply clean-env three-lane scheduling to the complete validation union. `Exp9589` times complete cold/warm raw-text forward and durable adaptation services with `PCP`/`OCPQ`/`OCEA`/`CompCRC` escalation accounting and `FuncCode` (`2609.26067`) / `QuantKAN` / `discopt` external hardware leads.

The November 7 north star stays the oracle-distinct verifier. ARC stays opportunistic and is not scheduled in V811. Generator weights stay frozen.

## Research recorded before experiment design

The V811 scan in [research-references.md](../../research-references.md) checks all eight primary arXiv topics and all six secondary channels on 2026-11-29 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| [Optimal Alternating Regret for Online Learning and Games, `arXiv:2608.24731`](https://arxiv.org/abs/2608.24731) (Tao & Zheng, Aug 2026) | Horizon-independent $O(\log d)$ simplex alternating regret learner in `Exp9580` (`v12_exp9580`) | `<5.0 ms/tick` GC-guarded CPU budget; offline qualification only (`verdict_class=null`, `heldout_matches_played=0`) when `arena_sim` is absent |
| *Energy-Weighted Conformal Classification: Efficiency Failure Modes and Cost-Bounded Adaptation* (OpenReview 2026) | Pooled Cost Projection (`PCP`) nuisance-energy controller in `Exp9580`, non-interfering audit slice in `Exp9587`–`Exp9588`, and escalation cost rule in `Exp9589` | Shadow and diagnostic only in `Exp9587`–`Exp9589`; never alters frozen `Exp9126`/`Exp9132` primary bounds |
| *Audit-Certified Conformal Routing for Reliable Hybrid Training* (OpenReview 2026) & [CRC Feasibility Bounds, `arXiv:2606.29054`](https://arxiv.org/abs/2606.29054) | Split-conformal update certification in `Exp9580` plus non-interfering update/feasibility shadows in `Exp9587`–`Exp9588` | Shadow and diagnostic only in `Exp9587`–`Exp9588`; never replaces `CAL50` promotion guard |
| [Classical Energies Learn to Reason Faster than Looped Models, `arXiv:2611.17309`](https://arxiv.org/abs/2611.17309), [Retrieval-Warmed EBR, `arXiv:2606.26476`](https://arxiv.org/abs/2606.26476), [EBCN, `arXiv:2605.00960`](https://arxiv.org/abs/2605.00960), [`2604.05042`](https://arxiv.org/abs/2604.05042), [`2610.38173`](https://arxiv.org/abs/2610.38173) | Logged as deferred post-panel reference leads in `Exp9588` | Deferred reference leads only; `Exp9581`–`Exp9588` keep frozen teacher-forced forwards with `generated_tokens=0` |
| [FuncCode FPGA KAN Codebook Compression, `arXiv:2609.26067`](https://arxiv.org/abs/2609.26067), multi-FPGA 6,400-spin probabilistic computers, Versal 20ns higher-order Ising machines, `discopt`, `ferrotherm`, `burn-efficient-kan` | External hardware operation-mapping and Rust/JAX leads in `Exp9589` | External leads only; zero local FPGA, TSU, or analogue hardware speedup claims |

Secondary channel notes: checked OpenReview (*Energy-Weighted Conformal Classification*, *Audit-Certified Conformal Routing*), Semantic Scholar (`2507.02092` EBT confirmed ICLR 2026 Oral; prior verified counts stay frozen), Hugging Face Papers (conformal hallucination limits, `2611.08977` EBR, `Enoki`), GitHub (`discopt`, `ferrotherm`, `burn-efficient-kan`, `jaxKAN`, `kanx`), Extropic (`extropic.ai/writing`: Z1 tape-out, `thrml`/`Torx`/`Thermalizers`/Z1T; no local hardware access), and Logical Intelligence (`logicalintelligence.com`: closed commercial Kona 1.0/Aleph, no public weights).

## Architecture

```mermaid
flowchart TD
  O["Authenticated Exp9097 and qualified Exp9126-Exp9566 authorities (incl. green Exp9563 & Exp9564 587s scan_corpus)"]
  R["30 LPT parallel reporting shards + 11 serial no-trace Victris shards + pre-flight 100% CLI coverage + isolated V780-V810 roots + <10 MB sidecars"]
  C["Exp9577: Split V810 contract (41 shards), LPT parallel pool, pre-flight CLI coverage gate, V810 roots, <10 MB sidecars, 14 matching V811 tasks"]
  F["Exp9578: Close all 3 exact Exp9564 residuals (three-lane post-corpus CLI scheduler, honest historical_module_2 budget, balanced heavy contract halves)"]
  V["Exp9579: Complete remediated V811 validation union once across three-lane clean-env disjoint shards"]
  U["Exp9580: Independent Victris v12 Optimal Alternating Regret (2608.24731), Pooled Cost Projection, Audit-Certified Conformal Routing, 12-Gen Conformal Elo"]
  Q["Exp9581: Frozen Qwen3.8-27B forward qualification"]
  A["Exp9582: Shard A (qids 0:100)"]
  B["Exp9583: Shard B (qids 100:200)"]
  D["Exp9584: Shard C (qids 200:300)"]
  J["Exp9585: Exact 900-answer cohort admission + Tail-CRC + GURI stats"]
  S["Exp9586: Five static calibrated binary-energy decision arms"]
  L["Exp9587: Six delayed-learning arms, E2E-020 recovery, ACR, PCP, CRC Feasibility (2606.29054), NP-OGD, OCPQ, Helmholtz Energy shadows"]
  E["Exp9588: Multi-lens audit + PCP, ACR, CRC Feasibility, Helmholtz Energy, NP-OGD, OCPQ slices + post-panel Classical-Energies/RW-EBR/EBCN leads"]
  K["Exp9589: Complete raw-text and durable adaptation service costs + PCP/OCPQ/OCEA/CompCRC escalation + FuncCode/QuantKAN/discopt hardware leads"]
  Z["Exp9590: Unconditional 14-outcome capstone reconciliation preserving V789-V810 lineage with <10 MB sidecar offload"]
  R --> C --> F --> V --> Q
  O --> C
  O -. "qualified Exp9550, Exp9270 & Exp9564 scan_corpus" .-> F
  O -. "qualified Exp9258-Exp9566 Victris v1-v11 stack" .-> U
  Q --> A --> J
  Q --> B --> J
  Q --> D --> J
  J --> S --> E
  J --> L --> E
  O -. "qualified Exp9225 and Exp9244 shadow masks" .-> L
  O -. "qualified Exp9211, Exp9225 and Exp9244 descriptive reducers" .-> E
  Q --> K
  S -. "eligible static service" .-> K
  L -. "eligible online service" .-> K
  E --> Z
  K --> Z
  U --> Z
  C --> Z
```

Labels stay outside model inputs. Static fitting uses `TRAIN150`. Online fitting uses its separate `TRAIN100` initialization. `CAL50` guards promotion. `TEST100` retention never selects updates. All five GPU tasks run teacher-forced forwards only and generate zero tokens.

## Phase 1 — LPT-Scheduled 41-Shard Contract, Three-Residual Exp9564 Remediation, Complete V811 Validation Union, and Victris v12 Optimal Alternating Regret (Exp9577–Exp9580)

`Exp9577` builds on `Exp9563`'s 37/37 green shards (`contract_ready_score=1`), isolates generation `810` byte-for-byte, splits `tests/python/test_v810_contract_9563.py` (34 nodes) into two balanced disjoint shards (`17 + 17` nodes) with `verify_v810_contract_partition()`, and adds `direct_consumers_v810_capstone` and serial no-trace `direct_consumers_v810_victris` (**30 LPT-scheduled `parallel_coverage` reporting shards + 11 `serial_no_trace` Victris shards = 41 consumer shards**). It enforces the `<15s` pre-flight 100 percent CLI coverage gate before launching the 41-shard run, keeps primary JSON strictly `< 10 MB` via hashed sidecars, and binds all 14 matching V811 tasks (`exp9577`–`exp9590`).

`Exp9578` builds on `Exp9564`'s already-landed wins (`shard_target_corpus` `587.24s`, 100 percent owned/modified coverage) and closes all three exact remaining scheduling/budget residuals without weakening any assertion or memory watchdog: (1) splitting `shard_consumers_v788_capstone` from the prefilter shard and running I/O-sensitive private-CLI capstone shards (`shard_consumers_v788_capstone`, `historical_module_2`) in Lane 2 (`low_contention_cli`, `max_workers=2`) strictly AFTER Lane 1 (`shard_target_corpus`) drains; (2) calibrating `historical_module_2`'s budget to check multi-subprocess function time (`< 450s`) and shard time (`< 900s`) while preserving the test's unchanged 180s per-subprocess timeout; and (3) restoring balanced opposite-half partitions for `v809`, `v810`, and `v811` contracts (keeping `test_isolated_*` and `test_interleaved_generations` in opposite halves) with a `< 1200s` per-half budget.

`Exp9579` executes the complete remediated V811 validation union ONCE across `Exp9578`'s three clean-env lanes (Lane 1 LPT parallel -> Lane 2 post-corpus low-contention CLI -> Lane 3 serial no-trace Victris) with compact hashed sidecars, clearing `forward_validation_ready_score=1` well inside the 3300s measurement cap.

`Exp9580` has no upstream gate. Building on the qualified `v11_exp9566` Victris stack, it advances continuous self-learning (FR-11) to `v12_exp9580` in `python/carnot/victris/optimal_alt_regret.py` with **Optimal Alternating Regret OLO/OCO (`2608.24731`)**, **Pooled Cost Projection (`PCP`, OpenReview 2026)**, **Audit-Certified Conformal Routing (`ACR`, OpenReview 2026)**, and **12-generation Conformal Elo** (`v1_exp9258`..`v12_exp9580`) under `<5.0 ms/tick` GC-guarded timing. When `arena_sim` is absent, it qualifies cleanly offline (`verdict_class=null`, `heldout_matches_played=0`, zero fabricated matches).

## Phase 2 — Collect Frozen Qwen3.8-27B Logits for the Unchanged Human Panel (Exp9581–Exp9585)

`Exp9581` qualifies serial versus `chunk128` teacher-forced forwards for frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) on GPU0 and projects all three 300-answer shard budgets. `Exp9582`–`Exp9584` share one collector module with per-qid checkpoints across disjoint lexical ranges (`0:100`, `100:200`, `200:300`) and hashed sidecars. `Exp9585` admits exactly the original 900 answers and 300 qids, cold-recomputes designated raw-vector statistics, retains upper-tail token-surprise and GURI summaries, and emits separate static (`TRAIN150`) and online (`TRAIN100`) views plus token-entropy sequences.

## Phase 3 — Static Energy Decisions, Continuous Self-Learning, and Multi-Lens Audit (Exp9586–Exp9588)

`Exp9586` fulfills the `Energy-Based Calibrated-Decision Training Floor` by fitting the five fixed binary Gibbs energy arms (`Exp9126`) on `TRAIN150`, calibrating temperature on `CAL50`, and sealing all `TEST100` typed decisions before evaluator access. `Exp9587` executes the continuous self-learning (FR-11) six-arm delayed learner (`Exp9132`) with real E2E-020 hard-exit recovery plus non-interfering shadows, adding **Audit-Certified Conformal Routing (`OpenReview 2026`)**, **Pooled Cost Projection (`OpenReview 2026`)**, and **CRC Structured-Generation Feasibility (`2606.29054`)** alongside `NP-OGD`, `OCPQ`, `Helmholtz Free Energy`, `LEDGER`, `OCEA`, `ORCA`, `MKAN`, `CompCRC`, `Randomized CRC`, `GLCP`, `SCRC`, `CPC`, and $E^2$-LoRA. `Exp9588` audits every eligible static and learning branch against frozen primary/secondary bounds plus descriptive slices for **Pooled Cost Projection**, **Audit-Certified Conformal Routing**, **CRC Feasibility (`2606.29054`)**, **Helmholtz Free Energy**, **NP-OGD**, **OCPQ**, `LEDGER`, `OCEA`, `CAVEAT`, `ORCA`, `MKAN`, `CompCRC`, `Randomized CRC`, `D-CEM`, `GLCP`, `SCRC`, and logs deferred post-panel leads (`2611.17309` Classical Energies, `2606.26476` Retrieval-Warmed EBR, `2605.00960` EBCN, `2604.05042`, `2610.38173`).

## Phase 4 — Complete Service Costs, Hardware Operation Limits, and Reconciliation (Exp9589–Exp9590)

`Exp9589` times every eligible raw-text forward and durable continuous-learning service end-to-end across three fresh processes, pairs **Pooled Cost Projection (`PCP`, OpenReview 2026)** with `OCPQ` (`2608.07139`), `OCEA` (`2610.15011`), and `CompCRC` (`2611.11114`) for non-interfering escalation amortized cost, and maps measured component fractions to actual supported hardware operations (Amdahl ceilings, local KV260/PolarFire/GateMate limits, and external leads including **FuncCode `2609.26067`**, `QuantKAN` `2511.18689`/`2606.03345`, `2604.03345`, `2602.07518`, multi-FPGA 6,400-spin probabilistic computers, AMD Versal 20ns higher-order Ising machines, `discopt`, `ferrotherm`, `burn-efficient-kan`, `jaxKAN`, `kanx`, Extropic `Z1`/`Z1T`/`thrml`/`Torx`/`Thermalizers`, and Logical Intelligence `Kona 1.0`/`Aleph` with zero local speedup claims). `Exp9590` unconditionally reconciles all 14 V811 outcomes (`exp9577`–`exp9590`), recomputes stable historical G1–G4 via `scripts/publication_gate.py --json`, preserves V789–V810 lineage byte-for-byte, offloads bulky tables to hashed sidecars so primary JSON stays strictly below `10,485,760` bytes (target `< 7 MB`), and freezes exact continuation boundaries.

## Inherited methods and acceptance thresholds

V811 preserves all immutable scientific methods, arms, cohorts, and acceptance thresholds from `Exp9126`, `Exp9132`, `Exp9211`, `Exp9225`, `Exp9244`, `Exp9258`, `Exp9270`, `Exp9272`, `Exp9286`, `Exp9300`, `Exp9314`, `Exp9325`, `Exp9496`, `Exp9510`, `Exp9524`, `Exp9538`, `Exp9549`, `Exp9550`, `Exp9552`, `Exp9563`, `Exp9564`, and `Exp9566` without weakening any bound:

- **Lossless corpus walk (`Exp9270` + `Exp9564`):** Preserve exact five-sentinel EOF traversal and zero skipped files.
- **Whole-answer forward statistics (`Exp9581`–`Exp9585`):** Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) via embedded `llama.cpp` tokenizer (no BOS, no chat template), literal `Question: ` / `Answer: ` prefix, right caps 256/768, `chunk128`, float64 `L_i`, `NLL_i`, `H_i`, `M_i=-L_i`, `D_i=-z_i[a_i]+L_(i+1)`.
- **Static binary Gibbs energy (`Exp9586`):** Five arms (`prevalence`, `probability_length`, `raw_energy`, `combined`, `combined_donor`), `TRAIN150` scaling, ridge `0.01`, L-BFGS-B zero start, `CAL50` temperature in `[0.5, 1, 2, 4]`, accept `<= 0.1`, reject `>= 0.9`, else escalate. `energy_increment_score=1` requires both combined Brier improvement lower bounds `> 0` (10000 paired `TEST100`-qid draws, seed `777121`, one-sided tail `0.05/2`) and no accepted-risk increase.
- **Continuous delayed self-learning (`Exp9587`):** `SHA256('v776-online'+qid)` split (`TRAIN100` init, ten 5-qid streams, `CAL50` guard, `TEST100` retention), fixed 57-column cubic B-spline basis, six primary arms, AdaGrad `lr=0.05`, L2 clip `1.0`, anchor `0.01`, `CAL50` promotion guard, atomic snapshots with genuine E2E-020 hard-exit recovery. `learning_signal_score=1` requires all five adaptive-spline future Brier lower bounds `> 0`, retained Brier upper `<= 0.005`, retained error upper `<= 0` (10000 paired stream draws, seed `778135`, tail `0.05/7`), and exact hard-exit recovery.
- **Descriptive and secondary audits (`Exp9588`):** Exact population Brier moments within `1e-12`, gauge shifts, secondary CES entropy reference, qualified `Exp9211`/`Exp9225`/`Exp9244` reducers, and all V805–V811 non-interfering diagnostic slices and deferred post-panel reference notes.

## Complete cost and hardware requirements

`Exp9589` uses the original first 20 `TEST` qids (60 siblings), three fresh processes, seed `776108`, probability parity `atol=1e-5 / rtol=1e-4`, and exact typed decisions. Separate cold load, warm uncached raw-text verification, cached-feature head costs, and durable online proposal/guard/fsync/recovery costs. Compute Amdahl ceilings `1/(1-f)` from measured nonoverlapping fractions only.

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 30 LPT-scheduled parallel coverage reporting shards + 11 serial no-trace Victris shards (`Exp9577`), three-lane clean-env union (`Exp9578`–`Exp9579`) under the unchanged 500 MB memory watchdog, `<15s` CLI coverage pre-flight, Victris v12 Optimal Alternating Regret & PCP/ACR (`<5.0 ms/tick`), small-head fitting, bootstrap, and durable updates; keep primary JSONs `< 10 MB` via hashed sidecars. |
| Private disk | At least 2 GiB free for designated raw vectors, hashed sidecars, checkpoints, and logs; verify before model runs. |
| GPU0 RTX 3090 24 GB | Verify CUDA offload via `cached_current_model(gpu_index=0)` under the existing lease. Five model tasks run serially; leave GPU1 untouched. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`); pin GGUF, embedded tokenizer, and `llama.cpp` hashes; `generated_tokens=0`. |
| Victris `arena-sim` wheel | Optional local wheel (`sha256:5393811ad663f2b1c9fdf5dac9a83f317894fc04c39463bdda7551762c5a010c`); absent wheel qualifies `Exp9580` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`, zero fabricated matches). |
| KV260 / PolarFire / GateMate | Preserve qualified Ising fabric (`k_max <= 5`), Linux CPU dispatch, and unchanged physical GateMate JTAG blocker; no hardware speedup claims. |
| Wishlist / external leads | `FuncCode` (`2609.26067`), `QuantKAN` (`2511.18689`/`2606.03345`), `2604.03345`, `2602.07518`, `2602.02056`, multi-FPGA 6,400-spin probabilistic computers, AMD Versal 20ns higher-order Ising machines, `discopt`, `ferrotherm`, `burn-efficient-kan`, `jaxKAN`, `kanx`, Extropic `Z1`/`Z1T`/`thrml`/`Torx`/`Thermalizers`, Logical Intelligence `Kona 1.0`/`Aleph`, NPU, and larger FPGAs stay external leads until access and matching bottlenecks are measured. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at each phase boundary, before and after minute-scale calls, and inside long loops so every silence gap stays below 600 seconds. Files over 200 lines must be written in chunks of at most 200 lines with progress messages between calls. Each task stops measurement by 3300 seconds, reserving 1200 seconds for verification and 300 seconds for publication within the 4800-second hard cap.

`Exp9577`–`Exp9579` use Claude Opus (`max_turns=100`) for split V810 contract sharding, three-residual `Exp9564` union remediation, and complete three-lane clean-env validation union execution. Formulaic runtime, sharded forward collection, and admission (`Exp9581`–`Exp9585`) use Codex `gpt-6.1-sol`. Scientific analysis, Victris v12 Optimal Alternating Regret, continuous learning, complete cost, and reconciliation (`Exp9580`, `Exp9586`–`Exp9590`) use Claude Sonnet. All five GPU tasks declare `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) with `model_load_no_generation` (2-second floor, `generated_tokens=0`); all nine CPU tasks declare `no_model_load` and `MODEL_SPECS: []`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp9577`, `Exp9580`, and `Exp9590` have no structured upstream gate; `Exp9582`–`Exp9584` share independent gates.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp9577-contract | None; authenticate own inputs |
| exp9578-union-remediation | exp9577-contract.contract_ready_score; exp9577-contract.replay_authority_ready_score |
| exp9579-forward-qualification | exp9578-union-remediation.union_remediation_ready_score |
| exp9580-victris-optimal-alt-regret | None; authenticate own inputs |
| exp9581-logit-runtime | exp9579-forward-qualification.forward_validation_ready_score; exp9577-contract.static_methods_ready_score |
| exp9582-logits-a | exp9577-contract.source_ready_score; exp9581-logit-runtime.logit_runtime_ready_score; exp9581-logit-runtime.shard_feasible_score |
| exp9583-logits-b | exp9577-contract.source_ready_score; exp9581-logit-runtime.logit_runtime_ready_score; exp9581-logit-runtime.shard_feasible_score |
| exp9584-logits-c | exp9577-contract.source_ready_score; exp9581-logit-runtime.logit_runtime_ready_score; exp9581-logit-runtime.shard_feasible_score |
| exp9585-logit-admission | exp9582-logits-a.logits_a_ready_score; exp9583-logits-b.logits_b_ready_score; exp9584-logits-c.logits_c_ready_score |
| exp9586-static-energy | exp9585-logit-admission.admission_ready_score; exp9577-contract.static_methods_ready_score |
| exp9587-delayed-learning | exp9585-logit-admission.admission_ready_score; exp9577-contract.online_methods_ready_score |
| exp9588-decision-audit | exp9585-logit-admission.admission_ready_score |
| exp9589-complete-cost | exp9581-logit-runtime.logit_runtime_ready_score |
| exp9590-capstone | None; authenticate own inputs |

## Task contract

Exactly 14 tasks, Exp9577 through Exp9590, in this exact order. Each path is a distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp9577-contract | results/experiment_9577_v811_contract.json |
| 2 | 1 | exp9578-union-remediation | results/experiment_9578_v811_union_remediation.json |
| 3 | 1 | exp9579-forward-qualification | results/experiment_9579_v811_forward_qualification.json |
| 4 | 1 | exp9580-victris-optimal-alt-regret | results/experiment_9580_v811_victris_optimal_alt_regret.json |
| 5 | 2 | exp9581-logit-runtime | results/experiment_9581_v811_logit_runtime.json |
| 6 | 2 | exp9582-logits-a | results/experiment_9582_v811_logits_a.json |
| 7 | 2 | exp9583-logits-b | results/experiment_9583_v811_logits_b.json |
| 8 | 2 | exp9584-logits-c | results/experiment_9584_v811_logits_c.json |
| 9 | 2 | exp9585-logit-admission | results/experiment_9585_v811_logit_admission.json |
| 10 | 3 | exp9586-static-energy | results/experiment_9586_v811_static_energy.json |
| 11 | 3 | exp9587-delayed-learning | results/experiment_9587_v811_delayed_learning.json |
| 12 | 3 | exp9588-decision-audit | results/experiment_9588_v811_decision_audit.json |
| 13 | 4 | exp9589-complete-cost | results/experiment_9589_v811_complete_cost.json |
| 14 | 4 | exp9590-capstone | results/experiment_9590_v811_capstone.json |

## Planning verification

Verify exact object and table parity between the embedded YAML contract below and `research-roadmap-next.yaml`, prompt brace encoding, backward gate field existence, four-field `prior_failures` compliance, operation-accurate model metadata, and all roadmap linters (`exclusion_manifest_lint.py`, `harness_fit_lint.py`, `overdue_priority_lint.py`, `audit_roadmap_gates.py`). Planning does not activate the queue or execute any proposed experiment.

## Full machine-readable contract

```yaml
milestone: 2026.11.811
milestone_title: LPT-Scheduled 41-Shard Contract, Three-Residual Exp9564 Union Remediation, Complete V811 Validation Union,
  Victris v12 Optimal Alternating Regret & PCP/ACR, and PCP/Audit-Certified Human Energy Decisions
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp9577-contract
  title: 'Exp9577: Split V810 contract shard, schedule 30 parallel reporting shards LPT-first + 11 serial no-trace Victris
    shards (41 total), enforce pre-flight 100% CLI coverage gate, and bind fourteen matching V811 tasks'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 75
  per_unit_rows: true
  milestone: 2026.11.811
  deliverable: results/experiment_9577_v811_contract.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation following Exp9563 complete_positive_v810_contract
    (sha256:47f5a6e8515eb59ddf74a474ac6e32c9783c5114f3c8e0d2fffae2f0c07bbb42, 37/37 shards passed, <10 MB sidecars, 100% CLI
    coverage); Exp9577 isolates V810, splits test_v810_contract_9563.py (34 nodes) into two balanced disjoint shards (17+17),
    adds v810_capstone and serial no-trace v810_victris (41 shards total), and retains LPT scheduling plus the <15s pre-flight
    100% CLI coverage gate.'
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nIn V810 (2026.11.810), Exp9563 PASSED 100 percent and Exp9564\
    \ cut shard_target_corpus from 1800.7s to 587.24s while surfacing three exact scheduling/budget residuals for Exp9578:\n\
    - Exp9563 (results/experiment_9563_v810_contract.json, sha256:47f5a6e8515eb59ddf74a474ac6e32c9783c5114f3c8e0d2fffae2f0c07bbb42,\
    \ 4,908,132 bytes) passed ALL 37 OF 37 consumer shards (27 LPT-scheduled parallel_coverage reporting shards + 10 serial_no_trace\
    \ Victris shards), all 2,966 gate checks (0 failed), 100.0 percent owned statement coverage including CLI pre-flight,\
    \ and compact <10 MB primary JSON (honest_verdict=complete_positive_v810_contract, verdict_class=positive, contract_ready_score=1,\
    \ replay_authority_ready_score=1, source_ready_score=1, static_methods_ready_score=1, online_methods_ready_score=1).\n\
    - Exp9564 (results/experiment_9564_v810_union_remediation.json, sha256:626bd1eb597a0d8d931c7eeb157092c09fe8cb84cd1a6a05a3aedaaa4b2d18e4,\
    \ 93,508 bytes) achieved 100.0 percent owned and modified coverage, cut shard_target_corpus from 1800.67s to 587.24s (PASSED,\
    \ 0 failures), and exited 0 on historical_module_2 and all four split heavy contract halves, disqualifying solely on three\
    \ exact scheduling/budget residuals (I/O contention from shard_target_corpus against test_v788_capstone_9268.py::test_private_real_cli\
    \ 60s terminal_checks, conflated whole-function <180s check on historical_module_2, and an imbalanced heavy-node swap\
    \ pushing v809_contract_b to 957.27s vs a 900s cap) that Exp9578 now closes directly.\n- Exp9566 (results/experiment_9566_v810_victris_constrained_rm.json,\
    \ sha256:e512c262a19538c71a8213ea2157d6acc03bce4b8e2ade179a8633f09b3500d7, 294,596 bytes) qualified Victris v11_exp9566\
    \ cleanly offline (victris_v11_ready_score=1, verdict_class=null, 100 percent owned coverage on 981 + 10 statements).\n\
    - Exp9576 (results/experiment_9576_v810_capstone.json, sha256:33d0755394001b832d0fa99872b9b008e092de318d47aeb37d929d443434ac63,\
    \ 6,783,601 bytes) passed reconciliation_ready_score=1 with <10 MB compact sidecars.\n\nV810 is preserved byte-for-byte\
    \ in openspec/change-proposals/research-roadmap-v810-preserved-20261129.md (sha256:2d1cfe7d2d9e39c39625234a87467e78fa68e031acbf8de1e28a43625f084f6e)\
    \ and openspec/change-proposals/research-roadmap-v810-queue-preserved-20261129.yaml (sha256:708a4a32723ddbf3931805a66c35478f6480efc5ed01a1c5cc6cb3be2c1c6e71),\
    \ alongside openspec/change-proposals/v810-contract-inputs.json (sha256:c6a7bb3d91850d47a920da19654fd1b979bb34931618eebeffc750b6410dfd1d),\
    \ openspec/change-proposals/v810-capstone-inputs.json (sha256:40858c2c93bc3e5142464bd863ebcd036f5dfc0709c8df6c3cf8610588e68042),\
    \ and results/operational_retro_2026_11_810.json (sha256:2bb9ec820898df699b5c192ae33ff5640c15e7d09353da17fb1fbb650632d3e4).\n\
    \nEXISTING CODE TO READ FIRST:\n\n- python/carnot/reporting/v810_contract.py (37-shard layout, LPT priority, pre-flight\
    \ CLI coverage gate, verify_v788_contract_partition, verify_v808_contract_partition, verify_v809_contract_partition, VICTRIS_LATENCY_SHARDS,\
    \ compact sidecars)\n- python/carnot/reporting/v810_contract_evidence.py (authority, input pinning, compact_table, compact_gate_row)\n\
    - python/carnot/reporting/historical_contract_inputs.py (isolated roots V780-V809, bounded LRU _YAML_CACHE, PRESERVED_LINEAGE)\n\
    - tests/python/test_v810_contract_9563.py (34 test functions; CLI pre-flight coverage gate and balanced partition tests)\n\
    - openspec/change-proposals/v810-contract-inputs.json\n- openspec/change-proposals/research-roadmap-vNEXT.md and research-roadmap.yaml\
    \ (activated V811 queue)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9577: Isolate V810 replay\
    \ roots byte-for-byte, split tests/python/test_v810_contract_9563.py (34 tests) into two balanced disjoint reporting shards\
    \ (17 + 17 nodes), add V810 capstone and serial no-trace V810 Victris shards (41 consumer shards = 30 LPT-scheduled parallel_coverage\
    \ reporting shards + 11 serial_no_trace Victris shards), enforce the <15s pre-flight 100 percent CLI statement coverage\
    \ gate before launching the 41-shard run, keep primary JSON strictly < 10 MB via hashed compact sidecars, and bind all\
    \ 14 matching V811 tasks (exp9577-exp9590).\n\nDeliver results/experiment_9577_v811_contract.json (strictly < 10 MB, target\
    \ < 6 MB, bulky tables in hashed sidecars).\n\nImplement:\n- openspec/capabilities/research-reporting/spec.md (REQ-REPORT-9577-V811,\
    \ SCENARIO-REPORT-9577-V811)\n- openspec/change-proposals/v811-contract-inputs.json (frozen pins for V811 design, active\
    \ queue, research-complete.yaml, exclusion_manifest.yaml, and V810 preserved files)\n- python/carnot/reporting/historical_contract_inputs.py\
    \ (add generation 810 isolated pre-run root pin + V810 preserved lineage while keeping V780-V809 pins and the bounded\
    \ _YAML_CACHE LRU cap of 2 + deepcopy untouched)\n- python/carnot/reporting/v811_contract_evidence.py\n- python/carnot/reporting/v811_contract.py\
    \ (41 consumer shards = 30 LPT-ordered parallel_coverage reporting shards + 11 serial_no_trace Victris shards, verify_v810_contract_partition,\
    \ pre-flight CLI 100 percent coverage gate, compact sidecars)\n- scripts/experiments/experiment_9577_v811_contract.py\n\
    - tests/python/test_v811_contract_9577.py (100 percent owned statement coverage, zero exclusions, including fast CLI pre-flight\
    \ 100 percent coverage check)\n\nCRITICAL ARCHITECTURAL REQUIREMENTS IN python/carnot/reporting/v811_contract.py AND tests/python/test_v811_contract_9577.py:\n\
    \n1. Balanced 41-shard layout (ZERO Victris files in parallel_coverage):\n   - Keep all 37 V810 shards intact and add\
    \ four V810 consumer shards:\n     * direct_consumers_v810_contract_a: first 17 explicit pytest node IDs of tests/python/test_v810_contract_9563.py\
    \ (test_cli_full_statement_coverage_preflight, test_yaml_cache_lru_bound_and_mutation_isolation, test_historical_import_preserves_private_serialization_cache,\
    \ test_compactness_guard, test_binding_restores_all_predecessor_partitions, test_v809_root_preserves_cold_producer_projections,\
    \ test_historical_v783_queue_name_uses_pinned_authority, test_root_recipe_memoization_keeps_private_copies_and_reauthenticates,\
    \ test_compact_sidecars_preserve_interleaved_references, test_compact_tables_stream_without_whole_table_dumps, test_cli_declares_no_model_work,\
    \ test_cold_replay_uses_reserved_verification_budget, test_owned_coverage_list_mismatch, test_zero_victris_in_parallel_coverage_and_v788_v808_v809_disjoint_partitions,\
    \ test_isolated_v780_to_v809_historical_roots, test_cold_terminal_and_cache_persistence_controls, test_authentic_contract_and_compact_tables).\n\
    \     * direct_consumers_v810_contract_b: remaining 17 explicit pytest node IDs of tests/python/test_v810_contract_9563.py\
    \ (test_serial_commands_clear_inherited_coverage, test_lpt_parallel_scheduling_and_victris_serial_no_trace_after_pool_drains,\
    \ test_partitioned_supervisor_and_deadline, test_qualification_bounds_independent_workers, test_cli_preflight_failure_blocks_all_shards,\
    \ test_cli_preflight_missing_statements_block_all_shards, test_private_publication_tamper_and_interleaved_replay, test_external_absence_and_bad_task,\
    \ test_complete_task_mutations, test_external_drift_is_blocked, test_matching_task_omissions_are_blocked, test_all_qualified_scores_from_rows,\
    \ test_replay_size_and_count_controls, test_interleaved_generations, test_rehashed_false_protocols_rejected, test_invalid_machine_contract,\
    \ test_reused_contract_root_rejects_post_run_pollution).\n     * direct_consumers_v810_capstone: [\"tests/python/test_v810_capstone_9576.py\"\
    ] (parallel_coverage lane).\n     * direct_consumers_v810_victris: [\"tests/python/test_victris_constrained_rm_9566.py\"\
    ] (serial_no_trace lane).\n   - Add verify_v810_contract_partition() verifying exact 34-node disjoint cover across direct_consumers_v810_contract_a\
    \ (17 nodes) + direct_consumers_v810_contract_b (17 nodes) == all 34 test functions of tests/python/test_v810_contract_9563.py,\
    \ while preserving verify_v788_contract_partition() (25-node 3-way cover), verify_v808_contract_partition() (30-node 2-way\
    \ cover), and verify_v809_contract_partition() (33-node 2-way cover).\n   - Define VICTRIS_LATENCY_SHARDS with all 11\
    \ Victris shards (v788_victris through v810_victris).\n2. Longest-Processing-Time-First (LPT) scheduling inside ThreadPoolExecutor(max_workers=8):\n\
    \   - Place heavy shards first in PARALLEL_LPT_PRIORITY (owned_tests, v810_contract_b, v809_contract_b, v808_contract_b,\
    \ v807_contract, v806_contract, v805_contract, v788_contract_b, v793_contract, v787, v792_contract, v790, v791_contract,\
    \ v789, v784, v785, v783, v782, v810_contract_a, v809_contract_a, v808_contract_a, v788_capstone, v786, v806_capstone,\
    \ v805_capstone, v807_capstone, v808_capstone, v809_capstone, v810_capstone, v788_contract_a, direct_consumers_core),\
    \ preserving canonical CHECKS order in final reporting. Run all 11 VICTRIS_LATENCY_SHARDS serially without coverage tracing\
    \ after the parallel pool drains.\n3. Mandatory <15s Pre-Flight 100 Percent CLI Coverage Gate:\n   - Execute test_cli_full_statement_coverage_preflight\
    \ BEFORE launching the 41-shard run and assert 100.0 percent statement coverage on scripts/experiments/experiment_9577_v811_contract.py\
    \ with zero missing lines and zero exclusions.\n4. Primary JSON compactness (< 10 MB hard guard):\n   - Retain all six\
    \ hashed compact sidecars so results/experiment_9577_v811_contract.json stays strictly below MAX_PRIMARY_BYTES (10,485,760\
    \ bytes, target < 6 MB).\n5. Do NOT weaken ANY Victris <5.0ms assertion, do NOT weaken the 500 MB memory watchdog, and\
    \ do NOT drop any test node from the 41-shard union.\n\nMODEL_SPECS: []. Requested inference_substrate_class: no_model_load.\
    \ Do not load any LLM; current_llm_invocations=0, generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress\
    \ line (`print(..., flush=True)`) at each phase boundary, before and after every test run, shard execution, coverage combine,\
    \ lint check, or subprocess that can take minutes, and inside loops with 30-60s heartbeats so no silence gap ever exceeds\
    \ 600 seconds.\n2. Write any new or edited file exceeding 200 lines in multiple tool calls of at most 200 lines each,\
    \ emitting a short progress message between file chunks.\n3. Update openspec/capabilities/research-reporting/spec.md first\
    \ with REQ-REPORT-9577-V811 and SCENARIO-REPORT-9577-V811 requirements (spec-first workflow).\n4. Add generation 810 isolated\
    \ pre-run root support and V810 preserved pins to python/carnot/reporting/historical_contract_inputs.py without altering\
    \ any V780-V809 pin or the bounded _YAML_CACHE repair.\n5. Create openspec/change-proposals/v811-contract-inputs.json,\
    \ python/carnot/reporting/v811_contract_evidence.py, python/carnot/reporting/v811_contract.py (41 shards = 30 parallel_coverage\
    \ + 11 serial_no_trace Victris shards, LPT scheduling, verify_v810_contract_partition, pre-flight CLI coverage gate, compact\
    \ sidecars), and scripts/experiments/experiment_9577_v811_contract.py.\n6. Write tests/python/test_v811_contract_9577.py\
    \ covering 100 percent owned statements, CLI 100 percent coverage pre-flight, LPT ordering, zero-Victris-in-parallel_coverage\
    \ invariant, serial no-trace scheduling controls, V810 root isolation, compactness guard, tamper controls, and private\
    \ CLI cold replay.\n7. Run the fast (<15s) CLI coverage pre-flight test (`pytest tests/python/test_v811_contract_9577.py\
    \ -k \"test_cli_full_statement_coverage_preflight or test_zero_victris\" -q`) FIRST and confirm 100 percent CLI statement\
    \ coverage BEFORE starting the full 41-shard run.\n8. Run scripts/experiments/experiment_9577_v811_contract.py --date\
    \ {date} to execute all 41 consumer shards (30 LPT-ordered parallel reporting shards + 11 serial no-trace Victris shards),\
    \ owned_tests, ruff check/format, strict mypy, spec_coverage, and combined 100 percent owned coverage, writing results/experiment_9577_v811_contract.json\
    \ (< 10 MB) plus hashed sidecars.\n9. Verify cold replay (`--cold-replay`), scripts/adversarial_verify.py, and scripts/verdict_row_consistency_lint.py\
    \ --strict on results/experiment_9577_v811_contract.json, stopping measurement by 3300s to reserve 1200s for validation\
    \ and 300s for publication.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9577), milestone (2026.11.811), task_id (exp9577-contract),\
    \ run_date, duration_s, random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_deterministic_contract),\
    \ inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- honest_verdict: complete_positive_v811_contract\
    \ (iff all 41 consumer shards, owned checks, 100 percent owned coverage including CLI, exact 14-task parity, and <10 MB\
    \ primary size pass) or complete_disqualified_v811_contract.\n- verdict_class: positive | disqualified | blocked | null\
    \ | partial (closed enum; terminal matches verdict).\n- contract_ready_score: integer 0/1 (1 iff all 14 matching V811\
    \ tasks, exact parity, and all 41 shards pass).\n- replay_authority_ready_score: integer 0/1 (1 iff all 30 parallel reporting\
    \ shards + 11 serial no-trace Victris shards, V780-V810 root isolation, 100 percent owned coverage including CLI, and\
    \ cold replay pass).\n- source_ready_score: integer 0/1 (1 iff authenticated Exp9097 human source hashes match frozen\
    \ pins).\n- static_methods_ready_score: integer 0/1 (1 iff frozen Exp9126 static energy methods authenticate).\n- online_methods_ready_score:\
    \ integer 0/1 (1 iff frozen Exp9132 online delayed-learning methods authenticate).\n- consumer_shard_rows (all 41 shards\
    \ with shard_name, execution_lane in [\"parallel_coverage\", \"serial_no_trace\"], passed, exit_code, duration_s), per_unit_rows\
    \ / rows, owned_statement_coverage, required_checks_passed, gate_check_summary, validation_receipts, full_task_digest,\
    \ historical_input_roots, compact_table_references.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python\
    \ -u scripts/experiments/experiment_9577_v811_contract.py --date {date}\n\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9578-union-remediation
  title: 'Exp9578: Close the three exact Exp9564 scheduling and budget residuals (low-contention private-CLI capstone lane
    after shard_target_corpus, honest historical_module_2 per-subprocess budget, and balanced heavy-contract halves)'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.811
  deliverable: results/experiment_9578_v811_union_remediation.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  gated_on:
  - upstream: exp9577-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  - upstream: exp9577-contract
    artifact_field: replay_authority_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9564-union-remediation
    verdict: complete_disqualified_v810_union_remediation
    addressed_by: 'In V810, Exp9564 (results/experiment_9564_v810_union_remediation.json, sha256:626bd1eb597a0d8d931c7eeb157092c09fe8cb84cd1a6a05a3aedaaa4b2d18e4,
      93,508 bytes) closed shard_target_corpus (1800.67s -> 587.24s, PASSED, 0 failures), achieved 100.0 percent owned and
      modified statement coverage, and exited 0 on historical_module_2 and all four split heavy contract halves. It disqualified
      on exactly three scheduling/budget residuals: (1) running test_v788_capstone_9268.py::test_private_real_cli concurrently
      with the 764,150-file shard_target_corpus walk pushed one 60s scoped_provenance_9014.terminal() check past 60s (reason=terminal_checks;
      passed 100% in 256.13s in Exp9563 without corpus contention); (2) v810_union_remediation.py:343 wrongly required the
      entire multi-subprocess test_v781_capstone_9179.py::test_private_real_cli function to finish in <180s (passed 10/10
      in 267.18s with zero 180s subprocess timeouts); and (3) v810_union_remediation.py:160-169 swapped test_isolated_v780_to_v808_historical_roots
      (162.70s) into v809_contract_b alongside test_interleaved_generations (317.24s), pushing v809_contract_b (32/32 passed)
      to 957.27s vs a 900s budget cap. Exp9578 closes all three residuals directly without weakening any assertion.'
    retire_if_same_verdict: true
  - experiment_id: exp9551-forward-qualification
    verdict: complete_null_v809_forward_qualification
    addressed_by: 'In V809, Exp9550 (sha256:8d57bc4fc7b4ca4740a5cfdd7f5506423610ee5b79804083eea4965dfded2983) passed shard_remediation_ready_score=1
      closing all four Exp9326 residuals, and Exp9551 (sha256:b9679a4419fb3c761938c58c9f9e7166d9d1ad92f4b999469aff6a1b946c6e43)
      ran 3303.35s completing 1420/1705 nodes before surfacing four exact mechanical union defects: non-owning --cov/COVERAGE_RCFILE
      leak into test_private_real_cli (v781_capstone 180s timeout, v788_capstone terminal_checks), HEAVY_CONTRACT_MAX_WORKERS=2
      pool starvation, unsplit heavy contract shards hitting 1800s, and shard_target_corpus hitting 1800s. Exp9564 directly
      closes all four Exp9551 defects before Exp9565 runs the full union.'
    retire_if_same_verdict: true
  - experiment_id: exp9536-validation-closure
    verdict: blocked_gate_check_failed
    addressed_by: In V808, exp9536-validation-closure (results/experiment_9536_validation_closure.json, sha256:70e72fa2af38bf6dc93cd81016d2b74d3f8b46139ab069dec9e4bc607c1690af)
      was refused at conductor pre-gate solely because exp9535-contract returned contract_ready_score=0 from 3 uncovered Attempt-1
      CLI lines and Attempt-2 tail-straggler timeout despite passing 29/29 shards. Exp9549 splits v808_contract, schedules
      parallel shards LPT-first, and enforces a <15s pre-flight 100% CLI coverage gate to qualify contract_ready_score=1 and
      replay_authority_ready_score=1 before Exp9550 launches.
    retire_if_same_verdict: true
  - experiment_id: exp9522-validation-closure
    verdict: blocked_gate_check_failed
    addressed_by: In V807, exp9522-validation-closure (results/experiment_9522_validation_closure.json, sha256:99dd6baadb88ec7d035e34b3cb79ff485ec862c0294268be4db4b616dbf6207e)
      was refused at conductor pre-gate solely because exp9521-contract disqualified on direct_consumers_v790 (test_victris_ensemble_selfplay_9286.py:269
      still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris files (9258, 9272, 9286) into serial_no_trace
      (29 shards total) to qualify contract_ready_score=1 and replay_authority_ready_score=1 before Exp9536 launches.
    retire_if_same_verdict: true
  - experiment_id: exp9508-validation-closure
    verdict: blocked_gate_check_failed
    addressed_by: In V806, exp9508-validation-closure was refused at conductor pre-gate solely because exp9507-contract disqualified
      on two Victris consumer shards run under 8-worker contention + coverage tracing. Exp9521 isolates the 4 Victris shards
      serially without coverage tracing to qualify contract_ready_score=1 and replay_authority_ready_score=1 before Exp9522
      launches.
    retire_if_same_verdict: true
  - experiment_id: exp9494-validation-closure
    verdict: complete_blocked_declared_gate
    addressed_by: In V805, Exp9494 (results/experiment_9494_validation_closure.json sha256:2a1b449870c2fae22ce0ed8cd03d43a0be1302b3a4cd522b696ae4a8e199a761)
      was refused at conductor pre-gate solely because exp9493-contract returned contract_ready_score=0 and replay_authority_ready_score=0
      from the _YAML_CACHE +541..+957MB teardown leak and mutable-cache bug on 8 historical shards. Exp9507 repairs both defects
      first so Exp9508 receives contract_ready_score=1 and replay_authority_ready_score=1 and closes all four Exp9326 residuals
      cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9480-validation-closure
    verdict: blocked_upstream_retired
    addressed_by: In V804, exp9480-validation-closure pre-emptively gate-skipped (experiments_completed=0, results/operational_retro_2026_11_804.json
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
  - experiment_id: exp9466-validation-closure
    verdict: blocked_upstream_retired
    addressed_by: In V803, exp9466-validation-closure was pre-emptively skipped (blocked_upstream_retired, experiments_completed=0,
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
  - experiment_id: exp9452-validation-closure
    verdict: blocked_upstream_retired
    addressed_by: In V802, exp9452-validation-closure never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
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
  - experiment_id: exp9438-validation-closure
    verdict: blocked_upstream_retired
    addressed_by: In V801, exp9438-validation-closure never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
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
  - experiment_id: exp9424-validation-closure
    verdict: blocked_upstream_retired
    addressed_by: In V800, exp9424-validation-closure never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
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
  - experiment_id: exp9410-validation-closure
    verdict: blocked_upstream_retired
    addressed_by: In V799, exp9410-validation-closure never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9396-validation-closure
    verdict: blocked_upstream_retired
    addressed_by: In V798, exp9396-validation-closure never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9382-validation-closure
    verdict: blocked_upstream_retired
    addressed_by: In V797, exp9382-validation-closure never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9368-validation-closure
    verdict: blocked_upstream_retired
    addressed_by: In V796, exp9368-validation-closure never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9354-validation-closure
    verdict: blocked_upstream_retired
    addressed_by: In V795, exp9354-validation-closure never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9340-validation-closure
    verdict: blocked_upstream_retired
    addressed_by: In V794, exp9340-validation-closure never executed (experiments_completed=0) because the 39-file uncommitted
      sequential (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added
      test_v793_validation_remediation_9326.py, and generation 793 was not yet isolated in historical_contract_inputs.py.
      V795 preserves V794 bytes, isolates generation 793 plus read-only root memoization in Exp9353, closes the 4 Exp9326
      residuals in Exp9354, and integrates V795 arXiv findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404,
      2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9326-validation-remediation
    verdict: complete_disqualified_v793_validation_remediation
    addressed_by: 'Exp9326 passed five_defect_controls=True, 100% owned coverage, and 12/13 original Exp9271 shards (862/862
      nodes). Exp9340 fixes the four exact measured residuals: (A) +519MB teardown memory leak in test_v788_corpus_prefilter_9256.py;
      (B) KeyboardInterrupt at ~940s on historical_successor_v790-v792 by raising deadline to 1800s with max_workers=2; (C)
      clean-checkout shard_consumers_v784 run; and (D) covering the 21 missing lines in modified_statement_coverage while
      removing the unrequested 85,913-test full_python_suite SIGKILL.'
    retire_if_same_verdict: true
  - experiment_id: exp9312-validation-remediation
    verdict: blocked_gate_check_failed
    addressed_by: Exp9312 skipped in V792 solely because Exp9311 blocked on V792 4-vs-14 planner truncation despite passing
      replay_authority_ready_score=1 (14/14 shards). V793 programmatically emits exact matching 14-task files so Exp9325 passes
      both gates and Exp9326 executes all five Exp9271 shard remediations cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9298-validation-remediation
    verdict: blocked_gate_check_failed
    addressed_by: Exp9298 skipped in V791 solely because Exp9297 blocked on the V791 9-vs-14 planner mismatch and direct_consumers_v788_contract
      1200s timeout. V792 emits matching 14-task files and splits direct_consumers_v788_contract into two fast node-list shards
      so Exp9311 passes and Exp9312 executes all five Exp9271 shard remediations cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9284-validation-remediation
    verdict: blocked_gate_check_failed
    addressed_by: Retain prior failure. Exp9284 skipped in V790 because Exp9283 timed out on direct_consumers_v788. Exp9311
      resolves the timeout cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9271-forward-qualification
    verdict: complete_null_v789_forward_qualification
    addressed_by: Exp9271 executed the full 1,226-node union and isolated five exact mechanical shard defects across its 13
      failing commands. Exp9312 fixes all five defects cleanly and verifies all 13 previously-failing shards pass individually
      before Exp9313 runs the full union.
    retire_if_same_verdict: true
  - experiment_id: exp9256-corpus-prefilter
    verdict: complete_disqualified_v788_corpus_prefilter
    addressed_by: Retain prior failure. Exp9270 already achieved corpus_scan_ready_score=1 across all 775,834 files; Exp9312
      preserves Exp9270 lossless prefilter parity intact.
    retire_if_same_verdict: true
  - experiment_id: exp9181-validation-loop-repair
    verdict: complete_disqualified_causal_validation
    addressed_by: Retain prior failure. Exp9312 supplies authenticated historical baseline snapshots for Exp9125/Exp9139/Exp9181
      pins without relaxing any original SHA256 assertion.
    retire_if_same_verdict: true
  - experiment_id: exp9167-causal-validation
    verdict: complete_disqualified_causal_validation
    addressed_by: Retain prior failure. Exp9312 targets the exact five measured shard failures from Exp9271 rather than repeating
      an unmeasured validation repair.
    retire_if_same_verdict: true
  - experiment_id: exp9153-measured-validation
    verdict: complete_blocked_validation_prerequisite
    addressed_by: Retain prior failure. Exp9312 resolves the exact 9153 historical byte pin drift via immutable authenticated
      snapshots.
    retire_if_same_verdict: true
  - experiment_id: exp9125-receipt-qualification
    verdict: complete_disqualified_bounded_receipt_qualification
    addressed_by: Retain prior failure. Exp9312 fixes outside-checkout plugin import of scripts.conductor_gates and preserves
      all original receipt assertions.
    retire_if_same_verdict: true
  - experiment_id: exp9140-forward-qualification
    verdict: complete_blocked_infeasible_forward_schedule
    addressed_by: Retain prior failure. Exp9312 fixes the validation_schedule_9139 reference_drift that caused all 12 Exp9140
      setup errors in Exp9271.
    retire_if_same_verdict: true
  operator_override: '2026-05-29 operator directive (standing): Exp9564 (sha256:626bd1eb597a0d8d931c7eeb157092c09fe8cb84cd1a6a05a3aedaaa4b2d18e4)
    cut shard_target_corpus from 1800.67s to 587.24s and reached 100% owned/modified coverage; Exp9578 closes the exact three
    remaining scheduling and budget residuals (post-corpus low-contention capstone lane, honest multi-subprocess function
    budget on historical_module_2, and balanced v809/v810/v811 contract halves) so Exp9579 reaches forward_validation_ready_score=1.'
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nIn V810 (2026.11.810):\n- Exp9563 (sha256:47f5a6e8515eb59ddf74a474ac6e32c9783c5114f3c8e0d2fffae2f0c07bbb42)\
    \ passed ALL 37/37 consumer shards (contract_ready_score=1, replay_authority_ready_score=1).\n- Exp9564 (results/experiment_9564_v810_union_remediation.json,\
    \ sha256:626bd1eb597a0d8d931c7eeb157092c09fe8cb84cd1a6a05a3aedaaa4b2d18e4, 93,508 bytes) landed major mechanical wins:\
    \ 100.0 percent owned statement coverage (0 missing, 0 excluded), 100.0 percent modified statement coverage on python/carnot/reporting/v788_corpus_prefilter.py\
    \ (0 missing, 0 excluded), lossless scan_corpus acceleration cutting shard_target_corpus from 1800.67s (timeout) down\
    \ to 587.24s (PASSED, 0 failures), and exit_code=0 with 0 failed tests on historical_module_2 (416.08s), historical_successor_v793_a\
    \ (695.57s), historical_successor_v793_b (695.52s), shard_consumers_v809_contract_a (845.50s), and shard_consumers_v809_contract_b\
    \ (957.27s).\n\nForensic audit of Exp9564's validation_receipts sidecar proved EXACTLY THREE remaining scheduling/budget\
    \ residuals caused union_remediation_ready_score=0:\n1. RESIDUAL 1 (I/O contention against 60s terminal_checks in test_v788_capstone_9268.py::test_private_real_cli):\n\
    \   - In Exp9564, shard_consumers_v788_capstone_and_prefilter ran inside ThreadPoolExecutor(max_workers=8) AT THE EXACT\
    \ SAME TIME as shard_target_corpus (scanning 764,150 files on disk).\n   - Inside test_v788_capstone_9268.py::test_private_real_cli,\
    \ scoped_provenance_9014.terminal() enforces a 60-second subprocess deadline on cold_replay, adversarial_verify.py, and\
    \ verdict_row_consistency_lint.py. Under simultaneous 764k-file disk contention + 6 other heavy workers, one 60s check\
    \ exceeded 60s and returned passed=false, reason=terminal_checks.\n   - Proof this is pure I/O contention: in Exp9563\
    \ (without concurrent shard_target_corpus), direct_consumers_v788_capstone passed 100 percent in 256.13s (exit_code=0).\n\
    \   - FIX: Split shard_consumers_v788_capstone ([\"tests/python/test_v788_capstone_9268.py\"]) from shard_consumers_v788_prefilter\
    \ ([\"tests/python/test_v788_corpus_prefilter_9256.py\", \"tests/python/test_v789_corpus_prefilter_9270.py\"]), AND implement\
    \ a three-lane scheduler in python/carnot/reporting/v811_union_remediation.py:\n     * Lane 1 (parallel_lpt, max_workers=8,\
    \ clean env --no-cov on non-owning shards): shard_target_corpus (rank 0) + balanced heavy contract halves + remaining\
    \ non-CLI reporting shards.\n     * Lane 2 (low_contention_cli, max_workers=2, runs ONLY AFTER Lane 1 drains so shard_target_corpus\
    \ is finished, clean env --no-cov): shard_consumers_v788_capstone, historical_module_2 (tests/python/test_v781_capstone_9179.py),\
    \ and any other 60s-terminal-check private-CLI capstone shards.\n     * Lane 3 (serial_victris, concurrency=1, runs AFTER\
    \ Lane 2 drains, clean env --no-cov): all 11 Victris test modules (9258 through 9566).\n2. RESIDUAL 2 (Conflated whole-function\
    \ <180s check on historical_module_2):\n   - In Exp9564, historical_module_2 (tests/python/test_v781_capstone_9179.py)\
    \ passed 10/10 tests (exit_code=0, 381.28s), including test_private_real_cli (267.18s) with ZERO 180s subprocess timeouts\
    \ (the test runs multiple sequential subprocess.run(..., timeout=180) calls for --from-work, --cold-replay, and tamper\
    \ controls).\n   - v810_union_remediation.py:343 wrongly checked whole-function duration < 180 instead of per-subprocess\
    \ timeout + multi-subprocess function headroom.\n   - FIX: Keep test_v781_capstone_9179.py's internal 180s per-subprocess\
    \ timeout untouched, run historical_module_2 in Lane 2 (low_contention_cli, after shard_target_corpus completes), and\
    \ require exit_code == 0, failed_nodes == 0, timed_out == False, total shard duration < 900s, and test_private_real_cli\
    \ total call duration < 450s.\n3. RESIDUAL 3 (Imbalanced heavy-node swap + tight 900s cap on shard_consumers_v809_contract_b):\n\
    \   - In Exp9564, v810_union_remediation.py lines 160-169 swapped test_isolated_v780_to_v808_historical_roots (162.70s)\
    \ OUT of v809_contract_a and INTO v809_contract_b alongside test_interleaved_generations (317.24s), stacking 480s of runtime\
    \ into one half. Even so, v809_contract_b passed ALL 32/32 tests in 957.27s (exit_code=0, 0 failures), missing the arbitrary\
    \ 900s budget check by 57s.\n   - FIX: Remove the imbalanced swap so v809_contract_a keeps test_isolated_v780_to_v808_historical_roots\
    \ and v809_contract_b keeps test_interleaved_generations (exact match to v810_contract.V809_CONTRACT_A_NODES / B_NODES,\
    \ and matching opposite-half balance for V810 and V811 contract halves!), add verify_v811_contract_partition(), and calibrate\
    \ the per-half shard budget to < 1200s (still well below SHARD_DEADLINE_S=1800s).\n\nEXISTING CODE TO READ FIRST:\n\n\
    - python/carnot/reporting/v810_union_remediation.py (existing four-defect remediation, lines 153-210 heavy partitions,\
    \ lines 311-345 execute_union_shards & shard_budget_passed)\n- python/carnot/reporting/v788_corpus_prefilter.py (already-accelerated\
    \ lossless scan_corpus from Exp9564 \u2014 preserve 100% parity and coverage)\n- python/carnot/reporting/v811_contract.py\
    \ (from Exp9577; 41 shards, V810_CONTRACT_A/B_NODES)\n- tests/python/test_v810_union_remediation_9564.py\n- results/experiment_9564_v810_union_remediation.json\
    \ (sha256:626bd1eb597a0d8d931c7eeb157092c09fe8cb84cd1a6a05a3aedaaa4b2d18e4)\n- openspec/capabilities/research-reporting/spec.md\n\
    \nTASK:\n\nExp9578: Implement the three-lane clean-env scheduler (Lane 1 parallel_lpt -> Lane 2 low_contention_cli after\
    \ shard_target_corpus drains -> Lane 3 serial_victris), fix the historical_module_2 multi-subprocess budget, restore balanced\
    \ opposite-half partitions for v809/v810/v811 contracts with a <1200s half-shard budget, verify all targeted remediated\
    \ shards pass 100 percent with zero assertion weakening and zero 500 MB watchdog weakening, and export the shared execute_union_shards()\
    \ scheduler and partition verifiers for Exp9579.\n\nDeliver results/experiment_9578_v811_union_remediation.json (strictly\
    \ < 10 MB via hashed compact sidecars).\n\nImplement:\n- openspec/capabilities/research-reporting/spec.md (REQ-REPORT-9578-V811,\
    \ SCENARIO-REPORT-9578-V811)\n- python/carnot/reporting/v811_union_remediation.py (three-lane scheduler execute_union_shards,\
    \ balanced verify_v793/v808/v809/v810/v811_contract_partition, calibrated shard_budget_passed, pre-flight CLI coverage\
    \ gate, compact sidecars)\n- scripts/experiments/experiment_9578_v811_union_remediation.py\n- tests/python/test_v811_union_remediation_9578.py\
    \ (100 percent owned statement coverage, zero exclusions, including <15s pre-flight CLI 100 percent coverage check and\
    \ negative controls proving Lane 2 never overlaps shard_target_corpus, heavy-node balance invariant, and clean-env stripping\
    \ of COVERAGE_RCFILE/COVERAGE_FILE/COVERAGE_CORE/COVERAGE_PROCESS_START)\n\nDO NOT WEAKEN ANY TEST ASSERTION, ANY 60s\
    \ TERMINAL CHECK TIMEOUT, ANY 180s SUBPROCESS TIMEOUT, ANY VICTRIS <5.0ms ASSERTION, OR THE 500 MB MEMORY WATCHDOG.\n\n\
    MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load any LLM; current_llm_invocations=0, generated_tokens=0.\n\
    \nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after\
    \ every shard execution, test run, lint check, or subprocess that can take minutes, and inside loops with 30-60s heartbeats\
    \ so no silence gap ever exceeds 600 seconds.\n2. Write any new or edited file exceeding 200 lines in multiple tool calls\
    \ of at most 200 lines each, emitting a short progress message between file chunks.\n3. Update openspec/capabilities/research-reporting/spec.md\
    \ first with REQ-REPORT-9578-V811 and SCENARIO-REPORT-9578-V811.\n4. Build python/carnot/reporting/v811_union_remediation.py\
    \ and scripts/experiments/experiment_9578_v811_union_remediation.py closing all three exact Exp9564 residuals (Lane 1\
    \ parallel_lpt -> Lane 2 low_contention_cli post-corpus -> Lane 3 serial_victris; balanced opposite-half heavy partitions\
    \ with <1200s per-half budget; honest historical_module_2 multi-subprocess <450s function / <900s shard budget; clean\
    \ non-owning --no-cov env; compact hashed sidecars).\n5. Write tests/python/test_v811_union_remediation_9578.py covering\
    \ 100 percent of owned statements with zero exclusions, including test_cli_full_statement_coverage_preflight, three-lane\
    \ ordering controls (proving Lane 2 starts strictly after Lane 1 drains and Lane 3 starts strictly after Lane 2 drains),\
    \ heavy-node opposite-half balance tests, and private CLI outside-checkout replay.\n6. Run the fast (<15s) pre-flight\
    \ CLI coverage and invariant test (`pytest tests/python/test_v811_union_remediation_9578.py -k \"preflight or scheduler\
    \ or partition\" -q`) FIRST before running the live remediated shards.\n7. Run scripts/experiments/experiment_9578_v811_union_remediation.py\
    \ --date {date} to verify all targeted remediated shards (Lane 1: shard_target_corpus, shard_consumers_v788_prefilter,\
    \ historical_successor_v793_a/b, shard_consumers_v809_contract_a/b, shard_consumers_v810_contract_a/b; Lane 2 post-corpus:\
    \ shard_consumers_v788_capstone, historical_module_2), owned tests, 100 percent owned coverage, ruff check/format, strict\
    \ mypy, and spec_coverage, writing results/experiment_9578_v811_union_remediation.json (< 10 MB).\n8. Verify cold replay\
    \ (`--cold-replay`), scripts/adversarial_verify.py, and scripts/verdict_row_consistency_lint.py --strict on results/experiment_9578_v811_union_remediation.json,\
    \ stopping measurement by 3300s to reserve 1200s for validation and 300s for publication.\n\nREQUIRED ARTIFACT FIELDS:\n\
    - experiment_id (9578), milestone (2026.11.811), task_id (exp9578-union-remediation), run_date, duration_s, random_seed,\
    \ reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_deterministic_validation_remediation), inference_substrate_class\
    \ (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- honest_verdict: complete_positive_v811_union_remediation\
    \ or complete_null_v811_union_remediation (iff all three Exp9564 residuals, all targeted shards across Lane 1 and Lane\
    \ 2, 100 percent owned coverage, and all checks pass) or complete_disqualified_v811_union_remediation.\n- verdict_class:\
    \ positive | null | blocked | disqualified | partial.\n- union_remediation_ready_score: integer 0/1 (1 iff all three Exp9564\
    \ residuals are closed with verified Lane 1 + Lane 2 shard passes, balanced heavy-contract partitions, 100 percent owned\
    \ coverage including CLI, and cold replay).\n- residual_remediation_rows (3 rows for residual_1_post_corpus_cli_lane,\
    \ residual_2_historical_module_2_budget, residual_3_balanced_heavy_contract_halves with negative_control_observed, remediated_passed,\
    \ before_duration_s, after_duration_s), remediated_shard_rows, heavy_contract_partitions, per_unit_rows / rows, owned_statement_coverage,\
    \ required_checks_passed, gate_check_summary, validation_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_9578_v811_union_remediation.py --date {date}\n\nDo NOT push. Do NOT\
    \ modify scripts/research_conductor.py."
- id: exp9579-forward-qualification
  title: 'Exp9579: Execute the complete remediated V811 validation union once across three-lane clean-env disjoint shards
    (LPT parallel -> post-corpus CLI -> serial Victris)'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.811
  deliverable: results/experiment_9579_v811_forward_qualification.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  gated_on:
  - upstream: exp9578-union-remediation
    artifact_field: union_remediation_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9565-forward-qualification
    verdict: blocked_gate_check_failed
    addressed_by: In V810, exp9565-forward-qualification (results/experiment_9565_forward_qualification.json, sha256:5bae8239e18495bcb999727d77e5805c2451ae70f558f0ac3e84c00f626adc0a)
      refused at conductor pre-gate solely because exp9564-union-remediation returned union_remediation_ready_score=0 on three
      scheduling/budget residuals despite cutting shard_target_corpus to 587.24s and passing all heavy contract tests. Exp9578
      closes all three residuals (three-lane post-corpus CLI scheduler, honest historical_module_2 budget, and balanced heavy-contract
      halves) so Exp9579 runs the complete union once cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9551-forward-qualification
    verdict: complete_null_v809_forward_qualification
    addressed_by: 'In V809, Exp9551 (sha256:b9679a4419fb3c761938c58c9f9e7166d9d1ad92f4b999469aff6a1b946c6e43) ran 3303.35s
      completing 1420/1705 nodes and failed on four mechanical defects: non-owning --cov/COVERAGE_RCFILE leak (v781_capstone
      180s timeout, v788_capstone terminal_checks), HEAVY_CONTRACT_MAX_WORKERS=2 starvation, monolithic contract shards hitting
      1800s, and shard_target_corpus hitting 1800s. Exp9564 closes all four defects and Exp9565 runs the unified 8-worker
      LPT clean-env union to reach forward_validation_ready_score=1.'
    retire_if_same_verdict: true
  - experiment_id: exp9537-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V808, exp9537-forward-qualification cascade-skipped solely because exp9536-validation-closure blocked
      on exp9535-contract's 3-line Attempt-1 CLI coverage miss and Attempt-2 timeout despite 29/29 shards passing. Exp9549
      fixes CLI pre-flight coverage and LPT scheduling to unblock Exp9550 and Exp9551.
    retire_if_same_verdict: true
  - experiment_id: exp9523-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V807, exp9523-forward-qualification cascade-skipped solely because exp9521-contract disqualified on direct_consumers_v790
      (test_victris_ensemble_selfplay_9286.py:269 still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris
      files into serial_no_trace so Exp9536 closes the four Exp9326 residuals and Exp9537 completes the full validation union.
    retire_if_same_verdict: true
  - experiment_id: exp9509-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V806, exp9509-forward-qualification cascade-skipped after exp9508-validation-closure was pre-gate blocked
      on exp9507-contract. Exp9521 fixes the 2-shard Victris contention defect so Exp9522 closes the 4 Exp9326 residuals and
      Exp9523 executes the complete validation union once.
    retire_if_same_verdict: true
  - experiment_id: exp9495-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V805, Exp9495 skipped on retired upstream Exp9494 after Exp9493 disqualified on the _YAML_CACHE memory-leak/mutation
      regression. Exp9507 fixes both defects and Exp9508 closes the four Exp9326 residuals before Exp9509 runs the complete
      remediated V806 validation union once.
    retire_if_same_verdict: true
  - experiment_id: exp9481-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V804, exp9481-forward-qualification pre-emptively gate-skipped (experiments_completed=0, results/operational_retro_2026_11_804.json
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
  - experiment_id: exp9467-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V803, exp9467-forward-qualification was pre-emptively skipped (blocked_upstream_retired, experiments_completed=0,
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
  - experiment_id: exp9453-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V802, exp9453-forward-qualification never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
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
  - experiment_id: exp9439-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V801, exp9439-forward-qualification never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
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
  - experiment_id: exp9425-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V800, exp9425-forward-qualification never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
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
  - experiment_id: exp9411-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V799, exp9411-forward-qualification never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9397-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V798, exp9397-forward-qualification never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9383-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V797, exp9383-forward-qualification never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9369-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V796, exp9369-forward-qualification never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9355-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V795, exp9355-forward-qualification never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9341-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V794, exp9341-forward-qualification never executed (experiments_completed=0) because the 39-file uncommitted
      sequential (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added
      test_v793_validation_remediation_9326.py, and generation 793 was not yet isolated in historical_contract_inputs.py.
      V795 preserves V794 bytes, isolates generation 793 plus read-only root memoization in Exp9353, closes the 4 Exp9326
      residuals in Exp9354, and integrates V795 arXiv findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404,
      2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9327-forward-qualification
    verdict: blocked_gate_check_failed
    addressed_by: Exp9327 skipped in V793 because Exp9326 finished 12/13 Exp9271 shards and disqualified on four exact mechanical
      residuals (+519MB teardown leak, tight 1050s successor deadlines, dirty count_validator_8567.py during v784 run, and
      21 uncovered modified lines + unrequested full_python_suite). Exp9340 closes all four before Exp9341 executes the complete
      union with deadline=1800 and bounded max_workers=2 on heavy shards.
    retire_if_same_verdict: true
  - experiment_id: exp9313-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: Exp9313 skipped in V792 solely because Exp9311 blocked on V792 4-vs-14 planner truncation despite passing
      replay_authority_ready_score=1. V793 fixes contract parity in Exp9325 and remediates all five Exp9271 shard defects
      in Exp9326 so Exp9327 executes the complete union once.
    retire_if_same_verdict: true
  - experiment_id: exp9299-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: Exp9299 skipped in V791 because Exp9297 blocked on V791 9-vs-14 planner mismatch and direct_consumers_v788_contract
      timeout. Exp9311 fixes both and Exp9312 remediates all five Exp9271 shard defects so Exp9313 executes the complete union
      once.
    retire_if_same_verdict: true
  - experiment_id: exp9285-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9285 skipped in V790.
    retire_if_same_verdict: true
  - experiment_id: exp9271-forward-qualification
    verdict: complete_null_v789_forward_qualification
    addressed_by: Exp9271 ran all 1,226 nodes in 3098.3s and isolated five exact mechanical shard defects. Exp9312 fixes and
      verifies all five defects and all 13 previously-failing shards before Exp9313 executes the full union.
    retire_if_same_verdict: true
  - experiment_id: exp9257-forward-qualification
    verdict: blocked_gate_check_failed
    addressed_by: Retain prior failure. Exp9270 cleared corpus_scan_ready_score=1 and Exp9312 clears all five Exp9271 shard
      defects.
    retire_if_same_verdict: true
  - experiment_id: exp9243-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9243 skipped in V787.
    retire_if_same_verdict: true
  - experiment_id: exp9229-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9229 skipped in V786.
    retire_if_same_verdict: true
  - experiment_id: exp9224-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9224 skipped in V785.
    retire_if_same_verdict: true
  - experiment_id: exp9210-forward-qualification
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9311 isolates V780-V791 roots and Exp9312 remediates all 13 failing shards before
      Exp9313 executes.
    retire_if_same_verdict: true
  - experiment_id: exp9196-forward-qualification
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9311 and Exp9312 supply verified replay and shard-remediation prerequisites.
    retire_if_same_verdict: true
  - experiment_id: exp9182-forward-qualification
    verdict: blocked_gate_check_failed
    addressed_by: Retain prior failure. Exp9313 gates on Exp9312 shard_remediation_ready_score==1 rather than retired Exp9181/9182.
    retire_if_same_verdict: true
  - experiment_id: exp9168-forward-qualification
    verdict: blocked_gate_check_failed
    addressed_by: Retain prior failure. Exp9313 runs only after Exp9312 qualifies all remediated shards.
    retire_if_same_verdict: true
  - experiment_id: exp9154-forward-qualification
    verdict: blocked_gate_check_failed
    addressed_by: Retain prior failure. Exp9313 uses measured-cost parallel single-pass orchestration.
    retire_if_same_verdict: true
  - experiment_id: exp9140-v779-forward-qualification
    verdict: complete_blocked_infeasible_forward_schedule
    addressed_by: Retain prior failure. Exp9313 executes each obligation once with measured elapsed clocks and lossless corpus
      traversal.
    retire_if_same_verdict: true
  - experiment_id: exp9125-receipt-qualification
    verdict: complete_disqualified_bounded_receipt_qualification
    addressed_by: Retain prior failure. Exp9313 preserves every original assertion and real CLI receipt check.
    retire_if_same_verdict: true
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9565-forward-qualification
    (sha256:5bae8239e18495bcb999727d77e5805c2451ae70f558f0ac3e84c00f626adc0a); Exp9578 closes the exact three Exp9564 scheduling/budget
    residuals before Exp9579 executes the three-lane clean-env union.'
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nIn V810, Exp9563 (sha256:47f5a6e8515eb59ddf74a474ac6e32c9783c5114f3c8e0d2fffae2f0c07bbb42)\
    \ passed contract_ready_score=1 across 37/37 shards and Exp9564 (sha256:626bd1eb597a0d8d931c7eeb157092c09fe8cb84cd1a6a05a3aedaaa4b2d18e4)\
    \ cut shard_target_corpus from 1800.67s to 587.24s while surfacing three scheduling/budget residuals that blocked Exp9565\
    \ (sha256:5bae8239e18495bcb999727d77e5805c2451ae70f558f0ac3e84c00f626adc0a).\n\nIn V811, Exp9577 qualifies the 41-shard\
    \ V811 contract (`contract_ready_score==1`) and Exp9578 closes all three Exp9564 scheduling/budget residuals (`union_remediation_ready_score==1`),\
    \ exporting the three-lane clean-env scheduler (`execute_union_shards`) and balanced heavy-contract partitions.\n\nExp9579\
    \ executes the complete original 621 plus 53 V779 nodes and every affected V780-V810 obligation (including Exp9270/Exp9564\
    \ lossless corpus traversal, all 11 Victris test suites, all contract and capstone suites, and E2E-018/021) ONCE under\
    \ the current revision to clear `forward_validation_ready_score=1` and immediately unlock Phase 2 frozen `unsloth/Qwen3.8-27B-GGUF`\
    \ human-panel execution (`Exp9581`-`Exp9589`).\n\nEXISTING CODE TO READ FIRST:\n\n- python/carnot/reporting/v811_union_remediation.py\
    \ (from Exp9578; three-lane execute_union_shards, balanced heavy-contract partitions, clean-env non-owning --no-cov runner)\n\
    - python/carnot/reporting/v809_forward_qualification.py (complete node union accounting, compact node_completion_sidecar,\
    \ E2E-018/021 tail checks)\n- python/carnot/reporting/v811_contract.py (from Exp9577)\n- openspec/capabilities/research-reporting/spec.md\n\
    \nTASK:\n\nExp9579: Execute the complete remediated V811 validation union ONCE across disjoint shards using Exp9578's\
    \ three-lane clean-env scheduler:\n1. Lane 1 (`parallel_lpt`, `ThreadPoolExecutor(max_workers=8)`):\n   - Launch `shard_target_corpus`\
    \ at LPT rank 0 (`deadline_s=2400`, `--no-cov`, unset `COVERAGE_RCFILE`/`COVERAGE_FILE`/`COVERAGE_CORE`/`COVERAGE_PROCESS_START`).\n\
    \   - Run `owned_tests` with `--cov=carnot.reporting.v811_forward_qualification` and `scripts/experiments/experiment_9579_v811_forward_qualification.py`\
    \ ONLY (100 percent owned coverage, zero exclusions, preceded by the <15s pre-flight CLI coverage gate).\n   - Run all\
    \ balanced heavy contract halves (`v793_a/b`, `v808_a/b`, `v809_a/b`, `v810_a/b`, `v811_a/b`) and all remaining non-CLI\
    \ reporting/adversarial shards in LPT order with `--no-cov` and clean env.\n2. Lane 2 (`low_contention_cli`, `ThreadPoolExecutor(max_workers=2)`,\
    \ starts strictly AFTER Lane 1 drains so `shard_target_corpus` is finished):\n   - Run `shard_consumers_v788_capstone`\
    \ (`test_v788_capstone_9268.py`), `historical_module_2` (`test_v781_capstone_9179.py`), and any other 60s-terminal-check\
    \ private-CLI capstone shards with `--no-cov` and clean env.\n3. Lane 3 (`serial_victris`, concurrency=1, starts strictly\
    \ AFTER Lane 2 drains):\n   - Run all 11 Victris test modules (`9258` through `9566`) serially without coverage tracing\
    \ overhead, preserving every `<5.0 ms/tick` assertion.\n4. Keep primary JSON strictly `< 10 MB` (target `< 4 MB`) via\
    \ hashed compact sidecars (`node_completion_sidecar`, `validation_receipts_sidecar`).\n5. Never weaken any assertion,\
    \ timeout, or 500 MB memory watchdog, and never drop any node from the complete union.\n\nDeliver results/experiment_9579_v811_forward_qualification.json.\n\
    \nImplement:\n- openspec/capabilities/research-reporting/spec.md (REQ-REPORT-9579-V811, SCENARIO-REPORT-9579-V811)\n-\
    \ python/carnot/reporting/v811_forward_qualification.py\n- scripts/experiments/experiment_9579_v811_forward_qualification.py\n\
    - tests/python/test_v811_forward_qualification_9579.py (100 percent owned statement coverage, zero exclusions, including\
    \ <15s CLI coverage pre-flight and disjoint-union completeness check)\n\nMODEL_SPECS: []. Requested inference_substrate_class:\
    \ no_model_load. Do not load any LLM; current_llm_invocations=0, generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed\
    \ progress line (`print(..., flush=True)`) at each phase boundary, before and after every shard launch, lane drain, lint\
    \ check, or subprocess that can take minutes, and inside loops with 30-60s heartbeats so no silence gap ever exceeds 600\
    \ seconds.\n2. Write any new or edited file exceeding 200 lines in multiple tool calls of at most 200 lines each, emitting\
    \ a short progress message between file chunks.\n3. Update openspec/capabilities/research-reporting/spec.md first with\
    \ REQ-REPORT-9579-V811 and SCENARIO-REPORT-9579-V811.\n4. Implement python/carnot/reporting/v811_forward_qualification.py\
    \ and scripts/experiments/experiment_9579_v811_forward_qualification.py consuming Exp9578's three-lane scheduler and balanced\
    \ heavy-contract partitions, verifying exact disjoint complete node coverage with zero duplicates and zero Victris modules\
    \ in parallel lanes.\n5. Write tests/python/test_v811_forward_qualification_9579.py achieving 100 percent owned statement\
    \ coverage with zero exclusions, including test_cli_full_statement_coverage_preflight, three-lane separation controls,\
    \ disjoint union verification, and private CLI cold replay.\n6. Run the fast (<15s) pre-flight CLI coverage test (`pytest\
    \ tests/python/test_v811_forward_qualification_9579.py -k \"preflight or union\" -q`) FIRST before executing the full\
    \ union.\n7. Run scripts/experiments/experiment_9579_v811_forward_qualification.py --date {date} to execute the complete\
    \ V811 validation union once across Lane 1, Lane 2, and Lane 3, plus ruff check/format, strict mypy, spec_coverage, and\
    \ E2E-018/021 checks, writing results/experiment_9579_v811_forward_qualification.json (< 10 MB) and hashed sidecars.\n\
    8. Verify cold replay (`--cold-replay`), scripts/adversarial_verify.py, and scripts/verdict_row_consistency_lint.py --strict\
    \ on results/experiment_9579_v811_forward_qualification.json, stopping measurement by 3300s to reserve 1200s for validation\
    \ and 300s for publication.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9579), milestone (2026.11.811), task_id (exp9579-forward-qualification),\
    \ run_date, duration_s, random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_deterministic_validation_union),\
    \ inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- honest_verdict: complete_positive_v811_forward_qualification\
    \ (iff complete node union passes with 0 failed/censored/missing/duplicate, 100 percent owned coverage including CLI,\
    \ E2E-018/021 pass, and <10 MB primary size) or complete_null_v811_forward_qualification or complete_disqualified_v811_forward_qualification.\n\
    - verdict_class: positive | null | blocked | disqualified | partial.\n- forward_validation_ready_score: integer 0/1 (1\
    \ iff complete union passes once under current revision with 100 percent owned coverage, E2E-018/021 pass, zero failed/censored/missing\
    \ nodes, and cold replay).\n- per_unit_rows / rows (one row per shard and tail check with execution_lane, status, duration_s,\
    \ pass_score), node_union_summary, node_completion_sidecar, owned_statement_coverage, required_checks_passed, gate_check_summary,\
    \ validation_receipts, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python\
    \ -u scripts/experiments/experiment_9579_v811_forward_qualification.py --date {date}\n\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9580-victris-optimal-alt-regret
  title: 'Exp9580: Advance Victris to v12 with Optimal Alternating Regret OLO/OCO (2608.24731), Pooled Cost Projection Energy-Weighted
    Conformal Control (OpenReview 2026), Audit-Certified Conformal Routing (OpenReview 2026), and 12-Gen Conformal Elo'
  phase: 1
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 35
  per_unit_rows: true
  milestone: 2026.11.811
  deliverable: results/experiment_9580_v811_victris_optimal_alt_regret.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): independent continuous self-learning (FR-11) continuation
    following qualified Victris v11_exp9566 (sha256:e512c262a19538c71a8213ea2157d6acc03bce4b8e2ade179a8633f09b3500d7, victris_v11_ready_score=1,
    100% coverage); Exp9580 advances to v12_exp9580 with Optimal Alternating Regret (2608.24731), Pooled Cost Projection (OpenReview
    2026), and Audit-Certified Conformal Routing (OpenReview 2026).'
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nThis experiment advances Carnot's Continuous Self-Learning (FR-11)\
    \ track independently of the Phase 1 validation union gate. In V810, Exp9566 (results/experiment_9566_v810_victris_constrained_rm.json,\
    \ sha256:e512c262a19538c71a8213ea2157d6acc03bce4b8e2ade179a8633f09b3500d7, 294,596 bytes) qualified Victris `v11_exp9566`\
    \ (`python/carnot/victris/constrained_rm.py`, 981 + 10 statements at 100.0 percent coverage, `<5.0 ms/tick` GC-guarded\
    \ timing, `victris_v11_ready_score=1`, `verdict_class=null` with `arena_sim_installed=false`, `heldout_matches_played=0`).\n\
    \nThe V811 literature scan (`research-references.md`, 2026-11-29 UTC) identified three composable upgrades for constrained\
    \ continuous online equilibrium and conformal control:\n1. **Optimal Alternating Regret for Online Learning and Games\
    \ (`arXiv:2608.24731`, Tao & Zheng, Aug 2026):** Achieves constant $O(\\log d)$ alternating regret over the probability\
    \ simplex $\\Delta_d$ (independent of horizon $T$) and $O(d \\log(1 + T/d))$ over general compact convex sets, yielding\
    \ $O(\\log d / T)$ convergence to Nash Equilibria in two-player zero-sum games and $O(\\log d / T)$ to Coarse Correlated\
    \ Equilibria (CCE) in two-player general-sum games without extra $\\log T$ factors.\n2. **Energy-Weighted Conformal Classification\
    \ & Pooled Cost Projection (`PCP`, OpenReview 2026):** Identifies efficiency failure modes where label-independent nuisance\
    \ features inflate joint energy scores, and introduces Pooled Cost Projection (PCP) to bound escalation and prediction-set\
    \ cost while keeping finite-sample coverage guarantees.\n3. **Audit-Certified Conformal Routing (`ACR`, OpenReview 2026):**\
    \ Uses split-conformal prediction intervals with reward-based routing to certify online strategy updates before committing\
    \ them, preventing noisy or misaligned self-play steps from corrupting the running policy.\n\nEXISTING CODE TO READ FIRST:\n\
    \n- python/carnot/victris/constrained_rm.py (v11_exp9566: Constrained RM+ KKT, IREG-PRM+, NP-OGD, OCPQ, 11-Gen Conformal\
    \ Elo, GC-guarded per-tick timing)\n- python/carnot/victris/alternating_prm.py (v10_exp9552)\n- tests/python/test_victris_constrained_rm_9566.py\
    \ (both-branch offline/live testing, GC state preservation, private CLI outside checkout)\n- results/experiment_9566_v810_victris_constrained_rm.json\
    \ (sha256:e512c262a19538c71a8213ea2157d6acc03bce4b8e2ade179a8633f09b3500d7)\n- openspec/capabilities/victris-self-learning/spec.md\
    \ (or matching Victris OpenSpec capability file \u2014 check `openspec/capabilities/` first)\n\nTASK:\n\nExp9580: Advance\
    \ Victris from `v11_exp9566` to `v12_exp9580` in `python/carnot/victris/optimal_alt_regret.py` implementing:\n1. **Optimal\
    \ Alternating Regret OLO/OCO Learner (`2608.24731`):** Alternating simplex and bounded-convex updates with constant $O(\\\
    log d)$ simplex alternating regret tracking, evaluated head-to-head against `v11_exp9566` Constrained RM+ and `IREG-PRM+`\
    \ on deterministic zero-sum and general-sum strategic games (`exploitability_v12 <= exploitability_v11` or monotone $O(1/T)$\
    \ CCE/Nash convergence verified on per-unit rows).\n2. **Pooled Cost Projection (`PCP`) Energy-Weighted Conformal Controller\
    \ (OpenReview 2026):** Diagnoses nuisance-feature energy inflation on synthetic nuisance-injected states and applies Pooled\
    \ Cost Projection to bound average action/escalation cost below target budget while keeping empirical coverage >= $1 -\
    \ \\alpha$.\n3. **Audit-Certified Conformal Routing (`ACR`, OpenReview 2026):** Split-conformal update certification gate\
    \ that audits candidate self-play policy updates before promotion and rejects uncertified high-risk updates while preserving\
    \ monotone safety.\n4. **12-Generation Conformal Elo (`v1_exp9258` through `v12_exp9580`):** Extends the deterministic\
    \ 11-generation Conformal Elo ladder with strict `<5.0 ms/tick` GC-guarded `time.thread_time_ns()` timing (preserving\
    \ caller `gc.isenabled()` state!).\n5. **Strict honesty boundary on `arena_sim`:** Check for `arena_sim` wheel (`sha256:5393811ad663f2b1c9fdf5dac9a83f317894fc04c39463bdda7551762c5a010c`).\
    \ When absent, qualify cleanly offline with `arena_sim_installed=false`, `heldout_matches_played=0`, `scientific_effect_measured=false`,\
    \ `verdict_class=\"null\"`, `honest_verdict=\"complete_null_victris_v12_optimal_alt_regret_qualified_no_arena_sim\"`,\
    \ and `victris_v12_ready_score=1` \u2014 NEVER fabricate live matches!\n\nDeliver results/experiment_9580_v811_victris_optimal_alt_regret.json.\n\
    \nImplement:\n- OpenSpec capability update (REQ-VICTRIS-9580-V811, SCENARIO-VICTRIS-9580-V811)\n- python/carnot/victris/optimal_alt_regret.py\n\
    - scripts/experiments/experiment_9580_v811_victris_optimal_alt_regret.py\n- tests/python/test_victris_optimal_alt_regret_9580.py\
    \ (100 percent owned statement coverage on both module and CLI with zero exclusions, testing both offline and mocked-live\
    \ `arena_sim` branches, GC-state preservation, `<5.0 ms/tick` timing, and outside-checkout private CLI cold replay)\n\n\
    MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load any LLM; current_llm_invocations=0, generated_tokens=0.\n\
    \nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after\
    \ every benchmark, test run, coverage check, lint check, or subprocess that can take minutes, and inside multi-generation\
    \ loops so no silence gap ever exceeds 600 seconds.\n2. Write any new or edited file exceeding 200 lines in multiple tool\
    \ calls of at most 200 lines each, emitting a short progress message between file chunks.\n3. Locate the Victris capability\
    \ spec in openspec/capabilities/ and add REQ-VICTRIS-9580-V811 and SCENARIO-VICTRIS-9580-V811 first (spec-first workflow).\n\
    4. Implement python/carnot/victris/optimal_alt_regret.py (Optimal Alternating Regret OLO/OCO 2608.24731, Pooled Cost Projection\
    \ OpenReview 2026, Audit-Certified Conformal Routing OpenReview 2026, 12-Gen Conformal Elo, GC-guarded `<5.0 ms/tick`\
    \ timing) and scripts/experiments/experiment_9580_v811_victris_optimal_alt_regret.py.\n5. Write tests/python/test_victris_optimal_alt_regret_9580.py\
    \ achieving 100.0 percent statement coverage across python/carnot/victris/optimal_alt_regret.py and scripts/experiments/experiment_9580_v811_victris_optimal_alt_regret.py\
    \ with zero exclusions.\n6. Run pytest with coverage, ruff check, ruff format --check, strict mypy, and scripts/check_spec_coverage.py\
    \ on the owned files.\n7. Run scripts/experiments/experiment_9580_v811_victris_optimal_alt_regret.py --date {date} to\
    \ produce results/experiment_9580_v811_victris_optimal_alt_regret.json.\n8. Verify cold replay (`--cold-replay`), scripts/adversarial_verify.py,\
    \ and scripts/verdict_row_consistency_lint.py --strict on results/experiment_9580_v811_victris_optimal_alt_regret.json.\n\
    \nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9580), milestone (2026.11.811), task_id (exp9580-victris-optimal-alt-regret),\
    \ run_date, duration_s, random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_deterministic_victris_v12),\
    \ inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- honest_verdict: complete_null_victris_v12_optimal_alt_regret_qualified_no_arena_sim\
    \ (when arena_sim absent and all offline checks pass) or complete_positive_victris_v12_optimal_alt_regret (only if authenticated\
    \ arena_sim wheel runs held-out matches) or complete_disqualified_victris_v12_optimal_alt_regret.\n- verdict_class: null\
    \ | positive | disqualified | blocked | partial (use \"null\" when arena_sim is absent and offline qualification passes).\n\
    - victris_v12_ready_score: integer 0/1 (1 iff all offline/live checks, <5.0 ms/tick target, O(log d) alternating regret\
    \ convergence vs v11 baseline, PCP cost bound under nuisance features, ACR update-certification rejection control, 12-gen\
    \ Conformal Elo, 100 percent owned coverage, and cold replay pass).\n- arena_sim_installed (bool), heldout_matches_played\
    \ (int, 0 if wheel absent), scientific_effect_measured (bool), alternating_regret_rows, pcp_nuisance_cost_rows, acr_routing_rows,\
    \ tick_latency_rows, conformal_elo_rows (12 generations v1..v12), per_unit_rows / rows, owned_statement_coverage, required_checks_passed,\
    \ gate_check_summary, validation_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u\
    \ scripts/experiments/experiment_9580_v811_victris_optimal_alt_regret.py --date {date}\n\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9581-logit-runtime
  title: 'Exp9581: Qualify frozen Qwen3.8-27B forwards and all three shard budgets'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.811
  deliverable: results/experiment_9581_v811_logit_runtime.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9579-forward-qualification
    artifact_field: forward_validation_ready_score
    op: ==
    value: 1
  - upstream: exp9577-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned V811 lineage continuation vs exp9567-logit-runtime;
    Exp9563 passed 37/37 shards in V810, Exp9578 closes the exact three Exp9564 scheduling/budget residuals, and Exp9579 qualifies
    the three-lane clean-env union.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Exp9301 skipped in V791 and V792 did not reach Phase 2 due to planner truncation despite
    Exp9311 passing replay_authority_ready_score=1 (14/14 shards). After Exp9577-Exp9579 qualify matching 14-task parity,
    isolated V780-V807 roots, five remediated shard defects, and the complete validation union, Exp9581 qualifies frozen unsloth/Qwen3.8-27B-GGUF
    teacher-forced forwards on GPU0 and projects all three 100-qid shard budgets. The original human panel remains exposed
    development; no independent generalization is claimed.

    EXISTING CODE TO READ FIRST:

    research-references.md (V811 planning scan); CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml;
    openspec/change-proposals/research-roadmap-vNEXT.md; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py;
    python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/embedding_runtime_9098.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; results/experiment_9098_v776_embedding_runtime.json;
    results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9581: Qualify frozen Qwen forwards and all three shard budgets. Deliver results/experiment_9581_v811_logit_runtime.json.
    Implement scripts/experiments/experiment_9581_v811_logit_runtime.py using existing library seams. MODEL_SPECS: [{{"hf_id":
    "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested inference_substrate_class: model_load_no_generation.
    Use frozen Qwen teacher-forced forwards only; generated_tokens=0. model_load_no_generation has a 2-second floor; do not
    add token generation or duration padding.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9579 forward_validation_ready_score==1
    and Exp9577 static_methods_ready_score==1). Check imports, CPU/memory limits and private free disk (>=2 GiB). Resolve
    cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M; verify GGUF embedded tokenizer via llama.cpp (never
    AutoTokenizer), GPU0 lease, free VRAM and llama_supports_gpu_offload()==True. Pin GGUF and llama.cpp build hashes. Leave
    GPU1 untouched. Any missing resource writes terminal blocked_no_run with gate_check_summary; no download or small-model
    fallback.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9511-V811 and SCENARIO-REPORT-9511-V811, extend specs
    first, and write failing controls before code.

    4. Bind the frozen Exp9126 tokenization, Question/Answer prefix bytes, caps 256/768, full vocabulary and chunk128 protocol.
    Freeze a six-text pilot selected by text-length quantiles from the label-blind roster before model access.

    5. Verify serial versus chunk128 logit parity within atol 1e-5 / rtol 1e-4, identical token IDs, exact first-answer alignment,
    context reset, one-token answers, adjacent chunk boundaries and nonfinite-output refusal.

    6. Measure load, forward, float64 reduction, serialization, checkpoint and memory/disk costs. Project each of the three
    300-answer shards from its capped token lengths and worst observed per-token rate plus load/checkpoint overhead. Require
    each full shard projection <= 3300 seconds and free disk >= 2 GiB plus measured storage. Emit logit_runtime_ready_score
    and shard_feasible_score separately; generated_tokens remains 0.

    7. Run owned unit and real child-process coverage with 100 percent owned statements and zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and outside-checkout private CLI E2E-018/021 checks.

    8. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix
    must agree with its verdict class.

    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence,
    retirement or gate failure is blocked. Only unfinished owned work is partial.

    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every
    blocked result names its failed operand; missing evidence differs from an observed zero.

    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce
    invented measurements.

    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason,
    censor_reason; principle: All comparative headlines must be reproducible from their independent units.

    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings
    and repeated retention do not multiply independent sample size.

    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an
    independent verifier win.

    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and
    fixtures cannot close the independent-verifier gaps.

    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model
    work.

    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal
    before loading; attempted loads remain attempted loads.

    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction
    have different evidence requirements.

    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens;
    principle: Counters must agree with actual operation-specific receipts.

    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.

    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.

    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.

    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original
    authority.

    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.

    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.

    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do
    not establish readiness.

    - required_checks_passed: boolean; principle: Readiness requires every affected check.

    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot
    manufacture success.

    - logit_runtime_ready_score: integer 0/1; principle: Correct supported forwards and actual receipts precede collection.

    - shard_feasible_score: integer 0/1; principle: The complete planned populations must fit measured budgets.

    - runtime_reference: model/build/tokenizer hashes, prefix and role-blind pilot roster, full-vocabulary parity rows and
    actual counters; principle: A forward-only canary must be reproducible.

    - shard_budget_rows: load, tokens, worst observed rate, overhead, memory, disk and per-shard upper projection; principle:
    Feasibility includes the whole intended workload.


    V811 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9581_v811_logit_runtime.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9582-logits-a
  title: 'Exp9582: Collect complete frozen Qwen3.8-27B logit shard A (qids 0:100)'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.811
  deliverable: results/experiment_9582_v811_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9577-contract
    artifact_field: source_ready_score
    op: ==
    value: 1
  - upstream: exp9581-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9581-logit-runtime
    artifact_field: shard_feasible_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned V811 lineage continuation vs exp9568-logits-a; Exp9578
    closes the three Exp9564 residuals and Exp9579 qualifies the three-lane clean-env union.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Shard A skipped in V789 after Exp9271 failed on five mechanical shard defects. After
    Exp9577-Exp9581 pass contract parity, five-defect shard remediation, full validation, and runtime qualification, Exp9582
    collects frozen unsloth/Qwen3.8-27B-GGUF teacher-forced logits for lexical qid indices 0:100 (100 qids, 300 answers).
    The human panel remains exposed development; no independent generalization is claimed.

    EXISTING CODE TO READ FIRST:

    research-references.md (V811 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; python/carnot/reporting/embedding_runtime_9098.py;
    results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9582: Collect complete frozen Qwen logit shard A. Deliver results/experiment_9582_v811_logits_a.json. Implement scripts/experiments/experiment_9582_v811_logits_a.py
    using existing library seams. MODEL_SPECS: [{{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested
    inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9577 source_ready_score==1, Exp9581 logit_runtime_ready_score==1
    and shard_feasible_score==1). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0
    lease, free VRAM, embedded tokenizer and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing resources
    write terminal blocked_no_run with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9512-V811 and SCENARIO-REPORT-9512-V811, extend specs
    first, and write failing controls before code.

    4. Authenticate shard A from Exp9577: lexical qid indices 0:100, 100 qids and all three siblings (300 answers). Preserve
    original TRAIN/CAL/TEST roles and source identities. Pass question and answer text only; forbid labels, references, generator
    tags and annotation metadata as model features.

    5. Run the frozen Exp9126 forward/statistic protocol: question cap 256, answer cap 768, literal Question/Answer prefix
    bytes, no BOS or chat template, chunk128 streaming, and float64 sufficient statistics (L_i, NLL_i, H_i, M_i, D_i). Retain
    designated raw full-vocabulary vectors for the global first 20 lexical qids, all siblings, first 8 answer positions. Keep
    per-token IDs, offsets, selected logits, logsumexp, entropy and hashes in hashed sidecars under results/raw/experiment_9582_v811_logits_a/.

    6. Checkpoint after each qid and print progress inside every answer/chunk loop. Resume only matching hashes and unfinished
    units. Keep failed and empty answers in their intended slots with reasons; never replace or skip difficult answers. Preserve
    cross-chunk adjacent pairs and reset context between answers.

    7. Independently verify shard completeness and recompute sampled statistics. Require all 300 intended records, valid nonempty
    forwards, exact model custody and all required fields for logits_a_ready_score=1. Share one collector module across Exp9582,
    Exp9583 and Exp9584.

    8. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.

    9. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix
    must agree with its verdict class.

    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence,
    retirement or gate failure is blocked. Only unfinished owned work is partial.

    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every
    blocked result names its failed operand; missing evidence differs from an observed zero.

    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce
    invented measurements.

    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason,
    censor_reason; principle: All comparative headlines must be reproducible from their independent units.

    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings
    and repeated retention do not multiply independent sample size.

    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an
    independent verifier win.

    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and
    fixtures cannot close the independent-verifier gaps.

    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model
    work.

    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal
    before loading; attempted loads remain attempted loads.

    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction
    have different evidence requirements.

    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens;
    principle: Counters must agree with actual operation-specific receipts.

    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.

    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.

    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.

    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original
    authority.

    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.

    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.

    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do
    not establish readiness.

    - required_checks_passed: boolean; principle: Readiness requires every affected check.

    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot
    manufacture success.

    - logits_a_ready_score: integer 0/1; principle: An incomplete shard cannot authorize a smaller favorable corpus.

    - feature_shard_reference: token/statistic sidecar rows, model receipts, role and roster hashes; principle: Every feature
    traces to actual frozen Qwen work.

    - raw_vector_reference: selected full-vocabulary arrays with positions and hashes; principle: Aggregate energy statistics
    remain independently checkable.

    - checkpoint_reference: completed IDs and exact resume ledger; principle: Resume cannot silently duplicate or replace
    evidence.


    V811 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9582_v811_logits_a.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9583-logits-b
  title: 'Exp9583: Collect complete frozen Qwen3.8-27B logit shard B (qids 100:200)'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.811
  deliverable: results/experiment_9583_v811_logits_b.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9577-contract
    artifact_field: source_ready_score
    op: ==
    value: 1
  - upstream: exp9581-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9581-logit-runtime
    artifact_field: shard_feasible_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned V811 lineage continuation vs exp9569-logits-b; Exp9578
    closes the three Exp9564 residuals and Exp9579 qualifies the three-lane clean-env union.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Shard B skipped in V789 after Exp9271 failed on five mechanical shard defects. After
    Exp9577-Exp9581 pass contract parity, five-defect shard remediation, full validation, and runtime qualification, Exp9583
    collects frozen unsloth/Qwen3.8-27B-GGUF teacher-forced logits for lexical qid indices 100:200 (100 qids, 300 answers).
    The human panel remains exposed development; no independent generalization is claimed.

    EXISTING CODE TO READ FIRST:

    research-references.md (V811 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; python/carnot/reporting/embedding_runtime_9098.py;
    results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9583: Collect complete frozen Qwen logit shard B. Deliver results/experiment_9583_v811_logits_b.json. Implement scripts/experiments/experiment_9583_v811_logits_b.py
    using existing library seams. MODEL_SPECS: [{{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested
    inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9577 source_ready_score==1, Exp9581 logit_runtime_ready_score==1
    and shard_feasible_score==1). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0
    lease, free VRAM, embedded tokenizer and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing resources
    write terminal blocked_no_run with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9513-V811 and SCENARIO-REPORT-9513-V811, extend specs
    first, and write failing controls before code.

    4. Authenticate shard B from Exp9577: lexical qid indices 100:200, 100 qids and all three siblings (300 answers). Preserve
    original TRAIN/CAL/TEST roles and source identities. Pass question and answer text only; forbid labels, references, generator
    tags and annotation metadata as model features.

    5. Run the frozen Exp9126 forward/statistic protocol: question cap 256, answer cap 768, literal Question/Answer prefix
    bytes, no BOS or chat template, chunk128 streaming, and float64 sufficient statistics (L_i, NLL_i, H_i, M_i, D_i). Keep
    per-token IDs, offsets, selected logits, logsumexp, entropy and hashes in hashed sidecars under results/raw/experiment_9583_v811_logits_b/.

    6. Checkpoint after each qid and print progress inside every answer/chunk loop. Resume only matching hashes and unfinished
    units. Keep failed and empty answers in their intended slots with reasons; never replace or skip difficult answers. Preserve
    cross-chunk adjacent pairs and reset context between answers.

    7. Independently verify shard completeness and recompute sampled statistics. Require all 300 intended records, valid nonempty
    forwards, exact model custody and all required fields for logits_b_ready_score=1. Reuse the shared collector module from
    Exp9582.

    8. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.

    9. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix
    must agree with its verdict class.

    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence,
    retirement or gate failure is blocked. Only unfinished owned work is partial.

    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every
    blocked result names its failed operand; missing evidence differs from an observed zero.

    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce
    invented measurements.

    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason,
    censor_reason; principle: All comparative headlines must be reproducible from their independent units.

    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings
    and repeated retention do not multiply independent sample size.

    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an
    independent verifier win.

    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and
    fixtures cannot close the independent-verifier gaps.

    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model
    work.

    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal
    before loading; attempted loads remain attempted loads.

    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction
    have different evidence requirements.

    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens;
    principle: Counters must agree with actual operation-specific receipts.

    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.

    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.

    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.

    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original
    authority.

    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.

    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.

    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do
    not establish readiness.

    - required_checks_passed: boolean; principle: Readiness requires every affected check.

    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot
    manufacture success.

    - logits_b_ready_score: integer 0/1; principle: An incomplete shard cannot authorize a smaller favorable corpus.

    - feature_shard_reference: token/statistic sidecar rows, model receipts, role and roster hashes; principle: Every feature
    traces to actual frozen Qwen work.

    - raw_vector_reference: selected full-vocabulary arrays with positions and hashes; principle: Aggregate energy statistics
    remain independently checkable.

    - checkpoint_reference: completed IDs and exact resume ledger; principle: Resume cannot silently duplicate or replace
    evidence.


    V811 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9583_v811_logits_b.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9584-logits-c
  title: 'Exp9584: Collect complete frozen Qwen3.8-27B logit shard C (qids 200:300)'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.811
  deliverable: results/experiment_9584_v811_logits_c.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9577-contract
    artifact_field: source_ready_score
    op: ==
    value: 1
  - upstream: exp9581-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9581-logit-runtime
    artifact_field: shard_feasible_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned V811 lineage continuation vs exp9570-logits-c; Exp9578
    closes the three Exp9564 residuals and Exp9579 qualifies the three-lane clean-env union.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Shard C skipped in V789 after Exp9271 failed on five mechanical shard defects. After
    Exp9577-Exp9581 pass contract parity, five-defect shard remediation, full validation, and runtime qualification, Exp9584
    collects frozen unsloth/Qwen3.8-27B-GGUF teacher-forced logits for lexical qid indices 200:300 (100 qids, 300 answers).
    The human panel remains exposed development; no independent generalization is claimed.

    EXISTING CODE TO READ FIRST:

    research-references.md (V811 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; python/carnot/reporting/embedding_runtime_9098.py;
    results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9584: Collect complete frozen Qwen logit shard C. Deliver results/experiment_9584_v811_logits_c.json. Implement scripts/experiments/experiment_9584_v811_logits_c.py
    using existing library seams. MODEL_SPECS: [{{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested
    inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9577 source_ready_score==1, Exp9581 logit_runtime_ready_score==1
    and shard_feasible_score==1). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0
    lease, free VRAM, embedded tokenizer and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing resources
    write terminal blocked_no_run with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9514-V811 and SCENARIO-REPORT-9514-V811, extend specs
    first, and write failing controls before code.

    4. Authenticate shard C from Exp9577: lexical qid indices 200:300, 100 qids and all three siblings (300 answers). Preserve
    original TRAIN/CAL/TEST roles and source identities. Pass question and answer text only; forbid labels, references, generator
    tags and annotation metadata as model features.

    5. Run the frozen Exp9126 forward/statistic protocol: question cap 256, answer cap 768, literal Question/Answer prefix
    bytes, no BOS or chat template, chunk128 streaming, and float64 sufficient statistics (L_i, NLL_i, H_i, M_i, D_i). Keep
    per-token IDs, offsets, selected logits, logsumexp, entropy and hashes in hashed sidecars under results/raw/experiment_9584_v811_logits_c/.

    6. Checkpoint after each qid and print progress inside every answer/chunk loop. Resume only matching hashes and unfinished
    units. Keep failed and empty answers in their intended slots with reasons; never replace or skip difficult answers. Preserve
    cross-chunk adjacent pairs and reset context between answers.

    7. Independently verify shard completeness and recompute sampled statistics. Require all 300 intended records, valid nonempty
    forwards, exact model custody and all required fields for logits_c_ready_score=1. Reuse the shared collector module from
    Exp9582.

    8. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.

    9. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix
    must agree with its verdict class.

    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence,
    retirement or gate failure is blocked. Only unfinished owned work is partial.

    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every
    blocked result names its failed operand; missing evidence differs from an observed zero.

    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce
    invented measurements.

    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason,
    censor_reason; principle: All comparative headlines must be reproducible from their independent units.

    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings
    and repeated retention do not multiply independent sample size.

    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an
    independent verifier win.

    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and
    fixtures cannot close the independent-verifier gaps.

    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model
    work.

    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal
    before loading; attempted loads remain attempted loads.

    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction
    have different evidence requirements.

    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens;
    principle: Counters must agree with actual operation-specific receipts.

    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.

    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.

    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.

    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original
    authority.

    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.

    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.

    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do
    not establish readiness.

    - required_checks_passed: boolean; principle: Readiness requires every affected check.

    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot
    manufacture success.

    - logits_c_ready_score: integer 0/1; principle: An incomplete shard cannot authorize a smaller favorable corpus.

    - feature_shard_reference: token/statistic sidecar rows, model receipts, role and roster hashes; principle: Every feature
    traces to actual frozen Qwen work.

    - raw_vector_reference: selected full-vocabulary arrays with positions and hashes; principle: Aggregate energy statistics
    remain independently checkable.

    - checkpoint_reference: completed IDs and exact resume ledger; principle: Resume cannot silently duplicate or replace
    evidence.


    V811 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9584_v811_logits_c.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9585-logit-admission
  title: 'Exp9585: Admit the exact 900-answer full cohort and retain separate static/online fit views'
  phase: 2
  track: research
  priority: high
  requires_gpu: false
  max_turns: 30
  estimated_wall_time_min: 45
  per_unit_rows: true
  milestone: 2026.11.811
  deliverable: results/experiment_9585_v811_logit_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9582-logits-a
    artifact_field: logits_a_ready_score
    op: ==
    value: 1
  - upstream: exp9583-logits-b
    artifact_field: logits_b_ready_score
    op: ==
    value: 1
  - upstream: exp9584-logits-c
    artifact_field: logits_c_ready_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned V811 lineage continuation vs exp9571-logit-admission;
    Exp9578 closes the three Exp9564 residuals and Exp9579 qualifies the three-lane clean-env union.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Logit admission skipped in V789 after Exp9271 failed on five mechanical shard defects.
    After Exp9582-Exp9584 collect all three 100-qid shards, Exp9585 joins the exact 900-answer / 300-qid human cohort, verifies
    raw-vector recomputation, and emits separate static and online feature views without model calls.

    EXISTING CODE TO READ FIRST:

    research-references.md (V811 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/online_methods_9132.py; results/experiment_9126_v778_logit_methods.json;
    results/experiment_9132_v778_online_methods.json

    TASK:

    Exp9585: Admit the exact full cohort and retain separate fit views. Deliver results/experiment_9585_v811_logit_admission.json.
    Implement scripts/experiments/experiment_9585_v811_logit_admission.py using existing library seams. MODEL_SPECS: []. Requested
    inference_substrate_class: no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9582 logits_a_ready_score==1, Exp9583
    logits_b_ready_score==1, Exp9584 logits_c_ready_score==1). Distinguish missing_file, missing_field and observed zero.
    Missing external inputs produce terminal blocked evidence with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9515-V811 and SCENARIO-REPORT-9515-V811, extend specs
    first, and write failing controls before code.

    4. Join exactly 900 answers / 300 qids from the three disjoint 100-qid shards. Verify original TRAIN150/CAL50/TEST100
    membership, sibling order and exact model/tokenizer/build hashes. Prove equality to the original Exp9097 population. Retain
    every failed or empty slot; never select a favorable subset.

    5. Cold-recompute all retained raw-vector statistics and token indexing. Check full-vocabulary dimensions, prefix/answer
    boundary, clipping/cap accounting and chunk adjacency. Reject model-input label fields and opaque aggregate-only evidence.

    6. Emit separate static and online feature views in hashed sidecars. Static preprocessing fits TRAIN150 only; online initialization
    fits only its prescribed 100 TRAIN groups. Keep evaluator labels outside both scoring views. Retain token-entropy sequences
    in the admitted view for the frozen CES diagnostic without extra model calls.

    7. Emit admission_ready_score=1 from complete custody and parity only, independently of downstream scientific gain. Run
    owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format, strict
    mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.

    8. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix
    must agree with its verdict class.

    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence,
    retirement or gate failure is blocked. Only unfinished owned work is partial.

    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every
    blocked result names its failed operand; missing evidence differs from an observed zero.

    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce
    invented measurements.

    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason,
    censor_reason; principle: All comparative headlines must be reproducible from their independent units.

    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings
    and repeated retention do not multiply independent sample size.

    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an
    independent verifier win.

    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and
    fixtures cannot close the independent-verifier gaps.

    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model
    work.

    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal
    before loading; attempted loads remain attempted loads.

    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction
    have different evidence requirements.

    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens;
    principle: Counters must agree with actual operation-specific receipts.

    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.

    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.

    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.

    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original
    authority.

    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.

    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.

    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do
    not establish readiness.

    - required_checks_passed: boolean; principle: Readiness requires every affected check.

    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot
    manufacture success.

    - admission_ready_score: integer 0/1; principle: Complete custody is not scientific benefit.

    - static_features_reference: all role-bound feature records; principle: Static fitting cannot silently alter the population.

    - online_features_reference: initial100 and stream50 roles; principle: Static150 information cannot leak into online initialization.

    - evaluator_reference: private labels plus original authority; principle: Scoring cannot observe TEST truth.

    - raw_reduction_rows: per-token parity, joins, exclusions and exact support; principle: The admission decision can be
    recomputed.


    V811 addition (non-interfering metadata): retain per-answer upper-tail token-surprise summaries from the teacher-forced
    NLL_i sequences alongside CES token-entropy sequences and GURI top-candidate token-identity summaries so Exp9587 and Exp9588
    can audit Tail-CRC (arXiv:2611.31065) without modifying frozen Exp9126 or Exp9132 primary features.


    V811 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9585_v811_logit_admission.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9586-static-energy
  title: 'Exp9586: Train the five fixed calibrated binary-energy human decision arms'
  phase: 3
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 60
  per_unit_rows: true
  milestone: 2026.11.811
  deliverable: results/experiment_9586_v811_static_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9585-logit-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9577-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned V811 lineage continuation vs exp9572-static-energy;
    Exp9578 closes the three Exp9564 residuals and Exp9579 qualifies the three-lane clean-env union.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Static calibrated-decision energy training (CLAUDE.md Energy-Based Calibrated-Decision
    Training Floor) skipped in V789 after Exp9271 failed on five mechanical shard defects. Once Exp9585 admits the exact 900-answer
    feature views, Exp9586 fits the five frozen binary Gibbs energy arms from Exp9126 on TRAIN150, calibrates temperature
    on CAL50, and seals all TEST100 typed decisions (accept/reject/escalate) before evaluator access.

    EXISTING CODE TO READ FIRST:

    research-references.md (V811 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9586: Train the five fixed human energy decision arms. Deliver results/experiment_9586_v811_static_energy.json. Implement
    scripts/experiments/experiment_9586_v811_static_energy.py using existing library seams. MODEL_SPECS: []. Requested inference_substrate_class:
    no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9585 admission_ready_score==1 and Exp9577
    static_methods_ready_score==1). Distinguish missing_file, missing_field and observed zero. Missing external inputs produce
    terminal blocked evidence with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9516-V811 and SCENARIO-REPORT-9516-V811, extend specs
    first, and write failing controls before code.

    4. Use the frozen seven features and five arms: prevalence, probability+length logistic, raw-energy logistic, combined
    logistic, and combined with whole-qid TRAIN donor labels. Treat each classifier as a binary Gibbs energy E(0)=0, E(1)=-theta.phi,
    p(error)=sigmoid(theta.phi). Keep original TRAIN150/CAL50/TEST100 roles, ridge 0.01, zero start, L-BFGS-B maxiter 2000,
    gtol 1e-7, ftol 1e-12, and gradient infinity norm <= 1e-6.

    5. Fit imputation and scaling on TRAIN150 only. Select CAL50 temperature over [0.5, 1, 2, 4] with ascending tie-break.
    Emit accept at p(error)<=0.1, reject at p(error)>=0.9, otherwise escalate. Retain empty-answer escalation slots. Do not
    use generator identity or evaluator masks as features.

    6. Seal all per-answer TEST probabilities, raw logits and typed decisions before evaluator access. Record actual changed
    donor-label counts rather than assuming every label changed. Emit static_predictions_ready_score=1 from completeness,
    convergence and provenance only; retain fitted parameters and transforms for Exp9589 service replay.

    7. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.

    8. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix
    must agree with its verdict class.

    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence,
    retirement or gate failure is blocked. Only unfinished owned work is partial.

    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every
    blocked result names its failed operand; missing evidence differs from an observed zero.

    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce
    invented measurements.

    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason,
    censor_reason; principle: All comparative headlines must be reproducible from their independent units.

    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings
    and repeated retention do not multiply independent sample size.

    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an
    independent verifier win.

    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and
    fixtures cannot close the independent-verifier gaps.

    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model
    work.

    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal
    before loading; attempted loads remain attempted loads.

    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction
    have different evidence requirements.

    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens;
    principle: Counters must agree with actual operation-specific receipts.

    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.

    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.

    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.

    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original
    authority.

    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.

    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.

    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do
    not establish readiness.

    - required_checks_passed: boolean; principle: Readiness requires every affected check.

    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot
    manufacture success.

    - static_predictions_ready_score: integer 0/1; principle: Complete null results must reach the independent audit.

    - static_prediction_reference: five arms by qid/sibling with prediction seal; principle: Every risk and coverage comparison
    uses identical units.

    - fitted_heads_reference: parameters, transforms, CAL temperatures and convergence receipts; principle: Service replay
    must use the measured policy.

    - donor_change_rows: original and permuted training-label identities; principle: An unchanged donor is not a valid information
    control.


    V811 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9586_v811_static_energy.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9587-delayed-learning
  title: 'Exp9587: Measure continuous small-energy learning with E2E-020 recovery, Audit-Certified Conformal Routing (OpenReview
    2026), Pooled Cost Projection (OpenReview 2026), CRC Feasibility Bounds (2606.29054), NP-OGD (2605.21107), OCPQ (2608.07139),
    Helmholtz Energy (2602.19498), and conformal/KAN shadows'
  phase: 3
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 70
  per_unit_rows: true
  milestone: 2026.11.811
  deliverable: results/experiment_9587_v811_delayed_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9585-logit-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9577-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned V811 lineage continuation vs exp9573-delayed-learning;
    Exp9578 closes the three Exp9564 residuals and Exp9579 qualifies the three-lane clean-env union.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Continuous self-learning (FR-11) skipped in V789 after Exp9271 failed on five mechanical
    shard defects. Both Exp9225 (sha256:73125a9151fc8be16793ccd1daf3e2b369c5ac0929eac5a088cea7863ed8a4af) and Exp9244 (sha256:36890bc36e8a84c4d91b8d8bff2d60698de061938f591dafbf7845c38fe2e693)
    are qualified. Once Exp9585 admits the exact 900-answer online feature view, Exp9587 executes the unchanged six frozen
    delayed-learning arms from Exp9132 with genuine E2E-020 hard-exit recovery, plus non-interfering Exp9225 selective-deferral,
    Exp9244 CA-OCRC capacity-constrained, arXiv:2610.10829 partial-verification label-cost, and arXiv:2611.23427 stability-versus-plasticity
    shadow streams.

    EXISTING CODE TO READ FIRST:

    research-references.md (V811 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/online_methods_9132.py; python/carnot/reporting/online_methods_runner_9132.py; python/carnot/memory/human_online_9099.py;
    python/carnot/reporting/conformal_risk_9244.py; tests/python/test_hard_exit_learning_qualification_8206.py; results/experiment_9132_v778_online_methods.json;
    results/experiment_9225_v785_selective_deferral_protocol.json; results/experiment_9244_v787_conformal_risk_protocol.json

    TASK:

    Exp9587: Measure continuous small-energy learning with recovery, selective-deferral, CA-OCRC, partial-verification and
    stability-plasticity shadows. Deliver results/experiment_9587_v811_delayed_learning.json. Implement scripts/experiments/experiment_9587_v811_delayed_learning.py
    using existing library seams. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load an LLM;
    current_llm_invocations=0, generated_tokens=0.


    V811 NON-INTERFERING SHADOW ADDITIONS (never alter frozen Exp9132 primary six-arm updates or CAL50 guard): (1) Gate-Localized
    Conformal Prediction (GLCP, arXiv:2607.23165) shadow weighting calibration residuals by domain/regime-gate similarity
    and recency across the ten 5-qid delayed streams; (2) CRC Feasibility Frontier (arXiv:2606.29054) shadow logging exact
    minimum-abstention floor when base risk exceeds target alpha alongside Corrupted-Feedback OCP (2605.20515) and Selective-CRC
    (2512.12844).


    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9585 admission_ready_score==1 and Exp9577
    online_methods_ready_score==1). Independently authenticate Exp9225 (sha256:73125a9151fc8be16793ccd1daf3e2b369c5ac0929eac5a088cea7863ed8a4af)
    and Exp9244 (sha256:36890bc36e8a84c4d91b8d8bff2d60698de061938f591dafbf7845c38fe2e693) for shadow streams; missing shadow
    authority blocks only its own shadow branch, not the primary six arms.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9517-V811 and SCENARIO-REPORT-9517-V811, extend specs
    first, and write failing controls before code.

    4. Reuse Exp9132 exactly: original 100-group initialization, ten disjoint five-qid streams from the other 50 TRAIN groups,
    CAL50 operational guard and TEST100 research retention. Fit transforms on initialization only. Keep the fixed 57-column
    cubic B-spline basis and six primary arms: frozen spline, adaptive spline, bias-only spline, adaptive linear, donor-label
    spline and temperature-only spline.

    5. Apply original AdaGrad 0.05, L2 clip 1.0, anchor 0.01, donor map and temperature bounds [log(0.5), log(4)]. Seal all
    18 sibling/arm predictions for group g before releasing g-1 labels. Guard promotion once per released qid using CAL50
    only (Brier increase <= 0.005 and classification-error increase <= 0 vs initialization). TEST100 retention never chooses
    an update.

    6. Persist predictions, parameters, accumulators, temperature, pending feedback and acknowledgments atomically. Run real
    hard-exit children at prediction fsync, feedback receipt and state replacement under E2E-020; require exact uninterrupted/resumed
    state and prediction equality.

    7. In separate non-interfering shadow copies (never writing into primary states), replay adaptive_spline and temperature_only_spline
    under (a) Exp9225 frozen selective-deferral regimes (escalation_only 0.1 < p < 0.9 and audited_deferral at alpha in [0.10,
    0.25]), (b) Exp9244 frozen CA-OCRC capacity-constrained delayed-feedback tracking (capacities C in [1, 2, 5], delays in
    [1, 3], seed 787245, IPW inclusion probabilities pi_i), (c) descriptive partial-verification label-cost accounting (arXiv:2610.10829)
    recording exact fraction of labels queried vs preserved conformal sets, and (d) descriptive stability-versus-plasticity
    update telemetry (arXiv:2611.23427) logging per-update L2 parameter shift on spline vs bias/temperature blocks paired
    with label-free retained-TEST prediction drift without inspecting TEST labels. Seal all shadow streams separately for
    Exp9588.

    8. Seal complete primary online and retention predictions including raw pre-sigmoid logits before and after every update,
    plus label-free probability-change (>=0.05) and 0.5-crossing memberships. Emit online_predictions_ready_score=1 from valid
    causal execution and recovery regardless of gain. Run 100 percent owned unit+child statement coverage with zero exclusions,
    scoped Ruff check/format, strict mypy, spec coverage, and private outside-checkout CLI E2E-018/020/021 checks.

    9. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix
    must agree with its verdict class.

    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence,
    retirement or gate failure is blocked. Only unfinished owned work is partial.

    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every
    blocked result names its failed operand; missing evidence differs from an observed zero.

    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce
    invented measurements.

    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason,
    censor_reason; principle: All comparative headlines must be reproducible from their independent units.

    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings
    and repeated retention do not multiply independent sample size.

    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an
    independent verifier win.

    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and
    fixtures cannot close the independent-verifier gaps.

    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model
    work.

    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal
    before loading; attempted loads remain attempted loads.

    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction
    have different evidence requirements.

    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens;
    principle: Counters must agree with actual operation-specific receipts.

    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.

    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.

    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.

    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original
    authority.

    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.

    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.

    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do
    not establish readiness.

    - required_checks_passed: boolean; principle: Readiness requires every affected check.

    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot
    manufacture success.

    - online_predictions_ready_score: integer 0/1; principle: Complete causal nulls must remain auditable.

    - online_prediction_reference: six primary arms, stream/qid/sibling order and timestamps; principle: Prediction must precede
    feedback.

    - shadow_deferral_prediction_reference: escalation_only and audited_deferral shadow streams keyed to Exp9225 seeds; principle:
    Shadow deferral streams cannot alter primary states or promotion.

    - shadow_ca_ocrc_prediction_reference: capacity-constrained C in [1, 2, 5] delayed-feedback IPW shadow streams keyed to
    Exp9244 seed 787245 plus partial-verification label-query counts (arXiv:2610.10829), stability-plasticity block-shift
    logs (arXiv:2611.23427), SCoRE generalized e-value selective-risk trajectories (arXiv:2603.24704), and coverage-collapse/corrupted-feedback
    shadow logs (arXiv:2604.23987, arXiv:2605.20515); principle: Shadow tracking cannot alter primary states or promotion.

    - retention_prediction_reference: initial and post-update TEST predictions; principle: Repeated evaluation does not create
    new independent questions.

    - raw_logit_reference: initial and per-update pre/post logits keyed by stream, released qid, update, arm, qid, sibling
    and state hash; principle: Scale diagnostics require original logits, not inversion of clipped probabilities.

    - durable_state_reference: all state, release, proposal, rejection and acknowledgment rows; principle: Learning must survive
    real process failure without data loss.

    - recovery_rows: actual exit codes, state hashes and prediction equality; principle: A simulated exception is not hard-exit
    recovery.

    Also record two strictly non-interfering V811 shadow telemetry streams alongside the existing Exp9225/Exp9244/SCoRE/p-to-e
    shadows without altering the six frozen Exp9132 primary arms or the CAL50 promotion guard: (a) a KAN-CL per-knot importance
    regularization shadow (arXiv:2605.12306) anchoring active knots of the 57-column cubic B-spline basis against catastrophic
    forgetting, and (b) a Conformal Selective Acting (CSA, arXiv:2605.20270) Ville-type e-process shadow over a fixed Bonferroni
    threshold grid for anytime-valid pathwise selective risk tracking, and (c) a dense-versus-sparse spline knot calibration
    shadow (arXiv:2503.01195, arXiv:2511.08570) tracking calibration drift across occupied versus sparse knots of the frozen
    57-column cubic B-spline basis without altering frozen knots or primary updates, (d) a KAC RBF-vs-B-spline continual classification
    head stability shadow (arXiv:2503.21076) measuring representation drift without changing primary arms, and (e) a limited-feedback
    online conformal selection shadow (arXiv:2605.14953, arXiv:2608.07139) paired with CA-OCRC (arXiv:2611.17059), (f) an
    interleaved tau-delayed ACI and Delay-to-Memory Ratio r = tau / L shadow (arXiv:2609.07251) plus a Conformalized-KAN uncertainty-interval
    shadow over the frozen 57-column cubic B-spline basis, (g) a Staggered Integral multi-step online conformal horizon shadow
    (Oct 2026) tracking coverage across staggered feedback delays, and (h) a descriptive LACE loss-adaptive capacity-expansion
    trigger diagnostic (Tathe, Mar 2026) logging domain-boundary loss deviations without altering frozen knots or primary
    Exp9132 arms.


    Also record three strictly non-interfering V811 shadow diagnostics without altering frozen 57-column cubic B-spline knots
    or Exp9132 primary arms: (i) pin Conformalized-KANs to exact arXiv:2504.15240 coverage intervals over the frozen spline
    head, (j) log a descriptive arXiv:2610.00985 spline-activation evolution spectrum across the ten 5-qid delayed streams,
    and (k) compute a non-interfering MACI multiplicative group-conditional conformal shadow (arXiv:2602.01285, ICLR 2026).


    Also record two strictly non-interfering V811 shadow diagnostics without altering frozen 57-column cubic B-spline knots
    or Exp9132 primary arms: (l) an ExAUL adversarial-bandit conformal abstention shadow (arXiv:2506.14067, NeurIPS) applying
    feedback unlocking and Regret-to-SR bounds across the ten 5-qid delayed streams, (m) a descriptive Multilevel-KAN (arXiv:2603.04827)
    spline-to-power-ReLU basis conditioning and analytical knot-refinement diagnostic, (n) a non-interfering OLCP-Hedge localized
    online conformal shadow (arXiv:2605.05497) tracking covariate-localized coverage with Hedge bandwidth aggregation across
    the ten 5-qid delayed streams, and (o) a descriptive fixed-point B-spline update-sparsity diagnostic inspired by Ultrafast
    On-Chip Online Learning via Spline Locality in KANs (arXiv:2602.02056, ICML 2026).


    V803 additions (strictly non-interfering shadows; frozen Exp9132 six primary arms and CAL50 promotion guard stay unchanged):
    add (p) an Anytime-Valid Conformal Risk Control (arXiv:2602.04364, NeurIPS 2026) cumulative-calibration quantile risk
    shadow across the ten 5-qid delayed streams, and (q) an Optimal Training-Conditional Regret (arXiv:2602.16537) drift-detected
    online conformal shadow evaluating stability-based regret under stream shift.


    strictly non-interfering shadows; frozen Exp9132 six primary arms and CAL50 promotion guard stay unchanged): add (r) a
    Tail-CRC (arXiv:2611.31065, Nov 2026) single-pass upper-tail token-surprise conformal risk shadow across the ten 5-qid
    delayed streams, and (s) a KAN minimax Sobolev convergence-rate (arXiv:2509.19830, ICLR 2026) and nonlinear risk operating-regime
    (OpenReview 2026) smoothness-vs-threshold diagnostic on the frozen 57-column cubic B-spline head without altering knots
    or update rules.


    V811 additions (strictly non-interfering shadows; frozen Exp9132 six primary arms and CAL50 promotion guard stay unchanged):
    add (t) a Conformal Policy Control (CPC, arXiv:2603.02196, ICML 2026 Spotlight) reference-policy likelihood-ratio guard
    shadow calibrated on CAL50 over the ten 5-qid delayed streams, and (u) an Energy-Structured Low-Rank Adaptation (E2-LoRA,
    arXiv:2605.27482, ICML 2026) principal-energy subspace concentration and drift diagnostic over the 57-column cubic B-spline
    updates without altering frozen knots or update rules.


    V811 additions (strictly non-interfering shadows; frozen Exp9132 six primary arms and CAL50 promotion guard stay unchanged):
    add (v) an Online Conformal Prediction with Corrupted Feedback (arXiv:2605.20515, Wang, Zecchin & Simeone 2026) residual-filter
    + active-compensation shadow across the ten 5-qid delayed streams under injected label-delay/noise masks, and (w) a Selective
    Conformal Risk Control (SCRC, arXiv:2512.12844, Xu et al. v2 2026) accepted-subset risk-control shadow paired with the
    qualified Exp9225 selective-deferral masks. Emit flushed progress lines before/after every arm and write any file >200
    lines in <=200-line chunks.


    V811 additions (strictly non-interfering diagnostic shadows; NEVER alter frozen Exp9132 primary arms, CAL50 promotion
    guard, or the seven primary acceptance bounds): add (x) a Monotonic Kolmogorov-Arnold Network (MKAN, arXiv:2606.17886,
    Krasnov et al. Jun 2026) exponential B-spline coefficient monotonicity shadow on the frozen 57-column basis comparing
    monotone-constrained vs unconstrained delayed updates, (y) a Compositional Conformal Risk Control (CompCRC, arXiv:2611.11114,
    Sun et al. Nov 2026) additive two-stage cascade risk-budget shadow (screening + delayed spline head), and (z) a Randomized
    and Bootstrapped Conformal Risk Control (arXiv:2509.21404) finite-sample threshold variance shadow alongside GLCP (2607.23165)
    and CRC Feasibility (2606.29054).



    V811 non-interfering continuous-learning shadows (preserve frozen Exp9132 six primary arms, 57-column cubic B-spline basis,
    and CAL50 promotion guard unchanged): (1) LEDGER noisy-constraint online learning shadow (arXiv:2609.06921, Aggarwal,
    Sep 2026) tracking online constraint violation and regret under noisy delayed feedback without a Slater-condition assumption;
    (2) OCEA episodic conformal cost-constrained control shadow (arXiv:2610.15011, Naram et al., Oct 2026) evaluating per-stream
    episodic accepted-risk budgets alongside CompCRC (2611.11114) and Randomized CRC (2509.21404); (3) ORCA online conformal
    reasoning calibration shadow reference (arXiv:2604.01170, COLM 2026) logging distribution-shift quantile adjustment diagnostics
    without altering frozen generator weights or primary arms.



    V811 NON-INTERFERING SHADOW ADDITIONS (descriptive only; never alter the frozen six primary Exp9132 arms, 57-column cubic
    B-spline basis, or CAL50 guard):

    - NP-OGD nested-projection constrained online learning shadow (arXiv:2605.21107, Sarkar & Sinha): track O(log T) cumulative
    constraint violation (CCV) and projected-gradient drift across the ten 5-qid streams.

    - OCPQ partial-monitoring online conformal query shadow (arXiv:2608.07139, Skalse et al.): measure label-query fraction
    vs empirical coverage under delayed feedback.

    - Helmholtz Free Energy pre-softmax conformal reweighting shadow (arXiv:2602.19498, ICLR 2026, Attar et al.): score pre-softmax
    energy -T*logsumexp(z/T) difficulty reweighting alongside softmax probability nonconformity.



    V811 NON-INTERFERING SHADOW ADDITIONS (strictly descriptive; NEVER alter the frozen six primary Exp9132 arms, CAL50 promotion
    guard, or seven-bound acceptance gate):

    - Audit-Certified Conformal Routing shadow (OpenReview 2026): log split-conformal update certification decisions across
    the ten delayed 5-qid streams alongside the unchanged CAL50 promotion guard.

    - Pooled Cost Projection (PCP) shadow (OpenReview 2026): record energy-weighted nuisance-feature efficiency diagnostics
    and pooled cost-bounded abstention rates.

    - CRC Structured-Generation Feasibility diagnostic (arXiv:2606.29054): check per-stream base error feasibility margin
    against target risk alpha without altering primary online thresholds.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9587_v811_delayed_learning.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9588-decision-audit
  title: 'Exp9588: Audit primary gains, Pooled Cost Projection (OpenReview 2026), Audit-Certified Conformal Routing (OpenReview
    2026), CRC Feasibility (2606.29054), Helmholtz Free Energy (2602.19498), NP-OGD (2605.21107), OCPQ (2608.07139), LEDGER,
    OCEA, CAVEAT, ORCA, MKAN, CompCRC slices, and post-panel Classical-Energies/RW-EBR/EBCN leads'
  phase: 3
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.811
  deliverable: results/experiment_9588_v811_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9585-logit-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned V811 lineage continuation vs exp9574-decision-audit;
    Exp9578 closes the three Exp9564 residuals and Exp9579 qualifies the three-lane clean-env union.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. The decision audit skipped in V789 after Exp9271 failed on five mechanical shard defects.
    Once Exp9585 admits the exact 900-answer feature views, Exp9588 independently audits Exp9586 static predictions, Exp9587
    primary and shadow online predictions, exact Brier moments, secondary CES ranking, qualified Exp9211 target-identifiability
    and label-ambiguity envelopes, qualified Exp9225 selective-deferral IPW risk and B-spline support-density calibration
    slices, qualified Exp9244 cluster-valid conformal accepted-risk bounds, CA-OCRC IPW risk, and Mycelium provenance slices,
    plus descriptive partial-verification label savings (arXiv:2610.10829), behavioral-calibration abstention-risk curves
    (ICLR 2026 / arXiv:2604.23987), stability-versus-plasticity update slices (arXiv:2611.23427), and rare-error logarithmic
    information-cost floors (arXiv:2611.20248).

    EXISTING CODE TO READ FIRST:

    research-references.md (V811 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/online_methods_9132.py; python/carnot/reporting/human_contrast_9141.py;
    python/carnot/reporting/conformal_risk_9244.py; python/carnot/verify/restricted_decision_audit_8210.py; results/experiment_9211_v784_label_ambiguity.json;
    results/experiment_9225_v785_selective_deferral_protocol.json; results/experiment_9244_v787_conformal_risk_protocol.json

    TASK:

    Exp9588: Audit primary gains, entropy, ambiguity, deferral, spline support, conformal risk, CA-OCRC, partial verification
    and rare-error bounds. Deliver results/experiment_9588_v811_decision_audit.json. Implement scripts/experiments/experiment_9588_v811_decision_audit.py
    using existing library seams. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load an LLM;
    current_llm_invocations=0, generated_tokens=0.


    V811 NON-INTERFERING DIAGNOSTIC SLICES AND POST-PANEL LEADS (never alter primary two-bound or seven-bound gates): (1)
    GLCP (arXiv:2607.23165) localized regime-calibration diagnostic slice; (2) Behavioral Calibration proper-scoring abstention
    curve and threshold-compliance audit (arXiv:2512.19920 / arXiv:2609.14839); (3) CRC Feasibility & Impossibility phase
    diagram (arXiv:2606.29054: empirical Bernstein vs. e-CRC tail bounds and minimum-abstention floor); (4) Deferred post-panel
    EBM leads logged honestly as external references only: Thermodynamic Signatures (2606.19404), DiffuTruth (2602.11364),
    OpenReview 2026 Concept-Level EBM & Scalable Adversarial EBM, and HuggingFace EPPO RLHF energy-loss.


    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9585 admission_ready_score==1). Check
    Exp9586 static_predictions_ready_score and Exp9587 online_predictions_ready_score independently; audit either complete
    branch even if the other is absent or blocked. Independently authenticate Exp9211, Exp9225 and Exp9244 authorities; missing
    secondary authority blocks only its own secondary branch.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9518-V811 and SCENARIO-REPORT-9518-V811, extend specs
    first, and write failing controls before code.

    4. Recompute the original two static Brier bounds using 10000 paired TEST-qid bootstrap draws, seed 777121, tail 0.05/2,
    preserving siblings and exact-half-coverage reselection inside each draw. Require both lower bounds > 0 versus probability+length
    and donor, with no accepted-risk increase and defined accepted risk, for energy_increment_score=1. Recompute gauge controls
    (c_i=3 and c_i=3*(-1)^i) and diagnostic masks.

    5. Recompute the original five future contrasts plus two retention bounds using 10000 paired whole-stream draws, seed
    778135, tail 0.05/7. Require every future lower bound > 0, retained Brier upper <= 0.005, retained error upper <= 0, and
    exact hard-exit recovery for learning_signal_score=1. Forty future qids and 100 unique retention qids remain the effective
    supports.

    6. Compute exact population Brier moments: (mean(p)-mean(y))^2 + (sd(p)-sd(y))^2 + 2*(sd(p)*sd(y)-cov(p,y)), requiring
    identity agreement within 1e-12 without clamping roundoff, plus RMS-logit, tie-aware AUROC, Brier and class counts across
    static TEST, future groups, and retention updates.

    7. Execute the frozen CES entropy-reference diagnostic from admitted TRAIN150 A1-correct token entropies (F0 sealed before
    TEST). Compare CES AUROC against mean H, max H, and probability+length using 10000 paired TEST-qid draws, seed 782190,
    tail 0.05/3. Emit entropy_reference_complete_score and entropy_reference_signal_score separately; CES never rescues primary
    bounds.

    8. Consume qualified Exp9211 target-identifiability and exact label-ambiguity reducers, Exp9225 selective-deferral IPW
    vs naive risk and B-spline support slices, and Exp9244 qid-cluster-valid finite-sample conformal accepted-risk bounds,
    CA-OCRC IPW risk with corrupted-feedback envelopes, and Mycelium per-provenance descriptive slices. Also report descriptive
    partial-verification label-cost savings (arXiv:2610.10829), behavioral-calibration abstention-risk curves across accept/reject/escalate
    thresholds (ICLR 2026 / arXiv:2604.23987), stability-versus-plasticity update slices (arXiv:2611.23427), and rare-error
    logarithmic information-cost work floors (arXiv:2611.20248). None of these descriptive branches may alter primary acceptance
    or promotion.

    9. Run independent row recomputation, tamper controls, 100 percent owned unit+child statement coverage with zero exclusions,
    scoped Ruff check/format, strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.

    10. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix
    must agree with its verdict class.

    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence,
    retirement or gate failure is blocked. Only unfinished owned work is partial.

    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every
    blocked result names its failed operand; missing evidence differs from an observed zero.

    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce
    invented measurements.

    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason,
    censor_reason; principle: All comparative headlines must be reproducible from their independent units.

    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings
    and repeated retention do not multiply independent sample size.

    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an
    independent verifier win.

    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and
    fixtures cannot close the independent-verifier gaps.

    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model
    work.

    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal
    before loading; attempted loads remain attempted loads.

    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction
    have different evidence requirements.

    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens;
    principle: Counters must agree with actual operation-specific receipts.

    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.

    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.

    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.

    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original
    authority.

    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.

    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.

    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do
    not establish readiness.

    - required_checks_passed: boolean; principle: Readiness requires every affected check.

    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot
    manufacture success.

    - static_audit_complete_score: integer 0/1; principle: A complete static null is still an auditable result.

    - learning_audit_complete_score: integer 0/1; principle: A blocked static branch cannot erase eligible learning evidence.

    - energy_increment_score: integer 0/1; principle: Both original static bounds and accepted-risk requirements must pass.

    - learning_signal_score: integer 0/1; principle: All seven original bounds plus exact recovery must pass.

    - branch_outcomes: static, learning, CES, ambiguity, selective-deferral, spline-support, conformal, CA-OCRC, partial-verification,
    stability-plasticity and rare-error-bound branch verdict_class and gate_check_summary; principle: One blocked input cannot
    masquerade as a scientific null.

    - brier_components: mean_bias_squared, variance_mismatch, covariance_deficit, direct_brier, identity_residual; principle:
    Exact descriptive identities explain score changes without a new promotion threshold.

    - gauge_rows: original, constant and alternating shifts with all metrics; principle: Raw-energy sensitivity cannot be
    hidden by favorable gauge selection.

    - entropy_reference_complete_score: integer 0/1; principle: Completeness requires all three declared comparisons independently
    of a positive effect.

    - entropy_reference_signal_score: integer 0/1; principle: All three registered qid-clustered ranking bounds must exceed
    zero; this never replaces primary gates.

    - entropy_reference_rows: qid, sibling, token count, mean/max entropy, CES, comparator scores, exclusions and correlation;
    principle: Reference-distribution claims must be reproducible from individual answers.

    - label_ambiguity_rows: paired contrast, fixed support, observed-disagreement interval, missing-annotation interval and
    counts; principle: Conditional label robustness is separate from statistical confidence and primary benefit.

    - selective_deferral_audit_rows: regime, alpha, observed_fraction, naive_brier, ipw_brier, identifiability_status; principle:
    Escalation-only feedback leaves un-audited accepted drift unidentifiable.

    - spline_support_rows: stratum, count, brier, mean_bias, accepted_error; principle: Boundary clipping effects are descriptive
    and cannot refit frozen knots.

    - conformal_audit_complete_score: integer 0/1; principle: Cluster-valid conformal risk bounds, CA-OCRC IPW estimates,
    partial-verification label-cost slices, stability-plasticity slices and rare-error information bounds remain descriptive
    and cannot override primary gates.

    - conformal_risk_rows: arm, alpha_risk, accepted_qids, empirical_accepted_error, cluster_clopper_pearson_upper, cluster_evalue_upper,
    crc_feasibility_pass_2606_29054, score_evalue_selective_upper_2603_24704, provenance_slice; principle: Finite-sample risk
    guarantees require independent question-cluster denominators.

    - ca_ocrc_audit_rows: arm, capacity, delay, naive_risk, ipw_risk, corrupted_envelope_lo, corrupted_envelope_hi, partial_verification_label_fraction,
    stability_plasticity_ratio, rare_error_info_floor_nats; principle: Descriptive tracking and thermodynamic bounds never
    override primary learning bounds.

    Include descriptive V811 audit slices (strictly non-gating; never modifying frozen Exp9126/Exp9132 primary bounds) for:
    KAN-CL per-knot stability-plasticity (arXiv:2605.12306), CSA Ville e-process anytime-valid risk (arXiv:2605.20270), configuration-shift
    coverage sensitivity (arXiv:2608.01460), Density Ridge calibration-scarcity sensitivity beside CAL50 (arXiv:2606.10198),
    CAP per-instance conformal abstention utility curve across accept/reject/escalate thresholds (arXiv:2502.06884), dense-versus-sparse
    spline knot calibration audit (arXiv:2503.01195, arXiv:2511.08570), and documented post-panel Energy-Based Reasoners (arXiv:2611.08977)
    and thermodynamic free-energy / spectral-form-factor (arXiv:2606.19404) reference notes, plus descriptive V811 slices
    for KAC RBF-vs-B-spline continual head stability (arXiv:2503.21076) and limited-feedback online conformal selection (arXiv:2605.14953,
    arXiv:2608.07139), and documented post-panel reference notes for Distributional EBM structured verification (arXiv:2605.18871),
    Energy-guided Recursive Models (arXiv:2607.10128), CRV computational-graph CoT verification (arXiv:2510.09312), hidden-state
    self-verification probes (arXiv:2504.05419), Specification-Guided Generation (arXiv:2610.41511), MathConstraint (arXiv:2605.08498),
    plus descriptive V811 slices for interleaved tau-delayed ACI and Delay-to-Memory Ratio r = tau / L (arXiv:2609.07251)
    and Conformalized-KAN / SVGP-KAN uncertainty intervals, and documented post-panel reference notes for Diffusion-LM Finite-Automata
    Constrained Decoding (arXiv:2607.07026, NeurIPS 2026), Thinking Before Constraining In-Writing (arXiv:2601.07525), Thermodynamic
    Signatures of Reasoning (arXiv:2606.13455), and DiffuTruth (arXiv:2602.11287), plus V811 non-interfering descriptive slices
    for GURI gray-box token-identity hallucination detection (arXiv:2610.19996) over designated raw-vector candidate tokens,
    Geometry-Calibrated Conformal Abstention (arXiv:2604.27914), Staggered Integral multi-step online conformal horizon coverage
    (Oct 2026), and LACE loss-adaptive capacity triggers (Mar 2026), plus documented post-panel reference notes for External
    Observers cross-model span-level probing (arXiv:2610.02066), CHARM attention-graph GNNs (arXiv:2509.24770, ICLR 2026),
    Specification-Guided Generation (arXiv:2611.00843), and HardNet++/CAffNet/LNS+ConsFormer neural CSP layers.


    Also emit non-interfering V811 descriptive audit slices for MACI multiplicative group-conditional conformal calibration
    (arXiv:2602.01285, ICLR 2026), exact Conformalized-KAN intervals (arXiv:2504.15240), and KAN spline-activation evolution
    (arXiv:2610.00985), plus documented post-panel reference notes for Enoki claim/span verification (arXiv:2609.00581), EMFuse
    energy-additive policy fusion (ICLR 2026), FlowScore directed acyclic reasoning-graph auditing (ICML 2026), The Reasoning
    Trap tool-hallucination study (ACL/OpenReview 2026), GNNev incremental constraint verification (FM 2026), and Type-Constrained
    Code Generation (arXiv:2504.09246).


    Also emit non-interfering V811 descriptive audit slices (never altering frozen Exp9126/Exp9132 primary bounds) for ExAUL
    adversarial-bandit conformal abstention (arXiv:2506.14067, NeurIPS), TAPS answering-ability versus distinguishing-ability
    risk decomposition (arXiv:2610.16318), Judge-Retrieve-or-Abstain finite-sample Clopper-Pearson FDR versus escalation routing
    (arXiv:2608.17994, COLM 2026), and Multilevel-KAN spline-vs-power-ReLU conditioning (arXiv:2603.04827), plus documented
    post-panel reference notes for EBFT feature-matching energy fine-tuning (arXiv:2603.12248), LaSEr-Edit EBM span-level
    error localization (arXiv:2407.00740), and HalluScoring 2026 unseen-LLM verification (arXiv:2609.38355). Also add strictly
    non-interfering V811 descriptive slices for OLCP-Hedge localized online conformal coverage (arXiv:2605.05497), HG-CRC
    Bonferroni leaf-first hierarchical group-conditional risk control (arXiv:2607.24562), Prompt-Adaptive Conformal Factuality
    conditional coverage (arXiv:2604.13991), and UCCI isotonic calibration cost-optimal cascade routing (arXiv:2605.18796),
    plus deferred post-panel reference notes for Energy-Conserved Neural Pipelines (arXiv:2606.11341), Premise Verification
    via Retrieval-Augmented Logical Reasoning, and Frequency-Aware Attention (OpenReview 2026).


    V803 additions (strictly descriptive slices and deferred reference notes; frozen Exp9126 features and primary bounds stay
    unchanged): add descriptive audit slices for Anytime-Valid Conformal Risk Control (arXiv:2602.04364, NeurIPS 2026), Optimal
    Training-Conditional Regret drift sensitivity (arXiv:2602.16537), Multiple-Testing conformal p-value hallucination score
    aggregation (arXiv:2508.18473, ACL 2026), and CLIFT compositional polarity-aware lift (arXiv:2610.06829), plus deferred
    post-panel reference notes for Reasoning as Energy Minimization over Structured Latent Trajectories (arXiv:2603.28248),
    CIRCE Constraint Intermediate Representation complexity estimation (arXiv:2610.41089), and REDE reasoning trajectory denoising
    (OpenReview 2026).


    strictly descriptive slices and deferred reference notes; frozen Exp9126 features and primary bounds stay unchanged):
    add descriptive audit slices for Tail-CRC (arXiv:2611.31065, Nov 2026) single-pass upper-tail surprise risk control, CompCRC
    (Sun et al., Nov 2026) additive multi-stage cascade risk-budget decomposition, KAN Sobolev convergence and nonlinear risk
    regimes (arXiv:2509.19830, ICLR 2026; OpenReview 2026), Differentiable Coherent Factuality retention-vs-risk trade-offs
    (arXiv:2604.20098, ICML 2026), and Chance-Constrained Inference three-way Feasible/Infeasible/Undecided certification
    (arXiv:2602.01637, TMLR 2026), plus deferred post-panel reference notes for Specification-Guided Decoding (arXiv:2611.02507),
    EnFlow energy-guided flow generation (arXiv:2512.22597), An Energy-Based Perspective on ML (arXiv:2611.14383, Dai & Du),
    and EBT Reading Difficulty (Dotlacil & Takmaz, EMNLP 2026, citing 2507.02092).


    V811 additions (strictly descriptive slices and deferred reference notes; frozen Exp9126 features and primary bounds stay
    unchanged): add descriptive audit slices for Conformal Policy Control (arXiv:2603.02196, ICML 2026 Spotlight) reference-policy
    likelihood-ratio risk control, E2-LoRA (arXiv:2605.27482, ICML 2026) principal-energy drift concentration, and Hybrid
    Verified Decoding (arXiv:2606.01019) payoff-guided verification-allocation cost curves, plus exact arXiv:2609.23742 constrained-decoding
    semantic-gap pin and deferred post-panel reference notes for Boltzmann Attention (arXiv:2606.12478, learnable Ising couplings),
    Fast Weight Attention for Continual Learning (arXiv:2608.27072), VERGE SMT Minimal Correction Subsets refinement (2026),
    and GraphKAN (OpenReview 2026).


    V811 additions (strictly non-interfering descriptive audit slices; frozen primary Exp9126/Exp9132 acceptance bounds stay
    unchanged): add descriptive slices for (1) Selective Conformal Risk Control (arXiv:2512.12844) accepted-subset coverage
    and risk bounds on TEST100, (2) Verify when Uncertain (arXiv:2502.15845, Xue et al. 2026) two-stage uncertainty-triggered
    escalation accuracy-vs-verification-fraction curve alongside Hybrid Verified Decoding (2606.01019), and (3) Corrupted-Feedback
    OCP (arXiv:2605.20515) sensitivity summary; record deferred post-panel reference notes for Logitext (2602.18095), CANUF
    (2601.12442), Neuro-Symbolic Compliance (2601.06181), NeuroSCA (2603.01272), Energy-Based Calibration for Implicit CoT
    (2511.07124), and OpenReview 2026 Hyper-SET / CEM. Emit flushed progress lines and write any file >200 lines in <=200-line
    chunks.


    V811 additions (strictly descriptive / non-interfering slices; never alter primary static or online acceptance bounds):
    compute (1) MKAN (arXiv:2606.17886) energy-to-error monotonicity violation rate on TEST100, (2) CompCRC (arXiv:2611.11114)
    additive multi-stage cascade risk decomposition, (3) Randomized and Bootstrapped CRC (arXiv:2509.21404) threshold-variance
    reduction summary, and (4) OpenReview 2026 Diagnostic Consensus Energy Minimization (D-CEM / CEM) premature-agreement
    harm diagnostic on sibling clusters; record deferred post-panel reference notes for Energy-Based Decoding (EBD, arXiv:2605.28020),
    Constrained Decoding: Harmful or Beneficial? (arXiv:2610.35328), NeurIPS 2026 Verify-Agents persistent constraint compliance,
    and ICLR 2026 Verifying CoT via Computational Graph (preserving generated_tokens=0 on the current human panel).



    V811 non-interfering descriptive audit slices and deferred leads (never alter frozen Exp9126/Exp9132 acceptance bounds
    or generated_tokens=0): (1) LEDGER noisy-constraint violation diagnostic slice (arXiv:2609.06921); (2) OCEA per-episode
    risk-budget compliance slice (arXiv:2610.15011) paired with CompCRC (2611.11114); (3) OpenReview 2026 CAVEAT hypothesis-space-inadequacy
    triage slice flagging qids where all candidate sibling answers fail correctness (detecting when the true hypothesis is
    absent from the candidate pool); (4) ORCA distribution-shift conformal calibration diagnostic slice (arXiv:2604.01170,
    COLM 2026); (5) Deferred post-panel white-box/decoding leads: OpenReview 2026 Query-Key Ensembles for Reasoning Verification
    (linear attention QK verification without base-weight updates), Energy-Based Reasoners (arXiv:2611.08977, Chen, Gladstone,
    Li, Ji & Du, Nov 2026), and DCCD (arXiv:2603.03305).



    V811 NON-INTERFERING AUDIT SLICES & DEFERRED POST-PANEL LEADS (descriptive only; never replace frozen primary Exp9126/Exp9132
    acceptance bounds):

    - Helmholtz Free Energy adaptive conformal slice (arXiv:2602.19498, ICLR 2026): compare pre-softmax Helmholtz free-energy
    nonconformity efficiency and difficulty adaptiveness against raw softmax sets on TEST100.

    - NP-OGD cumulative constraint violation slice (arXiv:2605.21107) and OCPQ query-rate vs coverage frontier (arXiv:2608.07139)
    over the delayed-feedback stream.

    - Log Metacognitive Reasoning in EBMs via IBLT (arXiv:2610.00399, Malloy et al.) and EBM-CoT (arXiv:2511.07124, Chen et
    al.) honestly as deferred post-panel leads (generated_tokens=0 stays unchanged).



    V811 NON-INTERFERING AUDIT SLICES & DEFERRED POST-PANEL LEADS (descriptive only; never replace frozen primary Exp9126/Exp9132
    acceptance bounds):

    - Energy-Weighted Conformal Classification & Pooled Cost Projection (OpenReview 2026): diagnose whether nuisance features
    inflate raw energy nonconformity and compare PCP cost-bounded abstention.

    - Audit-Certified Conformal Routing (OpenReview 2026) and CRC Structured-Generation Feasibility (arXiv:2606.29054): report
    descriptive stream-level routing certification and feasibility bounds.

    - Log Classical Energies Learn to Reason Faster than Looped Models (arXiv:2611.17309), Retrieval-Warmed Energy-Based Reasoning
    (arXiv:2606.26476), Energy-Based Constraint Networks (arXiv:2605.00960), Energy-Based Dynamical Models (arXiv:2604.05042),
    and Neural Convex Constraint Satisfaction (arXiv:2610.38173) honestly as deferred post-panel leads (generated_tokens=0
    stays unchanged).


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9588_v811_decision_audit.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9589-complete-cost
  title: 'Exp9589: Measure complete raw-text and durable adaptation service costs and operation-matched hardware limits (with
    PCP OpenReview 2026, OCPQ 2608.07139, OCEA 2610.15011, FuncCode 2609.26067, QuantKAN 2511.18689/2606.03345, Hardware KAN
    Complexity 2604.03345, and discopt leads)'
  phase: 4
  track: hardware
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 70
  per_unit_rows: true
  milestone: 2026.11.811
  deliverable: results/experiment_9589_v811_complete_cost.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9581-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned V811 lineage continuation vs exp9575-complete-cost;
    Exp9578 closes the three Exp9564 residuals and Exp9579 qualifies the three-lane clean-env union.'
  prompt: "CONTEXT:\nWork in {project_root} on {date}. Complete-service cost measurement skipped in V789 after Exp9271 failed\
    \ on five mechanical shard defects. After Exp9581 qualifies frozen unsloth/Qwen3.8-27B-GGUF forwards on GPU0, Exp9589\
    \ times every eligible raw-text verification and durable continuous-learning service end-to-end and maps measured nonoverlapping\
    \ component fractions to actual supported hardware operations (preserving KV260 k_max<=5, PolarFire CPU, GateMate JTAG\
    \ blocker, and V789/V793 literature leads: 2611.20248 Logarithmic Thermodynamic Cost, 2611.08072 Coupled Ising Curvature,\
    \ NoahBSchwartz/Optimal_KAN_Abstractions, d2k-daniel/KAN_Analysis, zachbe/digial-ising, 2512.12850 KANEL\xC9 LUT-KAN FPGA,\
    \ 2607.00170 Scaling Up Thermodynamic AI, 2610.03972 Ising Machines Review, 2609.15439 Online Local Thermodynamic Learning,\
    \ 2611.17309 CRAM, Extropic Z1/XTR-0/CHIPS LOI, and 2602.23455 BiKA multiply-free comparator+accumulator FPGA KAN, 2604.03345\
    \ KAN RM/BOPs/NABS complexity, multi-FPGA million-p-bit boundary exchange, Snowball dual-mode MCMC FPGA Ising, VlaDexa/burn-efficient-kan,\
    \ tchaumeny/RustIsing, GreatDrake/jem-jax, higher-order multi-state FPGA Ising multiplexers with parallel tempering, multi-FPGA\
    \ million-p-bit networks, cryptopatrick/jax-rs, and jeertmans/extending-jax \u2014 ICCAD FPGA-ASIC Ising orchestration\
    \ co-design, KANEL\xC9 FPGA '26 LUT-KAN (arXiv:2512.12850), remigenet/TKAN JAX backend, and Extropic Z1 Stick/Card specs\
    \ \u2014 plus Anechoic Onsager-corrected sub-0.1 ms Alveo V80 FPGA dense Max-Cut (arXiv:2610.13368), Scaling Up Thermodynamic\
    \ AI Models (arXiv:2607.00170), Probabilistic Algorithms for Ising Machines (arXiv:2610.03972, Nature Reviews EE), speed1313/jaxkan,\
    \ and Extropic $75M CHIPS R&D LOI CMOS TSU fabrication \u2014 plus V799 hardware leads: Programmable Probabilistic Computer\
    \ with 1,000,000 p-bits multi-FPGA network (arXiv:2606.25313), Thermodynamic Kolmogorov-Arnold Model T-KAM exact inverse-transform\
    \ sampling (arXiv:2507.02701), FPGA-ASIC Ising orchestration co-design (arXiv:2602.15985), and Logical Intelligence Kona\
    \ 1.0 + Aleph orchestration framework \u2014 logged strictly as external leads with zero local FPGA/TSU timing or speedup\
    \ claims).\nEXISTING CODE TO READ FIRST:\nresearch-references.md (V811 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md;\
    \ CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;\
    \ scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;\
    \ python/carnot/reporting/complete_cost_9150.py; python/carnot/reporting/online_methods_9132.py; research-hardware-wishlist.md;\
    \ ops/known-issues.md\nTASK:\nExp9589: Measure complete service costs and operation-matched hardware limits. Deliver results/experiment_9589_v811_complete_cost.json.\
    \ Implement scripts/experiments/experiment_9589_v811_complete_cost.py using existing library seams. MODEL_SPECS: [{{\"\
    hf_id\": \"unsloth/Qwen3.8-27B-GGUF\", \"quantization\": \"Q4_K_M\"}}]. Requested inference_substrate_class: model_load_no_generation.\
    \ Use frozen Qwen teacher-forced forwards only; generated_tokens=0.\n\nV811 EXTERNAL HARDWARE OPERATION-MAPPING LEADS\
    \ (honest reference-only boundary; zero local FPGA/TSU/GPU-CFR speedup claims): log Kolmogorov-Arnold Reservoir Computing\
    \ (KARC, arXiv:2606.19984), KANEL\xC9 FPGA LUT spline evaluation (2512.12850), concurrent FPGA KAN Newton-Kaczmarz training\
    \ (2512.18921), 1M p-bit networked multi-FPGA Ising (2606.25313), Scaling Up Thermodynamic AI (2607.00170), Probabilistic\
    \ Algorithms for Ising Machines (2610.03972), and GitHub JAX EBM/Ising repos bhoov/barebones-hamux and therooler/dwave_vmc.\n\
    \nCONCRETE STEPS:\n1. Emit a flushed progress line at each phase boundary and before and after every model load, generation,\
    \ benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats\
    \ every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls\
    \ of at most 200 lines; send a progress message between calls. Never use one huge tool call.\n2. PRECONDITIONS: authenticate\
    \ exact required paths, hashes and gate fields (Exp9581 logit_runtime_ready_score==1). Resolve cached_current_model(gpu_index=0)\
    \ for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0 lease, free VRAM, embedded tokenizer and CUDA offload. Pin model and\
    \ llama.cpp hashes; leave GPU1 untouched. Missing resources write terminal blocked_no_run with gate_check_summary.\n3.\
    \ Before implementation inspect callers with rg. Confirm REQ-REPORT-9519-V811 and SCENARIO-REPORT-9519-V811, extend specs\
    \ first, and write failing controls before code.\n4. Inventory exact source, admission, static (Exp9586) and online (Exp9587)\
    \ readiness. Measure each eligible service independently; scientific benefit is not a timing prerequisite. If no service\
    \ is eligible, write terminal blocked evidence with exact gate_check_summary.\n5. Use original first 20 TEST qids / all\
    \ 60 siblings, three fresh processes, and order seed 776108. Match scientific probabilities within atol 1e-5 / rtol 1e-4\
    \ and typed decisions exactly. Separate cold load, warm uncached raw-text verification, and cached-feature head timing,\
    \ including tokenization, GPU forwards, transfers, float64 statistics, transforms, scores and serialization.\n6. For available\
    \ online service, time initialization, proposals, all CAL guard scans, rejected updates, atomic write/fsync, acknowledgment,\
    \ final drain, and E2E-020 recovery across all six arms. Preserve censored units and complete denominators.\n7. Map measured\
    \ nonoverlapping component fractions to CPU, GPU, and future native/FPGA/TSU kernels. Compute Amdahl ceilings 1/(1-f)\
    \ from actual measured fractions only (noting f>=0.99 for 100x and f>=0.90 for 10x; unknown fractions stay unknown). Preserve\
    \ KV260 k_max<=5 Ising fabric boundary, PolarFire Linux CPU boundary, and GateMate unchanged physical/JTAG 0xffffffff\
    \ blocker (no repeated identical probe). Record 2611.20248, 2611.08072, Optimal_KAN_Abstractions, KAN_Analysis, digial-ising,\
    \ 2512.12850, 2607.00170, 2610.03972, 2609.15439, 2611.17309, 2608.00859 (SparseKAN ZCU104), 2512.18921 (Concurrent FPGA\
    \ KAN), 2508.17440 (k-local Ising/KAN), AndresCdo/kan-rust, FhG-IISB/foundax, Magic-Man-us/RustPhysicsEngine, and Extropic\
    \ Z1/XTR-0 honestly as future operation-mapping leads only, never as local measurements or speedup claims.\n8. Run owned\
    \ unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format, strict mypy,\
    \ spec coverage, and private outside-checkout CLI E2E-018/020/021 checks.\n9. Stop measurement by 3300 seconds; reserve\
    \ 1200 seconds for verification and 300 for publication within 4800 seconds. Recompute claims from rows. Run scripts/adversarial_verify.py\
    \ and scripts/verdict_row_consistency_lint.py --strict with heartbeats; publish through primary_publication; reconcile\
    \ openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md. Do not activate a queue or publish externally.\n\
    REQUIRED ARTIFACT FIELDS:\n- honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work;\
    \ principle: A terminal prefix must agree with its verdict class.\n- verdict_class: positive | circular_positive | null\
    \ | blocked | disqualified | partial; principle: External absence, retirement or gate failure is blocked. Only unfinished\
    \ owned work is partial.\n- gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed,\
    \ passed; principle: Every blocked result names its failed operand; missing evidence differs from an observed zero.\n\
    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce\
    \ invented measurements.\n- rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator,\
    \ status, exclusion_reason, censor_reason; principle: All comparative headlines must be reproducible from their independent\
    \ units.\n- sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle:\
    \ Siblings and repeated retention do not multiply independent sample size.\n- verifier_is_oracle: boolean; principle:\
    \ Reusing executable truth as the verifier requires circular_positive, not an independent verifier win.\n- claim_scope:\
    \ exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and fixtures cannot\
    \ close the independent-verifier gaps.\n- MODEL_SPECS: actual requested list and invocation status; principle: An upstream\
    \ model reference is not current model work.\n- inference_substrate_class: actual class and requested_inference_substrate_class;\
    \ principle: Use blocked_no_run for refusal before loading; attempted loads remain attempted loads.\n- inference_substrate:\
    \ operation-accurate work description; principle: Forward work, generation and cached CPU reduction have different evidence\
    \ requirements.\n- model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls,\
    \ generated_tokens; principle: Counters must agree with actual operation-specific receipts.\n- duration_s: measured wall\
    \ time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.\n- random_seed: fixed before\
    \ outcomes; principle: A frozen seed permits replay without favorable seed selection.\n- reproducibility_checksum: inputs\
    \ and configuration digest; principle: Changed inputs cannot pass as the original experiment.\n- source_references: original\
    \ producer paths, SHA256 and imported fields; principle: Historical evidence retains its original authority.\n- code_config_hashes:\
    \ owned implementation, tests and configuration; principle: Validation qualifies the executed revision.\n- current_work_receipts:\
    \ operation-specific records; principle: Historical receipts cannot certify current inference.\n- validation_receipts:\
    \ commands, logs, exit codes and coverage references; principle: Self-reported passing checks do not establish readiness.\n\
    - required_checks_passed: boolean; principle: Readiness requires every affected check.\n- acceptance_gates: fixed conditions,\
    \ each with a principle annotation; principle: Outcome-dependent thresholds cannot manufacture success.\n- cost_inventory_ready_score:\
    \ integer 0/1; principle: Complete availability accounting survives upstream failure.\n- service_cost_ready_score: integer\
    \ 0/1; principle: Whole raw-text service requires actual matched outputs and complete clocks.\n- adaptation_cost_ready_score:\
    \ integer 0/1; principle: Durable guard and feedback work belongs in learning cost.\n- cost_rows: unit, arm, cold/warm\
    \ boundary, component clocks, complete clock and censor reason; principle: A head-only speedup cannot stand in for end-to-end\
    \ benefit.\n- hardware_operation_rows: actual supported operation, measured fraction, Amdahl ceiling or unavailable reason;\
    \ principle: Hardware recommendations require matching work.\n\nAlso record V800/V801 external sampling leads honestly\
    \ (zero local FPGA/TSU speedup claims): Multilevel Generative Ising Samplers (arXiv:2503.08918) and Discrete Flow Matching\
    \ for Ising Spin States (arXiv:2503.08063) for critical slowing-down tau_int mitigation, plus dcharlot-physicalai-bmi/ferrotherm\
    \ (pure-Rust block-Gibbs/PT Ising) and remigenet/KAMoE (JAX KAN MoE) plus V802 external operation-mapping leads (zero\
    \ local FPGA/TSU speedup claims): Ultrafast On-Chip Online Learning via Spline Locality in KANs (arXiv:2602.02056, ICML\
    \ 2026, <100 ns FPGA B-spline updates), CAIM adaptive controllable analog Ising machine (arXiv:2602.05595), UCCI cost-optimal\
    \ cascade routing escalation-cost model (arXiv:2605.18796), Extropic Z1/Z1T/Torx/Thermalizers/Thermo RSI, and Logical\
    \ Intelligence Kona 1.0 + Aleph beside KV260 (k_max<=5), PolarFire CPU, and GateMate 0xffffffff.\n\nAlso record V800/V801\
    \ external sampling leads honestly (zero local FPGA/TSU speedup claims): IsingFormer learned parallel-tempering proposals\
    \ (arXiv:2509.23043), Unified Performance-Cost Landscape of Parallel p-bit Ising Machines Based on Update Dynamics (arXiv:2604.01564),\
    \ Extropic Z1T hardware-software co-design for sparse TSU networks, uulm-mrm/energy-flow-classifier (EBM + Flow Matching),\
    \ and edisanch/extropic-thrml-exploration (JAX block-Gibbs Ising + THRML) plus V802 external operation-mapping leads (zero\
    \ local FPGA/TSU speedup claims): Ultrafast On-Chip Online Learning via Spline Locality in KANs (arXiv:2602.02056, ICML\
    \ 2026, <100 ns FPGA B-spline updates), CAIM adaptive controllable analog Ising machine (arXiv:2602.05595), UCCI cost-optimal\
    \ cascade routing escalation-cost model (arXiv:2605.18796), Extropic Z1/Z1T/Torx/Thermalizers/Thermo RSI, and Logical\
    \ Intelligence Kona 1.0 + Aleph beside KV260 (k_max<=5), PolarFire CPU, and GateMate 0xffffffff.\n\nV803 external hardware\
    \ leads (strictly external leads; zero local FPGA/TSU speedup claims): log Online Local Learning for Generative Thermodynamic\
    \ Computing (arXiv:2609.15439, local Onsager-Machlup per-step coupling updates), A Computational Phase Transition for\
    \ Learning-to-Sample from Ising Models (arXiv:2605.24752, spectral threshold), Probabilistic Computers for Neural Quantum\
    \ States (arXiv:2512.24558, multi-FPGA sparse Boltzmann dual-sampling), peapods (arXiv:2602.19045, Rust finite-size-scaling\
    \ Ising), lockwo/isax, Sony/energy-transformer, and Dicklesworthstone/frankenjax beside KV260 (k_max<=5), PolarFire CPU,\
    \ and GateMate 0xffffffff.\n\n (strictly external leads; zero local FPGA/TSU/GPU-CFR speedup claims): log GPU-CFR (Boning\
    \ Li & Longbo Huang, Sep 2026, static-dataflow CUDA-graph compiled CFR) and cpennetier/spectral-graph-diffusion (GitHub,\
    \ JAX/Flax denoiser paired with native Rust/PyO3 spectral verifier) alongside Extropic Z1/Z1T (269,568 p-bits, 16-neighbor\
    \ chromatic Gibbs, heterogeneous decode disaggregation) and Logical Intelligence Kona 1.0 + Aleph.\n\nV811 external hardware\
    \ and architecture leads (strictly external leads; zero local FPGA/TSU/GPU-CFR speedup claims): log Hybrid Verified Decoding\
    \ (arXiv:2606.01019) payoff-guided verification-allocation cost model, Boltzmann Attention (arXiv:2606.12478) learnable\
    \ Ising-coupling hardware mapping, ucla-mobility/EnerGS (ICML 2026), Extropic Z1/Z1 Thermo Compute Stick (>500k p-bits\
    \ M.2)/Z1 Accelerator Card (>4M p-bits PCIe)/Z1T heterogeneous classical-thermo transformer pipeline, and Logical Intelligence\
    \ Kona 1.0 + Aleph Lean 4 formal verification (>99% PutnamBench; ArkLib zkEVM libraries) beside KV260 (k_max<=5), PolarFire\
    \ CPU, and GateMate 0xffffffff.\n\nV811 additions (strictly external hardware/cost reference leads; zero local FPGA, TSU,\
    \ or GPU-CFR speedup claims): compute non-interfering two-stage escalation amortized cost from Verify when Uncertain (arXiv:2502.15845)\
    \ alongside Hybrid Verified Decoding (2606.01019), and log Parallelizing CFR (arXiv:2605.14277, Kim & Sandholm 2026) matrix-CFR,\
    \ GreatDrake/jem-jax, Extropic Z1/Z1T, and Logical Intelligence Kona 1.0/Aleph strictly as external operation-mapping\
    \ leads. Emit flushed progress lines before/after every process timing run and write any file >200 lines in <=200-line\
    \ chunks.\n\nV811 additions (strictly external hardware/cost reference leads; zero local FPGA, TSU, CIM, or GPU-CFR speedup\
    \ claims): pair CompCRC (arXiv:2611.11114) additive stage-wise risk allocation with Verify when Uncertain (arXiv:2502.15845)\
    \ in the non-interfering two-stage escalation amortized cost table, and log Parallel-Tempering SNN CSP Solvers (arXiv:2607.08897),\
    \ Coherent Ising Machine EBM Training (arXiv:2606.09117), VlaDexa/burn-efficient-kan (pure-Rust Burn KAN), srigas/jaxKAN,\
    \ bhoov/barebones-hamux, therooler/dwave_vmc, Extropic Z1/Z1T/Torx/Thermalizers, and Logical Intelligence Kona 1.0/Aleph\
    \ strictly as external operation-mapping leads.\n\n\nV811 cost & hardware operation-mapping additions (zero local FPGA,\
    \ TSU, or CIM speedup claims): (1) Pair OCEA episodic cost budgets (arXiv:2610.15011) with CompCRC (arXiv:2611.11114)\
    \ and Verify-When-Uncertain (arXiv:2502.15845) for non-interfering two-stage escalation amortized latency accounting;\
    \ (2) Record Polar & Poluektov (arXiv:2512.18921) division-free Newton-Kaczmarz FPGA KAN updates and disjoint-dataset\
    \ concurrent merging, AndresCdo/kan-rust (correctness-first fixed-grid cubic B-spline Rust KAN with versioned JSON persistence),\
    \ and stergiosba/kanx (Equinox/JAX fast KAN) strictly as external operation-mapping leads alongside VlaDexa/burn-efficient-kan,\
    \ srigas/jaxKAN, PT-SNN CSP (2607.08897), CIM-EBM (2606.09117), Extropic Z1/Z1T/thrml, and Logical Intelligence Kona 1.0/Aleph.\n\
    \n\nV811 ESCALATION-COST & HARDWARE OPERATION-MAPPING LEADS (external references only; zero local FPGA, TSU, or analogue\
    \ speedup claims):\n- Pair OCPQ partial-monitoring query rate (arXiv:2608.07139) with OCEA (arXiv:2610.15011) and CompCRC\
    \ (arXiv:2611.11114) in non-interfering two-stage escalation amortized-cost accounting.\n- Map measured Carnot spline/energy\
    \ operation counts against QuantKAN (arXiv:2606.03345), Hardware-Oriented KAN Inference Complexity formulae (arXiv:2604.03345,\
    \ Khalid et al.: Real Multiplications, BitOps, Additions/Bit-Shifts), and Physical Analogue KANs via RNPUs (arXiv:2602.07518)\
    \ as external leads.\n\n\nV811 ESCALATION-COST & HARDWARE OPERATION-MAPPING LEADS (external references only; zero local\
    \ FPGA, TSU, or analogue speedup claims):\n- Pair Pooled Cost Projection (PCP, OpenReview 2026) with OCPQ (arXiv:2608.07139),\
    \ OCEA (arXiv:2610.15011), and CompCRC (arXiv:2611.11114) in non-interfering amortized escalation-cost accounting.\n-\
    \ Map measured Carnot spline/energy operation counts against FuncCode function-space FPGA KAN codebook compression (arXiv:2609.26067),\
    \ QuantKAN (arXiv:2511.18689 / 2606.03345), Hardware KAN Complexity (arXiv:2604.03345), multi-FPGA 6,400-spin probabilistic\
    \ computers, AMD Versal 20ns higher-order Ising machines, and Rust/JAX discopt + ferrotherm + burn-efficient-kan as external\
    \ leads.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9589_v811_complete_cost.py\
    \ --date {date}\n\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9590-capstone
  title: 'Exp9590: Reconcile fourteen V811 outcomes, preserve V789-V810 lineage, enforce <10 MB sidecar compactness, and freeze
    exact continuation boundaries'
  phase: 4
  track: research
  priority: high
  requires_gpu: false
  max_turns: 30
  estimated_wall_time_min: 45
  per_unit_rows: true
  milestone: 2026.11.811
  deliverable: results/experiment_9590_v811_capstone.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned V811 lineage continuation vs exp9576-capstone; Exp9563
    passed 37/37 shards in V810, Exp9578 closes the exact three Exp9564 scheduling/budget residuals, and Exp9579 qualifies
    the three-lane clean-env union.'
  prompt: "CONTEXT:\nWork in {project_root} on {date}. Unconditionally reconcile all fourteen V811 tasks (Exp9577 through\
    \ Exp9590) and preserve the authenticated V790-V792 record: V790 Exp9296 (sha256:f1305aa957e2776af69e02d3d7845d8d7ba1a0f8528da41c93456ecf59ab6be8)\
    \ passed reconciliation_ready_score=1; V791 Exp9297 (sha256:dc4fa4827bfd906141bff48ce9b336dfb36c2366186229585dd167c483bbe75c)\
    \ blocked on planner mismatch and v788 timeout while Exp9300 (sha256:0f0900b09a3d56852887208b9c3dd2f3fea8e3bf36466b4da4a0506338e06d80)\
    \ passed victris_conformal_belief_ready_score=1; V793 Exp9325 (sha256:73d76058dd920005543c2fa396258a91aeb67733182d2c72aa81a7712a220de9)\
    \ passed all 6 gates across 16/16 shards and Exp9326 fixed 12/13 Exp9271 shards; V794 (preserved queue sha256:4b8475b304c8a92741a2d74d7d42eceb4e0fd85826bd21201c8c7ac8e1074afa,\
    \ preserved design sha256:a5efc135c12e939e8929904a36bb8d66b3c455962f0768ce1e70b70b20574393) completed 0 tasks due to the\
    \ 1200s smart-subset pre-test timeout wall (results/operational_retro_2026_11_794.json); V795 (preserved queue sha256:39dfaf31f7daad4013a60846f6c3287995e0148049e523e21fd89b7275515e5d,\
    \ preserved design sha256:54c7d179be6fd9a09be986833fa568c212506628b824d7e8ffd5068eb4715ae2) also completed 0 tasks due\
    \ to the same uncommitted-tree 1200s smart-subset pre-test wall (results/operational_retro_2026_11_795.json sha256:f70fa19dafe878636189dc9035b2bbc04c23115cdfbaf913c7730a4b59d04f21);\
    \ V796 (preserved queue sha256:ae97e021d6d6c90cdfef7a899decbd81da7c0c11ce5e9bf65a8a61b85976d77b, preserved design sha256:a0a28d4b2cc73f311fe2b450700c5105dcdc823d8e86f0940942eed5e7377414)\
    \ also completed 0 tasks due to the same 36-file uncommitted 1200s smart-subset pre-test wall (results/operational_retro_2026_11_796.json\
    \ sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85); V797 (preserved queue sha256:ae21dd892a7b68178b17f17a6cd192b3fccc31170e58bd2527eee99eee8ff045,\
    \ preserved design sha256:c80a03711e32cd8679033781f7ae263de89a9b6a094cec8dc55943620aae6995) also completed 0 tasks due\
    \ to the same 36-file uncommitted 1200s smart-subset pre-test wall (results/operational_retro_2026_11_797.json sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d);\
    \ V798 (preserved queue sha256:0a68b9b59617484affe96f0c0657c131340e7b08389c3549de12e67cf1c95cf4, preserved design sha256:d83550283d326f8c89b457ed48d0e04bd4cfa6fba74423519c7c6e13d400ca41)\
    \ also completed 0 tasks due to the same 36-file uncommitted 1200s smart-subset pre-test wall (results/operational_retro_2026_11_798.json\
    \ sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4); V792 Exp9311 (sha256:485f96af05600a1a09f2528a0c48369b77128651781b884167e7b48e79a27cee)\
    \ passed replay_authority_ready_score=1 across all 14 consumer shards and blocked solely on V792 4-vs-14 planner truncation\
    \ while Exp9314 (sha256:b6fb1e37ce660a0068bab47e9980d6981d3a1cb60e0e0dc7ca73b850379706c9) passed victris_td_calibration_ready_score=1\
    \ (max_tick_ms=0.7515, arena_sim_installed=false). Administrative completeness stays separate from scientific benefit;\
    \ no independent generalization is claimed for the exposed human panel.\nEXISTING CODE TO READ FIRST:\nresearch-references.md\
    \ (V811 planning scan); openspec/change-proposals/research-roadmap-v804-queue-preserved-20261126.yaml; openspec/change-proposals/research-roadmap-v804-preserved-20261126.md;\
    \ results/operational_retro_2026_11_804.json; openspec/change-proposals/research-roadmap-v801-queue-preserved-20261125.yaml;\
    \ openspec/change-proposals/research-roadmap-v801-preserved-20261125.md; results/operational_retro_2026_11_801.json; openspec/change-proposals/research-roadmap-v800-queue-preserved-20261124.yaml;\
    \ openspec/change-proposals/research-roadmap-v800-preserved-20261124.md; results/operational_retro_2026_11_800.json; openspec/change-proposals/research-roadmap-v799-queue-preserved-20261124.yaml;\
    \ openspec/change-proposals/research-roadmap-v799-preserved-20261124.md; results/operational_retro_2026_11_799.json; openspec/change-proposals/research-roadmap-v798-queue-preserved-20261124.yaml;\
    \ openspec/change-proposals/research-roadmap-v798-preserved-20261124.md; results/operational_retro_2026_11_798.json; openspec/change-proposals/research-roadmap-v797-queue-preserved-20261124.yaml;\
    \ openspec/change-proposals/research-roadmap-v797-preserved-20261124.md; results/operational_retro_2026_11_797.json; openspec/change-proposals/research-roadmap-v792-queue-preserved-20261122.yaml;\
    \ openspec/change-proposals/research-roadmap-v791-queue-preserved-20261122.yaml; openspec/change-proposals/research-roadmap-v790-preserved-20261121.md;\
    \ openspec/change-proposals/research-roadmap-v790-queue-preserved-20261121.yaml; CLAUDE.md; CODEX.md; ops/north-star.md;\
    \ ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/change-proposals/research-roadmap-vNEXT.md; openspec/capabilities/research-reporting/spec.md;\
    \ scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;\
    \ python/carnot/reporting/v790_capstone.py; python/carnot/reporting/v790_capstone_evidence.py; scripts/publication_gate.py;\
    \ scripts/recurring_blocker_ledger.py; results/experiment_9325_v793_contract.json; results/experiment_9326_v793_validation_remediation.json;\
    \ results/experiment_9327_forward_qualification.json; results/experiment_9311_v792_contract.json; results/experiment_9314_v792_victris_td_calibration_replay.json;\
    \ results/experiment_9296_v790_capstone.json; results/experiment_9270_v789_corpus_prefilter.json; results/experiment_9271_v789_forward_qualification.json;\
    \ openspec/change-proposals/research-roadmap-v795-queue-preserved-20261123.yaml; openspec/change-proposals/research-roadmap-v795-preserved-20261123.md;\
    \ results/operational_retro_2026_11_795.json; openspec/change-proposals/research-roadmap-v796-queue-preserved-20261123.yaml;\
    \ openspec/change-proposals/research-roadmap-v796-preserved-20261123.md; results/operational_retro_2026_11_796.json; research-roadmap.yaml\n\
    \nV806 AUTHENTICATED LINEAGE TO PRESERVE IN EXP9534: V806 preserved design openspec/change-proposals/research-roadmap-v806-preserved-20261128.md\
    \ (sha256:555943f4feb5eee62ae435a99772f6516190964b45f77202f5826aa34c461b69), V806 preserved queue openspec/change-proposals/research-roadmap-v806-queue-preserved-20261128.yaml\
    \ (sha256:f9ee0158d2aabda7edcd312662290cfc4c5194c271259077d87fbd3587b5a1ac), v806-contract-inputs.json (sha256:b18fa76b1340deca6457e4d37873682590563f52b785a969807aa4bfc6dec736),\
    \ v806-capstone-inputs.json (sha256:1edf1a6b78545a1dc4f9816fc6eaa16ee3c46fe111f07cdd41eadbfabfbc5df7), Exp9507 (sha256:13b38012072031fb08a82b59f27edda10d71773cd3a50767d4dba3edf0af3a86,\
    \ 18/20 shards passed, _YAML_CACHE fixed, disqualified solely on 2 Victris shards under parallel coverage contention),\
    \ Exp9510 (sha256:20d53555b80619286d2b7de50db12ce006f7d3461195f40442446ef8837e1f4f, victris_v7_ready_score=1, verdict_class=null),\
    \ Exp9520 (sha256:8986396a2daf912ba76a0903921647f00d4919210c1ce19cd23ef93a9a684938, reconciliation_ready_score=1, complete_blocked_declared_gate),\
    \ and results/operational_retro_2026_11_806.json (sha256:c57bae7c64e57ef1b1f138b6444a83d90bdf96f8781db4c8c3797e4baa41f5c4).\n\
    \nTASK:\nExp9590: Reconcile fourteen V811 outcomes and exact continuation boundaries. Deliver results/experiment_9590_v811_capstone.json.\
    \ Implement scripts/experiments/experiment_9590_v811_capstone.py using existing library seams. MODEL_SPECS: []. Requested\
    \ inference_substrate_class: no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.\nCONCRETE\
    \ STEPS:\n1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark\
    \ or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every\
    \ 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at\
    \ most 200 lines; send a progress message between calls. Never use one huge tool call.\n2. PRECONDITIONS: authenticate\
    \ both complete V811 contracts and all fourteen task outcomes in order (exp9577 through exp9590). Accept canonical primaries\
    \ or explicitly identified scheduler skips; absent scientific primaries remain absent. No positive upstream gate applies\
    \ to this unconditional capstone.\n3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9520-V811 and\
    \ SCENARIO-REPORT-9520-V811, extend specs first, and write failing controls before code.\n4. Preserve V789-V792 history\
    \ explicitly: Exp9270 passed corpus_scan_ready_score=1 across 775,834 files; Exp9271 ran 1,226 nodes and exposed five\
    \ mechanical shard defects; Exp9296 passed reconciliation_ready_score=1; Exp9300 passed victris_conformal_belief_ready_score=1;\
    \ V793 Exp9325 (sha256:73d76058dd920005543c2fa396258a91aeb67733182d2c72aa81a7712a220de9) passed all six gates across 16/16\
    \ shards; Exp9326 (sha256:b890aeb3fdc3e575e054d01b9176a563a3681bd748826e363b7d68119cd2c4a6) passed five_defect_controls=True\
    \ and 12/13 Exp9271 shards before disqualifying on 4 residuals; Exp9327 (sha256:5d698d50669f23a66727f75501fc75cb451d1b1c3314d1b1977573327342c750)\
    \ gate-blocked; Exp9328/Exp9338 skipped on pre-tests; V792 Exp9314 (sha256:b6fb1e37ce660a0068bab47e9980d6981d3a1cb60e0e0dc7ca73b850379706c9)\
    \ passed victris_td_calibration_ready_score=1 offline.\n5. Account for all fourteen V811 outcomes in exact order: isolated\
    \ V780-V807 roots and compact 17-shard contract parity (Exp9577), four-item residual Exp9326 validation closure (Exp9578),\
    \ complete 1,226+ node validation union (Exp9579), independent Victris depth-limited CFR+ opponent-mixture search (Exp9580),\
    \ frozen Qwen runtime and three shards (Exp9581-Exp9584), exact 900-answer admission (Exp9585), static five-arm energy\
    \ decisions (Exp9586), six-arm continuous delayed learning with E2E-020 recovery plus Exp9225/Exp9244/SCoRE/coverage-collapse\
    \ shadows (Exp9587), multi-lens decision audit with CRC feasibility and SCoRE e-value bounds (Exp9588), and complete service\
    \ costs with hardware operation limits (Exp9589). Keep primary JSON compact (<10 MB) by referencing bulky historical tables\
    \ via hashed sidecars.\n6. Reduce the two original static bounds, seven original learning bounds, three CES ranking bounds,\
    \ descriptive ambiguity/deferral/spline-support/conformal/CRC-feasibility/SCoRE/CA-OCRC/partial-verification/stability-plasticity/rare-error\
    \ branches, and Victris CFR+ opponent-mixture or held-out outcome from independently eligible rows only. Keep missing_file,\
    \ missing_field and observed zero distinct. External absence is terminal blocked, never partial.\n7. Recompute stable\
    \ historical G1-G4 publication gates using scripts/publication_gate.py --json and report unmet_gates separately from current_science_paper_ready=false.\
    \ Apply repeated-verdict retirement recommendations only to authenticated repeated failed scope without editing ops/exclusion_manifest.yaml\
    \ directly.\n8. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff\
    \ check/format, strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.\n9. Stop measurement\
    \ by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds. Recompute claims\
    \ from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with heartbeats; publish\
    \ through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md. Do not\
    \ activate a queue, edit the exclusion manifest, publish externally or push.\nREQUIRED ARTIFACT FIELDS:\n- honest_verdict:\
    \ complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix must agree with\
    \ its verdict class.\n- verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle:\
    \ External absence, retirement or gate failure is blocked. Only unfinished owned work is partial.\n- gate_check_summary:\
    \ check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every blocked result names\
    \ its failed operand; missing evidence differs from an observed zero.\n- preconditions_checked: resource, available and\
    \ actual check receipt; principle: Unavailable resources cannot produce invented measurements.\n- rows: unit_id, qid/group,\
    \ sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason, censor_reason; principle:\
    \ All comparative headlines must be reproducible from their independent units.\n- sample_size_budget: intended, attempted,\
    \ completed, failed, censored, effective_independent_groups; principle: Siblings and repeated retention do not multiply\
    \ independent sample size.\n- verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires\
    \ circular_positive, not an independent verifier win.\n- claim_scope: exposure_scope, independent_generalization_score=0\
    \ and allowed claims; principle: Exposed development and fixtures cannot close the independent-verifier gaps.\n- MODEL_SPECS:\
    \ actual requested list and invocation status; principle: An upstream model reference is not current model work.\n- inference_substrate_class:\
    \ actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal before loading; attempted\
    \ loads remain attempted loads.\n- inference_substrate: operation-accurate work description; principle: Forward work,\
    \ generation and cached CPU reduction have different evidence requirements.\n- model_invocation_counts: current_llm_invocations,\
    \ loads attempted/completed/failed, forward calls, generated_tokens; principle: Counters must agree with actual operation-specific\
    \ receipts.\n- duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate\
    \ floor.\n- random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.\n\
    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.\n\
    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original\
    \ authority.\n- code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the\
    \ executed revision.\n- current_work_receipts: operation-specific records; principle: Historical receipts cannot certify\
    \ current inference.\n- validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported\
    \ passing checks do not establish readiness.\n- required_checks_passed: boolean; principle: Readiness requires every affected\
    \ check.\n- acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds\
    \ cannot manufacture success.\n- reconciliation_ready_score: integer 0/1; principle: Administrative completeness stays\
    \ separate from scientific success.\n- outcome_rows: fourteen ordered task IDs with actual paths, classes and gate operands;\
    \ principle: No blocked branch disappears from the milestone record.\n- publication_gates: historical G1-G4, unmet_gates\
    \ and current_science_paper_ready=false; principle: Historical paper readiness cannot authorize a new exposed-panel claim.\n\
    \nPreserve V799 zero-execution lineage explicitly: results/operational_retro_2026_11_799.json (sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199,\
    \ experiments_completed=0), preserved queue (sha256:5d90ad881ac3c6c3d31c973430ba46e22c28d5e29b9d4b803c09458b06e09c21),\
    \ and preserved design (sha256:9dff22932cbfdfad7ae62aa099c6e0d6d0e93edba951e18ec4c2cafdcde733dd) with zero fabricated\
    \ V799 primaries.\n\nPreserve V800 zero-execution lineage explicitly: results/operational_retro_2026_11_800.json (sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5,\
    \ experiments_completed=0), preserved queue (sha256:df4cd2732664fc48e26cc0f021c435826a27c48f8d1b4becf7a3db86eb9aff58),\
    \ and preserved design (sha256:d3451ff3c02575e062a5f5acb3fa4b25893d273939aa878dbef2b9ac5fb4787b) with zero fabricated\
    \ V800 primaries.\n\nPreserve V801 zero-execution lineage explicitly: results/operational_retro_2026_11_801.json (sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889,\
    \ experiments_completed=0), preserved queue (sha256:6f2761346b2ffc8086193a61216eb0a49322ba7a1155ec00b5ef85487ffd6e64),\
    \ and preserved design (sha256:52c7a1ccb2407217ee67188b9175e95f55f6a9a9ce829a9423f7b55314e26a8c) with zero fabricated\
    \ V801 primaries.\n\nPreserve V802 zero-execution lineage explicitly: results/operational_retro_2026_11_802.json (sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928,\
    \ experiments_completed=0), preserved queue (sha256:bb11223326c096a272cbdf21d8c0be4bc8133e8c6f815ae5305b2ea4f0bc473e),\
    \ and preserved design (sha256:90a7e18812dd286416543d48a55f3e6704f5a3d133c7b79535b7dbfb60e35b45) with zero fabricated\
    \ V802 primaries.\n\nPreserve V803 zero-execution lineage explicitly: results/operational_retro_2026_11_803.json (sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc,\
    \ experiments_completed=0), preserved queue (sha256:445d20a4e770358f7747804ee907c04dbd513d433c6556f7dd59501eeac69646),\
    \ and preserved design (sha256:996f4b71cf1eb619800afa09344c773e475945de6889944e47debc25683efd32) with zero fabricated\
    \ V803 primaries.\n\nPreserve V804 zero-execution lineage explicitly: results/operational_retro_2026_11_804.json (sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a,\
    \ experiments_completed=0), preserved queue (sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e),\
    \ and preserved design (sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c) with zero fabricated\
    \ V804 primaries.\n\nV805 LINEAGE TO PRESERVE EXPLICITLY IN EXP9520:\nAuthenticate V805 (2026.11.805) byte-for-byte with\
    \ 3 executed tasks (Exp9493 disqualified on 8 historical shards from _YAML_CACHE +541..+957MB leak and v788_contract_b\
    \ mutable-cache regression; Exp9496 qualified v6_exp9496 offline with victris_cfr_search_ready_score=1; Exp9506 reconciled\
    \ all 14 outcomes), 1 pre-gate block (Exp9494), and 10 scheduler skips (Exp9495, Exp9497-Exp9505):\n- openspec/change-proposals/research-roadmap-v805-queue-preserved-20261128.yaml\
    \ (sha256:c179b01c3ec2de7d439ad290cfb2799e9068770398cc869b016fe9444940d3a0)\n- openspec/change-proposals/research-roadmap-v805-preserved-20261128.md\
    \ (sha256:77441db3ccf25f8942b26b3165b140489389d8b12a83ff7a82810dfa8bbfbca1)\n- openspec/change-proposals/v805-contract-inputs.json\
    \ (sha256:ee9114435440a78cff584623dfe20ddafa4986b9ed4827abacfb2118ddcf06d9)\n- openspec/change-proposals/v805-capstone-inputs.json\
    \ (sha256:c73e779012265293645480110aff3f0993e5342c93b17d3d4603ad41a3d40528)\n- results/experiment_9493_v805_contract.json\
    \ (sha256:da93b8990b9e8338b3f02e95bfd1c6f2e79d780cf25b19216dbc9059742f91ab)\n- results/experiment_9494_validation_closure.json\
    \ (sha256:2a1b449870c2fae22ce0ed8cd03d43a0be1302b3a4cd522b696ae4a8e199a761)\n- results/experiment_9496_v805_victris_cfr_opponent_search.json\
    \ (sha256:e1132e0edfe4a31d40a74ca8bb79aadfd344210bdcf24d21f2e5e865f03a6e2e)\n- results/experiment_9506_v805_capstone.json\
    \ (sha256:ea5678552a306a3652c5cdaa02a3238cc673ff4ee76b3535325877cd2c9b0c42)\n- results/operational_retro_2026_11_805.json\
    \ (sha256:9a3ba5f0550e805ce007e0f5237c0c56850693444a283142963f9e9b5531a144)\nNever declare verdict_class='partial' when\
    \ incompleteness is external/upstream \u2014 emit 'blocked' if upstream gates blocked the run or 'positive' strictly for\
    \ administrative reconciliation with current_science_paper_ready=false when science branches stayed blocked. Emit flushed\
    \ progress lines and write any file over 200 lines in <=200-line chunks.\n\nV807 preserved authority to include verbatim\
    \ in openspec/change-proposals/v809-capstone-inputs.json and reconciliation:\n- openspec/change-proposals/research-roadmap-v807-preserved-20261128.md\
    \ (sha256:42c54d7f274d3128a380635d3c44247628267845f33c6d7a89b3656b5bb605c9)\n- openspec/change-proposals/research-roadmap-v807-queue-preserved-20261128.yaml\
    \ (sha256:6dbce6f97477e7b66470aa8c753b690b39bc8e7727046d52a3c0c8205fc15b5d)\n- openspec/change-proposals/v807-contract-inputs.json\
    \ (sha256:c4680bac9e86cb61fd5321ff87ecb4b8e52fe72962a2ce539a24d3799a1ef923)\n- openspec/change-proposals/v807-capstone-inputs.json\
    \ (sha256:cc24afeaf85509818d8303aa59873de9daa0edd12e547a4c88855327fde7cb8d)\n- results/experiment_9521_v807_contract.json\
    \ (sha256:d13cd7dc2c3c6c68c51319e29a27cb03f0452eacb761a7dbc5b2867845a44431)\n- results/experiment_9522_validation_closure.json\
    \ (sha256:99dd6baadb88ec7d035e34b3cb79ff485ec862c0294268be4db4b616dbf6207e)\n- results/experiment_9524_v807_victris_depth_limited_counter.json\
    \ (sha256:d7fd8c95800f86f55fd01d47b1a423f922beb5ee1c225f3ef4e12afaccdc975d)\n- results/experiment_9534_v807_capstone.json\
    \ (sha256:661fecbc14f388b24187aa4474b00b17d4f4c10d0b74c090ee88f8b1e1202d3a)\n- results/operational_retro_2026_11_807.json\
    \ (sha256:fa421b7c8d1c82bf5b95d67621f12f4327d9157a75a2e2ef7940d4667c3bb5bb)\n\nCRITICAL V811 PRIMARY-SIZE COMPACTNESS\
    \ REQUIREMENT (< 10 MB):\nresults/experiment_9534_v807_capstone.json reached 10,112,203 bytes (only 373 KB below MAX_PRIMARY_BYTES\
    \ = 10,485,760) because preserved_v805_retirement (821 KB), preserved_v806_retirement (853 KB), and retirement_recommendations\
    \ (882 KB) were embedded inline. In python/carnot/reporting/v811_capstone.py, write bulky preserved historical retirement\
    \ and outcome tables (including preserved_v805_retirement, preserved_v806_retirement, preserved_v807_retirement, and detailed\
    \ retirement_recommendations) to hashed compact sidecar JSON files listed in compact_table_references (keeping exact SHA-256\
    \ digests, counts, and summary verdicts inline in the primary JSON) so results/experiment_9590_v811_capstone.json stays\
    \ strictly below 10,485,760 bytes (target < 7 MB) with zero loss of auditability.\n\n\nV808 preserved authority to include\
    \ verbatim in openspec/change-proposals/v809-capstone-inputs.json and reconciliation:\n- openspec/change-proposals/research-roadmap-v808-preserved-20261129.md\
    \ (sha256:6d008777752dce0233542b6e46ec1a2e87c05e964aa207cb9aaa91a9e99270f4)\n- openspec/change-proposals/research-roadmap-v808-queue-preserved-20261129.yaml\
    \ (sha256:69697164402553b57cc2e346539411855139450f2fd90b5d0872adcc651652c8)\n- openspec/change-proposals/v808-contract-inputs.json\
    \ (sha256:cf6e082dcfe2cb09244d88543f47dec9b1757c3f60f4ae92f2e52567ab7c2451)\n- openspec/change-proposals/v808-capstone-inputs.json\
    \ (sha256:4d35a03f91adf75fd01f00f344cfe3fbbcaef69eee9bc480ea0909a3c993cd0e)\n- results/experiment_9535_v808_contract.json\
    \ (sha256:f08126f1b6b0f7b00036537fa33a5373d955b9c22d0f0bf07cdd91dc97584994)\n- results/experiment_9536_validation_closure.json\
    \ (sha256:70e72fa2af38bf6dc93cd81016d2b74d3f8b46139ab069dec9e4bc607c1690af)\n- results/experiment_9538_v808_victris_imperfect_recall_rm.json\
    \ (sha256:8367b64122ce7f7e213a9334f35aae58545e6aebc89a3953c64f2e1be943f974)\n- results/experiment_9548_v808_capstone.json\
    \ (sha256:008f350863049e6b1fd1f227d87827f4cb71dff482ad2cd175f035401fb4cbd4)\n- results/operational_retro_2026_11_808.json\
    \ (sha256:de80a7e2af1bc842a5833db2c45b8696196c0fafdbd330383ce379dad90bf6eb)\nAlso keep preserved_v808_retirement and all\
    \ bulky historical retirement/outcome tables in hashed compact sidecars listed in compact_table_references so results/experiment_9590_v811_capstone.json\
    \ stays strictly below 10,485,760 bytes (target < 7 MB) with zero loss of auditability.\n\n\nV809 AUTHENTICATED LINEAGE\
    \ TO PRESERVE BYTE-FOR-BYTE IN EXP9590:\n- openspec/change-proposals/research-roadmap-v809-preserved-20261129.md (sha256:3e465c21320495432b8109585fc9d80ed810d2b38feb2465a7bf0a5748bc0726)\n\
    - openspec/change-proposals/research-roadmap-v809-queue-preserved-20261129.yaml (sha256:117fbae08c664c9eafeac7102aa4821a2dd119ad5a7e207f44c191102ca01af7)\n\
    - openspec/change-proposals/v809-contract-inputs.json (sha256:4659aa7d479f2b9cb68e7e6063826e0bf1f4cddc9632e9986223890d9582d783)\n\
    - openspec/change-proposals/v809-capstone-inputs.json (sha256:191bafb620f92d8b53c9705e078bd1132c697d8a0c7d315e4666bfc60bfcfe27)\n\
    - results/experiment_9549_v809_contract.json (sha256:0c07a265128bc776feab0d2bcd46d6fc2d322de1e6212112fa2a5c611ef13ad5,\
    \ complete_positive_v809_contract, 33/33 shards passed)\n- results/experiment_9550_v809_validation_closure.json (sha256:8d57bc4fc7b4ca4740a5cfdd7f5506423610ee5b79804083eea4965dfded2983,\
    \ shard_remediation_ready_score=1, all 4 Exp9326 residuals closed)\n- results/experiment_9551_v809_forward_qualification.json\
    \ (sha256:b9679a4419fb3c761938c58c9f9e7166d9d1ad92f4b999469aff6a1b946c6e43, forward_validation_ready_score=0, 1420/1705\
    \ nodes, surfaced 4 mechanical defects closed by Exp9578)\n- results/experiment_9552_v809_victris_alternating_prm.json\
    \ (sha256:77f04c49b24149b47bf50120596731abd8c982454295ea549f520becc64ec00b, victris_v10_ready_score=1, verdict_class=null)\n\
    - results/experiment_9562_v809_capstone.json (sha256:55efd197c9398a1f7c064a52d17b646fd38e4469b4488e1ada3326c3546a0f45,\
    \ reconciliation_ready_score=1, 6,699,693 bytes)\n- results/operational_retro_2026_11_809.json (sha256:654a3fc2b3cfd1bbbadd8a98655ce7365a587c881cb362c53c593b41d7f49592)\n\
    Keep preserved_v809_retirement and all bulky historical tables in hashed compact sidecars listed in compact_table_references\
    \ so results/experiment_9590_v811_capstone.json stays strictly below 10,485,760 bytes (target < 7 MB).\n\n\nV810 AUTHENTICATED\
    \ LINEAGE TO PRESERVE IN EXP9590:\n- openspec/change-proposals/research-roadmap-v810-preserved-20261129.md (sha256:2d1cfe7d2d9e39c39625234a87467e78fa68e031acbf8de1e28a43625f084f6e)\n\
    - openspec/change-proposals/research-roadmap-v810-queue-preserved-20261129.yaml (sha256:708a4a32723ddbf3931805a66c35478f6480efc5ed01a1c5cc6cb3be2c1c6e71)\n\
    - openspec/change-proposals/v810-contract-inputs.json (sha256:c6a7bb3d91850d47a920da19654fd1b979bb34931618eebeffc750b6410dfd1d)\n\
    - openspec/change-proposals/v810-capstone-inputs.json (sha256:40858c2c93bc3e5142464bd863ebcd036f5dfc0709c8df6c3cf8610588e68042)\n\
    - results/experiment_9563_v810_contract.json (sha256:47f5a6e8515eb59ddf74a474ac6e32c9783c5114f3c8e0d2fffae2f0c07bbb42,\
    \ contract_ready_score=1, 37/37 shards passed)\n- results/experiment_9564_v810_union_remediation.json (sha256:626bd1eb597a0d8d931c7eeb157092c09fe8cb84cd1a6a05a3aedaaa4b2d18e4,\
    \ union_remediation_ready_score=0, shard_target_corpus 587.24s, three exact scheduling/budget residuals)\n- results/experiment_9565_forward_qualification.json\
    \ (sha256:5bae8239e18495bcb999727d77e5805c2451ae70f558f0ac3e84c00f626adc0a, blocked_gate_check_failed)\n- results/experiment_9566_v810_victris_constrained_rm.json\
    \ (sha256:e512c262a19538c71a8213ea2157d6acc03bce4b8e2ade179a8633f09b3500d7, victris_v11_ready_score=1, verdict_class=null)\n\
    - results/experiment_9576_v810_capstone.json (sha256:33d0755394001b832d0fa99872b9b008e092de318d47aeb37d929d443434ac63,\
    \ reconciliation_ready_score=1, verdict_class=blocked)\n- results/operational_retro_2026_11_810.json (sha256:2bb9ec820898df699b5c192ae33ff5640c15e7d09353da17fb1fbb650632d3e4)\n\
    Keep preserved_v810_retirement and all bulky historical tables in hashed compact sidecars listed in compact_table_references\
    \ so results/experiment_9590_v811_capstone.json stays strictly below 10,485,760 bytes (target < 7 MB).\n\nRun command:\
    \ cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9590_v811_capstone.py --date\
    \ {date}\n\nDo NOT push. Do NOT modify scripts/research_conductor.py."
```
