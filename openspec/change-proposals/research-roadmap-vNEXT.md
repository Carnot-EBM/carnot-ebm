# Carnot Research Roadmap v808: Complete Victris Serial No-Trace Extraction (29 Shards) & Compact Sidecar Guard, Four-Item Residual Validation Closure, Victris v9 Imperfect-Recall Regret Matching & CompCRC, and MKAN/CompCRC/Randomized-CRC Human Energy Decisions

**Milestone:** 2026.11.808
**Created:** 2026-11-28 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.11.807, complete (3 tasks executed — `Exp9521`, `Exp9524`, `Exp9534`; `Exp9521` passed 22 of 23 shards including all 4 isolated Victris shards; `Exp9522` pre-gate blocked; 10 tasks cascade-skipped).
**Execution contract:** Exactly **14 tasks, Exp9535 through Exp9548**, in the
order below, across **four phases**. The full embedded YAML contract below equals
`research-roadmap-next.yaml`, including prompts, gates, and model metadata.

The [V807 preserved queue](research-roadmap-v807-queue-preserved-20261128.yaml)
(`sha256:6dbce6f97477e7b66470aa8c753b690b39bc8e7727046d52a3c0c8205fc15b5d`) and [V807 preserved design](research-roadmap-v807-preserved-20261128.md)
(`sha256:42c54d7f274d3128a380635d3c44247628267845f33c6d7a89b3656b5bb605c9`) are saved byte for byte alongside
[v807-contract-inputs.json](v807-contract-inputs.json) (`sha256:c4680bac9e86cb61fd5321ff87ecb4b8e52fe72962a2ce539a24d3799a1ef923`),
[v807-capstone-inputs.json](v807-capstone-inputs.json) (`sha256:cc24afeaf85509818d8303aa59873de9daa0edd12e547a4c88855327fde7cb8d`),
and the preserved V790 through V806 archives. The active queue (`research-roadmap.yaml`),
conductor (`scripts/research_conductor.py`), completion archive, and exclusion manifest stay unchanged.

## What V807 proved (22/23 shards green, 4/4 isolated Victris shards green, and exact 3-file legacy Victris root cause fixed in V808)

| Experiment / Milestone | Observed outcome | What it does not establish |
|---|---|---|
| Serial no-trace Victris isolation (`Exp9521`, `results/experiment_9521_v807_contract.json`, `sha256:d13cd7dc2c3c6c68c51319e29a27cb03f0452eacb761a7dbc5b2867845a44431`) | **22 OF 23 SHARDS PASSED.** All four isolated `serial_no_trace` Victris shards passed cleanly (`v791_victris` `31.9s`, `v792_victris` `36.9s`, `v805_victris` `43.6s`, `v806_victris` `56.2s`), all 18 other reporting shards passed, owned statement coverage reached 100.0 percent (`886/886` statements, zero exclusions), and exact 14-task parity passed. Disqualified (`contract_ready_score=0`, `replay_authority_ready_score=0`) solely on `direct_consumers_v790` (`tests/python/test_victris_ensemble_selfplay_9286.py:269`, `691.1s`) because three older Victris test files (`9258` in `v788_contract_b`, `9272` in `v789`, `9286` in `v790`) remained bundled inside `parallel_coverage` shards wrapped in `coverage run` under 8-worker contention. Primary JSON also reached `9,312,344` bytes (near the `10,485,760`-byte ceiling). | Disqualified V807 replay authority; does not invalidate the serial no-trace fix (4/4 pass), the `_YAML_CACHE` repair, V793 `Exp9325` (16/16 shards), or V789 `Exp9270` lossless prefilter. |
| `Exp9522`–`Exp9523`, `Exp9525`–`Exp9533` | `Exp9522` (`sha256:99dd6baadb88ec7d035e34b3cb79ff485ec862c0294268be4db4b616dbf6207e`) refused at conductor pre-gate (`exp9521-contract.contract_ready_score==0`); `Exp9523` and `Exp9525`–`Exp9533` cascade-skipped on retired upstream (`blocked_upstream_retired`). | No frozen `unsloth/Qwen3.8-27B-GGUF` logits or human-panel energy results yet. |
| `Exp9524` (`results/experiment_9524_v807_victris_depth_limited_counter.json`, `sha256:d7fd8c95520f86f55fd01d47b1a423f922beb5ee1c225f3ef4e12afaccdc975d`) | **QUALIFIED OFFLINE (`victris_v8_ready_score=1`, `verdict_class=null`).** Built `python/carnot/victris/depth_limited_counter.py` (`v8_exp9524`) with Depth-Limited Matrix-Valued Counter-Strategies (`2501.10464`), Gate-Localized Conformal Prediction (`2607.23165`), Corrupted-Feedback OCP (`2605.20515`), Vectorized Matrix CFR+ (`2605.14277`), and 8-generation Conformal Elo under `<5 ms/tick` GC-guarded timing and 100 percent owned coverage. | `arena_sim_installed=false`, `heldout_matches_played=0`; no live opponent win-rate claim without the authenticated wheel. |
| `Exp9534` (`results/experiment_9534_v807_capstone.json`, `sha256:661fecbc14f388b24187aa4474b00b17d4f4c10d0b74c090ee88f8b1e1202d3a`) | **RECONCILED (`reconciliation_ready_score=1`, `verdict_class=blocked`).** Authenticated all 14 V807 outcomes, preserved V789–V806 lineage, verified stable historical FoVer G1–G4 (`paper_ready=true`, `unmet_gates=[]`), and kept `current_science_paper_ready=false`. Primary JSON reached **`10,112,203` bytes** (only `373 KB` below `10,485,760` bytes) from inline historical retirement tables. | Administrative reconciliation only; `GAP-ORACLE-DISTINCT` and `GAP-DETECTOR-AUROC-4208` stay open. |

## Three biggest gaps between current state and PRD

1. **FR-12: an oracle-distinct factual verifier.** Authenticated human labels (`Exp9097`), frozen static and online methods (`Exp9126`, `Exp9132`), lossless corpus scanning (`Exp9270`), 12/13 remediated shards (`Exp9326`), the `_YAML_CACHE` repair (`Exp9507`), and 4/4 proven serial no-trace Victris isolation (`Exp9521`, 22/23 shards green) exist. Extracting the last three legacy Victris files (`9258`, `9272`, `9286`) into `serial_no_trace` (`Exp9535`), closing the four `Exp9326` residuals (`Exp9536`), and completing the single-pass validation union (`Exp9537`) immediately opens the frozen `unsloth/Qwen3.8-27B-GGUF` energy-versus-probability benchmark (`Exp9539`–`Exp9546`).
2. **FR-06/FR-11: autonomous continuous self-learning.** Victris `v8_exp9524` is qualified offline, while bounded-memory imperfect-recall regret stability, additive multi-stage cascade risk control, variance-reduced finite-sample conformal actuation, monotonic B-spline energy calibration, and online future-loss gain on human factual errors remain open. V808 advances both: `Exp9538` upgrades Victris to `v9_exp9538` with Imperfect-Recall Regret Matching (`2602.15252`), CompCRC (`2611.11114`), and Randomized/Bootstrapped CRC (`2509.21404`); `Exp9545` executes the frozen six-arm delayed learner (`Exp9132`) with E2E-020 hard-exit recovery plus non-interfering `2606.17886` MKAN, `2611.11114` CompCRC, and `2509.21404` Randomized CRC shadows.
3. **FR-05/FR-08/NFR-01: reproducible, affordable whole-service execution.** `Exp9535` guarantees ZERO Victris files ever run in `parallel_coverage` (21 `parallel_coverage` reporting shards + 8 `serial_no_trace` Victris shards = 29 shards) with a permanent mechanical regression check, replaces the hardcoded `commands[:24]` slice with `1 + len(SHARDS)`, and enforces `< 10 MB` primary JSON headroom via hashed sidecars in both `Exp9535` and `Exp9548`. `Exp9547` times complete cold/warm raw-text forward and durable adaptation services mapped to actual hardware operations plus `2611.11114` CompCRC, `2607.08897` PT-SNN CSP, `2606.09117` CIM-EBM, and `VlaDexa/burn-efficient-kan` leads.

The November 7 north star stays the oracle-distinct verifier. ARC stays opportunistic and is not scheduled in V808. Generator weights stay frozen.

## Research recorded before experiment design

The V808 scan in [research-references.md](../../research-references.md) checks all eight primary arXiv topics and all six secondary channels on 2026-11-28 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| [Decision Making under Imperfect Recall, `arXiv:2602.15252`](https://arxiv.org/abs/2602.15252) (Tewolde, Zhang, Anagnostides, Sandholm & Conitzer, Feb 2026) | Bounded-memory Imperfect-Recall Regret Matching (`imperfect_recall_rm.py`) in `Exp9538` paired with `v8_exp9524` matrix-valued leaf evaluators (`2501.10464`) | `<5 ms/tick` GC-guarded CPU budget; offline qualification only (`verdict_class=null`, `heldout_matches_played=0`) when `arena_sim` is absent |
| [Monotonic Kolmogorov-Arnold Networks (`MKAN`), `arXiv:2606.17886`](https://arxiv.org/abs/2606.17886) (Krasnov, Bertalanič & Fortuna, Jun 2026) | Non-interfering exponential B-spline monotonicity shadow in `Exp9545` and energy-to-error monotonicity violation audit slice in `Exp9546` | Shadow and diagnostic only; never alters frozen `Exp9132` primary arms, 57-column cubic B-spline basis, or `CAL50` guard |
| [Compositional Conformal Risk Control (`CompCRC`), `arXiv:2611.11114`](https://arxiv.org/abs/2611.11114) (Sun, Wang, Liu, Huang, Pei & Long, Nov 2026) | Additive three-stage risk budget guard in `Exp9538`, non-interfering cascade risk shadow/slice in `Exp9545`–`Exp9546`, and two-stage escalation amortized cost in `Exp9547` | Shadow and diagnostic only in `Exp9545`–`Exp9547`; never alters frozen primary acceptance bounds |
| [Taming Variability: Randomized and Bootstrapped CRC, `arXiv:2509.21404`](https://arxiv.org/abs/2509.21404) | Variance-reduced safety actuator in `Exp9538` and non-interfering threshold-variance shadow/slice in `Exp9545`–`Exp9546` | Shadow and diagnostic only in `Exp9545`–`Exp9546`; primary `Exp9126`/`Exp9132` thresholds stay frozen |
| [Energy-Based Decoding (`EBD`), `arXiv:2605.28020`](https://arxiv.org/abs/2605.28020) (Wang et al., May 2026); [Constrained Decoding: Harmful or Beneficial?, `arXiv:2610.35328`](https://arxiv.org/abs/2610.35328) (Nguyen et al., Oct 2026); OpenReview 2026 *D-CEM / CEM*, *Verify-Agents*, and *CoT Computational Graph* | Non-interfering D-CEM premature-agreement diagnostic slice plus deferred post-panel leads in `Exp9546` | External leads and descriptive slice only; `Exp9539`–`Exp9546` keep `generated_tokens=0` frozen teacher-forced forwards |
| [Parallel-Tempering SNN CSP Solvers, `arXiv:2607.08897`](https://arxiv.org/abs/2607.08897) (Jul 2026); [Coherent Ising Machine EBM Training, `arXiv:2606.09117`](https://arxiv.org/abs/2606.09117) (Jun 2026); `VlaDexa/burn-efficient-kan`; `srigas/jaxKAN`; `bhoov/barebones-hamux`; `therooler/dwave_vmc` | External hardware operation-mapping and Rust/JAX KAN/EBM reference leads in `Exp9547` | External leads only; zero local FPGA, TSU, CIM, or GPU-CFR speedup claims |

Secondary channel notes: checked OpenReview (ICLR/ICML/NeurIPS 2026 workshops: *D-CEM / CEM*, *Verify-Agents*, *CoT Computational Graph*), Semantic Scholar (`2507.02092` EBT confirmed ICLR 2026 Oral and `2512.15605` ARM-EBM; live citation endpoints not queried directly, prior verified counts stay frozen), Hugging Face Papers (*Mycelium*, *Enoki*), GitHub (`VlaDexa/burn-efficient-kan`, `srigas/jaxKAN`, `speed1313/jaxkan`, `bhoov/barebones-hamux`, `therooler/dwave_vmc`), Extropic (`extropic.ai/writing`: TSU / `Z1` / `Z1T` / `thrml` / `Torx` / `Thermalizers`, no local hardware access), and Logical Intelligence (`logicalintelligence.com`: closed commercial `Kona 1.0` / `Aleph Prover` stack, no public weights or local benchmark).

## Architecture

```mermaid
flowchart TD
  O["Authenticated Exp9097 and qualified Exp9126/9132/9211/9225/9244/9258/9270/9272/9286/9300/9314/9325/9496/9510/9524 authorities"]
  R["21 parallel coverage reporting shards + 8 serial no-trace Victris shards + isolated V780-V807 roots + <10 MB sidecar guard"]
  C["Exp9535: Complete Victris no-trace extraction (29 shards), V807 roots, <10 MB sidecars, 14 matching V808 tasks"]
  F["Exp9536: Close 4 exact residual Exp9326 defects and verify all disjoint shards cleanly"]
  V["Exp9537: Complete 1,226+ node V808 validation union"]
  U["Exp9538: Independent Victris v9 Imperfect-Recall RM (2602.15252), CompCRC (2611.11114), Randomized CRC (2509.21404), 9-Gen Conformal Elo"]
  Q["Exp9539: Frozen Qwen3.8-27B forward qualification"]
  A["Exp9540: Shard A (qids 0:100)"]
  B["Exp9541: Shard B (qids 100:200)"]
  D["Exp9542: Shard C (qids 200:300)"]
  J["Exp9543: Exact 900-answer cohort admission + Tail-CRC + GURI stats"]
  S["Exp9544: Five static calibrated binary-energy decision arms"]
  L["Exp9545: Six delayed-learning arms, E2E-020 recovery, MKAN (2606.17886), CompCRC (2611.11114), Randomized CRC (2509.21404), GLCP, and conformal/KAN shadows"]
  E["Exp9546: Multi-lens audit + MKAN, CompCRC, Randomized CRC, D-CEM, GLCP, Behavioral Calibration, CRC Feasibility, SCRC slices + post-panel EBD/EBM leads"]
  K["Exp9547: Complete raw-text and durable adaptation service costs + CompCRC/PT-SNN/CIM-EBM/burn-efficient-kan/KARC/Z1T/Aleph leads"]
  Z["Exp9548: Unconditional 14-outcome capstone reconciliation with <10 MB sidecar offload"]
  R --> C --> F --> V --> Q
  O --> C
  O -. "qualified Exp9270 lossless prefilter" .-> F
  O -. "qualified Exp9258-Exp9524 Victris v1-v8 stack" .-> U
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

## Phase 1 — Complete Victris Serial No-Trace Extraction, V807 Roots, Residual Validation Closure, Full Validation Union, and Victris v9 Imperfect-Recall Regret Matching (Exp9535–Exp9538)

`Exp9535` retains the proven `_YAML_CACHE` repair from `Exp9507` and the proven 4/4 `serial_no_trace` Victris scheduling from `Exp9521`, isolates generation `807` byte-for-byte, and closes the exact single-shard V807 failure (`direct_consumers_v790` failing on `test_victris_ensemble_selfplay_9286.py:269`) by extracting ALL THREE remaining legacy Victris test files (`9258` from `v788_contract_b`, `9272` from `v789`, `9286` from `v790`) into dedicated `serial_no_trace` shards alongside `v791`, `v792`, `v805`, `v806`, and new `v807` (**21 `parallel_coverage` reporting shards + 8 `serial_no_trace` Victris shards = 29 consumer shards**). It replaces the hardcoded `commands[:24]` slice with `1 + len(SHARDS)`, adds a permanent regression assertion forbidding any `*victris*` test path in `parallel_coverage`, offloads bulky tables to hashed sidecars to stay well under `10,485,760` bytes, preserves every Victris `<5.0ms` assertion, the unchanged 500 MB watchdog, and 100 percent owned statement coverage, and binds all 14 matching V808 tasks (`exp9535`–`exp9548`).

`Exp9536` closes the four exact mechanical residuals surfaced by `Exp9326` without weakening any assertion or memory watchdog and verifies all disjoint shards cleanly (running all Victris shards serially without coverage tracing).

`Exp9537` executes the complete remediated 1,226+ node validation union once across parallel disjoint whole-module shards with compact hashed sidecars, achieving `forward_validation_ready_score=1`.

`Exp9538` has no upstream gate. Building on the qualified `v8_exp9524` Victris stack, it advances continuous self-learning (FR-11) to `v9_exp9538` in `python/carnot/victris/imperfect_recall_rm.py` with Imperfect-Recall Regret Matching (`2602.15252`), Compositional Conformal Risk Control (`CompCRC`, `2611.11114`), Randomized/Bootstrapped Conformal Risk Control (`2509.21404`), Depth-Limited Matrix-Valued Counter-Strategies (`2501.10464`), GLCP (`2607.23165`), Corrupted-Feedback OCP (`2605.20515`), Vectorized Matrix CFR+ (`2605.14277`), and 9-generation Conformal Elo continuity (`v1_exp9258`..`v9_exp9538`) under `<5 ms/tick` GC-guarded timing. When `arena_sim` is absent, it qualifies cleanly offline (`verdict_class=null`, `heldout_matches_played=0`, zero fabricated matches).

## Phase 2 — Collect Frozen Qwen3.8-27B Logits for the Unchanged Human Panel (Exp9539–Exp9543)

`Exp9539` qualifies serial versus `chunk128` teacher-forced forwards for frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) on GPU0 and projects all three 300-answer shard budgets. `Exp9540`–`Exp9542` share one collector module with per-qid checkpoints across disjoint lexical ranges (`0:100`, `100:200`, `200:300`) and hashed sidecars. `Exp9543` admits exactly the original 900 answers and 300 qids, cold-recomputes designated raw-vector statistics, retains upper-tail token-surprise and GURI summaries, and emits separate static (`TRAIN150`) and online (`TRAIN100`) views plus token-entropy sequences.

## Phase 3 — Static Energy Decisions, Continuous Self-Learning, and Multi-Lens Audit (Exp9544–Exp9546)

`Exp9544` fulfills the `Energy-Based Calibrated-Decision Training Floor` by fitting the five fixed binary Gibbs energy arms (`Exp9126`) on `TRAIN150`, calibrating temperature on `CAL50`, and sealing all `TEST100` typed decisions before evaluator access. `Exp9545` executes the continuous self-learning (FR-11) six-arm delayed learner (`Exp9132`) with real E2E-020 hard-exit recovery plus non-interfering shadows, adding **MKAN hard-monotonicity B-splines (`2606.17886`)**, **CompCRC additive stage risk budgets (`2611.11114`)**, and **Randomized/Bootstrapped CRC (`2509.21404`)** alongside GLCP (`2607.23165`), CRC Feasibility (`2606.29054`), Corrupted-Feedback OCP (`2605.20515`), SCRC (`2512.12844`), CPC (`2603.02196`), $E^2$-LoRA (`2605.27482`), and prior KAN/conformal shadows. `Exp9546` audits every eligible static and learning branch against frozen primary/secondary bounds plus descriptive slices for **MKAN (`2606.17886`)**, **CompCRC (`2611.11114`)**, **Randomized CRC (`2509.21404`)**, **D-CEM premature-agreement control (OpenReview 2026)**, GLCP, Behavioral Calibration, CRC Feasibility, SCRC, Verify-When-Uncertain, and Corrupted-Feedback OCP, and logs deferred post-panel leads (`2605.28020` EBD, `2610.35328`, NeurIPS 2026 Verify-Agents, ICLR 2026 CoT Computational Graph, `2606.19404`, `2602.11364`).

## Phase 4 — Complete Service Costs, Hardware Operation Limits, and Reconciliation (Exp9547–Exp9548)

`Exp9547` times every eligible raw-text forward and durable continuous-learning service end-to-end across three fresh processes, pairs CompCRC (`2611.11114`) with Verify-When-Uncertain (`2502.15845`) for non-interfering two-stage escalation amortized cost, and maps measured component fractions to actual supported hardware operations (Amdahl ceilings, local KV260/PolarFire/GateMate limits, and external leads including **PT-SNN CSP `2607.08897`**, **CIM-EBM `2606.09117`**, **`VlaDexa/burn-efficient-kan`**, KARC `2606.19984`, KANELÉ `2512.12850`, `bhoov/barebones-hamux`, `therooler/dwave_vmc`, Extropic `Z1`/`Z1T`/`Torx`/`Thermalizers`, and Logical Intelligence `Kona 1.0`/`Aleph` with zero local speedup claims). `Exp9548` unconditionally reconciles all 14 V808 outcomes, recomputes stable historical G1–G4 via `scripts/publication_gate.py --json`, preserves V789–V807 history, offloads bulky historical retirement/outcome tables to hashed sidecars so primary JSON stays strictly below `10,485,760` bytes (preventing the `10,112,203`-byte V807 cliff), and freezes exact continuation boundaries.

## Inherited methods and acceptance thresholds

V808 preserves all immutable scientific methods, arms, cohorts, and acceptance thresholds from `Exp9126`, `Exp9132`, `Exp9211`, `Exp9225`, `Exp9244`, `Exp9258`, `Exp9270`, `Exp9272`, `Exp9286`, `Exp9300`, `Exp9314`, `Exp9325`, `Exp9496`, `Exp9510`, and `Exp9524` without weakening any bound:

- **Lossless corpus walk (`Exp9270`):** Preserve the qualified five-sentinel streaming reader.
- **Whole-answer forward statistics (`Exp9539`–`Exp9543`):** Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) via embedded `llama.cpp` tokenizer (no BOS, no chat template), literal `Question: ` / `Answer: ` prefix, right caps 256/768, `chunk128`, float64 `L_i`, `NLL_i`, `H_i`, `M_i=-L_i`, `D_i=-z_i[a_i]+L_(i+1)`.
- **Static binary Gibbs energy (`Exp9544`):** Five arms (`prevalence`, `probability_length`, `raw_energy`, `combined`, `combined_donor`), `TRAIN150` scaling, ridge `0.01`, L-BFGS-B zero start, `CAL50` temperature in `[0.5, 1, 2, 4]`, accept `<= 0.1`, reject `>= 0.9`, else escalate. `energy_increment_score=1` requires both combined Brier improvement lower bounds `> 0` (10000 paired `TEST100`-qid draws, seed `777121`, one-sided tail `0.05/2`) and no accepted-risk increase.
- **Continuous delayed self-learning (`Exp9545`):** `SHA256('v776-online'+qid)` split (`TRAIN100` init, ten 5-qid streams, `CAL50` guard, `TEST100` retention), fixed 57-column cubic B-spline basis, six primary arms, AdaGrad `lr=0.05`, L2 clip `1.0`, anchor `0.01`, `CAL50` promotion guard, atomic snapshots with genuine E2E-020 hard-exit recovery. `learning_signal_score=1` requires all five adaptive-spline future Brier lower bounds `> 0`, retained Brier upper `<= 0.005`, retained error upper `<= 0` (10000 paired stream draws, seed `778135`, tail `0.05/7`), and exact hard-exit recovery.
- **Descriptive and secondary audits (`Exp9546`):** Exact population Brier moments within `1e-12`, gauge shifts, secondary CES entropy reference, qualified `Exp9211`/`Exp9225`/`Exp9244` reducers, and all V805–V808 non-interfering diagnostic slices and deferred post-panel reference notes.

## Complete cost and hardware requirements

`Exp9547` uses the original first 20 `TEST` qids (60 siblings), three fresh processes, seed `776108`, probability parity `atol=1e-5 / rtol=1e-4`, and exact typed decisions. Separate cold load, warm uncached raw-text verification, cached-feature head costs, and durable online proposal/guard/fsync/recovery costs. Compute Amdahl ceilings `1/(1-f)` from measured nonoverlapping fractions only.

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 21 parallel coverage reporting shards + 8 serial no-trace Victris shards under the unchanged 500 MB memory watchdog, residual validation closure, 1,226+ node validation union, Victris v9 imperfect-recall regret matching (`<5 ms/tick`), small-head fitting, bootstrap, conformal/MKAN/audit bounds, and durable updates; stream large JSONs and write bulky tables to hashed sidecars (`<10 MB` primary cap). |
| Private disk | At least 2 GiB free for designated raw vectors, hashed sidecars, checkpoints, and logs; verify before model runs. |
| GPU0 RTX 3090 24 GB | Verify CUDA offload via `cached_current_model(gpu_index=0)` under the existing lease. Five model tasks run serially; leave GPU1 untouched. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`); pin GGUF, embedded tokenizer, and `llama.cpp` hashes; `generated_tokens=0`. |
| Victris `arena-sim` wheel | Optional local wheel (`sha256:5393811ad663f2b1c9fdf5dac9a83f317894fc04c39463bdda7551762c5a010c`); absent wheel qualifies `Exp9538` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`, zero fabricated matches). |
| KV260 | Preserve qualified Ising fabric at `k_max <= 5`; dense Qwen forwards and spline updates require distinct kernels. |
| PolarFire | Preserve qualified Linux CPU dispatch only; no fabric speedup claim. |
| GateMate | Preserve unchanged physical/JTAG `0xffffffff` blocker; no repeated identical probe. |
| Wishlist / leads | PT-SNN CSP (`2607.08897`), CIM-EBM (`2606.09117`), `VlaDexa/burn-efficient-kan`, KARC (`2606.19984`), KANELÉ (`2512.12850`), `bhoov/barebones-hamux`, `therooler/dwave_vmc`, Extropic `Z1`/`Z1T`/`Torx`/`Thermalizers`, Logical Intelligence `Kona 1.0`/`Aleph`, NPU, and larger FPGAs stay external leads until access and matching bottlenecks are measured. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at each phase boundary, before and after minute-scale calls, and inside long loops so every silence gap stays below 600 seconds. Files over 200 lines must be written in chunks of at most 200 lines with progress messages between calls. Each task stops measurement by 3300 seconds, reserving 1200 seconds for verification and 300 seconds for publication within the 4800-second hard cap.

`Exp9535`–`Exp9537` use Claude Opus (`max_turns=100`) for complete Victris serial no-trace extraction, V807 root isolation, `<10 MB` sidecar compaction, residual validation closure, and complete validation union coordination. Formulaic runtime, sharded forward collection, and admission (`Exp9539`–`Exp9543`) use Codex `gpt-6.1-sol`. Scientific analysis, Victris v9 imperfect-recall regret matching, continuous learning, complete cost, and reconciliation (`Exp9538`, `Exp9544`–`Exp9548`) use Claude Sonnet. All five GPU tasks declare `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) with `model_load_no_generation` (2-second floor, `generated_tokens=0`); all nine CPU tasks declare `no_model_load` and `MODEL_SPECS: []`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp9535`, `Exp9538`, and `Exp9548` have no structured upstream gate; `Exp9540`–`Exp9542` share independent gates.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp9535-contract | None; authenticate own inputs |
| exp9536-validation-closure | exp9535-contract.contract_ready_score; exp9535-contract.replay_authority_ready_score |
| exp9537-forward-qualification | exp9536-validation-closure.shard_remediation_ready_score |
| exp9538-victris-imperfect-recall-rm | None; authenticate own inputs |
| exp9539-logit-runtime | exp9537-forward-qualification.forward_validation_ready_score; exp9535-contract.static_methods_ready_score |
| exp9540-logits-a | exp9535-contract.source_ready_score; exp9539-logit-runtime.logit_runtime_ready_score; exp9539-logit-runtime.shard_feasible_score |
| exp9541-logits-b | exp9535-contract.source_ready_score; exp9539-logit-runtime.logit_runtime_ready_score; exp9539-logit-runtime.shard_feasible_score |
| exp9542-logits-c | exp9535-contract.source_ready_score; exp9539-logit-runtime.logit_runtime_ready_score; exp9539-logit-runtime.shard_feasible_score |
| exp9543-logit-admission | exp9540-logits-a.logits_a_ready_score; exp9541-logits-b.logits_b_ready_score; exp9542-logits-c.logits_c_ready_score |
| exp9544-static-energy | exp9543-logit-admission.admission_ready_score; exp9535-contract.static_methods_ready_score |
| exp9545-delayed-learning | exp9543-logit-admission.admission_ready_score; exp9535-contract.online_methods_ready_score |
| exp9546-decision-audit | exp9543-logit-admission.admission_ready_score |
| exp9547-complete-cost | exp9539-logit-runtime.logit_runtime_ready_score |
| exp9548-capstone | None; authenticate own inputs |

## Task contract

Exactly 14 tasks, Exp9535 through Exp9548, in this exact order. Each path is a distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp9535-contract | results/experiment_9535_v808_contract.json |
| 2 | 1 | exp9536-validation-closure | results/experiment_9536_v808_validation_closure.json |
| 3 | 1 | exp9537-forward-qualification | results/experiment_9537_v808_forward_qualification.json |
| 4 | 1 | exp9538-victris-imperfect-recall-rm | results/experiment_9538_v808_victris_imperfect_recall_rm.json |
| 5 | 2 | exp9539-logit-runtime | results/experiment_9539_v808_logit_runtime.json |
| 6 | 2 | exp9540-logits-a | results/experiment_9540_v808_logits_a.json |
| 7 | 2 | exp9541-logits-b | results/experiment_9541_v808_logits_b.json |
| 8 | 2 | exp9542-logits-c | results/experiment_9542_v808_logits_c.json |
| 9 | 2 | exp9543-logit-admission | results/experiment_9543_v808_logit_admission.json |
| 10 | 3 | exp9544-static-energy | results/experiment_9544_v808_static_energy.json |
| 11 | 3 | exp9545-delayed-learning | results/experiment_9545_v808_delayed_learning.json |
| 12 | 3 | exp9546-decision-audit | results/experiment_9546_v808_decision_audit.json |
| 13 | 4 | exp9547-complete-cost | results/experiment_9547_v808_complete_cost.json |
| 14 | 4 | exp9548-capstone | results/experiment_9548_v808_capstone.json |

## Planning verification

Verify exact object and table parity between the embedded YAML contract below and `research-roadmap-next.yaml`, prompt brace encoding, backward gate field existence, four-field `prior_failures` compliance, operation-accurate model metadata, and all roadmap linters (`exclusion_manifest_lint.py`, `harness_fit_lint.py`, `overdue_priority_lint.py`, `audit_roadmap_gates.py`). Planning does not activate the queue or execute any proposed experiment.

## Full machine-readable contract

```yaml
milestone: 2026.11.808
milestone_title: Complete Victris Serial No-Trace Extraction (29 Shards) & Compact Sidecar Guard, Four-Item Residual Validation
  Closure, Victris v9 Imperfect-Recall Regret Matching & CompCRC, and MKAN/CompCRC/Randomized-CRC Human Energy Decisions
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp9535-contract
  title: 'Exp9535: Extract all three legacy Victris test files into serial no-trace shards, isolate V807 roots, qualify twenty-nine
    consumer shards under 10 MB primary cap, and bind fourteen matching V808 tasks'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 75
  per_unit_rows: true
  milestone: 2026.11.808
  deliverable: results/experiment_9535_v808_contract.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9521-contract; V807 passed
    22/23 shards (proving 4/4 serial_no_trace Victris shards pass) and pinpointed the sole remaining failure in direct_consumers_v790
    (test_victris_ensemble_selfplay_9286.py:269 still bundled in parallel_coverage); Exp9535 extracts all 3 legacy Victris
    files (9258, 9272, 9286) into serial_no_trace (21 parallel reporting + 8 serial Victris = 29 shards), isolates V807 byte-for-byte,
    keeps primary JSON < 10 MB via hashed sidecars, and qualifies all 29 shards.'
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nIn V807 (2026.11.807), Exp9521 (results/experiment_9521_v807_contract.json,\
    \ sha256:d13cd7dc2c3c6c68c51319e29a27cb03f0452eacb761a7dbc5b2867845a44431, 9,312,344 bytes) PROVED that serial no-trace\
    \ Victris scheduling works 100 percent: 22 OF 23 consumer shards PASSED, including ALL FOUR isolated Victris shards (direct_consumers_v791_victris\
    \ in 31.9s, direct_consumers_v792_victris in 36.9s, direct_consumers_v805_victris in 43.6s, direct_consumers_v806_victris\
    \ in 56.2s), all 18 other reporting shards, 100.0 percent owned statement coverage (886/886 statements, zero exclusions),\
    \ and exact 14-task parity.\n\nExp9521 disqualified (contract_ready_score=0, replay_authority_ready_score=0) SOLELY on\
    \ ONE shard:\n- direct_consumers_v790 (tests/python/test_victris_ensemble_selfplay_9286.py:269, rc=1, 691.1s): assert\
    \ all(r[\"within_5ms_target\"] and r[\"within_1000ms_budget\"] for r in res_b[\"tick_latency_rows\"]) failed.\n\nDirect\
    \ root-cause trace in python/carnot/reporting/v807_contract.py:\n- THREE older Victris test files were STILL bundled inside\
    \ parallel_coverage shards wrapped in coverage run under ThreadPoolExecutor(max_workers=8):\n  1. tests/python/test_victris_energy_bot_9258.py\
    \ (inside direct_consumers_v788_contract_b)\n  2. tests/python/test_victris_epo_trainer_9272.py (inside direct_consumers_v789)\n\
    \  3. tests/python/test_victris_ensemble_selfplay_9286.py (inside direct_consumers_v790)\n- None of those Victris files\
    \ import any owned carnot.reporting file, so coverage run added zero owned coverage statements while injecting Python\
    \ trace overhead and 8-worker SMT/L3 contention into <5.0ms tick windows.\n- Also note two secondary mechanical hazards\
    \ spotted during V807 inspection:\n  (a) v807_contract.py line 257 used a hardcoded slice commands[:24]; V808 must slice\
    \ dynamically using shard_end = 1 + len(SHARDS).\n  (b) results/experiment_9521_v807_contract.json reached 9,312,344 bytes\
    \ (near MAX_PRIMARY_BYTES = 10,485,760) because previous_outcome_rows (2.35 MB), full-object expected/observed entries\
    \ inside gate_check_summary (2.33 MB), and source_references (1.55 MB) were embedded inline. V808 must offload bulky tables\
    \ to hashed compact sidecars referenced in compact_table_references while preserving all required summaries, hashes, and\
    \ verdict fields in the primary JSON strictly below 10 MB.\n\nIn V807, Exp9524 (results/experiment_9524_v807_victris_depth_limited_counter.json,\
    \ sha256:d7fd8c95520f86f55fd01d47b1a423f922beb5ee1c225f3ef4e12afaccdc975d) qualified v8_exp9524 cleanly offline (victris_v8_ready_score=1,\
    \ verdict_class=null), and Exp9534 (results/experiment_9534_v807_capstone.json, sha256:661fecbc14f388b24187aa4474b00b17d4f4c10d0b74c090ee88f8b1e1202d3a)\
    \ passed reconciliation_ready_score=1. V807 is preserved byte-for-byte in openspec/change-proposals/research-roadmap-v807-preserved-20261128.md\
    \ (sha256:42c54d7f274d3128a380635d3c44247628267845f33c6d7a89b3656b5bb605c9) and openspec/change-proposals/research-roadmap-v807-queue-preserved-20261128.yaml\
    \ (sha256:6dbce6f97477e7b66470aa8c753b690b39bc8e7727046d52a3c0c8205fc15b5d), alongside openspec/change-proposals/v807-contract-inputs.json\
    \ (sha256:c4680bac9e86cb61fd5321ff87ecb4b8e52fe72962a2ce539a24d3799a1ef923), openspec/change-proposals/v807-capstone-inputs.json\
    \ (sha256:cc24afeaf85509818d8303aa59873de9daa0edd12e547a4c88855327fde7cb8d), and results/operational_retro_2026_11_807.json\
    \ (sha256:fa421b7c8d1c82bf5b95d67621f12f4327d9157a75a2e2ef7940d4667c3bb5bb).\n\nEXISTING CODE TO READ FIRST:\n\n- python/carnot/reporting/v807_contract.py\
    \ (23-shard layout, verify_v788_contract_partition, VICTRIS_LATENCY_SHARDS, qualify)\n- python/carnot/reporting/v807_contract_evidence.py\
    \ (authority, input pinning, compact sidecars)\n- python/carnot/reporting/historical_contract_inputs.py (isolated roots\
    \ V780-V806, bounded LRU _YAML_CACHE, PRESERVED_LINEAGE)\n- openspec/change-proposals/v807-contract-inputs.json\n- openspec/change-proposals/research-roadmap-vNEXT.md\
    \ and research-roadmap.yaml (activated V808 queue)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9535:\
    \ Isolate V807 replay roots, extract ALL THREE remaining legacy Victris test files out of parallel_coverage into dedicated\
    \ serial_no_trace shards, add V807 consumer shards, keep primary JSON well under 10 MB via hashed compact sidecars, qualify\
    \ all 29 bounded consumer shards (v782-v807), and bind all 14 matching V808 tasks (exp9535-exp9548).\n\nDeliver results/experiment_9535_v808_contract.json\
    \ (strictly < 10 MB, target < 6 MB, bulky tables in hashed sidecars).\n\nImplement:\n- openspec/capabilities/research-reporting/spec.md\
    \ (REQ-REPORT-9535-V808, SCENARIO-REPORT-9535-V808)\n- openspec/change-proposals/v808-contract-inputs.json (frozen pins\
    \ for V808 design, active queue, research-complete.yaml, exclusion_manifest.yaml, and V807 preserved files)\n- python/carnot/reporting/historical_contract_inputs.py\
    \ (add generation 807 isolated pre-run root pin + V807 lineage preserving V780-V806 intact and keeping the proven _YAML_CACHE\
    \ bytes-only >=1MB LRU cap of 2 + deepcopy)\n- python/carnot/reporting/v808_contract_evidence.py\n- python/carnot/reporting/v808_contract.py\
    \ (29 consumer shards = 21 parallel_coverage reporting shards + 8 serial_no_trace Victris shards)\n- scripts/experiments/experiment_9535_v808_contract.py\n\
    - tests/python/test_v808_contract_9535.py (100 percent owned statement coverage, zero exclusions)\n\nCRITICAL ARCHITECTURAL\
    \ FIX IN python/carnot/reporting/v808_contract.py:\n\n1. Complete Victris extraction (ZERO Victris files in parallel_coverage):\n\
    \   - In SHARDS, remove tests/python/test_victris_energy_bot_9258.py from direct_consumers_v788_contract_b and move it\
    \ into direct_consumers_v788_victris.\n   - Remove tests/python/test_victris_epo_trainer_9272.py from direct_consumers_v789\
    \ and move it into direct_consumers_v789_victris.\n   - Remove tests/python/test_victris_ensemble_selfplay_9286.py from\
    \ direct_consumers_v790 and move it into direct_consumers_v790_victris.\n   - Add direct_consumers_v807_contract (tests/python/test_v807_contract_9521.py),\
    \ direct_consumers_v807_victris (tests/python/test_victris_depth_limited_counter_9524.py), and direct_consumers_v807_capstone\
    \ (tests/python/test_v807_capstone_9534.py).\n   - Define VICTRIS_LATENCY_SHARDS = frozenset((\"direct_consumers_v788_victris\"\
    , \"direct_consumers_v789_victris\", \"direct_consumers_v790_victris\", \"direct_consumers_v791_victris\", \"direct_consumers_v792_victris\"\
    , \"direct_consumers_v805_victris\", \"direct_consumers_v806_victris\", \"direct_consumers_v807_victris\")).\n   - Update\
    \ verify_v788_contract_partition() to verify exact disjoint cover across direct_consumers_v788_contract_a (11 nodes) +\
    \ direct_consumers_v788_contract_b (10 nodes) + direct_consumers_v788_victris (4 nodes) == all 25 nodes of test_v788_contract_9255.py\
    \ + test_victris_energy_bot_9258.py.\n   - In qualify(), replace the hardcoded commands[:24] slice with shard_end = 1\
    \ + len(SHARDS) so all 21 parallel reporting shards + owned_tests run inside ThreadPoolExecutor(max_workers=8) with coverage\
    \ run, then all 8 VICTRIS_LATENCY_SHARDS run SERIALLY (concurrency=1) after the pool drains WITHOUT coverage run tracing\
    \ (unset COVERAGE_FILE, COVERAGE_RCFILE, COVERAGE_PROCESS_START), then tail_commands run. Set deadline=1800 on direct_consumers_v807_contract\
    \ and direct_consumers_v807_capstone (matching v805/v806), and deadline=1200 on all 8 serial Victris shards.\n2. Primary\
    \ JSON compactness (< 10 MB hard guard):\n   - Offload bulky tables (previous_outcome_rows, bulky full-object gate payload\
    \ details, verbose source_references) into hashed sidecar JSON files under compact_table_references while retaining exact\
    \ counts, SHA-256 hashes, and compact per-check gate_check_summary rows in results/experiment_9535_v808_contract.json\
    \ so primary size stays strictly below MAX_PRIMARY_BYTES (10,485,760 bytes) with > 4 MB headroom.\n3. Permanent mechanical\
    \ regression controls in tests/python/test_v808_contract_9535.py:\n   - Assert NO test path containing \"victris\" (case-insensitive)\
    \ appears in ANY parallel_coverage shard.\n   - Assert ALL 8 VICTRIS_LATENCY_SHARDS run after the parallel pool drains\
    \ and without coverage run in argv.\n   - Assert exact 25-node disjoint cover in verify_v788_contract_partition().\n \
    \  - Assert 100 percent owned statement coverage with zero exclusions, primary JSON < 10 MB, and exact 14-task parity\
    \ (exp9535-exp9548) between research-roadmap-vNEXT.md and research-roadmap.yaml.\n   - Do NOT weaken ANY Victris <5.0ms\
    \ assertion, do NOT weaken the 500 MB memory watchdog, and do NOT drop any test node from the 29-shard union.\n\nMODEL_SPECS:\
    \ []. Requested inference_substrate_class: no_model_load. Do not load any LLM; current_llm_invocations=0, generated_tokens=0.\n\
    \nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after\
    \ every test run, shard execution, coverage combine, lint check, or subprocess that can take minutes, and inside loops\
    \ with 30-60s heartbeats so no silence gap ever exceeds 600 seconds.\n2. Write any new or edited file exceeding 200 lines\
    \ in multiple tool calls of at most 200 lines each, emitting a short progress message between file chunks.\n3. Update\
    \ openspec/capabilities/research-reporting/spec.md first with REQ-REPORT-9535-V808 and SCENARIO-REPORT-9535-V808 requirements\
    \ (spec-first workflow).\n4. Add generation 807 isolated pre-run root support and V807 preserved pins to python/carnot/reporting/historical_contract_inputs.py\
    \ without altering any V780-V806 pin or the bounded _YAML_CACHE repair.\n5. Create openspec/change-proposals/v808-contract-inputs.json,\
    \ python/carnot/reporting/v808_contract_evidence.py, python/carnot/reporting/v808_contract.py (29 shards = 21 parallel_coverage\
    \ + 8 serial_no_trace Victris shards, dynamic shard_end = 1 + len(SHARDS), compact sidecar offload), and scripts/experiments/experiment_9535_v808_contract.py.\n\
    6. Write tests/python/test_v808_contract_9535.py covering 100 percent owned statements, zero-Victris-in-parallel_coverage\
    \ invariant, serial no-trace scheduling controls, V807 root isolation, compactness guard, tamper controls, and private\
    \ CLI cold replay.\n7. Run scripts/experiments/experiment_9535_v808_contract.py --date {date} to execute all 29 consumer\
    \ shards (21 parallel reporting shards + 8 serial no-trace Victris shards), owned_tests, ruff check/format, strict mypy,\
    \ spec_coverage, and combined 100 percent owned coverage, writing results/experiment_9535_v808_contract.json (< 10 MB)\
    \ plus hashed sidecars.\n8. Verify cold replay (`--cold-replay`), scripts/adversarial_verify.py, and scripts/verdict_row_consistency_lint.py\
    \ --strict on results/experiment_9535_v808_contract.json, stopping measurement by 3300s to reserve 1200s for validation\
    \ and 300s for publication.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9535), milestone (2026.11.808), task_id (exp9535-contract),\
    \ run_date, duration_s, random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_deterministic_contract),\
    \ inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- honest_verdict: complete_positive_v808_contract\
    \ (iff all 29 consumer shards, owned checks, 100 percent owned coverage, exact 14-task parity, and <10 MB primary size\
    \ pass) or complete_disqualified_v808_contract.\n- verdict_class: positive | disqualified | blocked | null | partial (closed\
    \ enum; terminal matches verdict).\n- contract_ready_score: integer 0/1 (1 iff all 14 matching V808 tasks, exact parity,\
    \ and all 29 shards pass).\n- replay_authority_ready_score: integer 0/1 (1 iff all 21 parallel reporting shards + 8 serial\
    \ no-trace Victris shards, V780-V807 root isolation, 100 percent owned coverage, and cold replay pass).\n- source_ready_score:\
    \ integer 0/1 (1 iff authenticated Exp9097 human source hashes match frozen pins).\n- static_methods_ready_score: integer\
    \ 0/1 (1 iff frozen Exp9126 static energy methods authenticate).\n- online_methods_ready_score: integer 0/1 (1 iff frozen\
    \ Exp9132 online delayed-learning methods authenticate).\n- consumer_shard_rows (all 29 shards with shard_name, execution_lane\
    \ in [\"parallel_coverage\", \"serial_no_trace\"], passed, exit_code, duration_s), per_unit_rows / rows, owned_statement_coverage,\
    \ required_checks_passed, gate_check_summary, validation_receipts, full_task_digest, historical_input_roots, compact_table_references.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9535_v808_contract.py\
    \ --date {date}\n\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9536-validation-closure
  title: 'Exp9536: Close the four exact residual Exp9326 validation defects without weakening any assertion'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 75
  per_unit_rows: true
  milestone: 2026.11.808
  deliverable: results/experiment_9536_v808_validation_closure.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  gated_on:
  - upstream: exp9535-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  - upstream: exp9535-contract
    artifact_field: replay_authority_ready_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9522-validation-closure;
    V807 pre-gate blocked solely on Exp9521''s single-shard Victris bundling failure in direct_consumers_v790; Exp9535 extracts
    all 3 legacy Victris files into serial_no_trace to clear the gate before Exp9536 closes the four exact Exp9326 residuals.'
  prompt: 'CONTEXT:


    Work in {project_root} on {date}. In V793, Exp9325 (sha256:73d76058dd920005543c2fa396258a91aeb67733182d2c72aa81a7712a220de9)
    passed contract_ready_score=1 and replay_authority_ready_score=1 across all 16 consumer shards. Exp9326 (sha256:b890aeb3fdc3e575e054d01b9176a563a3681bd748826e363b7d68119cd2c4a6,
    104 KB, 2372.2s) then passed upstream_preconditions=True, five_defect_controls=True, 100.0 percent owned statement coverage,
    and 12 of the 13 original Exp9271 failing shards (e2e018_021 25/25, historical_module_0..4 36/36, shard_consumers_v789
    22/22, shard_original_reporting_and_v779 177/177, shard_v780_controls 84/84, shard_v781_v782_causal_and_lint 48/48, shard_original_adversarial_a
    245/245, shard_v781_v782_arc_and_regressions 225/225 = 862/862 nodes passing). Forensic inspection of Exp9326 sidecars
    reduced its disqualification to FOUR EXACT RESIDUAL DEFECTS: (A) exp9270_corpus_prefilter_parity passed 24/25 tests and
    errored at teardown of tests/python/test_v788_corpus_prefilter_9256.py::test_req_9256_gate_operands_and_historical_receipts
    with Memory leak: +519MB; (B) historical_successor_v790, historical_successor_v791, and historical_successor_v792 passed
    12/13/16 tests with zero failures before hitting KeyboardInterrupt at ~940s against deadline=1050 under parallel contention;
    (C) shard_consumers_v784 (23 passed, 1 failed) failed tests/python/test_v784_capstone_9221.py::test_private_real_cli only
    because test_suite_mutation_check saw in-flight edits to python/carnot/reporting/count_validator_8567.py during the run;
    and (D) owned_validation_and_coverage missed 21 lines in modified_statement_coverage (primary_publication.py:19, v789_forward_qualification.py:472,474,475,483,503,
    historical_contract_inputs.py:198,211,500,568-589,872) and invoked an unrequested 85,913-test full_python_suite with deadline=1200
    (rc=-9 at 4 percent). Exp9536 closes all four residuals cleanly without weakening any assertion or memory watchdog and
    verifies every shard passes before Exp9537 runs the complete validation union.


    EXISTING CODE TO READ FIRST:


    research-references.md (V808 planning scan); CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml;
    openspec/change-proposals/research-roadmap-vNEXT.md; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py;
    python/carnot/reporting/primary_publication.py; python/carnot/reporting/historical_contract_inputs.py; python/carnot/reporting/v788_corpus_prefilter.py;
    python/carnot/reporting/v789_forward_qualification.py; python/carnot/reporting/v793_validation_remediation.py; python/carnot/reporting/count_validator_8567.py;
    tests/python/test_v788_corpus_prefilter_9256.py; tests/python/test_v789_corpus_prefilter_9270.py; tests/python/test_v784_capstone_9221.py;
    tests/python/test_v790_contract_9283.py; tests/python/test_v791_contract_9297.py; tests/python/test_v792_contract_9311.py;
    tests/python/test_v793_contract_9325.py; tests/python/test_v793_validation_remediation_9326.py; results/experiment_9325_v793_contract.json;
    results/experiment_9326_v793_validation_remediation.json; results/experiment_9270_v789_corpus_prefilter.json; results/experiment_9271_v789_forward_qualification.json


    TASK:


    Exp9536: Close the four exact residual Exp9326 validation defects without weakening any assertion. Deliver results/experiment_9536_v808_validation_closure.json.
    Implement scripts/experiments/experiment_9536_v808_validation_closure.py, python/carnot/reporting/v808_validation_closure.py,
    and targeted module fixes. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. No current LLM load or
    generation; current_llm_invocations=0, generated_tokens=0.


    CONCRETE STEPS:


    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.


    2. PRECONDITIONS: authenticate Exp9535 (contract_ready_score==1 and replay_authority_ready_score==1), Exp9326 (sha256:b890aeb3fdc3e575e054d01b9176a563a3681bd748826e363b7d68119cd2c4a6),
    Exp9270 (sha256:2c13ec623618640f04468164f27cb315fca3aba06c8d2ad888919e19130e6831, corpus_scan_ready_score==1), and Exp9271
    (sha256:6f593b2e0306410b78d9c5bd8cbf83e2147ce2cde04f205f3b0c6843427302c1). Check CPU, memory, git history access, and
    private free disk. Missing external inputs write terminal blocked with gate_check_summary.


    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9508-V808 and SCENARIO-REPORT-9508-V808 in openspec/capabilities/research-reporting/spec.md,
    extend the spec first, then write failing reproduction controls for all four residual Exp9326 defect buckets before editing
    production code.


    4. Fix Residual Defect A (exp9270_corpus_prefilter_parity +519MB teardown memory leak): inspect python/carnot/reporting/v788_corpus_prefilter.py
    and tests/python/test_v788_corpus_prefilter_9256.py::test_req_9256_gate_operands_and_historical_receipts to identify why
    authenticate_only=True retains >500 MB across teardown (streaming large historical JSON reads, avoiding retained full-document
    copies, or clearing temporary caches without weakening the memory watchdog or any test assertion). Verify tests/python/test_v788_corpus_prefilter_9256.py
    and tests/python/test_v789_corpus_prefilter_9270.py pass 100 percent under the unchanged memory watchdog.


    5. Fix Residual Defect B (historical_successor_v790/v791/v792 KeyboardInterrupt at ~940s): in python/carnot/reporting/v808_validation_closure.py
    schedule heavy cold-replay successor shards (historical_successor_v790, historical_successor_v791, historical_successor_v792,
    historical_successor_v793) with explicit per-shard deadline=1800 and bounded concurrency max_workers=2 (instead of saturating
    CPU against a shared 1050s cap), and verify all four successor shards pass with zero failures, errors, missing, or censored
    nodes.


    6. Fix Residual Defect C (shard_consumers_v784 clean-checkout execution): complete all source and test edits before launching
    shard measurement so no repository file is modified while test_v784_capstone_9221.py::test_private_real_cli runs its test_suite_mutation_check,
    and verify all 24/24 nodes in shard_consumers_v784 pass cleanly.


    7. Fix Residual Defect D (modified_statement_coverage 100 percent + scoped validation receipts): add real unit controls
    covering all 21 previously-uncovered statements in primary_publication.py (line 19), v789_forward_qualification.py (lines
    472, 474, 475, 483, 503), and historical_contract_inputs.py (lines 198, 211, 500, 568, 572-576, 579-580, 585-586, 589,
    872) plus any newly modified statements so both owned_statement_coverage and modified_statement_coverage reach 100.0 percent
    with zero exclusions. Remove the unrequested 85,913-test full_python_suite subprocess from Exp9536 validation_receipts
    (full disjoint obligation execution belongs to Exp9537).


    8. Re-verify all 13 previously-failing Exp9271 shards, all 4 historical successor shards (v790-v793), and exp9270_corpus_prefilter_parity
    in fresh private subprocesses with distinct .coverage.<shard> files and 0 failures/errors/missing/censored nodes. Keep
    primary JSON strictly under 10 MB using hashed sidecars under results/raw/experiment_9536_v808_validation_closure/.


    9. Set shard_remediation_ready_score=1 only when all four residual defect controls, all 18 shards (13 Exp9271 + 4 historical
    successor + exp9270 parity), 100 percent owned and modified statement coverage with zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and outside-checkout private CLI E2E-018/021 checks pass.


    10. Stop measurement by 3300 seconds using one monotonic deadline; reserve 1200 seconds for verification and 300 for publication
    within 4800 seconds. Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py
    --strict with heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md
    and ops/changelog.md. Do not activate a queue, edit the exclusion manifest or publish externally.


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

    - shard_remediation_ready_score: integer 0/1; principle: All four residual Exp9326 defects, all 18 verification shards,
    and 100 percent owned and modified coverage must pass without weakening any assertion.

    - defect_remediation_rows: defect_id, target_shards, root_cause, fix_files, before_failures, after_failures, passed; principle:
    Every closed residual defect must map one-to-one to a verified root cause and passing re-check.

    - remediated_shard_rows: shard_name, module_count, completed, failed, missing, censored, duration_s, exit_code, passed;
    principle: Every verification shard must pass cleanly with zero censored nodes before Exp9537 runs the full union.


    V808 note: include tests/python/test_v805_contract_9493.py, tests/python/test_v805_capstone_9506.py, tests/python/test_v806_contract_9507.py,
    tests/python/test_v806_capstone_9520.py, tests/python/test_v807_contract_9521.py, and tests/python/test_v807_capstone_9534.py
    cleanly in the disjoint reporting shard inventory, and run all Victris test files (9258, 9272, 9286, 9300, 9314, 9496,
    9510, 9524) serially without coverage tracing with deadline=1800 and max_workers=2 on heavy cold-replay shards, emitting
    flushed progress lines before/after every shard and writing any file over 200 lines in <=200-line chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9536_v808_validation_closure.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9537-forward-qualification
  title: 'Exp9537: Execute the complete remediated V808 validation union once across disjoint shards'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 75
  per_unit_rows: true
  milestone: 2026.11.808
  deliverable: results/experiment_9537_v808_forward_qualification.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  gated_on:
  - upstream: exp9536-validation-closure
    artifact_field: shard_remediation_ready_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9523-forward-qualification;
    V807 cascade-blocked solely on Exp9521''s single-shard Victris bundling failure in direct_consumers_v790; Exp9535 clears
    all 29 shards and Exp9536 closes the four residuals first.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. In V793, Exp9325 (sha256:73d76058dd920005543c2fa396258a91aeb67733182d2c72aa81a7712a220de9)
    passed contract_ready_score=1 and replay_authority_ready_score=1 across 16/16 shards, Exp9326 (sha256:b890aeb3fdc3e575e054d01b9176a563a3681bd748826e363b7d68119cd2c4a6)
    passed 12/13 original Exp9271 shards, and Exp9327 (sha256:5d698d50669f23a66727f75501fc75cb451d1b1c3314d1b1977573327342c750)
    skipped at its gate. Exp9535 now isolates V793 across 17 bounded consumer shards, and Exp9536 has closed all four residual
    Exp9326 defects with 18/18 shards passing. Exp9537 executes the complete original 621 plus 53 V779 nodes and every affected
    V780-V807 obligation (including Exp9270 lossless corpus traversal, Exp9272/Exp9286/Exp9300/Exp9314 Victris modules, Exp9535
    contract, and Exp9536 remediation controls) once under the current revision in parallel disjoint whole-module shards before
    any frozen Qwen3.8-27B forward task runs.

    EXISTING CODE TO READ FIRST:

    research-references.md (V808 planning scan); CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml;
    openspec/change-proposals/research-roadmap-vNEXT.md; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py;
    python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/v789_forward_qualification.py;
    python/carnot/reporting/forward_qualification_9140.py; python/carnot/reporting/receipt_qualification_9125.py; tests/python/test_v789_forward_qualification_9271.py;
    results/experiment_9270_v789_corpus_prefilter.json; results/experiment_9271_v789_forward_qualification.json; results/experiment_9311_v792_contract.json;
    results/experiment_9314_v792_victris_td_calibration_replay.json; results/experiment_9325_v793_contract.json; results/experiment_9326_v793_validation_remediation.json

    TASK:

    Exp9537: Execute the complete remediated V808 validation union once across disjoint shards. Deliver results/experiment_9537_v808_forward_qualification.json.
    Implement scripts/experiments/experiment_9537_v808_forward_qualification.py reusing v789_forward_qualification.py seams.
    MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9536 shard_remediation_ready_score==1,
    Exp9535 contract_ready_score==1, Exp9270 corpus_scan_ready_score==1) before dependent work. Check imports, CPU/memory
    limits and private free disk. Distinguish missing_file, missing_field and observed zero. Missing external inputs produce
    terminal blocked evidence with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9509-V808 and SCENARIO-REPORT-9509-V808. Extend specs
    first, then write failing controls before code. Freeze units, exclusions, formulas and the complete obligation union before
    outcomes.

    4. Freeze the complete union of all 621 original nodes, 53 V779 additions, and all affected V780-V807 obligations (explicitly
    including test_causal_validation_9181.py, isolated V780-V793 contract/capstone suites, Exp9211, Exp9225, Exp9244, Exp9258,
    Exp9270, Exp9272, Exp9286, Exp9300, Exp9314, Exp9325, Exp9326, Exp9535, Exp9536, and Exp9537 controls, using per-shard
    deadline=1800 and bounded max_workers=2 for heavy cold-replay contract shards). Store large per-node lists in a hashed
    sidecar under results/raw/experiment_9537_v808_forward_qualification/ so primary JSON stays strictly under 10 MB. Past
    completions grant zero current execution credit; no retired task ID is a dependency.

    5. Execute the complete normal orchestration once under the current code revision across balanced parallel disjoint whole-module
    shards with distinct COVERAGE_FILE (.coverage.<shard>) paths, ensuring shard_v781_v782_arc_and_regressions includes python/carnot/agentic/arc_solver_kit.py
    in its coverage scope and e2e018_021 runs cleanly with zero missing nodes. Preserve whole-module fixture lifetimes and
    measured setup/call/teardown clocks. Count each obligation once in this invocation and consume same-invocation authenticated
    receipts in final verification rather than running the suite twice.

    6. Emit forward_validation_ready_score=1 only when the entire node and command union (0 failed, 0 missing, 0 duplicate,
    0 censored), exact code/config revision, 100 percent owned statement coverage with zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and outside-checkout private CLI E2E-018/021 checks pass within budget. Any missing, failed
    or censored obligation leaves forward_validation_ready_score=0.

    7. Stop measurement by 3300 seconds using one monotonic deadline for all descendants; reserve 1200 seconds for verification
    and 300 for publication within 4800 seconds. Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py
    --strict with heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md
    and ops/changelog.md. Preserve historical primaries, quarantines and exclusions. Do not activate a queue or publish externally.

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

    - forward_validation_ready_score: integer 0/1; principle: Only complete normal-path execution authorizes current model
    evidence.

    - node_completion_rows: per-shard summary rows plus hashed sidecar reference for all original and added node IDs, phase
    exits and actual durations; principle: No duplicated or absent node can satisfy the full union.

    - qualified_revision_reference: exact code and configuration plus full validation receipts; principle: Downstream work
    uses only the revision actually tested.


    V808 note: run every disjoint whole-module shard once with flushed progress lines before/after each shard and <=200-line
    chunked writes for any file over 200 lines.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9537_v808_forward_qualification.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9538-victris-imperfect-recall-rm
  title: 'Exp9538: Advance Victris to v9 with Imperfect-Recall Regret Matching (2602.15252), CompCRC Multi-Stage Cascade Risk
    Budgets (2611.11114), Randomized/Bootstrapped CRC (2509.21404), and 9-Generation Conformal Elo'
  phase: 1
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 50
  per_unit_rows: true
  milestone: 2026.11.808
  deliverable: results/experiment_9538_v808_victris_imperfect_recall_rm.json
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
  prompt: 'CONTEXT:


    Work in {project_root} on {date}. This task advances continuous self-learning (FR-11), the Victris Arena Self-Improvement
    Floor, and the Energy-Based Calibrated-Decision Training Floor independently of the human-panel contract chain.


    In V807, Exp9524 (results/experiment_9524_v807_victris_depth_limited_counter.json, sha256:d7fd8c95520f86f55fd01d47b1a423f922beb5ee1c225f3ef4e12afaccdc975d)
    qualified v8_exp9524 cleanly offline (victris_v8_ready_score=1, verdict_class=null, arena_sim_installed=false, heldout_matches_played=0,
    100 percent owned statement coverage, all ticks <5.0 ms GC-guarded). Exp9524 built python/carnot/victris/depth_limited_counter.py
    with Depth-Limited Matrix-Valued Counter-Strategies (arXiv:2501.10464), Gate-Localized Conformal Prediction (GLCP, arXiv:2607.23165),
    Corrupted-Feedback Conformal Filtering (arXiv:2605.20515), Vectorized Matrix CFR+ (arXiv:2605.14277), and 8-generation
    Conformal Elo continuity (v1_exp9258 through v8_exp9524).


    Three newly audited 2026 papers directly strengthen continuous tactical self-learning under bounded per-tick memory and
    multi-stage uncertainty:

    1. Tewolde, Zhang, Anagnostides, Sandholm & Conitzer (Feb 2026), Decision Making under Imperfect Recall: Algorithms and
    Benchmarks (arXiv:2602.15252): proves Regret Matching (RM) for constrained imperfect-recall decision problems outperforms
    first-order optimizers when an agent acts on bounded state summaries under partial observability. In Victris fog-of-war
    play under a strict <5.0 ms/tick CPU budget, the agent operates with bounded memory abstraction (imperfect recall); integrating
    Imperfect-Recall Regret Matching (IR-RM) with v8_exp9524 matrix-valued leaf evaluators prevents cyclic drift across aliased
    observation states.

    2. Sun, Wang, Liu, Huang, Pei & Long (Nov 2026), Compositional Conformal Risk Control for Multi-Stage LLM Cascades (CompCRC,
    arXiv:2611.11114): decomposes a system-level risk budget alpha into additive stage-wise risk allocations (alpha_belief
    + alpha_counter + alpha_exec <= alpha) under conditional exchangeability, preventing downstream execution overrides from
    silently blowing the end-to-end risk cap.

    3. Taming Variability: Randomized and Bootstrapped Conformal Risk Control (arXiv:2509.21404): reduces finite-sample threshold
    variance in conformal ship/abstain/escalate (deploy/fallback/defend) actuators via randomized tie-breaking and bootstrap
    quantile stabilization.


    EXISTING CODE TO READ FIRST:


    - python/carnot/victris/depth_limited_counter.py (qualified v8_exp9524 stack, GC-guarded tick measurement, 8-gen archive)

    - python/carnot/victris/consistent_exploitation.py (v7_exp9510 stack)

    - python/carnot/victris/cfr_opponent_search.py (v6_exp9496 stack)

    - tests/python/test_victris_depth_limited_counter_9524.py (v8 unit, GC-guard, both-branch, and private CLI controls)

    - openspec/capabilities/victris-arena/spec.md (if present; else openspec/capabilities/research-reporting/spec.md)


    TASK:


    Exp9538: Advance Victris continuous self-learning to v9_exp9538 in python/carnot/victris/imperfect_recall_rm.py by integrating:

    1. Imperfect-Recall Regret Matching (IR-RM, arXiv:2602.15252) over bounded-memory fog-of-war tactical abstractions (comparing
    IR-RM vs first-order projected gradient baseline on aliased imperfect-recall tactical regimes), paired with v8_exp9524
    Depth-Limited Matrix-Valued Counter-Strategies (2501.10464) and Vectorized Matrix CFR+ (2605.14277).

    2. Compositional Conformal Risk Control (CompCRC, arXiv:2611.11114) enforcing explicit additive stage-wise risk budgets
    across Stage 1 (fog-of-war belief tracker), Stage 2 (matrix counter-strategy selection), and Stage 3 (safety-certified
    action execution) so sum(stage_risks) <= alpha_total.

    3. Randomized and Bootstrapped Conformal Risk Control (arXiv:2509.21404) variance-reduced safety actuator alongside GLCP
    (2607.23165) and Corrupted-Feedback OCP (2605.20515), comparing threshold variance and empirical risk against unrandomized
    deterministic thresholds on synthetic non-stationary regimes.

    4. Full 9-generation Conformal Elo archive continuity (v1_exp9258 through v9_exp9538) with theta_sha256, median_tick_ms,
    max_tick_ms, and strict <5.0 ms/tick GC-guarded CPU timing (suspending cyclic GC only during timed tick windows and restoring
    prior gc.isenabled() state cleanly).

    5. Honest wheel-detection boundary: check for the authenticated local arena-sim wheel (sha256:5393811ad663f2b1c9fdf5dac9a83f317894fc04c39463bdda7551762c5a010c).
    If absent, run deterministic offline verification across synthetic regimes and emit arena_sim_installed=false, heldout_matches_played=0,
    scientific_effect_measured=false, victris_v9_ready_score=1, verdict_class="null", honest_verdict="complete_null_victris_v9_imperfect_recall_rm_qualified_no_arena_sim"
    (ZERO fabricated live matches). If installed, run live held-out tournament with one-shot evaluation guard.


    Implement:

    - Spec update (REQ-VICTRIS-9538-V9, SCENARIO-VICTRIS-9538-V9)

    - python/carnot/victris/imperfect_recall_rm.py

    - scripts/experiments/experiment_9538_v808_victris_imperfect_recall_rm.py

    - tests/python/test_victris_imperfect_recall_rm_9538.py (100 percent owned statement coverage, zero exclusions, both live-stub
    and offline branches, GC-state preservation, CompCRC budget-sum invariant, IR-RM vs PGD control, Randomized/Bootstrapped
    CRC variance control, and private CLI cold replay)


    Deliver results/experiment_9538_v808_victris_imperfect_recall_rm.json.


    MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load any LLM; current_llm_invocations=0, generated_tokens=0.


    CONCRETE STEPS:


    1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after every benchmark sweep,
    test run, coverage check, lint check, or subprocess, and inside loops so no silence gap ever exceeds 600 seconds.

    2. Write any new or edited file exceeding 200 lines in multiple tool calls of at most 200 lines each, emitting a short
    progress message between chunks.

    3. Update the Victris OpenSpec file first with REQ-VICTRIS-9538-V9 and SCENARIO-VICTRIS-9538-V9 (spec-first workflow).

    4. Implement python/carnot/victris/imperfect_recall_rm.py (reusing v8_exp9524 components cleanly; keeping per-tick latency
    strictly <5.0 ms with GC-pause bracketing) and scripts/experiments/experiment_9538_v808_victris_imperfect_recall_rm.py.

    5. Write tests/python/test_victris_imperfect_recall_rm_9538.py covering 100 percent of owned statements with zero exclusions,
    including stubbed live-sim branch, offline no-wheel branch, CompCRC additive risk budget check, IR-RM vs PGD comparison,
    Randomized/Bootstrapped CRC stability check, 9-generation archive continuity, and private CLI cold replay.

    6. Run scripts/experiments/experiment_9538_v808_victris_imperfect_recall_rm.py --date {date} to emit results/experiment_9538_v808_victris_imperfect_recall_rm.json,
    keeping measurement under 3300s.

    7. Run pytest with 100 percent coverage on owned files (serially without trace contamination inside timed ticks via unit
    tests), ruff check/format, strict mypy, spec_coverage, cold replay, scripts/adversarial_verify.py, and scripts/verdict_row_consistency_lint.py
    --strict.


    REQUIRED ARTIFACT FIELDS:

    - experiment_id (9538), milestone (2026.11.808), task_id (exp9538-victris-imperfect-recall-rm), run_date, duration_s,
    random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_deterministic_victris_v9), inference_substrate_class
    (no_model_load), generated_tokens (0), verifier_is_oracle (false).

    - honest_verdict: complete_null_victris_v9_imperfect_recall_rm_qualified_no_arena_sim (when arena_sim absent and all offline
    checks pass) or complete_positive_victris_v9_imperfect_recall_rm (iff authenticated arena_sim wheel runs real held-out
    matches meeting acceptance bounds) or complete_disqualified_v808_victris_imperfect_recall_rm.

    - verdict_class: null | positive | disqualified | blocked | partial (closed enum; use "null" when arena_sim is absent
    and offline qualification passes).

    - victris_v9_ready_score: integer 0/1 (1 iff all offline/live checks, <5.0 ms/tick target, CompCRC budget sum <= alpha,
    9-gen continuity, and 100 percent owned coverage pass).

    - arena_sim_installed (bool), heldout_matches_played (int, 0 if wheel absent), scientific_effect_measured (bool, false
    if wheel absent).

    - per_unit_rows / rows: per-regime comparison rows (regime_id, opponent_type, recall_aliasing_level, corruption_rate,
    ir_rm_ev, pgd_baseline_ev, ir_rm_gain, comp_crc_stage_risk_sum, comp_crc_budget_alpha, comp_crc_budget_met, rand_boot_crc_var,
    det_crc_var, glcp_coverage, max_tick_ms, within_5ms_target).

    - archive_versions: 9-generation continuity list (v1_exp9258 through v9_exp9538) with theta_sha256, median_tick_ms, max_tick_ms,
    and Conformal Elo intervals.

    - standalone_bundle_reference, owned_statement_coverage, required_checks_passed, gate_check_summary.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9538_v808_victris_imperfect_recall_rm.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
  operator_override: '2026-05-29 operator directive (standing): forward v9_exp9538 advance on top of qualified Exp9524 (victris_v8_ready_score=1,
    v8_exp9524, sha256:d7fd8c95520f86f55fd01d47b1a423f922beb5ee1c225f3ef4e12afaccdc975d); adds Imperfect-Recall Regret Matching
    (arXiv:2602.15252), Compositional Conformal Risk Control (CompCRC, arXiv:2611.11114), Randomized/Bootstrapped CRC (arXiv:2509.21404),
    and 9-generation Conformal Elo continuity under <5 ms/tick GC-guarded CPU timing.'
- id: exp9539-logit-runtime
  title: 'Exp9539: Qualify frozen Qwen3.8-27B forwards and all three shard budgets'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.808
  deliverable: results/experiment_9539_v808_logit_runtime.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9537-forward-qualification
    artifact_field: forward_validation_ready_score
    op: ==
    value: 1
  - upstream: exp9535-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9525-logit-runtime; V807
    cascade-blocked solely on Exp9521''s single-shard Victris bundling failure in direct_consumers_v790; Exp9535 extracts
    all three legacy Victris files into serial_no_trace to clear all 29 shards.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Exp9301 skipped in V791 and V792 did not reach Phase 2 due to planner truncation despite
    Exp9311 passing replay_authority_ready_score=1 (14/14 shards). After Exp9535-Exp9537 qualify matching 14-task parity,
    isolated V780-V807 roots, five remediated shard defects, and the complete validation union, Exp9539 qualifies frozen unsloth/Qwen3.8-27B-GGUF
    teacher-forced forwards on GPU0 and projects all three 100-qid shard budgets. The original human panel remains exposed
    development; no independent generalization is claimed.

    EXISTING CODE TO READ FIRST:

    research-references.md (V808 planning scan); CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml;
    openspec/change-proposals/research-roadmap-vNEXT.md; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py;
    python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/embedding_runtime_9098.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; results/experiment_9098_v776_embedding_runtime.json;
    results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9539: Qualify frozen Qwen forwards and all three shard budgets. Deliver results/experiment_9539_v808_logit_runtime.json.
    Implement scripts/experiments/experiment_9539_v808_logit_runtime.py using existing library seams. MODEL_SPECS: [{{"hf_id":
    "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested inference_substrate_class: model_load_no_generation.
    Use frozen Qwen teacher-forced forwards only; generated_tokens=0. model_load_no_generation has a 2-second floor; do not
    add token generation or duration padding.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9537 forward_validation_ready_score==1
    and Exp9535 static_methods_ready_score==1). Check imports, CPU/memory limits and private free disk (>=2 GiB). Resolve
    cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M; verify GGUF embedded tokenizer via llama.cpp (never
    AutoTokenizer), GPU0 lease, free VRAM and llama_supports_gpu_offload()==True. Pin GGUF and llama.cpp build hashes. Leave
    GPU1 untouched. Any missing resource writes terminal blocked_no_run with gate_check_summary; no download or small-model
    fallback.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9511-V808 and SCENARIO-REPORT-9511-V808, extend specs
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


    V808 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9539_v808_logit_runtime.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9540-logits-a
  title: 'Exp9540: Collect complete frozen Qwen3.8-27B logit shard A (qids 0:100)'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.808
  deliverable: results/experiment_9540_v808_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9535-contract
    artifact_field: source_ready_score
    op: ==
    value: 1
  - upstream: exp9539-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9539-logit-runtime
    artifact_field: shard_feasible_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9526-logits-a; V807 cascade-blocked
    solely on Exp9521''s single-shard Victris bundling failure in direct_consumers_v790; Exp9535 extracts all three legacy
    Victris files into serial_no_trace to clear all 29 shards.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Shard A skipped in V789 after Exp9271 failed on five mechanical shard defects. After
    Exp9535-Exp9539 pass contract parity, five-defect shard remediation, full validation, and runtime qualification, Exp9540
    collects frozen unsloth/Qwen3.8-27B-GGUF teacher-forced logits for lexical qid indices 0:100 (100 qids, 300 answers).
    The human panel remains exposed development; no independent generalization is claimed.

    EXISTING CODE TO READ FIRST:

    research-references.md (V808 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; python/carnot/reporting/embedding_runtime_9098.py;
    results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9540: Collect complete frozen Qwen logit shard A. Deliver results/experiment_9540_v808_logits_a.json. Implement scripts/experiments/experiment_9540_v808_logits_a.py
    using existing library seams. MODEL_SPECS: [{{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested
    inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9535 source_ready_score==1, Exp9539 logit_runtime_ready_score==1
    and shard_feasible_score==1). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0
    lease, free VRAM, embedded tokenizer and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing resources
    write terminal blocked_no_run with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9512-V808 and SCENARIO-REPORT-9512-V808, extend specs
    first, and write failing controls before code.

    4. Authenticate shard A from Exp9535: lexical qid indices 0:100, 100 qids and all three siblings (300 answers). Preserve
    original TRAIN/CAL/TEST roles and source identities. Pass question and answer text only; forbid labels, references, generator
    tags and annotation metadata as model features.

    5. Run the frozen Exp9126 forward/statistic protocol: question cap 256, answer cap 768, literal Question/Answer prefix
    bytes, no BOS or chat template, chunk128 streaming, and float64 sufficient statistics (L_i, NLL_i, H_i, M_i, D_i). Retain
    designated raw full-vocabulary vectors for the global first 20 lexical qids, all siblings, first 8 answer positions. Keep
    per-token IDs, offsets, selected logits, logsumexp, entropy and hashes in hashed sidecars under results/raw/experiment_9540_v808_logits_a/.

    6. Checkpoint after each qid and print progress inside every answer/chunk loop. Resume only matching hashes and unfinished
    units. Keep failed and empty answers in their intended slots with reasons; never replace or skip difficult answers. Preserve
    cross-chunk adjacent pairs and reset context between answers.

    7. Independently verify shard completeness and recompute sampled statistics. Require all 300 intended records, valid nonempty
    forwards, exact model custody and all required fields for logits_a_ready_score=1. Share one collector module across Exp9540,
    Exp9541 and Exp9542.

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


    V808 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9540_v808_logits_a.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9541-logits-b
  title: 'Exp9541: Collect complete frozen Qwen3.8-27B logit shard B (qids 100:200)'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.808
  deliverable: results/experiment_9541_v808_logits_b.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9535-contract
    artifact_field: source_ready_score
    op: ==
    value: 1
  - upstream: exp9539-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9539-logit-runtime
    artifact_field: shard_feasible_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9527-logits-b; V807 cascade-blocked
    solely on Exp9521''s single-shard Victris bundling failure in direct_consumers_v790; Exp9535 extracts all three legacy
    Victris files into serial_no_trace to clear all 29 shards.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Shard B skipped in V789 after Exp9271 failed on five mechanical shard defects. After
    Exp9535-Exp9539 pass contract parity, five-defect shard remediation, full validation, and runtime qualification, Exp9541
    collects frozen unsloth/Qwen3.8-27B-GGUF teacher-forced logits for lexical qid indices 100:200 (100 qids, 300 answers).
    The human panel remains exposed development; no independent generalization is claimed.

    EXISTING CODE TO READ FIRST:

    research-references.md (V808 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; python/carnot/reporting/embedding_runtime_9098.py;
    results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9541: Collect complete frozen Qwen logit shard B. Deliver results/experiment_9541_v808_logits_b.json. Implement scripts/experiments/experiment_9541_v808_logits_b.py
    using existing library seams. MODEL_SPECS: [{{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested
    inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9535 source_ready_score==1, Exp9539 logit_runtime_ready_score==1
    and shard_feasible_score==1). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0
    lease, free VRAM, embedded tokenizer and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing resources
    write terminal blocked_no_run with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9513-V808 and SCENARIO-REPORT-9513-V808, extend specs
    first, and write failing controls before code.

    4. Authenticate shard B from Exp9535: lexical qid indices 100:200, 100 qids and all three siblings (300 answers). Preserve
    original TRAIN/CAL/TEST roles and source identities. Pass question and answer text only; forbid labels, references, generator
    tags and annotation metadata as model features.

    5. Run the frozen Exp9126 forward/statistic protocol: question cap 256, answer cap 768, literal Question/Answer prefix
    bytes, no BOS or chat template, chunk128 streaming, and float64 sufficient statistics (L_i, NLL_i, H_i, M_i, D_i). Keep
    per-token IDs, offsets, selected logits, logsumexp, entropy and hashes in hashed sidecars under results/raw/experiment_9541_v808_logits_b/.

    6. Checkpoint after each qid and print progress inside every answer/chunk loop. Resume only matching hashes and unfinished
    units. Keep failed and empty answers in their intended slots with reasons; never replace or skip difficult answers. Preserve
    cross-chunk adjacent pairs and reset context between answers.

    7. Independently verify shard completeness and recompute sampled statistics. Require all 300 intended records, valid nonempty
    forwards, exact model custody and all required fields for logits_b_ready_score=1. Reuse the shared collector module from
    Exp9540.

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


    V808 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9541_v808_logits_b.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9542-logits-c
  title: 'Exp9542: Collect complete frozen Qwen3.8-27B logit shard C (qids 200:300)'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.808
  deliverable: results/experiment_9542_v808_logits_c.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9535-contract
    artifact_field: source_ready_score
    op: ==
    value: 1
  - upstream: exp9539-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9539-logit-runtime
    artifact_field: shard_feasible_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9528-logits-c; V807 cascade-blocked
    solely on Exp9521''s single-shard Victris bundling failure in direct_consumers_v790; Exp9535 extracts all three legacy
    Victris files into serial_no_trace to clear all 29 shards.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Shard C skipped in V789 after Exp9271 failed on five mechanical shard defects. After
    Exp9535-Exp9539 pass contract parity, five-defect shard remediation, full validation, and runtime qualification, Exp9542
    collects frozen unsloth/Qwen3.8-27B-GGUF teacher-forced logits for lexical qid indices 200:300 (100 qids, 300 answers).
    The human panel remains exposed development; no independent generalization is claimed.

    EXISTING CODE TO READ FIRST:

    research-references.md (V808 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; python/carnot/reporting/embedding_runtime_9098.py;
    results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9542: Collect complete frozen Qwen logit shard C. Deliver results/experiment_9542_v808_logits_c.json. Implement scripts/experiments/experiment_9542_v808_logits_c.py
    using existing library seams. MODEL_SPECS: [{{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested
    inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9535 source_ready_score==1, Exp9539 logit_runtime_ready_score==1
    and shard_feasible_score==1). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0
    lease, free VRAM, embedded tokenizer and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing resources
    write terminal blocked_no_run with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9514-V808 and SCENARIO-REPORT-9514-V808, extend specs
    first, and write failing controls before code.

    4. Authenticate shard C from Exp9535: lexical qid indices 200:300, 100 qids and all three siblings (300 answers). Preserve
    original TRAIN/CAL/TEST roles and source identities. Pass question and answer text only; forbid labels, references, generator
    tags and annotation metadata as model features.

    5. Run the frozen Exp9126 forward/statistic protocol: question cap 256, answer cap 768, literal Question/Answer prefix
    bytes, no BOS or chat template, chunk128 streaming, and float64 sufficient statistics (L_i, NLL_i, H_i, M_i, D_i). Keep
    per-token IDs, offsets, selected logits, logsumexp, entropy and hashes in hashed sidecars under results/raw/experiment_9542_v808_logits_c/.

    6. Checkpoint after each qid and print progress inside every answer/chunk loop. Resume only matching hashes and unfinished
    units. Keep failed and empty answers in their intended slots with reasons; never replace or skip difficult answers. Preserve
    cross-chunk adjacent pairs and reset context between answers.

    7. Independently verify shard completeness and recompute sampled statistics. Require all 300 intended records, valid nonempty
    forwards, exact model custody and all required fields for logits_c_ready_score=1. Reuse the shared collector module from
    Exp9540.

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


    V808 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9542_v808_logits_c.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9543-logit-admission
  title: 'Exp9543: Admit the exact 900-answer full cohort and retain separate static/online fit views'
  phase: 2
  track: research
  priority: high
  requires_gpu: false
  max_turns: 30
  estimated_wall_time_min: 45
  per_unit_rows: true
  milestone: 2026.11.808
  deliverable: results/experiment_9543_v808_logit_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9540-logits-a
    artifact_field: logits_a_ready_score
    op: ==
    value: 1
  - upstream: exp9541-logits-b
    artifact_field: logits_b_ready_score
    op: ==
    value: 1
  - upstream: exp9542-logits-c
    artifact_field: logits_c_ready_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9529-logit-admission;
    V807 cascade-blocked solely on Exp9521''s single-shard Victris bundling failure in direct_consumers_v790; Exp9535 extracts
    all three legacy Victris files into serial_no_trace to clear all 29 shards.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Logit admission skipped in V789 after Exp9271 failed on five mechanical shard defects.
    After Exp9540-Exp9542 collect all three 100-qid shards, Exp9543 joins the exact 900-answer / 300-qid human cohort, verifies
    raw-vector recomputation, and emits separate static and online feature views without model calls.

    EXISTING CODE TO READ FIRST:

    research-references.md (V808 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/online_methods_9132.py; results/experiment_9126_v778_logit_methods.json;
    results/experiment_9132_v778_online_methods.json

    TASK:

    Exp9543: Admit the exact full cohort and retain separate fit views. Deliver results/experiment_9543_v808_logit_admission.json.
    Implement scripts/experiments/experiment_9543_v808_logit_admission.py using existing library seams. MODEL_SPECS: []. Requested
    inference_substrate_class: no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9540 logits_a_ready_score==1, Exp9541
    logits_b_ready_score==1, Exp9542 logits_c_ready_score==1). Distinguish missing_file, missing_field and observed zero.
    Missing external inputs produce terminal blocked evidence with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9515-V808 and SCENARIO-REPORT-9515-V808, extend specs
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


    V808 addition (non-interfering metadata): retain per-answer upper-tail token-surprise summaries from the teacher-forced
    NLL_i sequences alongside CES token-entropy sequences and GURI top-candidate token-identity summaries so Exp9545 and Exp9546
    can audit Tail-CRC (arXiv:2611.31065) without modifying frozen Exp9126 or Exp9132 primary features.


    V808 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9543_v808_logit_admission.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9544-static-energy
  title: 'Exp9544: Train the five fixed calibrated binary-energy human decision arms'
  phase: 3
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 60
  per_unit_rows: true
  milestone: 2026.11.808
  deliverable: results/experiment_9544_v808_static_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9543-logit-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9535-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9530-static-energy; V807
    cascade-blocked solely on Exp9521''s single-shard Victris bundling failure in direct_consumers_v790; Exp9535 extracts
    all three legacy Victris files into serial_no_trace to clear all 29 shards.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Static calibrated-decision energy training (CLAUDE.md Energy-Based Calibrated-Decision
    Training Floor) skipped in V789 after Exp9271 failed on five mechanical shard defects. Once Exp9543 admits the exact 900-answer
    feature views, Exp9544 fits the five frozen binary Gibbs energy arms from Exp9126 on TRAIN150, calibrates temperature
    on CAL50, and seals all TEST100 typed decisions (accept/reject/escalate) before evaluator access.

    EXISTING CODE TO READ FIRST:

    research-references.md (V808 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9544: Train the five fixed human energy decision arms. Deliver results/experiment_9544_v808_static_energy.json. Implement
    scripts/experiments/experiment_9544_v808_static_energy.py using existing library seams. MODEL_SPECS: []. Requested inference_substrate_class:
    no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9543 admission_ready_score==1 and Exp9535
    static_methods_ready_score==1). Distinguish missing_file, missing_field and observed zero. Missing external inputs produce
    terminal blocked evidence with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9516-V808 and SCENARIO-REPORT-9516-V808, extend specs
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
    convergence and provenance only; retain fitted parameters and transforms for Exp9547 service replay.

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


    V808 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9544_v808_static_energy.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9545-delayed-learning
  title: 'Exp9545: Measure continuous small-energy learning with E2E-020 recovery, MKAN (2606.17886), CompCRC (2611.11114),
    Randomized/Bootstrapped CRC (2509.21404), GLCP (2607.23165), CRC Feasibility (2606.29054), Corrupted-Feedback OCP, SCRC,
    CPC, E2-LoRA, and KAN/conformal shadows'
  phase: 3
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 70
  per_unit_rows: true
  milestone: 2026.11.808
  deliverable: results/experiment_9545_v808_delayed_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9543-logit-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9535-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9531-delayed-learning;
    V807 cascade-blocked solely on Exp9521''s single-shard Victris bundling failure in direct_consumers_v790; Exp9535 extracts
    all three legacy Victris files into serial_no_trace to clear all 29 shards.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Continuous self-learning (FR-11) skipped in V789 after Exp9271 failed on five mechanical
    shard defects. Both Exp9225 (sha256:73125a9151fc8be16793ccd1daf3e2b369c5ac0929eac5a088cea7863ed8a4af) and Exp9244 (sha256:36890bc36e8a84c4d91b8d8bff2d60698de061938f591dafbf7845c38fe2e693)
    are qualified. Once Exp9543 admits the exact 900-answer online feature view, Exp9545 executes the unchanged six frozen
    delayed-learning arms from Exp9132 with genuine E2E-020 hard-exit recovery, plus non-interfering Exp9225 selective-deferral,
    Exp9244 CA-OCRC capacity-constrained, arXiv:2610.10829 partial-verification label-cost, and arXiv:2611.23427 stability-versus-plasticity
    shadow streams.

    EXISTING CODE TO READ FIRST:

    research-references.md (V808 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/online_methods_9132.py; python/carnot/reporting/online_methods_runner_9132.py; python/carnot/memory/human_online_9099.py;
    python/carnot/reporting/conformal_risk_9244.py; tests/python/test_hard_exit_learning_qualification_8206.py; results/experiment_9132_v778_online_methods.json;
    results/experiment_9225_v785_selective_deferral_protocol.json; results/experiment_9244_v787_conformal_risk_protocol.json

    TASK:

    Exp9545: Measure continuous small-energy learning with recovery, selective-deferral, CA-OCRC, partial-verification and
    stability-plasticity shadows. Deliver results/experiment_9545_v808_delayed_learning.json. Implement scripts/experiments/experiment_9545_v808_delayed_learning.py
    using existing library seams. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load an LLM;
    current_llm_invocations=0, generated_tokens=0.


    V808 NON-INTERFERING SHADOW ADDITIONS (never alter frozen Exp9132 primary six-arm updates or CAL50 guard): (1) Gate-Localized
    Conformal Prediction (GLCP, arXiv:2607.23165) shadow weighting calibration residuals by domain/regime-gate similarity
    and recency across the ten 5-qid delayed streams; (2) CRC Feasibility Frontier (arXiv:2606.29054) shadow logging exact
    minimum-abstention floor when base risk exceeds target alpha alongside Corrupted-Feedback OCP (2605.20515) and Selective-CRC
    (2512.12844).


    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9543 admission_ready_score==1 and Exp9535
    online_methods_ready_score==1). Independently authenticate Exp9225 (sha256:73125a9151fc8be16793ccd1daf3e2b369c5ac0929eac5a088cea7863ed8a4af)
    and Exp9244 (sha256:36890bc36e8a84c4d91b8d8bff2d60698de061938f591dafbf7845c38fe2e693) for shadow streams; missing shadow
    authority blocks only its own shadow branch, not the primary six arms.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9517-V808 and SCENARIO-REPORT-9517-V808, extend specs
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
    Exp9546.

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

    Also record two strictly non-interfering V808 shadow telemetry streams alongside the existing Exp9225/Exp9244/SCoRE/p-to-e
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


    Also record three strictly non-interfering V808 shadow diagnostics without altering frozen 57-column cubic B-spline knots
    or Exp9132 primary arms: (i) pin Conformalized-KANs to exact arXiv:2504.15240 coverage intervals over the frozen spline
    head, (j) log a descriptive arXiv:2610.00985 spline-activation evolution spectrum across the ten 5-qid delayed streams,
    and (k) compute a non-interfering MACI multiplicative group-conditional conformal shadow (arXiv:2602.01285, ICLR 2026).


    Also record two strictly non-interfering V808 shadow diagnostics without altering frozen 57-column cubic B-spline knots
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


    ___PROT_V808_ADD___strictly non-interfering shadows; frozen Exp9132 six primary arms and CAL50 promotion guard stay unchanged):
    add (r) a Tail-CRC (arXiv:2611.31065, Nov 2026) single-pass upper-tail token-surprise conformal risk shadow across the
    ten 5-qid delayed streams, and (s) a KAN minimax Sobolev convergence-rate (arXiv:2509.19830, ICLR 2026) and nonlinear
    risk operating-regime (OpenReview 2026) smoothness-vs-threshold diagnostic on the frozen 57-column cubic B-spline head
    without altering knots or update rules.


    V808 additions (strictly non-interfering shadows; frozen Exp9132 six primary arms and CAL50 promotion guard stay unchanged):
    add (t) a Conformal Policy Control (CPC, arXiv:2603.02196, ICML 2026 Spotlight) reference-policy likelihood-ratio guard
    shadow calibrated on CAL50 over the ten 5-qid delayed streams, and (u) an Energy-Structured Low-Rank Adaptation (E2-LoRA,
    arXiv:2605.27482, ICML 2026) principal-energy subspace concentration and drift diagnostic over the 57-column cubic B-spline
    updates without altering frozen knots or update rules.


    V808 additions (strictly non-interfering shadows; frozen Exp9132 six primary arms and CAL50 promotion guard stay unchanged):
    add (v) an Online Conformal Prediction with Corrupted Feedback (arXiv:2605.20515, Wang, Zecchin & Simeone 2026) residual-filter
    + active-compensation shadow across the ten 5-qid delayed streams under injected label-delay/noise masks, and (w) a Selective
    Conformal Risk Control (SCRC, arXiv:2512.12844, Xu et al. v2 2026) accepted-subset risk-control shadow paired with the
    qualified Exp9225 selective-deferral masks. Emit flushed progress lines before/after every arm and write any file >200
    lines in <=200-line chunks.


    V808 additions (strictly non-interfering diagnostic shadows; NEVER alter frozen Exp9132 primary arms, CAL50 promotion
    guard, or the seven primary acceptance bounds): add (x) a Monotonic Kolmogorov-Arnold Network (MKAN, arXiv:2606.17886,
    Krasnov et al. Jun 2026) exponential B-spline coefficient monotonicity shadow on the frozen 57-column basis comparing
    monotone-constrained vs unconstrained delayed updates, (y) a Compositional Conformal Risk Control (CompCRC, arXiv:2611.11114,
    Sun et al. Nov 2026) additive two-stage cascade risk-budget shadow (screening + delayed spline head), and (z) a Randomized
    and Bootstrapped Conformal Risk Control (arXiv:2509.21404) finite-sample threshold variance shadow alongside GLCP (2607.23165)
    and CRC Feasibility (2606.29054).


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9545_v808_delayed_learning.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9546-decision-audit
  title: 'Exp9546: Audit primary gains, MKAN (2606.17886), CompCRC (2611.11114), Randomized CRC (2509.21404), D-CEM premature-agreement,
    GLCP, Behavioral Calibration, CRC Feasibility, SCRC, Verify-When-Uncertain slices, and post-panel EBD/EBM leads'
  phase: 3
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.808
  deliverable: results/experiment_9546_v808_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9543-logit-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9532-decision-audit;
    V807 cascade-blocked solely on Exp9521''s single-shard Victris bundling failure in direct_consumers_v790; Exp9535 extracts
    all three legacy Victris files into serial_no_trace to clear all 29 shards.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. The decision audit skipped in V789 after Exp9271 failed on five mechanical shard defects.
    Once Exp9543 admits the exact 900-answer feature views, Exp9546 independently audits Exp9544 static predictions, Exp9545
    primary and shadow online predictions, exact Brier moments, secondary CES ranking, qualified Exp9211 target-identifiability
    and label-ambiguity envelopes, qualified Exp9225 selective-deferral IPW risk and B-spline support-density calibration
    slices, qualified Exp9244 cluster-valid conformal accepted-risk bounds, CA-OCRC IPW risk, and Mycelium provenance slices,
    plus descriptive partial-verification label savings (arXiv:2610.10829), behavioral-calibration abstention-risk curves
    (ICLR 2026 / arXiv:2604.23987), stability-versus-plasticity update slices (arXiv:2611.23427), and rare-error logarithmic
    information-cost floors (arXiv:2611.20248).

    EXISTING CODE TO READ FIRST:

    research-references.md (V808 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/online_methods_9132.py; python/carnot/reporting/human_contrast_9141.py;
    python/carnot/reporting/conformal_risk_9244.py; python/carnot/verify/restricted_decision_audit_8210.py; results/experiment_9211_v784_label_ambiguity.json;
    results/experiment_9225_v785_selective_deferral_protocol.json; results/experiment_9244_v787_conformal_risk_protocol.json

    TASK:

    Exp9546: Audit primary gains, entropy, ambiguity, deferral, spline support, conformal risk, CA-OCRC, partial verification
    and rare-error bounds. Deliver results/experiment_9546_v808_decision_audit.json. Implement scripts/experiments/experiment_9546_v808_decision_audit.py
    using existing library seams. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load an LLM;
    current_llm_invocations=0, generated_tokens=0.


    V808 NON-INTERFERING DIAGNOSTIC SLICES AND POST-PANEL LEADS (never alter primary two-bound or seven-bound gates): (1)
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

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9543 admission_ready_score==1). Check
    Exp9544 static_predictions_ready_score and Exp9545 online_predictions_ready_score independently; audit either complete
    branch even if the other is absent or blocked. Independently authenticate Exp9211, Exp9225 and Exp9244 authorities; missing
    secondary authority blocks only its own secondary branch.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9518-V808 and SCENARIO-REPORT-9518-V808, extend specs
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

    Include descriptive V808 audit slices (strictly non-gating; never modifying frozen Exp9126/Exp9132 primary bounds) for:
    KAN-CL per-knot stability-plasticity (arXiv:2605.12306), CSA Ville e-process anytime-valid risk (arXiv:2605.20270), configuration-shift
    coverage sensitivity (arXiv:2608.01460), Density Ridge calibration-scarcity sensitivity beside CAL50 (arXiv:2606.10198),
    CAP per-instance conformal abstention utility curve across accept/reject/escalate thresholds (arXiv:2502.06884), dense-versus-sparse
    spline knot calibration audit (arXiv:2503.01195, arXiv:2511.08570), and documented post-panel Energy-Based Reasoners (arXiv:2611.08977)
    and thermodynamic free-energy / spectral-form-factor (arXiv:2606.19404) reference notes, plus descriptive V808 slices
    for KAC RBF-vs-B-spline continual head stability (arXiv:2503.21076) and limited-feedback online conformal selection (arXiv:2605.14953,
    arXiv:2608.07139), and documented post-panel reference notes for Distributional EBM structured verification (arXiv:2605.18871),
    Energy-guided Recursive Models (arXiv:2607.10128), CRV computational-graph CoT verification (arXiv:2510.09312), hidden-state
    self-verification probes (arXiv:2504.05419), Specification-Guided Generation (arXiv:2610.41511), MathConstraint (arXiv:2605.08498),
    plus descriptive V808 slices for interleaved tau-delayed ACI and Delay-to-Memory Ratio r = tau / L (arXiv:2609.07251)
    and Conformalized-KAN / SVGP-KAN uncertainty intervals, and documented post-panel reference notes for Diffusion-LM Finite-Automata
    Constrained Decoding (arXiv:2607.07026, NeurIPS 2026), Thinking Before Constraining In-Writing (arXiv:2601.07525), Thermodynamic
    Signatures of Reasoning (arXiv:2606.13455), and DiffuTruth (arXiv:2602.11287), plus V808 non-interfering descriptive slices
    for GURI gray-box token-identity hallucination detection (arXiv:2610.19996) over designated raw-vector candidate tokens,
    Geometry-Calibrated Conformal Abstention (arXiv:2604.27914), Staggered Integral multi-step online conformal horizon coverage
    (Oct 2026), and LACE loss-adaptive capacity triggers (Mar 2026), plus documented post-panel reference notes for External
    Observers cross-model span-level probing (arXiv:2610.02066), CHARM attention-graph GNNs (arXiv:2509.24770, ICLR 2026),
    Specification-Guided Generation (arXiv:2611.00843), and HardNet++/CAffNet/LNS+ConsFormer neural CSP layers.


    Also emit non-interfering V808 descriptive audit slices for MACI multiplicative group-conditional conformal calibration
    (arXiv:2602.01285, ICLR 2026), exact Conformalized-KAN intervals (arXiv:2504.15240), and KAN spline-activation evolution
    (arXiv:2610.00985), plus documented post-panel reference notes for Enoki claim/span verification (arXiv:2609.00581), EMFuse
    energy-additive policy fusion (ICLR 2026), FlowScore directed acyclic reasoning-graph auditing (ICML 2026), The Reasoning
    Trap tool-hallucination study (ACL/OpenReview 2026), GNNev incremental constraint verification (FM 2026), and Type-Constrained
    Code Generation (arXiv:2504.09246).


    Also emit non-interfering V808 descriptive audit slices (never altering frozen Exp9126/Exp9132 primary bounds) for ExAUL
    adversarial-bandit conformal abstention (arXiv:2506.14067, NeurIPS), TAPS answering-ability versus distinguishing-ability
    risk decomposition (arXiv:2610.16318), Judge-Retrieve-or-Abstain finite-sample Clopper-Pearson FDR versus escalation routing
    (arXiv:2608.17994, COLM 2026), and Multilevel-KAN spline-vs-power-ReLU conditioning (arXiv:2603.04827), plus documented
    post-panel reference notes for EBFT feature-matching energy fine-tuning (arXiv:2603.12248), LaSEr-Edit EBM span-level
    error localization (arXiv:2407.00740), and HalluScoring 2026 unseen-LLM verification (arXiv:2609.38355). Also add strictly
    non-interfering V808 descriptive slices for OLCP-Hedge localized online conformal coverage (arXiv:2605.05497), HG-CRC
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


    ___PROT_V808_ADD___strictly descriptive slices and deferred reference notes; frozen Exp9126 features and primary bounds
    stay unchanged): add descriptive audit slices for Tail-CRC (arXiv:2611.31065, Nov 2026) single-pass upper-tail surprise
    risk control, CompCRC (Sun et al., Nov 2026) additive multi-stage cascade risk-budget decomposition, KAN Sobolev convergence
    and nonlinear risk regimes (arXiv:2509.19830, ICLR 2026; OpenReview 2026), Differentiable Coherent Factuality retention-vs-risk
    trade-offs (arXiv:2604.20098, ICML 2026), and Chance-Constrained Inference three-way Feasible/Infeasible/Undecided certification
    (arXiv:2602.01637, TMLR 2026), plus deferred post-panel reference notes for Specification-Guided Decoding (arXiv:2611.02507),
    EnFlow energy-guided flow generation (arXiv:2512.22597), An Energy-Based Perspective on ML (arXiv:2611.14383, Dai & Du),
    and EBT Reading Difficulty (Dotlacil & Takmaz, EMNLP 2026, citing 2507.02092).


    V808 additions (strictly descriptive slices and deferred reference notes; frozen Exp9126 features and primary bounds stay
    unchanged): add descriptive audit slices for Conformal Policy Control (arXiv:2603.02196, ICML 2026 Spotlight) reference-policy
    likelihood-ratio risk control, E2-LoRA (arXiv:2605.27482, ICML 2026) principal-energy drift concentration, and Hybrid
    Verified Decoding (arXiv:2606.01019) payoff-guided verification-allocation cost curves, plus exact arXiv:2609.23742 constrained-decoding
    semantic-gap pin and deferred post-panel reference notes for Boltzmann Attention (arXiv:2606.12478, learnable Ising couplings),
    Fast Weight Attention for Continual Learning (arXiv:2608.27072), VERGE SMT Minimal Correction Subsets refinement (2026),
    and GraphKAN (OpenReview 2026).


    V808 additions (strictly non-interfering descriptive audit slices; frozen primary Exp9126/Exp9132 acceptance bounds stay
    unchanged): add descriptive slices for (1) Selective Conformal Risk Control (arXiv:2512.12844) accepted-subset coverage
    and risk bounds on TEST100, (2) Verify when Uncertain (arXiv:2502.15845, Xue et al. 2026) two-stage uncertainty-triggered
    escalation accuracy-vs-verification-fraction curve alongside Hybrid Verified Decoding (2606.01019), and (3) Corrupted-Feedback
    OCP (arXiv:2605.20515) sensitivity summary; record deferred post-panel reference notes for Logitext (2602.18095), CANUF
    (2601.12442), Neuro-Symbolic Compliance (2601.06181), NeuroSCA (2603.01272), Energy-Based Calibration for Implicit CoT
    (2511.07124), and OpenReview 2026 Hyper-SET / CEM. Emit flushed progress lines and write any file >200 lines in <=200-line
    chunks.


    V808 additions (strictly descriptive / non-interfering slices; never alter primary static or online acceptance bounds):
    compute (1) MKAN (arXiv:2606.17886) energy-to-error monotonicity violation rate on TEST100, (2) CompCRC (arXiv:2611.11114)
    additive multi-stage cascade risk decomposition, (3) Randomized and Bootstrapped CRC (arXiv:2509.21404) threshold-variance
    reduction summary, and (4) OpenReview 2026 Diagnostic Consensus Energy Minimization (D-CEM / CEM) premature-agreement
    harm diagnostic on sibling clusters; record deferred post-panel reference notes for Energy-Based Decoding (EBD, arXiv:2605.28020),
    Constrained Decoding: Harmful or Beneficial? (arXiv:2610.35328), NeurIPS 2026 Verify-Agents persistent constraint compliance,
    and ICLR 2026 Verifying CoT via Computational Graph (preserving generated_tokens=0 on the current human panel).


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9546_v808_decision_audit.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9547-complete-cost
  title: 'Exp9547: Measure complete raw-text and durable adaptation service costs and operation-matched hardware limits (with
    CompCRC 2611.11114, PT-SNN CSP 2607.08897, CIM-EBM 2606.09117, burn-efficient-kan, and KARC leads)'
  phase: 4
  track: hardware
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 70
  per_unit_rows: true
  milestone: 2026.11.808
  deliverable: results/experiment_9547_v808_complete_cost.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9539-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9533-complete-cost; V807
    cascade-blocked solely on Exp9521''s single-shard Victris bundling failure in direct_consumers_v790; Exp9535 extracts
    all three legacy Victris files into serial_no_trace to clear all 29 shards.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Complete-service cost measurement skipped in V789 after Exp9271 failed on five mechanical
    shard defects. After Exp9539 qualifies frozen unsloth/Qwen3.8-27B-GGUF forwards on GPU0, Exp9547 times every eligible
    raw-text verification and durable continuous-learning service end-to-end and maps measured nonoverlapping component fractions
    to actual supported hardware operations (preserving KV260 k_max<=5, PolarFire CPU, GateMate JTAG blocker, and V789/V793
    literature leads: 2611.20248 Logarithmic Thermodynamic Cost, 2611.08072 Coupled Ising Curvature, NoahBSchwartz/Optimal_KAN_Abstractions,
    d2k-daniel/KAN_Analysis, zachbe/digial-ising, 2512.12850 KANELÉ LUT-KAN FPGA, 2607.00170 Scaling Up Thermodynamic AI,
    2610.03972 Ising Machines Review, 2609.15439 Online Local Thermodynamic Learning, 2611.17309 CRAM, Extropic Z1/XTR-0/CHIPS
    LOI, and ___PROT_V808_HW_LEADS___ 2602.23455 BiKA multiply-free comparator+accumulator FPGA KAN, 2604.03345 KAN RM/BOPs/NABS
    complexity, multi-FPGA million-p-bit boundary exchange, Snowball dual-mode MCMC FPGA Ising, VlaDexa/burn-efficient-kan,
    tchaumeny/RustIsing, GreatDrake/jem-jax, higher-order multi-state FPGA Ising multiplexers with parallel tempering, multi-FPGA
    million-p-bit networks, cryptopatrick/jax-rs, and jeertmans/extending-jax — ICCAD FPGA-ASIC Ising orchestration co-design,
    KANELÉ FPGA ''26 LUT-KAN (arXiv:2512.12850), remigenet/TKAN JAX backend, and Extropic Z1 Stick/Card specs — plus ___PROT_V808_HW_LEADS___
    Anechoic Onsager-corrected sub-0.1 ms Alveo V80 FPGA dense Max-Cut (arXiv:2610.13368), Scaling Up Thermodynamic AI Models
    (arXiv:2607.00170), Probabilistic Algorithms for Ising Machines (arXiv:2610.03972, Nature Reviews EE), speed1313/jaxkan,
    and Extropic $75M CHIPS R&D LOI CMOS TSU fabrication — plus V799 hardware leads: Programmable Probabilistic Computer with
    1,000,000 p-bits multi-FPGA network (arXiv:2606.25313), Thermodynamic Kolmogorov-Arnold Model T-KAM exact inverse-transform
    sampling (arXiv:2507.02701), FPGA-ASIC Ising orchestration co-design (arXiv:2602.15985), and Logical Intelligence Kona
    1.0 + Aleph orchestration framework — logged strictly as external leads with zero local FPGA/TSU timing or speedup claims).

    EXISTING CODE TO READ FIRST:

    research-references.md (V808 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/complete_cost_9150.py; python/carnot/reporting/online_methods_9132.py; research-hardware-wishlist.md;
    ops/known-issues.md

    TASK:

    Exp9547: Measure complete service costs and operation-matched hardware limits. Deliver results/experiment_9547_v808_complete_cost.json.
    Implement scripts/experiments/experiment_9547_v808_complete_cost.py using existing library seams. MODEL_SPECS: [{{"hf_id":
    "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested inference_substrate_class: model_load_no_generation.
    Use frozen Qwen teacher-forced forwards only; generated_tokens=0.


    V808 EXTERNAL HARDWARE OPERATION-MAPPING LEADS (honest reference-only boundary; zero local FPGA/TSU/GPU-CFR speedup claims):
    log Kolmogorov-Arnold Reservoir Computing (KARC, arXiv:2606.19984), KANELÉ FPGA LUT spline evaluation (2512.12850), concurrent
    FPGA KAN Newton-Kaczmarz training (2512.18921), 1M p-bit networked multi-FPGA Ising (2606.25313), Scaling Up Thermodynamic
    AI (2607.00170), Probabilistic Algorithms for Ising Machines (2610.03972), and GitHub JAX EBM/Ising repos bhoov/barebones-hamux
    and therooler/dwave_vmc.


    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9539 logit_runtime_ready_score==1). Resolve
    cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0 lease, free VRAM, embedded tokenizer
    and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing resources write terminal blocked_no_run
    with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9519-V808 and SCENARIO-REPORT-9519-V808, extend specs
    first, and write failing controls before code.

    4. Inventory exact source, admission, static (Exp9544) and online (Exp9545) readiness. Measure each eligible service independently;
    scientific benefit is not a timing prerequisite. If no service is eligible, write terminal blocked evidence with exact
    gate_check_summary.

    5. Use original first 20 TEST qids / all 60 siblings, three fresh processes, and order seed 776108. Match scientific probabilities
    within atol 1e-5 / rtol 1e-4 and typed decisions exactly. Separate cold load, warm uncached raw-text verification, and
    cached-feature head timing, including tokenization, GPU forwards, transfers, float64 statistics, transforms, scores and
    serialization.

    6. For available online service, time initialization, proposals, all CAL guard scans, rejected updates, atomic write/fsync,
    acknowledgment, final drain, and E2E-020 recovery across all six arms. Preserve censored units and complete denominators.

    7. Map measured nonoverlapping component fractions to CPU, GPU, and future native/FPGA/TSU kernels. Compute Amdahl ceilings
    1/(1-f) from actual measured fractions only (noting f>=0.99 for 100x and f>=0.90 for 10x; unknown fractions stay unknown).
    Preserve KV260 k_max<=5 Ising fabric boundary, PolarFire Linux CPU boundary, and GateMate unchanged physical/JTAG 0xffffffff
    blocker (no repeated identical probe). Record 2611.20248, 2611.08072, Optimal_KAN_Abstractions, KAN_Analysis, digial-ising,
    2512.12850, 2607.00170, 2610.03972, 2609.15439, 2611.17309, 2608.00859 (SparseKAN ZCU104), 2512.18921 (Concurrent FPGA
    KAN), 2508.17440 (k-local Ising/KAN), AndresCdo/kan-rust, FhG-IISB/foundax, Magic-Man-us/RustPhysicsEngine, and Extropic
    Z1/XTR-0 honestly as future operation-mapping leads only, never as local measurements or speedup claims.

    8. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and private outside-checkout CLI E2E-018/020/021 checks.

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

    - cost_inventory_ready_score: integer 0/1; principle: Complete availability accounting survives upstream failure.

    - service_cost_ready_score: integer 0/1; principle: Whole raw-text service requires actual matched outputs and complete
    clocks.

    - adaptation_cost_ready_score: integer 0/1; principle: Durable guard and feedback work belongs in learning cost.

    - cost_rows: unit, arm, cold/warm boundary, component clocks, complete clock and censor reason; principle: A head-only
    speedup cannot stand in for end-to-end benefit.

    - hardware_operation_rows: actual supported operation, measured fraction, Amdahl ceiling or unavailable reason; principle:
    Hardware recommendations require matching work.


    Also record V800/V801 external sampling leads honestly (zero local FPGA/TSU speedup claims): Multilevel Generative Ising
    Samplers (arXiv:2503.08918) and Discrete Flow Matching for Ising Spin States (arXiv:2503.08063) for critical slowing-down
    tau_int mitigation, plus dcharlot-physicalai-bmi/ferrotherm (pure-Rust block-Gibbs/PT Ising) and remigenet/KAMoE (JAX
    KAN MoE) plus V802 external operation-mapping leads (zero local FPGA/TSU speedup claims): Ultrafast On-Chip Online Learning
    via Spline Locality in KANs (arXiv:2602.02056, ICML 2026, <100 ns FPGA B-spline updates), CAIM adaptive controllable analog
    Ising machine (arXiv:2602.05595), UCCI cost-optimal cascade routing escalation-cost model (arXiv:2605.18796), Extropic
    Z1/Z1T/Torx/Thermalizers/Thermo RSI, and Logical Intelligence Kona 1.0 + Aleph beside KV260 (k_max<=5), PolarFire CPU,
    and GateMate 0xffffffff.


    Also record V800/V801 external sampling leads honestly (zero local FPGA/TSU speedup claims): IsingFormer learned parallel-tempering
    proposals (arXiv:2509.23043), Unified Performance-Cost Landscape of Parallel p-bit Ising Machines Based on Update Dynamics
    (arXiv:2604.01564), Extropic Z1T hardware-software co-design for sparse TSU networks, uulm-mrm/energy-flow-classifier
    (EBM + Flow Matching), and edisanch/extropic-thrml-exploration (JAX block-Gibbs Ising + THRML) plus V802 external operation-mapping
    leads (zero local FPGA/TSU speedup claims): Ultrafast On-Chip Online Learning via Spline Locality in KANs (arXiv:2602.02056,
    ICML 2026, <100 ns FPGA B-spline updates), CAIM adaptive controllable analog Ising machine (arXiv:2602.05595), UCCI cost-optimal
    cascade routing escalation-cost model (arXiv:2605.18796), Extropic Z1/Z1T/Torx/Thermalizers/Thermo RSI, and Logical Intelligence
    Kona 1.0 + Aleph beside KV260 (k_max<=5), PolarFire CPU, and GateMate 0xffffffff.


    V803 external hardware leads (strictly external leads; zero local FPGA/TSU speedup claims): log Online Local Learning
    for Generative Thermodynamic Computing (arXiv:2609.15439, local Onsager-Machlup per-step coupling updates), A Computational
    Phase Transition for Learning-to-Sample from Ising Models (arXiv:2605.24752, spectral threshold), Probabilistic Computers
    for Neural Quantum States (arXiv:2512.24558, multi-FPGA sparse Boltzmann dual-sampling), peapods (arXiv:2602.19045, Rust
    finite-size-scaling Ising), lockwo/isax, Sony/energy-transformer, and Dicklesworthstone/frankenjax beside KV260 (k_max<=5),
    PolarFire CPU, and GateMate 0xffffffff.


    ___PROT_V808_EXT_HW___ (strictly external leads; zero local FPGA/TSU/GPU-CFR speedup claims): log GPU-CFR (Boning Li &
    Longbo Huang, Sep 2026, static-dataflow CUDA-graph compiled CFR) and cpennetier/spectral-graph-diffusion (GitHub, JAX/Flax
    denoiser paired with native Rust/PyO3 spectral verifier) alongside Extropic Z1/Z1T (269,568 p-bits, 16-neighbor chromatic
    Gibbs, heterogeneous decode disaggregation) and Logical Intelligence Kona 1.0 + Aleph.


    V808 external hardware and architecture leads (strictly external leads; zero local FPGA/TSU/GPU-CFR speedup claims): log
    Hybrid Verified Decoding (arXiv:2606.01019) payoff-guided verification-allocation cost model, Boltzmann Attention (arXiv:2606.12478)
    learnable Ising-coupling hardware mapping, ucla-mobility/EnerGS (ICML 2026), Extropic Z1/Z1 Thermo Compute Stick (>500k
    p-bits M.2)/Z1 Accelerator Card (>4M p-bits PCIe)/Z1T heterogeneous classical-thermo transformer pipeline, and Logical
    Intelligence Kona 1.0 + Aleph Lean 4 formal verification (>99% PutnamBench; ArkLib zkEVM libraries) beside KV260 (k_max<=5),
    PolarFire CPU, and GateMate 0xffffffff.


    V808 additions (strictly external hardware/cost reference leads; zero local FPGA, TSU, or GPU-CFR speedup claims): compute
    non-interfering two-stage escalation amortized cost from Verify when Uncertain (arXiv:2502.15845) alongside Hybrid Verified
    Decoding (2606.01019), and log Parallelizing CFR (arXiv:2605.14277, Kim & Sandholm 2026) matrix-CFR, GreatDrake/jem-jax,
    Extropic Z1/Z1T, and Logical Intelligence Kona 1.0/Aleph strictly as external operation-mapping leads. Emit flushed progress
    lines before/after every process timing run and write any file >200 lines in <=200-line chunks.


    V808 additions (strictly external hardware/cost reference leads; zero local FPGA, TSU, CIM, or GPU-CFR speedup claims):
    pair CompCRC (arXiv:2611.11114) additive stage-wise risk allocation with Verify when Uncertain (arXiv:2502.15845) in the
    non-interfering two-stage escalation amortized cost table, and log Parallel-Tempering SNN CSP Solvers (arXiv:2607.08897),
    Coherent Ising Machine EBM Training (arXiv:2606.09117), VlaDexa/burn-efficient-kan (pure-Rust Burn KAN), srigas/jaxKAN,
    bhoov/barebones-hamux, therooler/dwave_vmc, Extropic Z1/Z1T/Torx/Thermalizers, and Logical Intelligence Kona 1.0/Aleph
    strictly as external operation-mapping leads.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9547_v808_complete_cost.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9548-capstone
  title: 'Exp9548: Reconcile fourteen V808 outcomes, enforce <10 MB sidecar compactness, and freeze exact continuation boundaries'
  phase: 4
  track: research
  priority: high
  requires_gpu: false
  max_turns: 30
  estimated_wall_time_min: 45
  per_unit_rows: true
  milestone: 2026.11.808
  deliverable: results/experiment_9548_v808_capstone.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): routine milestone-transition capstone task for 2026.11.808
    reconciling Exp9535-Exp9548, preserving V789-V807 lineage, and offloading bulky preserved tables to hashed sidecars so
    primary JSON stays strictly below 10 MB.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Unconditionally reconcile all fourteen V808 tasks (Exp9535 through Exp9548) and preserve
    the authenticated V790-V792 record: V790 Exp9296 (sha256:f1305aa957e2776af69e02d3d7845d8d7ba1a0f8528da41c93456ecf59ab6be8)
    passed reconciliation_ready_score=1; V791 Exp9297 (sha256:dc4fa4827bfd906141bff48ce9b336dfb36c2366186229585dd167c483bbe75c)
    blocked on planner mismatch and v788 timeout while Exp9300 (sha256:0f0900b09a3d56852887208b9c3dd2f3fea8e3bf36466b4da4a0506338e06d80)
    passed victris_conformal_belief_ready_score=1; V793 Exp9325 (sha256:73d76058dd920005543c2fa396258a91aeb67733182d2c72aa81a7712a220de9)
    passed all 6 gates across 16/16 shards and Exp9326 fixed 12/13 Exp9271 shards; V794 (preserved queue sha256:4b8475b304c8a92741a2d74d7d42eceb4e0fd85826bd21201c8c7ac8e1074afa,
    preserved design sha256:a5efc135c12e939e8929904a36bb8d66b3c455962f0768ce1e70b70b20574393) completed 0 tasks due to the
    1200s smart-subset pre-test timeout wall (results/operational_retro_2026_11_794.json); V795 (preserved queue sha256:39dfaf31f7daad4013a60846f6c3287995e0148049e523e21fd89b7275515e5d,
    preserved design sha256:54c7d179be6fd9a09be986833fa568c212506628b824d7e8ffd5068eb4715ae2) also completed 0 tasks due to
    the same uncommitted-tree 1200s smart-subset pre-test wall (results/operational_retro_2026_11_795.json sha256:f70fa19dafe878636189dc9035b2bbc04c23115cdfbaf913c7730a4b59d04f21);
    V796 (preserved queue sha256:ae97e021d6d6c90cdfef7a899decbd81da7c0c11ce5e9bf65a8a61b85976d77b, preserved design sha256:a0a28d4b2cc73f311fe2b450700c5105dcdc823d8e86f0940942eed5e7377414)
    also completed 0 tasks due to the same 36-file uncommitted 1200s smart-subset pre-test wall (results/operational_retro_2026_11_796.json
    sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85); V797 (preserved queue sha256:ae21dd892a7b68178b17f17a6cd192b3fccc31170e58bd2527eee99eee8ff045,
    preserved design sha256:c80a03711e32cd8679033781f7ae263de89a9b6a094cec8dc55943620aae6995) also completed 0 tasks due to
    the same 36-file uncommitted 1200s smart-subset pre-test wall (results/operational_retro_2026_11_797.json sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d);
    V798 (preserved queue sha256:0a68b9b59617484affe96f0c0657c131340e7b08389c3549de12e67cf1c95cf4, preserved design sha256:d83550283d326f8c89b457ed48d0e04bd4cfa6fba74423519c7c6e13d400ca41)
    also completed 0 tasks due to the same 36-file uncommitted 1200s smart-subset pre-test wall (results/operational_retro_2026_11_798.json
    sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4); V792 Exp9311 (sha256:485f96af05600a1a09f2528a0c48369b77128651781b884167e7b48e79a27cee)
    passed replay_authority_ready_score=1 across all 14 consumer shards and blocked solely on V792 4-vs-14 planner truncation
    while Exp9314 (sha256:b6fb1e37ce660a0068bab47e9980d6981d3a1cb60e0e0dc7ca73b850379706c9) passed victris_td_calibration_ready_score=1
    (max_tick_ms=0.7515, arena_sim_installed=false). Administrative completeness stays separate from scientific benefit; no
    independent generalization is claimed for the exposed human panel.

    EXISTING CODE TO READ FIRST:

    research-references.md (V808 planning scan); openspec/change-proposals/research-roadmap-v804-queue-preserved-20261126.yaml;
    openspec/change-proposals/research-roadmap-v804-preserved-20261126.md; results/operational_retro_2026_11_804.json; openspec/change-proposals/research-roadmap-v801-queue-preserved-20261125.yaml;
    openspec/change-proposals/research-roadmap-v801-preserved-20261125.md; results/operational_retro_2026_11_801.json; openspec/change-proposals/research-roadmap-v800-queue-preserved-20261124.yaml;
    openspec/change-proposals/research-roadmap-v800-preserved-20261124.md; results/operational_retro_2026_11_800.json; openspec/change-proposals/research-roadmap-v799-queue-preserved-20261124.yaml;
    openspec/change-proposals/research-roadmap-v799-preserved-20261124.md; results/operational_retro_2026_11_799.json; openspec/change-proposals/research-roadmap-v798-queue-preserved-20261124.yaml;
    openspec/change-proposals/research-roadmap-v798-preserved-20261124.md; results/operational_retro_2026_11_798.json; openspec/change-proposals/research-roadmap-v797-queue-preserved-20261124.yaml;
    openspec/change-proposals/research-roadmap-v797-preserved-20261124.md; results/operational_retro_2026_11_797.json; openspec/change-proposals/research-roadmap-v792-queue-preserved-20261122.yaml;
    openspec/change-proposals/research-roadmap-v791-queue-preserved-20261122.yaml; openspec/change-proposals/research-roadmap-v790-preserved-20261121.md;
    openspec/change-proposals/research-roadmap-v790-queue-preserved-20261121.yaml; CLAUDE.md; CODEX.md; ops/north-star.md;
    ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/change-proposals/research-roadmap-vNEXT.md; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/v790_capstone.py; python/carnot/reporting/v790_capstone_evidence.py; scripts/publication_gate.py;
    scripts/recurring_blocker_ledger.py; results/experiment_9325_v793_contract.json; results/experiment_9326_v793_validation_remediation.json;
    results/experiment_9327_forward_qualification.json; results/experiment_9311_v792_contract.json; results/experiment_9314_v792_victris_td_calibration_replay.json;
    results/experiment_9296_v790_capstone.json; results/experiment_9270_v789_corpus_prefilter.json; results/experiment_9271_v789_forward_qualification.json;
    openspec/change-proposals/research-roadmap-v795-queue-preserved-20261123.yaml; openspec/change-proposals/research-roadmap-v795-preserved-20261123.md;
    results/operational_retro_2026_11_795.json; openspec/change-proposals/research-roadmap-v796-queue-preserved-20261123.yaml;
    openspec/change-proposals/research-roadmap-v796-preserved-20261123.md; results/operational_retro_2026_11_796.json; research-roadmap.yaml


    V806 AUTHENTICATED LINEAGE TO PRESERVE IN EXP9534: V806 preserved design openspec/change-proposals/research-roadmap-v806-preserved-20261128.md
    (sha256:555943f4feb5eee62ae435a99772f6516190964b45f77202f5826aa34c461b69), V806 preserved queue openspec/change-proposals/research-roadmap-v806-queue-preserved-20261128.yaml
    (sha256:f9ee0158d2aabda7edcd312662290cfc4c5194c271259077d87fbd3587b5a1ac), v806-contract-inputs.json (sha256:b18fa76b1340deca6457e4d37873682590563f52b785a969807aa4bfc6dec736),
    v806-capstone-inputs.json (sha256:1edf1a6b78545a1dc4f9816fc6eaa16ee3c46fe111f07cdd41eadbfabfbc5df7), Exp9507 (sha256:13b38012072031fb08a82b59f27edda10d71773cd3a50767d4dba3edf0af3a86,
    18/20 shards passed, _YAML_CACHE fixed, disqualified solely on 2 Victris shards under parallel coverage contention), Exp9510
    (sha256:20d53555b80619286d2b7de50db12ce006f7d3461195f40442446ef8837e1f4f, victris_v7_ready_score=1, verdict_class=null),
    Exp9520 (sha256:8986396a2daf912ba76a0903921647f00d4919210c1ce19cd23ef93a9a684938, reconciliation_ready_score=1, complete_blocked_declared_gate),
    and results/operational_retro_2026_11_806.json (sha256:c57bae7c64e57ef1b1f138b6444a83d90bdf96f8781db4c8c3797e4baa41f5c4).


    TASK:

    Exp9548: Reconcile fourteen V808 outcomes and exact continuation boundaries. Deliver results/experiment_9548_v808_capstone.json.
    Implement scripts/experiments/experiment_9548_v808_capstone.py using existing library seams. MODEL_SPECS: []. Requested
    inference_substrate_class: no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate both complete V808 contracts and all fourteen task outcomes in order (exp9507 through exp9520).
    Accept canonical primaries or explicitly identified scheduler skips; absent scientific primaries remain absent. No positive
    upstream gate applies to this unconditional capstone.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9520-V808 and SCENARIO-REPORT-9520-V808, extend specs
    first, and write failing controls before code.

    4. Preserve V789-V792 history explicitly: Exp9270 passed corpus_scan_ready_score=1 across 775,834 files; Exp9271 ran 1,226
    nodes and exposed five mechanical shard defects; Exp9296 passed reconciliation_ready_score=1; Exp9300 passed victris_conformal_belief_ready_score=1;
    V793 Exp9325 (sha256:73d76058dd920005543c2fa396258a91aeb67733182d2c72aa81a7712a220de9) passed all six gates across 16/16
    shards; Exp9326 (sha256:b890aeb3fdc3e575e054d01b9176a563a3681bd748826e363b7d68119cd2c4a6) passed five_defect_controls=True
    and 12/13 Exp9271 shards before disqualifying on 4 residuals; Exp9327 (sha256:5d698d50669f23a66727f75501fc75cb451d1b1c3314d1b1977573327342c750)
    gate-blocked; Exp9328/Exp9338 skipped on pre-tests; V792 Exp9314 (sha256:b6fb1e37ce660a0068bab47e9980d6981d3a1cb60e0e0dc7ca73b850379706c9)
    passed victris_td_calibration_ready_score=1 offline.

    5. Account for all fourteen V808 outcomes in exact order: isolated V780-V807 roots and compact 17-shard contract parity
    (Exp9535), four-item residual Exp9326 validation closure (Exp9536), complete 1,226+ node validation union (Exp9537), independent
    Victris depth-limited CFR+ opponent-mixture search (Exp9538), frozen Qwen runtime and three shards (Exp9539-Exp9542),
    exact 900-answer admission (Exp9543), static five-arm energy decisions (Exp9544), six-arm continuous delayed learning
    with E2E-020 recovery plus Exp9225/Exp9244/SCoRE/coverage-collapse shadows (Exp9545), multi-lens decision audit with CRC
    feasibility and SCoRE e-value bounds (Exp9546), and complete service costs with hardware operation limits (Exp9547). Keep
    primary JSON compact (<10 MB) by referencing bulky historical tables via hashed sidecars.

    6. Reduce the two original static bounds, seven original learning bounds, three CES ranking bounds, descriptive ambiguity/deferral/spline-support/conformal/CRC-feasibility/SCoRE/CA-OCRC/partial-verification/stability-plasticity/rare-error
    branches, and Victris CFR+ opponent-mixture or held-out outcome from independently eligible rows only. Keep missing_file,
    missing_field and observed zero distinct. External absence is terminal blocked, never partial.

    7. Recompute stable historical G1-G4 publication gates using scripts/publication_gate.py --json and report unmet_gates
    separately from current_science_paper_ready=false. Apply repeated-verdict retirement recommendations only to authenticated
    repeated failed scope without editing ops/exclusion_manifest.yaml directly.

    8. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.

    9. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue, edit the exclusion manifest, publish externally or push.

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

    - reconciliation_ready_score: integer 0/1; principle: Administrative completeness stays separate from scientific success.

    - outcome_rows: fourteen ordered task IDs with actual paths, classes and gate operands; principle: No blocked branch disappears
    from the milestone record.

    - publication_gates: historical G1-G4, unmet_gates and current_science_paper_ready=false; principle: Historical paper
    readiness cannot authorize a new exposed-panel claim.


    Preserve V799 zero-execution lineage explicitly: results/operational_retro_2026_11_799.json (sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199,
    experiments_completed=0), preserved queue (sha256:5d90ad881ac3c6c3d31c973430ba46e22c28d5e29b9d4b803c09458b06e09c21), and
    preserved design (sha256:9dff22932cbfdfad7ae62aa099c6e0d6d0e93edba951e18ec4c2cafdcde733dd) with zero fabricated V799 primaries.


    Preserve V800 zero-execution lineage explicitly: results/operational_retro_2026_11_800.json (sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5,
    experiments_completed=0), preserved queue (sha256:df4cd2732664fc48e26cc0f021c435826a27c48f8d1b4becf7a3db86eb9aff58), and
    preserved design (sha256:d3451ff3c02575e062a5f5acb3fa4b25893d273939aa878dbef2b9ac5fb4787b) with zero fabricated V800 primaries.


    Preserve V801 zero-execution lineage explicitly: results/operational_retro_2026_11_801.json (sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889,
    experiments_completed=0), preserved queue (sha256:6f2761346b2ffc8086193a61216eb0a49322ba7a1155ec00b5ef85487ffd6e64), and
    preserved design (sha256:52c7a1ccb2407217ee67188b9175e95f55f6a9a9ce829a9423f7b55314e26a8c) with zero fabricated V801 primaries.


    Preserve V802 zero-execution lineage explicitly: results/operational_retro_2026_11_802.json (sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928,
    experiments_completed=0), preserved queue (sha256:bb11223326c096a272cbdf21d8c0be4bc8133e8c6f815ae5305b2ea4f0bc473e), and
    preserved design (sha256:90a7e18812dd286416543d48a55f3e6704f5a3d133c7b79535b7dbfb60e35b45) with zero fabricated V802 primaries.


    Preserve V803 zero-execution lineage explicitly: results/operational_retro_2026_11_803.json (sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc,
    experiments_completed=0), preserved queue (sha256:445d20a4e770358f7747804ee907c04dbd513d433c6556f7dd59501eeac69646), and
    preserved design (sha256:996f4b71cf1eb619800afa09344c773e475945de6889944e47debc25683efd32) with zero fabricated V803 primaries.


    Preserve V804 zero-execution lineage explicitly: results/operational_retro_2026_11_804.json (sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a,
    experiments_completed=0), preserved queue (sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e), and
    preserved design (sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c) with zero fabricated V804 primaries.


    V805 LINEAGE TO PRESERVE EXPLICITLY IN EXP9520:

    Authenticate V805 (2026.11.805) byte-for-byte with 3 executed tasks (Exp9493 disqualified on 8 historical shards from
    _YAML_CACHE +541..+957MB leak and v788_contract_b mutable-cache regression; Exp9496 qualified v6_exp9496 offline with
    victris_cfr_search_ready_score=1; Exp9506 reconciled all 14 outcomes), 1 pre-gate block (Exp9494), and 10 scheduler skips
    (Exp9495, Exp9497-Exp9505):

    - openspec/change-proposals/research-roadmap-v805-queue-preserved-20261128.yaml (sha256:c179b01c3ec2de7d439ad290cfb2799e9068770398cc869b016fe9444940d3a0)

    - openspec/change-proposals/research-roadmap-v805-preserved-20261128.md (sha256:77441db3ccf25f8942b26b3165b140489389d8b12a83ff7a82810dfa8bbfbca1)

    - openspec/change-proposals/v805-contract-inputs.json (sha256:ee9114435440a78cff584623dfe20ddafa4986b9ed4827abacfb2118ddcf06d9)

    - openspec/change-proposals/v805-capstone-inputs.json (sha256:c73e779012265293645480110aff3f0993e5342c93b17d3d4603ad41a3d40528)

    - results/experiment_9493_v805_contract.json (sha256:da93b8990b9e8338b3f02e95bfd1c6f2e79d780cf25b19216dbc9059742f91ab)

    - results/experiment_9494_validation_closure.json (sha256:2a1b449870c2fae22ce0ed8cd03d43a0be1302b3a4cd522b696ae4a8e199a761)

    - results/experiment_9496_v805_victris_cfr_opponent_search.json (sha256:e1132e0edfe4a31d40a74ca8bb79aadfd344210bdcf24d21f2e5e865f03a6e2e)

    - results/experiment_9506_v805_capstone.json (sha256:ea5678552a306a3652c5cdaa02a3238cc673ff4ee76b3535325877cd2c9b0c42)

    - results/operational_retro_2026_11_805.json (sha256:9a3ba5f0550e805ce007e0f5237c0c56850693444a283142963f9e9b5531a144)

    Never declare verdict_class=''partial'' when incompleteness is external/upstream — emit ''blocked'' if upstream gates
    blocked the run or ''positive'' strictly for administrative reconciliation with current_science_paper_ready=false when
    science branches stayed blocked. Emit flushed progress lines and write any file over 200 lines in <=200-line chunks.


    V807 preserved authority to include verbatim in openspec/change-proposals/v808-capstone-inputs.json and reconciliation:

    - openspec/change-proposals/research-roadmap-v807-preserved-20261128.md (sha256:42c54d7f274d3128a380635d3c44247628267845f33c6d7a89b3656b5bb605c9)

    - openspec/change-proposals/research-roadmap-v807-queue-preserved-20261128.yaml (sha256:6dbce6f97477e7b66470aa8c753b690b39bc8e7727046d52a3c0c8205fc15b5d)

    - openspec/change-proposals/v807-contract-inputs.json (sha256:c4680bac9e86cb61fd5321ff87ecb4b8e52fe72962a2ce539a24d3799a1ef923)

    - openspec/change-proposals/v807-capstone-inputs.json (sha256:cc24afeaf85509818d8303aa59873de9daa0edd12e547a4c88855327fde7cb8d)

    - results/experiment_9521_v807_contract.json (sha256:d13cd7dc2c3c6c68c51319e29a27cb03f0452eacb761a7dbc5b2867845a44431)

    - results/experiment_9522_validation_closure.json (sha256:99dd6baadb88ec7d035e34b3cb79ff485ec862c0294268be4db4b616dbf6207e)

    - results/experiment_9524_v807_victris_depth_limited_counter.json (sha256:d7fd8c95520f86f55fd01d47b1a423f922beb5ee1c225f3ef4e12afaccdc975d)

    - results/experiment_9534_v807_capstone.json (sha256:661fecbc14f388b24187aa4474b00b17d4f4c10d0b74c090ee88f8b1e1202d3a)

    - results/operational_retro_2026_11_807.json (sha256:fa421b7c8d1c82bf5b95d67621f12f4327d9157a75a2e2ef7940d4667c3bb5bb)


    CRITICAL V808 PRIMARY-SIZE COMPACTNESS REQUIREMENT (< 10 MB):

    results/experiment_9534_v807_capstone.json reached 10,112,203 bytes (only 373 KB below MAX_PRIMARY_BYTES = 10,485,760)
    because preserved_v805_retirement (821 KB), preserved_v806_retirement (853 KB), and retirement_recommendations (882 KB)
    were embedded inline. In python/carnot/reporting/v808_capstone.py, write bulky preserved historical retirement and outcome
    tables (including preserved_v805_retirement, preserved_v806_retirement, preserved_v807_retirement, and detailed retirement_recommendations)
    to hashed compact sidecar JSON files listed in compact_table_references (keeping exact SHA-256 digests, counts, and summary
    verdicts inline in the primary JSON) so results/experiment_9548_v808_capstone.json stays strictly below 10,485,760 bytes
    (target < 7 MB) with zero loss of auditability.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9548_v808_capstone.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
```
