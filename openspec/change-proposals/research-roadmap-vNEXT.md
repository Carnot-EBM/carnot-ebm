# Carnot Research Roadmap v848: V847 Retained Dual Runtimes (Exp9774 L_pad=512 & Exp9981 L_pad=1024) & 15-Source Transfer Heads (Exp10040 Code-Agent through Exp9799 General), TAUTOLOGY-Clean Decoupled GPU1 Closures (4-Cell 2x2 Causal Factorial Verifying TBIK/BlockLock Zero-Shift Chunked-1024 C2==C0 vs C3 [2511.17826/2601.17768/2611.06977] & Native L_pad=1024 Code-Agent Cost with Fast CPU Cold Replay), Programmatically Digested 100%-Official-3-Split Science-Reasoning Authority (allenai/ai2_arc ARC-Challenge, 900 Balanced Items, 0 Overlap, Closing Final Mycelium Singleton Expert/Science MCQA k=1->2), 2-Shard L_pad=512 Logits & 900-Item Admission, Sealed Official TEST300 Audit with SCRC-I (2512.12844) + CTRC Tail-Risk (2502.20285) + BB-CRC/RBWA-CRC (2509.23007) + BCEA (2606.16667) + Betting e-CRC + SLICE + combined_rich Fusion, Shifted Self-Learning (MMLU-Pro vs TruthfulQA -> ARC-Challenge + CSA 2605.20270), Kani-Disciplined Zero-Unsafe 26-Head Pure-Rust Parity (2607.01504), 16-Benchmark Synthesis (V828-V848, N=4,580, Zero Singleton Strata), and Victris v49 (SCRC-I / CTRC / TBIK / CSA)

**Milestone:** 2026.12.848
**Created:** 2026-12-10 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.12.847 (`experiments_completed=6` in `results/operational_retro_2026_12_847.json`, `sha256:7e70d34a21c5b31bf4cad89c4a50f825490ff36afa222ba8bbfd6148fa6bf16b`, `89.0 min` total). Three tasks passed cleanly under `gate_policy = current_milestone_only_v1`: `Exp10047` contract (`sha256:b219f6322df14121ab6cc89057488d256e044f2b1491a76d1f25f18af692795e`, `contract_ready_score=1`), `Exp10049` Victris `v48_exp10049` (`sha256:fda79f9c46627f883dd38c6c86d581beb42077cdf8273a7d2b214dd0cea1ee76`, `max_tick_ms=0.7316`, offline `null`), and `Exp10060` capstone (`sha256:c65cce10e396f44183fa4e0cb9994c8fb564ffb78e32a57157e164749a7c29e9`, `reconciliation_ready_score=1`, `G1–G4` all `true`, `unmet_gates=[]`, `historical_lineage_count=58`). Forensic audit isolated two exact mechanical defects: (1) `Exp10048` (`sha256:d116f027f53e695eaa3dadb67e07f0a863b0e5faf1b44bbca0cea26007cd80a7`) blocked on a 3-character hand-transcribed SHA256 typo in `ARC-Challenge` `train-00000-of-00001.parquet` (`55c6` vs on-disk `916c`), cascade-blocking `Exp10052`–`Exp10059`; (2) `Exp10050` (`sha256:61ce9f915bfd6b1c2f2d2cff2db7b8be2f54906fec81bd04d4cef93ca5628250`, `800` forwards in `877.6s`, `0.0` drift, diagnostic discovery `C0==C1==C2` to `0.0` vs `C3` `+15.8917` logit shift) and `Exp10051` (`sha256:13d8ea81e9e2e01f86bcb2f58b35963d14669abc183dc143539926a88ee285cd`, `600` forwards in `1,680.3s`, `0.0` drift, `7.77e-16` Rust parity) both completed 100% of live GPU1 work and flagged `CRITICAL: TAUTOLOGY` solely for emitting equal top-level `requested_live_forwards` and `total_live_forwards`.
**Execution contract:** Exactly **14 tasks, Exp10061 through Exp10074**, in the order below, across **four phases**. The full embedded YAML contract below equals `research-roadmap-next.yaml` byte for byte, including prompts, gates, and model metadata.

The [V847 preserved queue](research-roadmap-v847-queue-preserved-20261210.yaml) (`sha256:84670b44cab820fbda477826d2e8537796133aef07a800bb5980b71b3503e0a2`) and [V847 preserved design](research-roadmap-v847-preserved-20261210.md) (`sha256:50aaf6ec022470156643f9c554a9deeb8ad22cd08ecb4f961aa5714f7c524b64`) are saved byte for byte alongside `openspec/change-proposals/v847-contract-inputs.json` (`sha256:7a66c69460c3deb4dadbfd1b735bcf6fbe329d6097003f096c72a4aa7dfa849d`), `openspec/change-proposals/v847-capstone-inputs.json` (`sha256:838d459fbbc1cf9db1719604b96073b385333f3a7e9eb24958bbdb892273590f`), `results/operational_retro_2026_12_847.json` (`sha256:7e70d34a21c5b31bf4cad89c4a50f825490ff36afa222ba8bbfd6148fa6bf16b`), and all V847 artifacts (`Exp10047`–`Exp10060`). The active queue (`research-roadmap.yaml`), conductor (`scripts/research_conductor.py`), completion archive, and exclusion manifest stay unchanged.

## What V847 proved and why V848 advances the north star

| Experiment / Milestone | Observed outcome | What it does not establish |
|---|---|---|
| V847 Decoupled GPU1 Budget & 4-Cell Factorial Lead (`Exp10050`, `Exp10051`) | **DECOUPLING FIXED WALL-CLOCK COMPLETELY:** `Exp10050` ran all 4 factorial cells (`800` GPU1 forwards) in `877.6s` (`14.6 min`, `0.0` drift vs `Exp10029`) and `Exp10051` ran all 3 Code-Agent processes (`600` GPU1 forwards) in `1,680.3s` (`28.0 min`, `0.0` drift, `7.77e-16` Rust parity). Diagnostic lead in `Exp10050`: `C0==C1==C2` (`0.0` diff) while `C3` shifted `15.8917` logits / `0.2176` conformal score (100% pure single-chunk `>512`-token interaction). | Both disqualified on `CRITICAL: TAUTOLOGY` (`requested_live_forwards == total_live_forwards`), `Exp10050` wrote a `12.1 MB` primary JSON, and `Exp10051` spent `670.5s` in `cold_replay`. V848 `Exp10064`–`Exp10065` cleanly re-qualify both with nested `run_spec`, `<10 MB` sidecars, and `<30s` CPU cold replay. |
| V847 `ARC-Challenge` Fail-Closed Digest Guard (`Exp10048`) | **FAIL-CLOSED INTEGRITY WORKED:** `Exp10048` caught a 3-character hand-transcribed typo in the `train` parquet SHA256 (`55c6` vs on-disk `916c`) and refused to seal unauthenticated data, cascade-blocking `Exp10052`–`Exp10059`. | Expert/Science MCQA remains Carnot's sole singleton *Mycelium* stratum (`k=1`, `MMLU-Pro`). V848 injects all three digests programmatically from disk (`train`: `e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb`), unblocking `Exp10062` and `Exp10066`–`Exp10073`. |
| V847 Contract, Victris v48 & Capstone (`Exp10047`, `Exp10049`, `Exp10060`) | **CLEAN ADMIN & CONTROLLER QUALIFICATION:** `Exp10047` passed (`contract_ready_score=1`), `Exp10049` qualified `v48_exp10049` (`max_tick_ms=0.7316`, external 1000 ms budget passed, offline `null`), and `Exp10060` passed capstone (`reconciliation_ready_score=1`, `G1–G4` all `true`, `unmet_gates=[]`, `historical_lineage_count=58`). | Did not test `SCRC-I` (`2512.12844`), `CTRC` upper-tail CVaR (`2502.20285`), `TBIK` invariant reduction (`2511.17826`), `CSA` Ville e-process (`2605.20270`), or `Kani`-disciplined Rust (`2607.01504`). V848 integrates all five across `Exp10063`–`Exp10073`. |

## Three biggest gaps between current state and PRD

1. **FR-12 / Systems Causal Rigor (TAUTOLOGY-Clean Decoupled GPU1 Closures: 4-Cell 2x2 Causal Factorial Verifying `TBIK`/`BlockLock` Zero-Shift Chunked-1024 `Exp10064` + Native `L_pad=1024` Code-Agent Cost `Exp10065`):** `Exp10064` cleanly re-runs all four cells (`C0=(512,512)`, `C1=(512,1024)`, `C2=(1024,512)`, `C3=(1024,1024)` at fixed `n_ctx=2048`, `800` live forwards `~15 min`) on the 100 matched `TruthfulQA` items, testing the `TBIK` (`2511.17826`) / `BlockLock` (`2611.06977`) **Zero-Shift Chunked-1024 Hypothesis** (`C2 == C0` to `0.0` vs `C3` single-chunk `>512`-token threshold). `Exp10065` cleanly re-runs native `L_pad=1024` Code-Agent complete-service cost (`600` forwards `~28 min`, `<30s` CPU sidecar cold replay, updated 2026 external hardware/Rust map including `TBIK` & `Kani`). Both forbid duplicate top-level counts, stay `<10 MB`, and unit-test full-schema payloads against `adversarial_verify.py --json` (`flag_count==0`).
2. **FR-12 / North Star (Programmatically Digested 100%-Official-3-Split Science-Reasoning Benchmark `allenai/ai2_arc` `ARC-Challenge`, Closing the Final Singleton *Mycelium* Stratum `Expert/Science MCQA k=1 -> k=2`, Plus 16-Benchmark Synthesis `N=4,580`):** `Exp10062` seals `900` strictly unexposed balanced `ARC-Challenge` items using programmatically computed on-disk SHA256 digests (`TRAIN360/CAL240/TEST300`, 2 equal `450`-item `L_pad=512` shards, `0` overlap vs all 51 V823–V846 rosters). `Exp10066`–`Exp10071` collect both shards, admit all `900` items (`<=1e-12`), seal 26 item arms with `SCRC-I` (`2512.12844`), `CTRC` CVaR (`2502.20285`), `BB-CRC`/`RBWA-CRC` (`2509.23007`), `BCEA` 3-way (`2606.16667`), Betting `e-CRC` + Kotte feasibility floor (`2606.29054`), `SLICE`, and `Pure-CAL240` `FST-CP`, and audit official `TEST300` once. `Exp10073` synthesizes all **16 benchmarks (`V828`–`V848`, `N=4,580`)** with **zero singleton *Mycelium* strata**.
3. **FR-06 / FR-11 / FR-05 / FR-08 (Continuous Shifted Self-Learning + Victris `v49_exp10063` + `Kani`-Disciplined Zero-Unsafe 26-Head Pure-Rust Parity):** `Exp10063` advances Victris to `v49_exp10063` (`SCRC-I`, `CTRC`, `TBIK`, `CSA`, 49-gen Conformal Elo under external 1000 ms reply budget only). `Exp10070` runs causal delayed-block FR-11 shifted self-learning (`V840 MMLU-Pro` vs `V845 TruthfulQA -> ARC-Challenge STREAM360`, `KAN-CL`, non-interfering `SCRC-I`/`CTRC`/`CSA`/`BB-CRC`/`BCEA`/`SLICE`/`e-GAI`/`CARE`/`PACE` shadows, E2E-020 exit-73 recovery). `Exp10072` proves `Kani`-disciplined (`2607.01504`), panic-free, zero-unsafe 26-head + `SCRC-I`/`CTRC`/`BB-CRC`/`BCEA`/`e-CRC`/`SLICE` pure-Rust parity (`<=1e-12`, `0` unsafe).

The November 7 north star stays the oracle-distinct verifier. ARC-AGI-3 stays opportunistic and is not scheduled in V848. Generator weights stay frozen.

## Research recorded before experiment design

The V848 scan in [research-references.md](../../research-references.md) checks all eight primary arXiv topics and all six secondary channels on 2026-12-10 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| *TBIK: Deterministic Inference across Tensor Parallel Sizes* ([`arXiv:2511.17826`](https://arxiv.org/abs/2511.17826), ICML 2026) + *LLM-42* (`2601.17768`) + *BlockLock* (`2611.06977`) | TAUTOLOGY-clean 4-cell 2x2 causal factorial verifying Zero-Shift Chunked-1024 (`C2==C0` vs `C3` single-chunk `>512`-token threshold) (`Exp10064`, `Exp10073`); deterministic binary-tree reduction guard in `Exp10063`; external systems map in `Exp10065` | `label_access_count=0`, `generated_tokens=0`, frozen weights and prompts; identifies inference shift without claiming target coverage guarantee |
| *Selective Conformal Risk Control* (`SCRC-I`/`SCRC-T`, [`arXiv:2512.12844`](https://arxiv.org/abs/2512.12844)) & *Conformal Tail Risk Control* (`CTRC` L-statistic CVaR, [`arXiv:2502.20285`](https://arxiv.org/abs/2502.20285)) | Calibration-only PAC selective risk (`SCRC-I`) and upper-tail distortion risk (`CTRC`) alongside `BB-CRC`/`RBWA-CRC` (`2509.23007`), `BCEA` (`2606.16667`), Betting `e-CRC` (`2606.29054`), `SLICE`, and `FST-CP` (`Exp10069`, `Exp10071`, `Exp10072`, `Exp10073`); active controllers in `Exp10063` and non-interfering shadows in `Exp10070` | Calibrated strictly on official `CAL240`; zero `TEST300` threshold tuning; `0.0` shadow interference diff in `Exp10070` |
| *Conformal Selective Acting* (`CSA`, [`arXiv:2605.20270`](https://arxiv.org/abs/2605.20270)) & *When Can Conformal Risk Control Certify LLM Outputs?* ([`arXiv:2606.29054`](https://arxiv.org/abs/2606.29054)) | Anytime-pathwise Ville-type e-process monitor in `Exp10063` and non-interfering online shadow in `Exp10070`; formal feasibility frontier and abstention floor audited across all 16 benchmarks in `Exp10071` and `Exp10073` | Offline `null` in `Exp10063` when `arena-sim` wheel is absent; `0.0` shadow interference diff in `Exp10070` |
| *Kani: A Model Checker for Rust* ([`arXiv:2607.01504`](https://arxiv.org/abs/2607.01504), ASE 2026), `Duchstf/KANELE`, `philtomson/KAN_LUT`, `srigas/jaxKAN`, Extropic `Z1`/`THRML`/`Torx`, Logical Intelligence `Kona` | Panic-free, checked-indexing, zero-unsafe 26-head pure-Rust parity contract in `Exp10072`; updated 2026 external hardware/Rust map in `Exp10065` | External leads only; zero local FPGA, ASIC, NPU, or TSU speedup claims; zero `unsafe` Rust |

## Architecture

```mermaid
flowchart TD
  O["Retained 17 passed scientific assets: Exp9774 L_pad=512 + Exp9981 L_pad=1024 + all 15 transfer head authorities (Exp10040 Code-Agent through Exp9799 General) + Exp10041 online + 15 sealed audits + Exp10044 + Exp10049 + Exp10060"]
  P["Validation Gate Policy (current_milestone_only_v1) + Programmatic On-Disk SHA256 + Nested run_spec/shard_spec Anti-TAUTOLOGY + <10MB Sidecars + Fast CPU Cold Replay"]
  C["Exp10061: V848 14-task contract, V780-V847 isolation, read-only historical_contract_inputs.py, retain 17 passed upstream assets + 15 sealed audits"]
  A["Exp10062: Seal 900 unexposed allenai/ai2_arc ARC-Challenge items (programmatic on-disk digests, 100% official train/val/test TRAIN360/CAL240/TEST300, 2x450 shards, 0 overlap, vault unopened)"]
  V["Exp10063: Victris v49 SCRC-I (2512.12844), CTRC CVaR (2502.20285), TBIK Guard (2511.17826), CSA Ville e-process (2605.20270), 49-Gen Conformal Elo"]
  F["Exp10064: TAUTOLOGY-Clean <10MB 4-Cell 2x2 Causal Factorial L_pad vs n_batch/n_ubatch on 100 TruthfulQA items (800 fwds ~15m, verifying Zero-Shift Chunked-1024 C2==C0 vs C3)"]
  K["Exp10065: TAUTOLOGY-Clean Native L_pad=1024 Code-Agent Complete-Service Cost (3 GPU1 procs, 600 fwds ~28m, <30s CPU cold replay, 0.0 drift, 100% parity, TBIK/Kani HW/Rust map)"]
  SA["Exp10066: ARC-Challenge Shard A (nested shard_spec 0:450, 902 GPU1 L_pad=512 fwds, 45 .npy pairs, sidecar resume, zero TAUTOLOGY)"]
  SB["Exp10067: ARC-Challenge Shard B (nested shard_spec 450:900, 902 GPU1 L_pad=512 fwds, 45 .npy pairs, sidecar resume, zero TAUTOLOGY)"]
  M["Exp10068: Admit all 900 ARC-Challenge items + 90-pair float64 recompute (<=1e-12) + CGM/Semantic/Spilled/CORTEX/GURI/SHARS/PACE/BCEA/SCRC-I/CTRC features (label_access_count=0)"]
  S["Exp10069: 26 prospective ARC-Challenge item heads (10 in-domain + 16 zero-shot from 15 authorities) + SCRC-I + CTRC CVaR + BB-CRC/RBWA-CRC + BCEA 3-way + Betting e-CRC + SLICE + Pure-CAL240 FST-CP"]
  L["Exp10070: TAUTOLOGY-clean FR-11 shifted self-learning (MMLU-Pro vs TruthfulQA -> ARC-Challenge STREAM360, KAN-CL, SCRC-I/CTRC/CSA/BB-CRC/BCEA/SLICE/e-GAI/CARE/PACE shadows, E2E-020 exit-73 recovery)"]
  E["Exp10071: One-shot sealed official ARC-Challenge TEST300 audit (N=300, 10k bootstrap, seed=10062) + combined_rich fusion + CGM + SCRC-I/CTRC/BB-CRC/e-CRC/FST-CP + BCEA + 15-source transfer"]
  R["Exp10072: Kani-disciplined zero-unsafe pure-Rust 26-head + SCRC-I + CTRC + BB-CRC + BCEA + e-CRC + SLICE + FST-CP parity (<=1e-12 on 900 items, 0 unsafe)"]
  X["Exp10073: Dedicated 16-Benchmark Cross-Domain, Cross-Length, 4-Cell Causal-Factorial & Energy-Fusion Synthesis (V828-V848, N=4,580, ZERO singleton Mycelium strata, 16x16 transfer)"]
  Z["Exp10074: Unconditional 14-outcome V848 capstone reconciliation (milestone==2026.12.848, G1-G4, V789-V847 lineage count 59, V849 boundaries)"]
  P --> C
  O --> C
  C --> A
  C --> F
  C --> K
  C --> SA
  C --> SB
  A --> SA
  A --> SB
  A --> M
  SA --> M
  SB --> M
  M --> S --> E
  M --> L --> E
  C -. "static & 15-source transfer authorities" .-> S
  C -. "online & MMLU-Pro/TruthfulQA authorities" .-> L
  M --> R
  S --> R
  C --> X
  F --> X
  K --> X
  E --> X
  F --> Z
  K --> Z
  E --> Z
  R --> Z
  X --> Z
  V --> Z
  C --> Z
```

Labels stay strictly outside model inputs. `Exp10062` seals `allenai/ai2_arc` `ARC-Challenge` `TRAIN360/CAL240/TEST300` roles before evaluator vault materialization; `Exp10064`–`Exp10070` and `Exp10072` keep all `TEST` vaults strictly unopened; `Exp10071` opens `TEST300` labels once after authenticating `Exp10069` and `Exp10070` seals; and `Exp10073` reads only published sealed audit JSONs plus `Exp10029`/`Exp10064`/`Exp10065` with `label_access_count=0`. All four GPU tasks (`Exp10064`, `Exp10065`, `Exp10066`, `Exp10067`) run teacher-forced forward passes and generate zero tokens.

## Phase 1 — Read-Only V848 Contract, Programmatically Digested `ARC-Challenge` Cohort Authority, and Victris v49 (`Exp10061`–`Exp10063`)

`Exp10061` qualifies the 14-task V848 (`2026.12.848`) contract, isolates V780–V847 data-driven in `v848-contract-inputs.json` without modifying `historical_contract_inputs.py`, directly retains all 17 passed upstream scientific assets (`Exp9774` `L_pad=512` runtime, `Exp9981` `L_pad=1024` runtime, plus all 15 passed transfer head authorities `Exp10040` Code-Agent through `Exp9799` General) plus `Exp10041`, all 15 prior sealed audits, `Exp10044`, `Exp10049`, and `Exp10060` while keeping V847 `Exp10048` and `Exp10050`–`Exp10059` strictly diagnostic-only.

`Exp10062` seals `900` completely unexposed unique-question balanced `allenai/ai2_arc` (`ARC-Challenge`) science-reasoning items (`<=512` `Qwen3.8-27B` tokens, programmatically verified on-disk SHA256 digests fixing V847 `Exp10048`'s 3-char `train` typo, 100% official 3-way split `TRAIN360/CAL240/TEST300`, `0` overlap vs all 51 V823–V846 rosters, 2 equal `450`-item shards, sealed `TEST300` vault), closing the final *Mycelium* singleton stratum (`Expert/Science MCQA k=1 -> k=2`).

`Exp10063` advances FR-11 continuous self-learning in Victris from `v48_exp10049` to `v49_exp10063` with `SCRC-I` (`2512.12844`), `CTRC` L-statistic CVaR tail-risk control (`2502.20285`), `TBIK` deterministic binary-tree reduction guard (`2511.17826`), `CSA` anytime-valid Ville e-process (`2605.20270`), and 49-generation Conformal Elo under the external 1000 ms reply budget only.

## Phase 2 — TAUTOLOGY-Clean Decoupled GPU1 Closures (`Exp10064`–`Exp10065`) and 2-Shard `L_pad=512` `ARC-Challenge` Logits & 900-Item Admission (`Exp10066`–`Exp10068`)

`Exp10064` executes Carnot's TAUTOLOGY-clean, `<10 MB`-compact 4-cell 2x2 causal factorial disentanglement (`C0=(512,512)`, `C1=(512,1024)`, `C2=(1024,512)`, `C3=(1024,1024)`, fixed `n_ctx=2048`, `800` live forwards `~15 min`, `label_access_count=0`) on the exact same `100` `TruthfulQA` items from `Exp10029`, causally verifying the `TBIK`/`BlockLock` Zero-Shift Chunked-1024 Hypothesis (`C2 == C0` vs `C3` single-chunk `>512`-token threshold).

`Exp10065` benchmarks TAUTOLOGY-clean native `flash_attn=True` `L_pad=1024` complete-service cost on the first 100 `lettucedetect-code-agent` `TEST180` items across 3 fresh GPU1 processes (`600` live forwards `~28 min`, `0.0` drift, `100%` parity vs `Exp10040`/`Exp10044`, shared-prep A/B `0.0` diff, adaptation/guard overhead vs `Exp10041`, fast `<30s` CPU sidecar cold replay, updated 2026 external hardware/Rust map including `TBIK` and `Kani`).

`Exp10066` and `Exp10067` collect nested-`shard_spec` TAUTOLOGY-clean `L_pad=512` GPU1 shards (`0:450` and `450:900`; `902` live forwards and `45` raw `.npy` pairs per shard, `0.0` spot-check error, sidecar atomic resume `0.0` diff, `label_access_count=0`). `Exp10068` admits all `900` items, cold-recomputes all `90` raw `.npy` pairs in float64 (`<=1e-12`), derives all features with `label_access_count=0`, and publishes hashed static and online views.

## Phase 3 — `ARC-Challenge` 26-Head Prospective Static & 15-Source Transfer + `SCRC-I`/`CTRC`/`BB-CRC`/`BCEA`, FR-11 Shifted Self-Learning, and Sealed Official `TEST300` Audit (`Exp10069`–`Exp10071`)

`Exp10069` fulfills the `Energy-Based Calibrated-Decision Training Floor` on official `TRAIN360/CAL240`, sealing 26 prospective item arms (10 in-domain + 16 unchanged zero-shot heads from all 15 retained authorities) with `SCRC-I` (`2512.12844`), `CTRC` L-statistic CVaR (`2502.20285`), `BB-CRC`/`RBWA-CRC` (`2509.23007`), `BCEA` 3-way abstention (`2606.16667`), Betting `e-CRC` (`2606.29054`), `SLICE` (`2610.13855`), and `Pure-CAL240` `FST-CP` (`n_min=29`) strictly before `TEST300` access.

`Exp10070` runs TAUTOLOGY-clean causal delayed-block FR-11 shifted continuous self-learning (`V840 MMLU-Pro` vs `V845 TruthfulQA -> ARC-Challenge STREAM360`, 12 blocks of 30) with `KAN-CL`, non-interfering `SCRC-I`/`CTRC`/`CSA`/`BB-CRC`/`BCEA`/`SLICE`/`e-GAI`/`CARE`/`PACE` shadows (`0.0` diff), and real E2E-020 exit-73 crash recovery (`0.0` diff).

`Exp10071` authenticates `Exp10069` and `Exp10070` seals before opening `Exp10062`'s official `test-00000` `TEST300` vault once (`N=300`, 10,000 draws, `seed=10062`), auditing Science-MCQA `GAP-ORACLE-DISTINCT`, Incremental Energy Fusion (`combined_rich` vs `probability_length_rich`), symmetric `CGM`, `SCRC-I`/`CTRC`/`BB-CRC`/`RBWA-CRC` vs Betting `e-CRC` + Kotte feasibility floor vs `Pure-CAL240` `FST-CP`, `BCEA` 3-way policy, `SLICE`, `TRACT` length tertiles, 15-source transfer, and shifted self-learning.

## Phase 4 — `Kani`-Disciplined Zero-Unsafe 26-Head Pure-Rust Parity, Dedicated 16-Benchmark Synthesis (`N=4,580`), and Unconditional V848 Capstone (`Exp10072`–`Exp10074`)

`Exp10072` implements TAUTOLOGY-clean, `Kani`-disciplined panic-free (`2607.01504`), zero-unsafe `crates/carnot-core/src/bin/contrastive_energy_10072.rs` (FR-05/FR-08/NFR-01/NFR-02) scoring all `900` admitted `ARC-Challenge` items across all 26 item heads + `SCRC-I` + `CTRC` + `BB-CRC`/`RBWA-CRC` + `BCEA` + Betting `e-CRC` + `SLICE` + `Pure-CAL240` `FST-CP` (`<=1e-12` float64 parity, `100%` decision agreement, `0` unsafe).

`Exp10073` executes a dedicated, pure-CPU, read-only, SHA256-authenticated **16-benchmark cross-domain, cross-length, 4-cell causal-factorial & incremental energy-fusion synthesis (`V828`–`V848`, `N=4,580` sealed `TEST` items)** integrating `Exp10042` (`lettucedetect-code-agent`) and `Exp10071` (`ARC-Challenge`), eliminating all singleton *Mycelium* strata (`singleton_mycelium_strata_count=0`), incorporating `Exp10064`'s TAUTOLOGY-clean 4-cell 2x2 causal factorial (`TBIK`/`BlockLock` Zero-Shift `C2`) and `Exp10065`'s Code-Agent native cost, synthesizing `combined_rich` (`k=14`), `CGM` (`k=5`), 3-way Span-FDR (`k=4`), `SCRC-I`/`CTRC`/`BB-CRC`/`e-CRC`/`BCEA`/`FST-CP` frontiers + Kotte feasibility floor, leave-one-out sensitivity, and the 16x16 transfer matrix with `label_access_count=0`.

`Exp10074` unconditionally reconciles all 14 V848 outcomes (`Exp10061`–`Exp10074`), recomputes stable G1–G4 via `scripts/publication_gate.py --json`, preserves V789–V847 lineage read-only (`historical_lineage_count=59`), integrates `Exp10063`, `Exp10064`, `Exp10065`, `Exp10071`, `Exp10072`, and `Exp10073`, asserts `milestone == "2026.12.848"`, exact `task_id`, and integer `random_seed` on every row, enforces `<10 MB` primary JSON via hashed sidecars, and freezes honest continuation boundaries for V849.

## Complete cost and hardware requirements

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 24-thread / 125 GiB host: current-milestone gating checks first under `current_milestone_only_v1` with `historical_contract_inputs.py` read-only, direct-import strict `mypy`, and AST import inspection, then bounded non-blocking `health_run`; 90-pair float64 recompute, 26-arm + `SCRC-I`/`CTRC`/`BB-CRC`/`BCEA`/`e-CRC`/`SLICE` fitting, 10,000-draw paired bootstrap, 16-benchmark DerSimonian-Laird meta-synthesis, real E2E-020 exit-73 recovery, and owned Rust `cargo build --release`/`test`/`clippy`. |
| Private disk | At least 15 GiB free for 90 fresh `L_pad=512` `ARC-Challenge` raw dual-pass `.npy` logit pairs, 4-cell 2x2 causal factorial sidecars, native Code-Agent cost receipts, compact checkpoint sidecars, hashed artifacts, Rust build artifacts, and logs. |
| Dual RTX 3090 24 GB (GPU1) | Verify CUDA offload under exclusive `GpuLease`. Four right-sized GPU1 tasks (`Exp10064` 4-cell factorial `800` fwds `~15m`, `Exp10065` Code-Agent native cost `600` fwds `~28m`, `Exp10066`–`Exp10067` `ARC-Challenge` Shards A/B `902` fwds `~16.7m` each; `CUDA_VISIBLE_DEVICES=1`, `generated_tokens=0`) stay >1,600s below the 3300s safety deadline and log task-linked `gpu_telemetry`, `gpu_monitor_available`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, and structured dict `phase_timings_s`. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`, `architecture=qwen35`, `sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169`); pin GGUF, embedded tokenizer, and `libggml-*.so` hashes; `generated_tokens=0` across all four GPU tasks (`Exp10064`–`Exp10067`). |
| Victris `arena-sim` wheel | Optional local wheel; absent wheel qualifies `Exp10063` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`). |
| KV260 / PolarFire / GateMate / Wishlist | Preserve existing KV260 `k_max<=5`, PolarFire Linux CPU, and unchanged GateMate JTAG blocker. `TBIK`, `Kani`, `LLM-42`, `BlockLock`, `2607.00170`, `2508.17440`, `2512.18921`, `Duchstf/KANELE`, `philtomson/KAN_LUT`, `srigas/jaxKAN`, Extropic `Z1`/`THRML`/`Torx`, Logical Intelligence `Kona`, NPU, and larger FPGAs stay external leads with zero local speedup claims. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at each phase boundary, before and after minute-scale calls, and inside long loops (`<=60s` heartbeat) so every silence gap stays below 600 seconds. Files over 200 lines must be written in chunks of at most 200 lines with progress messages between calls. Each task stops measurement by 3300 seconds, reserving 1200 seconds for verification and 300 seconds for publication within the 4800-second hard cap. Every task obeys `gate_policy = current_milestone_only_v1`, keeps `historical_contract_inputs.py` unmodified, imports helpers directly from defining modules for strict `mypy`, uses AST import inspection, explicitly asserts `milestone=="2026.12.848"`, exact `task_id`, exact `experiment_id`, integer `random_seed`, `sha256` `reproducibility_checksum`, and all four severity branches of unified `verifier_check` in owned tests, initializes fine-grained execution phase clocks strictly at runner entry, emits explicit `target_model` provenance, structured dict `phase_timings_s`, `task_timestamps`, `task_clock_reference`, and `runner_identity`, and records required field `health_run`. Every GPU task (`Exp10064`–`Exp10067`) nests planned budgets inside `run_spec`/`shard_spec` (forbidding duplicate top-level scalar counts), offloads bulky tables to hashed sidecars (`<10 MB` primary JSON), and unit-tests BOTH its full-schema production-count completed `model_load_no_generation` payload (`flag_count==0`) and its `blocked_*` `blocked_no_run` payload against `scripts/adversarial_verify.py --json`.

`Exp10061` (contract) uses Claude Opus (`max_turns=100`). Formulaic `ARC-Challenge` Shards A/B, 900-item admission, and `Kani`-disciplined zero-unsafe 26-head pure-Rust parity (`Exp10066`, `Exp10067`, `Exp10068`, `Exp10072`) use Codex `gpt-6.1-sol`. `ARC-Challenge` cohort authority, Victris v49, 4-cell causal factorial, native Code-Agent cost, prospective static/15-source transfer, shifted self-learning, sealed official `TEST300` audit, dedicated 16-benchmark synthesis, and capstone reconciliation (`Exp10062`, `Exp10063`, `Exp10064`, `Exp10065`, `Exp10069`, `Exp10070`, `Exp10071`, `Exp10073`, `Exp10074`, each `max_turns=50`) use Claude Sonnet. All four GPU tasks declare `unsloth/Qwen3.8-27B-GGUF` with `model_load_no_generation` (`generated_tokens=0`); all ten CPU tasks declare `no_model_load` and `MODEL_SPECS: []` with explicit `target_model`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp10061`, `Exp10063`, and `Exp10074` have no structured upstream gate.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp10061-contract | None; authenticate own inputs |
| exp10062-ai2science-cohort-authority | exp10061-contract.contract_ready_score |
| exp10063-victris-scrc-ctrc-tbik | None; authenticate own inputs |
| exp10064-causal-factorial-pad-vs-batch | exp10061-contract.v826_runtime_retained_score; exp10061-contract.v842_pad1024_runtime_retained_score; exp10061-contract.v845_truthfulqa_heads_retained_score |
| exp10065-codeagent-native-service-cost | exp10061-contract.v842_pad1024_runtime_retained_score; exp10061-contract.v846_codeagent_heads_retained_score; exp10061-contract.v846_codeagent_online_retained_score |
| exp10066-ai2science-logits-a | exp10061-contract.v826_runtime_retained_score; exp10062-ai2science-cohort-authority.ai2science_cohort_authority_ready_score |
| exp10067-ai2science-logits-b | exp10061-contract.v826_runtime_retained_score; exp10062-ai2science-cohort-authority.ai2science_cohort_authority_ready_score |
| exp10068-ai2science-admission | exp10062-ai2science-cohort-authority.ai2science_cohort_authority_ready_score; exp10066-ai2science-logits-a.ai2science_logits_a_ready_score; exp10067-ai2science-logits-b.ai2science_logits_b_ready_score |
| exp10069-ai2science-prospective-energy | exp10068-ai2science-admission.ai2science_admission_ready_score; exp10061-contract.static_methods_ready_score; exp10061-contract.v846_codeagent_heads_retained_score; exp10061-contract.v845_truthfulqa_heads_retained_score; exp10061-contract.v844_wiki_heads_retained_score; exp10061-contract.v842_acl_heads_retained_score; exp10061-contract.v840_mmlupro_heads_retained_score; exp10061-contract.v838_nlifever_heads_retained_score; exp10061-contract.v837_tool_heads_retained_score; exp10061-contract.v836_readme_heads_retained_score; exp10061-contract.v835_summ_heads_retained_score; exp10061-contract.v834_gsmplus_heads_retained_score; exp10061-contract.v833_prmbench_heads_retained_score; exp10061-contract.v831_fever_heads_retained_score; exp10061-contract.v830_qa_heads_retained_score; exp10061-contract.v829_dialogue_heads_retained_score; exp10061-contract.v828_general_heads_retained_score |
| exp10070-ai2science-shifted-self-learning | exp10068-ai2science-admission.ai2science_admission_ready_score; exp10061-contract.online_methods_ready_score; exp10061-contract.v840_mmlupro_heads_retained_score; exp10061-contract.v845_truthfulqa_heads_retained_score |
| exp10071-ai2science-decision-audit | exp10068-ai2science-admission.ai2science_admission_ready_score; exp10069-ai2science-prospective-energy.ai2science_static_predictions_ready_score; exp10070-ai2science-shifted-self-learning.ai2science_online_predictions_ready_score |
| exp10072-ai2science-rust-parity | exp10068-ai2science-admission.ai2science_admission_ready_score; exp10069-ai2science-prospective-energy.ai2science_static_predictions_ready_score |
| exp10073-sixteen-benchmark-regime-synthesis | exp10061-contract.contract_ready_score; exp10064-causal-factorial-pad-vs-batch.causal_factorial_shift_ready_score; exp10065-codeagent-native-service-cost.service_cost_ready_score; exp10071-ai2science-decision-audit.ai2science_audit_complete_score |
| exp10074-capstone | None; authenticate own inputs |

## Task contract

Exactly 14 tasks, Exp10061 through Exp10074, in this exact order. Each path is a distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp10061-contract | results/experiment_10061_v848_contract.json |
| 2 | 1 | exp10062-ai2science-cohort-authority | results/experiment_10062_v848_ai2science_cohort_authority.json |
| 3 | 1 | exp10063-victris-scrc-ctrc-tbik | results/experiment_10063_v848_victris_scrc_ctrc_tbik.json |
| 4 | 2 | exp10064-causal-factorial-pad-vs-batch | results/experiment_10064_v848_causal_factorial_pad_vs_batch.json |
| 5 | 2 | exp10065-codeagent-native-service-cost | results/experiment_10065_v848_codeagent_native_service_cost.json |
| 6 | 2 | exp10066-ai2science-logits-a | results/experiment_10066_v848_ai2science_logits_a.json |
| 7 | 2 | exp10067-ai2science-logits-b | results/experiment_10067_v848_ai2science_logits_b.json |
| 8 | 2 | exp10068-ai2science-admission | results/experiment_10068_v848_ai2science_admission.json |
| 9 | 3 | exp10069-ai2science-prospective-energy | results/experiment_10069_v848_ai2science_prospective_energy.json |
| 10 | 3 | exp10070-ai2science-shifted-self-learning | results/experiment_10070_v848_ai2science_shifted_self_learning.json |
| 11 | 3 | exp10071-ai2science-decision-audit | results/experiment_10071_v848_ai2science_decision_audit.json |
| 12 | 4 | exp10072-ai2science-rust-parity | results/experiment_10072_v848_ai2science_rust_parity.json |
| 13 | 4 | exp10073-sixteen-benchmark-regime-synthesis | results/experiment_10073_v848_sixteen_benchmark_regime_synthesis.json |
| 14 | 4 | exp10074-capstone | results/experiment_10074_v848_capstone.json |

## Embedded execution YAML contract

```yaml
milestone: 2026.12.848
milestone_title: V847 Retained Dual Runtimes (Exp9774 L_pad=512 & Exp9981 L_pad=1024) & 15-Source Transfer Heads (Exp10040
  Code-Agent through Exp9799 General), TAUTOLOGY-Clean Decoupled GPU1 Closures (4-Cell 2x2 Causal Factorial Verifying TBIK/BlockLock
  Zero-Shift Chunked-1024 C2==C0 vs C3 [2511.17826/2601.17768/2611.06977] & Native L_pad=1024 Code-Agent Cost with Fast CPU
  Cold Replay), Programmatically Digested 100%-Official-3-Split Science-Reasoning Authority (allenai/ai2_arc ARC-Challenge,
  900 Balanced Items, 0 Overlap, Closing Final Mycelium Singleton Expert/Science MCQA k=1->2), 2-Shard L_pad=512 Logits &
  900-Item Admission, Sealed Official TEST300 Audit with SCRC-I (2512.12844) + CTRC Tail-Risk (2502.20285) + BB-CRC/RBWA-CRC
  (2509.23007) + BCEA (2606.16667) + Betting e-CRC + SLICE + combined_rich Fusion, Shifted Self-Learning (MMLU-Pro vs TruthfulQA
  -> ARC-Challenge + CSA 2605.20270), Kani-Disciplined Zero-Unsafe 26-Head Pure-Rust Parity (2607.01504), 16-Benchmark Synthesis
  (V828-V848, N=4,580, Zero Singleton Strata), and Victris v49 (SCRC-I / CTRC / TBIK / CSA)
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp10061-contract
  title: 'Exp10061: Qualify 14-task V848 contract with read-only historical_contract_inputs.py (V780-V847 isolation), programmatic
    on-disk SHA256 verification, nested-run_spec/shard_spec TAUTOLOGY & SUBSTRATE_CLASS_MISMATCH guards, runner-entry dict
    phase_timings_s, unified verifier_check, explicit random_seed/checksum, and retain 17 passed upstream scientific assets
    (Exp9774 L_pad=512 + Exp9981 L_pad=1024 + all 15 passed transfer head authorities Exp10040 Code-Agent through Exp9799
    General) plus all 15 prior sealed audits, Exp10041 online authority, Exp10044 Rust parity, Exp10049 Victris v48, and V847
    Exp10060 lineage'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.848
  deliverable: results/experiment_10061_v848_contract.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  prompt: "CONTEXT:\nV847 (2026.12.847) ran 6 experiments in 89.0 min (results/operational_retro_2026_12_847.json, sha256:7e70d34a21c5b31bf4cad89c4a50f825490ff36afa222ba8bbfd6148fa6bf16b):\n\
    - Passed cleanly: Exp10047 contract (sha256:b219f6322df14121ab6cc89057488d256e044f2b1491a76d1f25f18af692795e, positive),\
    \ Exp10049 Victris v48 (sha256:fda79f9c46627f883dd38c6c86d581beb42077cdf8273a7d2b214dd0cea1ee76, max_tick_ms=0.7316, offline\
    \ null), and Exp10060 capstone (sha256:c65cce10e396f44183fa4e0cb9994c8fb564ffb78e32a57157e164749a7c29e9, reconciliation_ready_score=1,\
    \ G1-G4 all true, unmet_gates=[], historical_lineage_count=58, blocked_v847_upstream_reconciliation).\n- Diagnostic-only\
    \ V847 mechanical defects (fixed in V848):\n  1. Exp10048 (sha256:d116f027f53e695eaa3dadb67e07f0a863b0e5faf1b44bbca0cea26007cd80a7)\
    \ blocked on a 3-character hand-transcribed SHA256 typo in ARC-Challenge train parquet (55c6 vs actual on-disk 916c),\
    \ cascade-blocking Exp10052 (sha256:f246b3b054bda961a2fc08b635eff6f8b1fdc68c5b5fee7e33bfa20264f78b0c), Exp10053 (sha256:ac55a1b052c14556bacee67d54db6b02b9cb9e3ad5645beed6341e080e6b29b5),\
    \ and Exp10054-Exp10059.\n  2. Exp10050 (sha256:61ce9f915bfd6b1c2f2d2cff2db7b8be2f54906fec81bd04d4cef93ca5628250, 12.1\
    \ MB) and Exp10051 (sha256:13d8ea81e9e2e01f86bcb2f58b35963d14669abc183dc143539926a88ee285cd) completed all 800 and 600\
    \ live GPU1 forwards cleanly (0.0 drift, 100% owned coverage) and flagged CRITICAL: TAUTOLOGY solely for emitting equal\
    \ top-level requested_live_forwards and total_live_forwards.\n\nPreserved V847 assets on disk:\n- openspec/change-proposals/research-roadmap-v847-preserved-20261210.md\
    \ (sha256:50aaf6ec022470156643f9c554a9deeb8ad22cd08ecb4f961aa5714f7c524b64)\n- openspec/change-proposals/research-roadmap-v847-queue-preserved-20261210.yaml\
    \ (sha256:84670b44cab820fbda477826d2e8537796133aef07a800bb5980b71b3503e0a2)\n- openspec/change-proposals/v847-contract-inputs.json\
    \ (sha256:7a66c69460c3deb4dadbfd1b735bcf6fbe329d6097003f096c72a4aa7dfa849d)\n- openspec/change-proposals/v847-capstone-inputs.json\
    \ (sha256:838d459fbbc1cf9db1719604b96073b385333f3a7e9eb24958bbdb892273590f)\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v847_contract.py\
    \ (READ-ONLY passed V847 reference)\n- python/carnot/reporting/v847_contract_evidence.py (READ-ONLY passed V847 reference)\n\
    - scripts/experiments/experiment_10047_v847_contract.py (READ-ONLY)\n- tests/python/test_v847_contract_10047.py (READ-ONLY)\n\
    - openspec/change-proposals/v847-contract-inputs.json (READ-ONLY)\n\nTASK:\nQualify the 14-task V848 (2026.12.848, Exp10061-Exp10074)\
    \ contract, isolate V780-V847 data-driven in openspec/change-proposals/v848-contract-inputs.json without modifying python/carnot/reporting/historical_contract_inputs.py,\
    \ and directly retain all 17 passed upstream scientific assets (Exp9774 L_pad=512 runtime + Exp9981 L_pad=1024 runtime\
    \ + all 15 passed transfer head authorities Exp10040 Code-Agent through Exp9799 General) plus Exp10041 online authority,\
    \ all 15 prior sealed audits (Exp9801 through Exp10042), Exp10044 Rust parity, Exp10049 Victris v48, and V847 Exp10060\
    \ lineage while keeping V847 Exp10048 and Exp10050-Exp10059 strictly diagnostic-only.\n\nCreate ONLY new V848-owned files:\n\
    - openspec/capabilities/v848-contract-10061/spec.md\n- openspec/change-proposals/v848-contract-inputs.json\n- python/carnot/reporting/v848_contract.py\n\
    - python/carnot/reporting/v848_contract_evidence.py\n- scripts/experiments/experiment_10061_v848_contract.py\n- tests/python/test_v848_contract_10061.py\n\
    \nVALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):\n- Gating checks cover\
    \ ONLY files created or modified by THIS task plus existing tests that directly import a modified module (discovered via\
    \ AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any pre-existing shared\
    \ module.\n- Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure,\
    \ and every timeout). health_run never changes a gate, verdict, or readiness score.\n- Wall-clock timing is a reported\
    \ measurement only (never assert timing in new tests; external Victris 1000 ms reply budget is the sole timing gate).\n\
    - Emit gate_policy = \"current_milestone_only_v1\", verdict_class (one of positive|circular_positive|null|blocked|disqualified|partial;\
    \ never emit partial for external upstream blocks), per_unit_rows (non-empty list of per-unit metrics alongside rows),\
    \ gate_check_summary, health_run, integer random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s\
    \ (initialized at runner entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle\
    \ = false.\n\nLIVENESS, CHUNKING, AND STE100 DISCIPLINE:\n- Flush a timestamped progress line (`print(..., flush=True)`)\
    \ at EVERY phase boundary, BEFORE and AFTER every minute-scale call (model load, inference cell, pytest, cold replay,\
    \ cargo build, subprocess), and inside every loop at <=60s heartbeat intervals so no silence gap ever approaches 600s.\n\
    - Write any file over ~200 lines in multiple chunks of <=200 lines with a flushed progress message between writes so no\
    \ single tool call stalls.\n- Stop measurement by 3300s to reserve 1200s for owned verification and 300s for publication\
    \ inside the 4800s hard cap.\n- Write all new prose, docstrings, comments, and spec text in Simplified Technical English\
    \ (STE100-spirit: short active sentences, <=20 words per instruction, plain words, no emojis).\n- Owned unit tests MUST\
    \ explicitly assert: milestone == \"2026.12.848\", exact task_id, exact experiment_id, integer random_seed, sha256 reproducibility_checksum,\
    \ unified verifier_check across all four severity branches (clean -1, info-only 0, warn 1, crit 2), direct imports from\
    \ defining modules (strict mypy --strict clean, zero implicit re-exports), and 100.0% owned statement coverage.\n\nCONCRETE\
    \ STEPS:\n1. Emit a flushed progress line (`print(\"[exp10061] phase=...\", flush=True)`) at every phase boundary, before\
    \ and after every minute-scale subprocess, and between every <=200-line file-write chunk.\n2. Read the V847 contract references\
    \ and verify exact byte-for-byte parity between the active V848 YAML and openspec/change-proposals/research-roadmap-vNEXT.md\
    \ for all 14 ordered task objects (Exp10061-Exp10074).\n3. Write openspec/capabilities/v848-contract-10061/spec.md (REQ-V848-CONTRACT-1..6,\
    \ SCENARIO-V848-CONTRACT-1..6) and openspec/change-proposals/v848-contract-inputs.json isolating V780-V847 hashes and\
    \ authenticating all 17 retained passed upstream assets + Exp10041 online + 15 sealed audits + Exp10044 + Exp10049 + Exp10060\
    \ (marking V847 Exp10048 and Exp10050-Exp10059 strictly diagnostic-only).\n4. Implement python/carnot/reporting/v848_contract_evidence.py,\
    \ python/carnot/reporting/v848_contract.py, and scripts/experiments/experiment_10061_v848_contract.py keeping historical_contract_inputs.py\
    \ untouched. Verify every V848 task's gated_on field matches its upstream prompt's REQUIRED ARTIFACT FIELDS.\n5. Write\
    \ tests/python/test_v848_contract_10061.py covering 100.0% of owned statements, milestone/task_id/experiment_id/random_seed/reproducibility_checksum\
    \ assertions, all 4 severity branches of unified verifier_check, and outside-checkout cold replay.\n6. Run owned gating\
    \ checks (AST importer check, pytest with 100.0% owned coverage, ruff check/format, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json, scripts/verdict_row_consistency_lint.py), run bounded\
    \ post-gate non-blocking health_run (<=300s), and publish results/experiment_10061_v848_contract.json.\n\nREQUIRED ARTIFACT\
    \ FIELDS:\nexperiment_id (10061), task_id (\"exp10061-contract\"), milestone (\"2026.12.848\"), gate_policy (\"current_milestone_only_v1\"\
    ), honest_verdict, verdict_class, random_seed (10061), reproducibility_checksum, inference_substrate, inference_substrate_class\
    \ (\"no_model_load\"), MODEL_SPECS ([]), target_model, verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference,\
    \ runner_identity, health_run, contract_ready_score, replay_authority_ready_score, source_ready_score, static_methods_ready_score,\
    \ online_methods_ready_score, v826_runtime_retained_score, v842_pad1024_runtime_retained_score, v846_codeagent_heads_retained_score,\
    \ v846_codeagent_online_retained_score, v845_truthfulqa_heads_retained_score, v844_wiki_heads_retained_score, v842_acl_heads_retained_score,\
    \ v840_mmlupro_heads_retained_score, v838_nlifever_heads_retained_score, v837_tool_heads_retained_score, v836_readme_heads_retained_score,\
    \ v835_summ_heads_retained_score, v834_gsmplus_heads_retained_score, v833_prmbench_heads_retained_score, v831_fever_heads_retained_score,\
    \ v830_qa_heads_retained_score, v829_dialogue_heads_retained_score, v828_general_heads_retained_score, sealed_fifteen_audit_references,\
    \ diagnostic_v847_references, full_task_objects, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\n\
    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10061_v848_contract.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.\n"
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
- id: exp10062-ai2science-cohort-authority
  title: 'Exp10062: Seal 900 completely unexposed unique-question balanced allenai/ai2_arc ARC-Challenge science-reasoning
    items (<=512 Qwen3.8-27B tokens, programmatically authenticated on-disk parquet digests fixing V847 Exp10048''s 3-char
    train typo, 100% official 3-way split: TRAIN360 from official train, CAL240 from official validation, TEST300 from official
    test, closest-length pairing, 0 shingle overlap vs all 51 V823-V846 rosters, 2 equal 450-item shards, sealed TEST300 evaluator
    vault) closing the final Mycelium singleton stratum (Expert/Science MCQA k=1->2)'
  phase: 1
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.848
  deliverable: results/experiment_10062_v848_ai2science_cohort_authority.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10061-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  prompt: "CONTEXT:\nAcross Carnot's 15 sealed benchmarks (V828-V846), every Mycelium typology stratum except Expert/Science\
    \ MCQA now has k>=2 benchmarks. Expert/Science MCQA remains a singleton k=1 (V840 TIGER-Lab/MMLU-Pro).\nIn V847, Exp10048\
    \ (sha256:d116f027f53e695eaa3dadb67e07f0a863b0e5faf1b44bbca0cea26007cd80a7) blocked solely because the V847 prompt hand-transcribed\
    \ 55c6 instead of 916c in train-00000-of-00001.parquet's SHA256.\nBelow are the exact programmatically computed on-disk\
    \ digests for cached allenai/ai2_arc (ARC-Challenge, snapshot 210d026faf9955653af8916fad021475a3f00453):\n- Official test-00000-of-00001.parquet\
    \ (1,172 raw rows, 203,808 bytes, sha256:62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9) -> 100% official\
    \ test TEST300 (150 correct + 150 closest-length incorrect).\n- Official validation-00000-of-00001.parquet (299 raw rows,\
    \ 55,743 bytes, sha256:395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05) -> 100% official validation CAL240\
    \ (120 correct + 120 closest-length incorrect).\n- Official train-00000-of-00001.parquet (1,119 raw rows, 189,909 bytes,\
    \ sha256:e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb) -> 100% official train TRAIN360 (180 correct\
    \ + 180 closest-length incorrect).\nFrozen Qwen3.8-27B GGUF (vocab_only=True, sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169)\
    \ authenticates the tokenizer without GPU load.\nThis delivers Carnot's first 100%-official-3-split benchmark (900 balanced\
    \ unique-question items, 2 equal 450-item L_pad=512 shards: 0:450 and 450:900, verifier_is_oracle=false) and eliminates\
    \ all singleton Mycelium strata.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/ai2science_cohort_authority_10048.py\
    \ (READ-ONLY V847 reference \u2014 reuse clean design with corrected train SHA256)\n- python/carnot/reporting/truthfulqa_cohort_authority_10020.py\
    \ (READ-ONLY passed V845 L_pad=512 cohort reference)\n- python/carnot/reporting/codeagent_cohort_authority_10034.py (READ-ONLY\
    \ passed V846 bounded shingle-scanner reference)\n- tests/python/test_v847_ai2science_cohort_authority_10048.py (READ-ONLY)\n\
    \nTASK:\nSeal 900 balanced unique-question allenai/ai2_arc (ARC-Challenge) items (TRAIN360 from official train, CAL240\
    \ from official validation, TEST300 from official test; deterministic closest-length incorrect pairing using frozen Qwen3.8-27B\
    \ vocab_only tokenizer; zero cross-split duplicates; zero 12-word shingle overlap vs all 51 V823-V846 rosters including\
    \ Exp10034; 2 equal 450-item shards a=[0,450], b=[450,900]) and write the public roster plus sealed TEST300 evaluator\
    \ vault (strictly unopened).\n\nCreate ONLY new V848-owned files:\n- openspec/capabilities/v848-ai2science-cohort-authority-10062/spec.md\n\
    - python/carnot/reporting/ai2science_cohort_authority_10062.py\n- scripts/experiments/experiment_10062_v848_ai2science_cohort_authority.py\n\
    - tests/python/test_v848_ai2science_cohort_authority_10062.py\n\nVALIDATION GATE POLICY (operator decision 2026-11-30;\
    \ gate_policy = current_milestone_only_v1):\n- Gating checks cover ONLY files created or modified by THIS task plus existing\
    \ tests that directly import a modified module (discovered via AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any pre-existing shared module.\n- Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run\
    \ (record what ran, every failure, and every timeout). health_run never changes a gate, verdict, or readiness score.\n\
    - Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget\
    \ is the sole timing gate).\n- Emit gate_policy = \"current_milestone_only_v1\", verdict_class (one of positive|circular_positive|null|blocked|disqualified|partial;\
    \ never emit partial for external upstream blocks), per_unit_rows (non-empty list of per-unit metrics alongside rows),\
    \ gate_check_summary, health_run, integer random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s\
    \ (initialized at runner entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle\
    \ = false.\n\nLIVENESS, CHUNKING, AND STE100 DISCIPLINE:\n- Flush a timestamped progress line (`print(..., flush=True)`)\
    \ at EVERY phase boundary, BEFORE and AFTER every minute-scale call (model load, inference cell, pytest, cold replay,\
    \ cargo build, subprocess), and inside every loop at <=60s heartbeat intervals so no silence gap ever approaches 600s.\n\
    - Write any file over ~200 lines in multiple chunks of <=200 lines with a flushed progress message between writes so no\
    \ single tool call stalls.\n- Stop measurement by 3300s to reserve 1200s for owned verification and 300s for publication\
    \ inside the 4800s hard cap.\n- Write all new prose, docstrings, comments, and spec text in Simplified Technical English\
    \ (STE100-spirit: short active sentences, <=20 words per instruction, plain words, no emojis).\n- Owned unit tests MUST\
    \ explicitly assert: milestone == \"2026.12.848\", exact task_id, exact experiment_id, integer random_seed, sha256 reproducibility_checksum,\
    \ unified verifier_check across all four severity branches (clean -1, info-only 0, warn 1, crit 2), direct imports from\
    \ defining modules (strict mypy --strict clean, zero implicit re-exports), and 100.0% owned statement coverage.\n\nCONCRETE\
    \ STEPS:\n1. Emit a flushed progress line (`print(\"[exp10062] phase=...\", flush=True)`) at every phase boundary, before\
    \ and after every minute-scale subprocess, and between every <=200-line file-write chunk.\n2. Read the V847/V846/V845\
    \ cohort references and authenticate all three cached ARC-Challenge parquet SHA256 digests (`train`: e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb,\
    \ `validation`: 395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05, `test`: 62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9)\
    \ plus frozen Qwen3.8-27B vocab_only tokenizer.\n3. Write openspec/capabilities/v848-ai2science-cohort-authority-10062/spec.md\
    \ (REQ-V848-AI2SCIENCE-COHORT-1..6, SCENARIO-V848-AI2SCIENCE-COHORT-1..6).\n4. Implement python/carnot/reporting/ai2science_cohort_authority_10062.py\
    \ and scripts/experiments/experiment_10062_v848_ai2science_cohort_authority.py: pair each question deterministically with\
    \ seed=10062 closest-length incorrect choice, verify <=512 tokens, verify 0 cross-split duplicates, run bounded 12-word\
    \ shingle scan across all 51 retained V823-V846 rosters (assert prior_exposure_overlap_count == 0), seal public roster\
    \ before materializing strictly unopened TEST300 evaluator vault, and emit 2 equal 450-item shard boundaries [0,450] and\
    \ [450,900].\n5. Write tests/python/test_v848_ai2science_cohort_authority_10062.py covering 100.0% of owned statements,\
    \ milestone/task_id/experiment_id/random_seed/reproducibility_checksum assertions, all 4 severity branches of unified\
    \ verifier_check, source-digest mismatch fail-closed test, and outside-checkout cold replay.\n6. Run owned gating checks\
    \ (AST importer check, pytest 100.0% owned coverage, ruff check/format, mypy --strict, spec coverage, outside-checkout\
    \ cold replay, adversarial_verify.py --json, verdict_row_consistency_lint.py), run bounded non-blocking health_run (<=300s),\
    \ and publish results/experiment_10062_v848_ai2science_cohort_authority.json.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id\
    \ (10062), task_id (\"exp10062-ai2science-cohort-authority\"), milestone (\"2026.12.848\"), gate_policy (\"current_milestone_only_v1\"\
    ), honest_verdict, verdict_class, random_seed (10062), reproducibility_checksum, inference_substrate, inference_substrate_class\
    \ (\"no_model_load\"), MODEL_SPECS ([]), target_model, verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference,\
    \ runner_identity, health_run, ai2science_cohort_authority_ready_score, item_count (900), split_counts (TRAIN360/CAL240/TEST300),\
    \ official_split_purity_summary, answer_len_auroc, question_len_auroc, max_token_length, prior_exposure_overlap_count\
    \ (0), evaluator_vault_unopened (true), public_roster_reference, evaluator_vault_reference, shard_boundaries, rows, per_unit_rows,\
    \ owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10062_v848_ai2science_cohort_authority.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.\n"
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
- id: exp10063-victris-scrc-ctrc-tbik
  title: 'Exp10063: Advance Victris FR-11 continuous self-learning from v48_exp10049 to v49_exp10063 with Selective Conformal
    Risk Control (SCRC-I, arXiv:2512.12844), Conformal Tail Risk Control (CTRC L-statistic CVaR, arXiv:2502.20285), Tree-Based
    Invariant Reduction Guard (TBIK, arXiv:2511.17826), Conformal Selective Acting (CSA Ville e-process, arXiv:2605.20270),
    and 49-generation Conformal Elo under external 1000 ms reply budget only'
  phase: 1
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.848
  deliverable: results/experiment_10063_v848_victris_scrc_ctrc_tbik.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prompt: 'CONTEXT:

    In V847, Exp10049 (sha256:fda79f9c46627f883dd38c6c86d581beb42077cdf8273a7d2b214dd0cea1ee76) passed cleanly with victris_v48_ready_score=1,
    max_tick_ms=0.7316 (well inside the external 1000 ms reply budget), honest offline null verdict_class="null" (arena-sim
    wheel absent, heldout_matches_played=0).

    V848 advances Victris continuous self-learning (FR-11) to generation 49 (v49_exp10063) integrating four verified arXiv
    mechanisms from the V848 scan:

    1. Selective Conformal Risk Control (SCRC-I, arXiv:2512.12844): two-stage select-then-certify calibration-only PAC controller.

    2. Conformal Tail Risk Control (CTRC, arXiv:2502.20285): L-statistic upper-tail distortion / CVaR risk control on worst-case
    move losses.

    3. Tree-Based Invariant Reduction Guard (TBIK, arXiv:2511.17826): fixed binary-tree reduction order verifying deterministic
    move-score invariance across batch/chunk boundaries (complementing LLM-42/BlockLock).

    4. Conformal Selective Acting (CSA, arXiv:2605.20270): anytime-pathwise Ville-type e-process monitor over non-exchangeable
    match streams.


    EXISTING CODE TO READ FIRST:

    - python/carnot/games/victris_v48_10049.py (READ-ONLY passed V847 Victris v48 reference)

    - scripts/experiments/experiment_10049_v847_victris_bbcrc_bcea_blocklock.py (READ-ONLY)

    - tests/python/test_v847_victris_10049.py (READ-ONLY)


    TASK:

    Implement Victris v49_exp10063 integrating SCRC-I (2512.12844), CTRC L-statistic CVaR tail-risk control (2502.20285),
    TBIK fixed-tree deterministic reduction guard (2511.17826), CSA anytime-valid Ville e-process (2605.20270), and 49-generation
    Conformal Elo tracking. Enforce ONLY the external 1000 ms reply budget (never assert internal sub-millisecond timing in
    new tests). If the optional arena-sim wheel is absent, qualify cleanly offline with verdict_class="null", heldout_matches_played=0,
    and arena_strength_established=false.


    Create ONLY new V848-owned files:

    - openspec/capabilities/v848-victris-v49-10063/spec.md

    - python/carnot/games/victris_v49_10063.py

    - scripts/experiments/experiment_10063_v848_victris_scrc_ctrc_tbik.py

    - tests/python/test_v848_victris_10063.py


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):

    - Gating checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified
    module (discovered via AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any
    pre-existing shared module.

    - Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure, and
    every timeout). health_run never changes a gate, verdict, or readiness score.

    - Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget
    is the sole timing gate).

    - Emit gate_policy = "current_milestone_only_v1", verdict_class (one of positive|circular_positive|null|blocked|disqualified|partial;
    never emit partial for external upstream blocks), per_unit_rows (non-empty list of per-unit metrics alongside rows), gate_check_summary,
    health_run, integer random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s (initialized at runner
    entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:

    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference cell, pytest, cold replay, cargo build, subprocess), and inside every loop at <=60s heartbeat
    intervals so no silence gap ever approaches 600s.

    - Write any file over ~200 lines in multiple chunks of <=200 lines with a flushed progress message between writes so no
    single tool call stalls.

    - Stop measurement by 3300s to reserve 1200s for owned verification and 300s for publication inside the 4800s hard cap.

    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).

    - Owned unit tests MUST explicitly assert: milestone == "2026.12.848", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, unified verifier_check across all four severity branches (clean -1, info-only 0, warn
    1, crit 2), direct imports from defining modules (strict mypy --strict clean, zero implicit re-exports), and 100.0% owned
    statement coverage.


    CONCRETE STEPS:

    1. Emit a flushed progress line (`print("[exp10063] phase=...", flush=True)`) at every phase boundary, before and after
    every minute-scale subprocess, and between every <=200-line file-write chunk.

    2. Read the V847 Victris v48 reference files and authenticate Exp10049 (sha256:fda79f9c46627f883dd38c6c86d581beb42077cdf8273a7d2b214dd0cea1ee76).

    3. Write openspec/capabilities/v848-victris-v49-10063/spec.md (REQ-V848-VICTRIS-1..6, SCENARIO-V848-VICTRIS-1..6).

    4. Implement python/carnot/games/victris_v49_10063.py and scripts/experiments/experiment_10063_v848_victris_scrc_ctrc_tbik.py
    adding SCRC-I, CTRC CVaR tail-risk controller, TBIK deterministic binary-tree reduction guard, CSA Ville e-process, and
    49-generation Conformal Elo. Keep primary JSON compact (<10 MB).

    5. Write tests/python/test_v848_victris_10063.py covering 100.0% owned statements, milestone/task_id/experiment_id/random_seed/reproducibility_checksum
    assertions, all 4 severity branches of unified verifier_check, SCRC-I/CTRC/TBIK/CSA unit properties, external 1000 ms
    reply budget check, and outside-checkout cold replay.

    6. Run owned gating checks (AST importer check, pytest 100.0% owned coverage, ruff check/format, mypy --strict, spec coverage,
    outside-checkout cold replay, adversarial_verify.py --json, verdict_row_consistency_lint.py), run bounded non-blocking
    health_run (<=300s), and publish results/experiment_10063_v848_victris_scrc_ctrc_tbik.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10063), task_id ("exp10063-victris-scrc-ctrc-tbik"), milestone ("2026.12.848"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10063), reproducibility_checksum, inference_substrate, inference_substrate_class
    ("no_model_load"), MODEL_SPECS ([]), target_model, verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, health_run, victris_v49_ready_score, generation (49), generation_count (49), arena_sim_installed, arena_strength_established,
    heldout_matches_played, max_tick_ms, external_reply_budget_ms (1000), external_1000ms_budget_passed, scrc_i_summary, ctrc_tail_risk_summary,
    tbik_invariance_summary, csa_eprocess_summary, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10063_v848_victris_scrc_ctrc_tbik.py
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
- id: exp10064-causal-factorial-pad-vs-batch
  title: 'Exp10064: Execute TAUTOLOGY-clean, <10MB-compact 4-Cell 2x2 Causal Factorial Disentanglement of L_pad vs n_batch/n_ubatch
    ((512,512), (512,1024), (1024,512), (1024,1024) at fixed n_ctx=2048) on 100 matched TruthfulQA items (800 live GPU1 forwards
    ~15m, verifying TBIK/BlockLock Zero-Shift Chunked-1024 C2==C0 vs C3 single-chunk >512-token threshold [2511.17826/2601.17768/2611.06977],
    0.0 drift vs Exp10029, label_access_count=0)'
  phase: 2
  track: systems
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 24
  per_unit_rows: true
  milestone: 2026.12.848
  deliverable: results/experiment_10064_v848_causal_factorial_pad_vs_batch.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10061-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: v842_pad1024_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: v845_truthfulqa_heads_retained_score
    op: ==
    value: 1
  prompt: "CONTEXT:\nIn V847, Exp10050 (sha256:61ce9f915bfd6b1c2f2d2cff2db7b8be2f54906fec81bd04d4cef93ca5628250) executed\
    \ ALL FOUR cells (800 live GPU1 forwards in 877.6s = 14.6 min, total wall 1,196.5s, 100.0% owned coverage, 0.0 drift vs\
    \ Exp10029 on C0 and C3) and produced a diagnostic-only breakthrough: C0==C1==C2 to 0.0 exact diff across all 100 TruthfulQA\
    \ items, while C3 shifted by 15.8917 max logit / 1.5582 max energy / 0.2176 max conformal score (100% pure single-chunk\
    \ >512-token interaction, directly matching TBIK arXiv:2511.17826, LLM-42 arXiv:2601.17768, and BlockLock arXiv:2611.06977).\n\
    However, Exp10050 disqualified SOLELY on adversarial_verify.py CRITICAL: TAUTOLOGY because it emitted equal top-level\
    \ scalar fields requested_live_forwards=800 and total_live_forwards=800, and wrote a 12.1 MB primary JSON by inlining\
    \ duplicated per_item_rows and per_unit_rows.\n\nExp10064 cleanly re-measures and qualifies the complete 4-cell 2x2 factorial\
    \ on GPU1 under exclusive GpuLease:\n- C0: (L_pad=512,  n_batch=512,  n_ubatch=512,  n_ctx=2048) \u2014 200 forwards\n\
    - C1: (L_pad=512,  n_batch=1024, n_ubatch=1024, n_ctx=2048) \u2014 200 forwards\n- C2: (L_pad=1024, n_batch=512,  n_ubatch=512,\
    \  n_ctx=2048) \u2014 200 forwards (native Llama.eval chunking into 2x512 chunks)\n- C3: (L_pad=1024, n_batch=1024, n_ubatch=1024,\
    \ n_ctx=2048) \u2014 200 forwards\nPinned frozen GGUF: unsloth/Qwen3.8-27B-GGUF Q4_K_M (sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169),\
    \ generated_tokens=0, label_access_count=0, evaluator_vault_opened=false.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/causal_factorial_pad_vs_batch_10050.py\
    \ (READ-ONLY diagnostic V847 reference \u2014 note exact TAUTOLOGY & >10MB bugs to fix)\n- python/carnot/reporting/truthfulqa_complete_cost_and_pad_shift_10029.py\
    \ (READ-ONLY passed V845 pad-shift reference)\n- scripts/experiments/experiment_10050_v847_causal_factorial_pad_vs_batch.py\
    \ (READ-ONLY)\n\nTASK:\nExecute the TAUTOLOGY-clean, <10MB-compact 4-cell 2x2 causal factorial on the exact same 100 matched\
    \ TruthfulQA items from Exp10029 (800 live GPU1 forwards across 4 fresh processes, CUDA_VISIBLE_DEVICES=1, generated_tokens=0,\
    \ label_access_count=0). Explicitly quantify: (1) pure_batch_kernel_effect at L_pad=512 (C1-C0) and L_pad=1024 (C3-C2),\
    \ (2) pure_padding_effect at n_batch=512 (C2-C0) and n_batch=1024 (C3-C1), (3) 2x2 interaction (C3-C2)-(C1-C0), (4) TBIK/BlockLock\
    \ Zero-Shift Chunked-1024 check (C2 vs C0 max_abs_logit_diff, energy_diff, probability_diff, conformal_score_diff), and\
    \ (5) cross-milestone drift vs Exp10029 on C0 and C3. Offload detailed per-cell/per-item arrays to SHA256-hashed sidecar\
    \ files and keep compact 100-item summary rows in per_unit_rows/rows so the primary JSON is strictly <2 MB.\n\nCreate\
    \ ONLY new V848-owned files:\n- openspec/capabilities/v848-causal-factorial-pad-vs-batch-10064/spec.md\n- python/carnot/reporting/causal_factorial_pad_vs_batch_10064.py\n\
    - scripts/experiments/experiment_10064_v848_causal_factorial_pad_vs_batch.py\n- tests/python/test_v848_causal_factorial_pad_vs_batch_10064.py\n\
    \nVALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):\n- Gating checks cover\
    \ ONLY files created or modified by THIS task plus existing tests that directly import a modified module (discovered via\
    \ AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any pre-existing shared\
    \ module.\n- Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure,\
    \ and every timeout). health_run never changes a gate, verdict, or readiness score.\n- Wall-clock timing is a reported\
    \ measurement only (never assert timing in new tests; external Victris 1000 ms reply budget is the sole timing gate).\n\
    - Emit gate_policy = \"current_milestone_only_v1\", verdict_class (one of positive|circular_positive|null|blocked|disqualified|partial;\
    \ never emit partial for external upstream blocks), per_unit_rows (non-empty list of per-unit metrics alongside rows),\
    \ gate_check_summary, health_run, integer random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s\
    \ (initialized at runner entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle\
    \ = false.\n\nLIVENESS, CHUNKING, AND STE100 DISCIPLINE:\n- Flush a timestamped progress line (`print(..., flush=True)`)\
    \ at EVERY phase boundary, BEFORE and AFTER every minute-scale call (model load, inference cell, pytest, cold replay,\
    \ cargo build, subprocess), and inside every loop at <=60s heartbeat intervals so no silence gap ever approaches 600s.\n\
    - Write any file over ~200 lines in multiple chunks of <=200 lines with a flushed progress message between writes so no\
    \ single tool call stalls.\n- Stop measurement by 3300s to reserve 1200s for owned verification and 300s for publication\
    \ inside the 4800s hard cap.\n- Write all new prose, docstrings, comments, and spec text in Simplified Technical English\
    \ (STE100-spirit: short active sentences, <=20 words per instruction, plain words, no emojis).\n- Owned unit tests MUST\
    \ explicitly assert: milestone == \"2026.12.848\", exact task_id, exact experiment_id, integer random_seed, sha256 reproducibility_checksum,\
    \ unified verifier_check across all four severity branches (clean -1, info-only 0, warn 1, crit 2), direct imports from\
    \ defining modules (strict mypy --strict clean, zero implicit re-exports), and 100.0% owned statement coverage.\n\nANTI-TAUTOLOGY,\
    \ COMPACT-JSON & SUBSTRATE_CLASS_MISMATCH PREVENTION (V847 Error Lifecycle Step 6):\n- NEVER emit two equal top-level\
    \ scalar counts (e.g., NEVER emit `requested_live_forwards` alongside `total_live_forwards`, and NEVER emit top-level\
    \ `slice_start`/`slice_end`). Store planned budgets and slice bounds strictly inside a nested `run_spec` or `shard_spec`\
    \ dictionary.\n- Offload bulky per-cell, per-item, or per-token tables to SHA256-hashed sidecar JSON files so the primary\
    \ deliverable JSON stays strictly under 10 MB.\n- Owned unit tests MUST run `scripts/adversarial_verify.py --json` on\
    \ BOTH a full-schema production-count synthetic completed payload (`inference_substrate_class=\"model_load_no_generation\"\
    `, exact production `total_live_forwards`) expecting `flag_count == 0` (zero `TAUTOLOGY`, zero `SUBSTRATE_CLASS_MISMATCH`)\
    \ AND a synthetic `blocked_*` payload (`inference_substrate_class=\"blocked_no_run\"`) expecting zero `SUBSTRATE_CLASS_MISMATCH`.\n\
    \nCONCRETE STEPS:\n1. Emit a flushed progress line (`print(\"[exp10064] phase=...\", flush=True)`) at every phase boundary,\
    \ before and after every GPU process launch, every 20 items inside each 200-forward cell (<=60s heartbeat), before and\
    \ after pytest/cold_replay, and between every <=200-line file-write chunk.\n2. Read the V847 diagnostic reference (causal_factorial_pad_vs_batch_10050.py)\
    \ and V845 Exp10029 reference; confirm zero top-level duplicate scalar counts (nest planned_forwards=800 inside run_spec,\
    \ emit ONLY total_live_forwards=800 at top level) and sidecar offload for bulky arrays.\n3. Write openspec/capabilities/v848-causal-factorial-pad-vs-batch-10064/spec.md\
    \ (REQ-V848-FACTORIAL-1..6, SCENARIO-V848-FACTORIAL-1..6).\n4. Implement python/carnot/reporting/causal_factorial_pad_vs_batch_10064.py\
    \ and scripts/experiments/experiment_10064_v848_causal_factorial_pad_vs_batch.py: run all 4 fresh GPU1 processes under\
    \ exclusive GpuLease (C0, C1, C2 via Llama.eval chunking, C3), compute paired contrasts, main effects, 2x2 interaction,\
    \ Zero-Shift Chunked-1024 C2-vs-C0 audit, and Exp10029 drift; write bulky arrays to hashed sidecars and keep primary JSON\
    \ strictly <10 MB.\n5. Write tests/python/test_v848_causal_factorial_pad_vs_batch_10064.py covering 100.0% owned statements,\
    \ milestone/task_id/experiment_id/random_seed/reproducibility_checksum assertions, all 4 severity branches of unified\
    \ verifier_check, full-schema 800-forward completed payload AND blocked_no_run payload checks against scripts/adversarial_verify.py\
    \ --json (flag_count==0), primary JSON <10 MB assertion, and fast CPU outside-checkout cold replay.\n6. Run live GPU1\
    \ measurement (~15 min), run owned gating checks (AST importer check, pytest 100.0% owned coverage, ruff check/format,\
    \ mypy --strict, spec coverage, fast CPU outside-checkout cold replay, adversarial_verify.py --json with 0 flags, verdict_row_consistency_lint.py),\
    \ run bounded non-blocking health_run (<=300s), and publish results/experiment_10064_v848_causal_factorial_pad_vs_batch.json.\n\
    \nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10064), task_id (\"exp10064-causal-factorial-pad-vs-batch\"), milestone (\"\
    2026.12.848\"), gate_policy (\"current_milestone_only_v1\"), honest_verdict, verdict_class, random_seed (10064), reproducibility_checksum,\
    \ inference_substrate, inference_substrate_class (\"model_load_no_generation\" on complete; \"blocked_no_run\" on blocked_*),\
    \ MODEL_SPECS ([\"unsloth/Qwen3.8-27B-GGUF\"]), target_model, verifier_is_oracle (false), generated_tokens (0), phase_timings_s,\
    \ task_timestamps, task_clock_reference, runner_identity, gpu_telemetry, gpu_monitor_available, concurrent_model_count\
    \ (1), runner_selection, health_run, run_spec, causal_factorial_shift_ready_score, total_live_forwards (800), completed_cells\
    \ ([\"C0\",\"C1\",\"C2\",\"C3\"]), cross_milestone_drift_vs_exp10029, pure_batch_kernel_effect_identified (true), pure_padding_effect_identified\
    \ (true), factorial_interaction_identified (true), zero_shift_chunked_1024_summary, causal_factorial_2x2_summary, sidecar_references,\
    \ label_access_count (0), evaluator_vault_opened (false), rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\
    \nRun: cd {project_root} && CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10064_v848_causal_factorial_pad_vs_batch.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.\n"
  prior_failures:
  - experiment_id: exp10050-causal-factorial-pad-vs-batch
    verdict: complete_null_v847_causal_factorial
    addressed_by: In V847, Exp10050 (sha256:61ce9f915bfd6b1c2f2d2cff2db7b8be2f54906fec81bd04d4cef93ca5628250) completed all
      4 cells (800 GPU1 forwards in 877.6s, 0.0 drift vs Exp10029, 100% coverage) and disqualified SOLELY on adversarial_verify.py
      TAUTOLOGY (requested_live_forwards=800 == total_live_forwards=800) plus a 12.1 MB primary JSON. Exp10064 removes top-level
      requested_live_forwards (nested in run_spec), offloads bulky arrays to hashed sidecars (<10 MB), and unit-tests the
      full-schema 800-forward payload against adversarial_verify.py expecting 0 flags.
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
- id: exp10065-codeagent-native-service-cost
  title: 'Exp10065: Benchmark TAUTOLOGY-clean native flash_attn=True L_pad=1024 complete-service cost on lettucedetect-code-agent
    (3 fresh GPU1 processes, first 100 TEST180 items, 600 live forwards ~28m, 0.0 drift, 100% parity vs Exp10040/Exp10044,
    shared-prep A/B 0.0 diff, adaptation/guard overhead vs Exp10041, fast CPU sidecar cold replay <30s, updated 2026 external
    hardware/Rust map including TBIK 2511.17826 & Kani 2607.01504)'
  phase: 2
  track: systems
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 36
  per_unit_rows: true
  milestone: 2026.12.848
  deliverable: results/experiment_10065_v848_codeagent_native_service_cost.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10061-contract
    artifact_field: v842_pad1024_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: v846_codeagent_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: v846_codeagent_online_retained_score
    op: ==
    value: 1
  prompt: "CONTEXT:\nIn V847, Exp10051 (sha256:13d8ea81e9e2e01f86bcb2f58b35963d14669abc183dc143539926a88ee285cd) completed\
    \ all 3 fresh GPU1 processes (600 live forwards in 1,680.3s = 28.0 min, 0.0 drift, 7.77e-16 Rust parity, 0.0 shared-prep\
    \ A/B diff, 100.0% owned coverage) and disqualified SOLELY on adversarial_verify.py CRITICAL: TAUTOLOGY because it emitted\
    \ equal top-level scalar fields requested_live_forwards=600 and total_live_forwards=600. In addition, its outside-checkout\
    \ cold_replay took 670.5s.\nExp10065 cleanly closes native flash_attn=True L_pad=1024 complete-service cost on the first\
    \ 100 lettucedetect-code-agent TEST180 items with zero top-level duplicate numeric counts (planned_forwards=600 nested\
    \ in run_spec, ONLY total_live_forwards=600 at top level) and a fast (<30s) deterministic CPU outside-checkout cold_replay\
    \ over the hashed measurement sidecar.\nPinned frozen GGUF: unsloth/Qwen3.8-27B-GGUF Q4_K_M (sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169),\
    \ generated_tokens=0, label_access_count=0, evaluator_vault_opened=false.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/codeagent_native_service_cost_10051.py\
    \ (READ-ONLY diagnostic V847 reference \u2014 note exact TAUTOLOGY & slow cold_replay bugs to fix)\n- python/carnot/reporting/wiki_complete_cost_10015.py\
    \ (READ-ONLY passed V844 native L_pad=1024 cost reference)\n- scripts/experiments/experiment_10051_v847_codeagent_native_service_cost.py\
    \ (READ-ONLY)\n\nTASK:\nBenchmark native flash_attn=True L_pad=1024 complete-service cost across 3 fresh GPU1 processes\
    \ on the first 100 lettucedetect-code-agent TEST180 items (600 live forwards, retained Exp9981 runtime config, CUDA_VISIBLE_DEVICES=1,\
    \ generated_tokens=0, label_access_count=0, evaluator_vault_opened=false):\n1. Measure cross-process max_abs_drift (0.0),\
    \ native decision parity rate (1.0) vs Exp10040/Exp10044 (<=1e-12), paired shared-prep A/B cache reuse (0.0 max_abs_diff),\
    \ Amdahl persistent-model projection, and adaptation/guard overhead vs Exp10041.\n2. Update the 2026 external hardware/Rust\
    \ operation map (TBIK arXiv:2511.17826, AWS Kani arXiv:2607.01504, LLM-42 2601.17768, BlockLock 2611.06977, 2607.00170,\
    \ 2508.17440, 2512.18921, Duchstf/KANELE, Extropic Z1/THRML, Logical Intelligence Kona \u2014 external leads only, zero\
    \ local hardware speedup claims).\n3. Eliminate top-level requested_live_forwards, keep primary JSON strictly <10 MB,\
    \ and make outside-checkout cold_replay strictly CPU reduction of the hashed measurement sidecar (<30s).\n\nCreate ONLY\
    \ new V848-owned files:\n- openspec/capabilities/v848-codeagent-native-service-cost-10065/spec.md\n- python/carnot/reporting/codeagent_native_service_cost_10065.py\n\
    - scripts/experiments/experiment_10065_v848_codeagent_native_service_cost.py\n- tests/python/test_v848_codeagent_native_service_cost_10065.py\n\
    \nVALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):\n- Gating checks cover\
    \ ONLY files created or modified by THIS task plus existing tests that directly import a modified module (discovered via\
    \ AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any pre-existing shared\
    \ module.\n- Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure,\
    \ and every timeout). health_run never changes a gate, verdict, or readiness score.\n- Wall-clock timing is a reported\
    \ measurement only (never assert timing in new tests; external Victris 1000 ms reply budget is the sole timing gate).\n\
    - Emit gate_policy = \"current_milestone_only_v1\", verdict_class (one of positive|circular_positive|null|blocked|disqualified|partial;\
    \ never emit partial for external upstream blocks), per_unit_rows (non-empty list of per-unit metrics alongside rows),\
    \ gate_check_summary, health_run, integer random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s\
    \ (initialized at runner entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle\
    \ = false.\n\nLIVENESS, CHUNKING, AND STE100 DISCIPLINE:\n- Flush a timestamped progress line (`print(..., flush=True)`)\
    \ at EVERY phase boundary, BEFORE and AFTER every minute-scale call (model load, inference cell, pytest, cold replay,\
    \ cargo build, subprocess), and inside every loop at <=60s heartbeat intervals so no silence gap ever approaches 600s.\n\
    - Write any file over ~200 lines in multiple chunks of <=200 lines with a flushed progress message between writes so no\
    \ single tool call stalls.\n- Stop measurement by 3300s to reserve 1200s for owned verification and 300s for publication\
    \ inside the 4800s hard cap.\n- Write all new prose, docstrings, comments, and spec text in Simplified Technical English\
    \ (STE100-spirit: short active sentences, <=20 words per instruction, plain words, no emojis).\n- Owned unit tests MUST\
    \ explicitly assert: milestone == \"2026.12.848\", exact task_id, exact experiment_id, integer random_seed, sha256 reproducibility_checksum,\
    \ unified verifier_check across all four severity branches (clean -1, info-only 0, warn 1, crit 2), direct imports from\
    \ defining modules (strict mypy --strict clean, zero implicit re-exports), and 100.0% owned statement coverage.\n\nANTI-TAUTOLOGY,\
    \ COMPACT-JSON & SUBSTRATE_CLASS_MISMATCH PREVENTION (V847 Error Lifecycle Step 6):\n- NEVER emit two equal top-level\
    \ scalar counts (e.g., NEVER emit `requested_live_forwards` alongside `total_live_forwards`, and NEVER emit top-level\
    \ `slice_start`/`slice_end`). Store planned budgets and slice bounds strictly inside a nested `run_spec` or `shard_spec`\
    \ dictionary.\n- Offload bulky per-cell, per-item, or per-token tables to SHA256-hashed sidecar JSON files so the primary\
    \ deliverable JSON stays strictly under 10 MB.\n- Owned unit tests MUST run `scripts/adversarial_verify.py --json` on\
    \ BOTH a full-schema production-count synthetic completed payload (`inference_substrate_class=\"model_load_no_generation\"\
    `, exact production `total_live_forwards`) expecting `flag_count == 0` (zero `TAUTOLOGY`, zero `SUBSTRATE_CLASS_MISMATCH`)\
    \ AND a synthetic `blocked_*` payload (`inference_substrate_class=\"blocked_no_run\"`) expecting zero `SUBSTRATE_CLASS_MISMATCH`.\n\
    \nCONCRETE STEPS:\n1. Emit a flushed progress line (`print(\"[exp10065] phase=...\", flush=True)`) at every phase boundary,\
    \ before and after every GPU process launch, every 20 items inside each 200-forward process (<=60s heartbeat), before\
    \ and after pytest/cold_replay, and between every <=200-line file-write chunk.\n2. Read the V847 diagnostic reference\
    \ (codeagent_native_service_cost_10051.py) and V844 Exp10015 reference; confirm zero top-level duplicate scalar counts\
    \ (nest planned_forwards=600 in run_spec) and fast (<30s) CPU cold_replay over the hashed measurement sidecar.\n3. Write\
    \ openspec/capabilities/v848-codeagent-native-service-cost-10065/spec.md (REQ-V848-CODEAGENT-COST-1..6, SCENARIO-V848-CODEAGENT-COST-1..6).\n\
    4. Implement python/carnot/reporting/codeagent_native_service_cost_10065.py and scripts/experiments/experiment_10065_v848_codeagent_native_service_cost.py\
    \ running 3 fresh GPU1 processes under exclusive GpuLease, checking parity vs Exp10040/Exp10044, paired prep A/B, adaptation\
    \ overhead vs Exp10041, and the updated 2026 external hardware/Rust map.\n5. Write tests/python/test_v848_codeagent_native_service_cost_10065.py\
    \ covering 100.0% owned statements, milestone/task_id/experiment_id/random_seed/reproducibility_checksum assertions, all\
    \ 4 severity branches of unified verifier_check, full-schema 600-forward completed payload AND blocked_no_run payload\
    \ checks against scripts/adversarial_verify.py --json (flag_count==0), primary JSON <10 MB assertion, and fast CPU outside-checkout\
    \ cold replay.\n6. Run live GPU1 measurement (~28 min), run owned gating checks (AST importer check, pytest 100.0% owned\
    \ coverage, ruff check/format, mypy --strict, spec coverage, fast CPU outside-checkout cold replay, adversarial_verify.py\
    \ --json with 0 flags, verdict_row_consistency_lint.py), run bounded non-blocking health_run (<=300s), and publish results/experiment_10065_v848_codeagent_native_service_cost.json.\n\
    \nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10065), task_id (\"exp10065-codeagent-native-service-cost\"), milestone (\"\
    2026.12.848\"), gate_policy (\"current_milestone_only_v1\"), honest_verdict, verdict_class, random_seed (10065), reproducibility_checksum,\
    \ inference_substrate, inference_substrate_class (\"model_load_no_generation\" on complete; \"blocked_no_run\" on blocked_*),\
    \ MODEL_SPECS ([\"unsloth/Qwen3.8-27B-GGUF\"]), target_model, verifier_is_oracle (false), generated_tokens (0), phase_timings_s,\
    \ task_timestamps, task_clock_reference, runner_identity, gpu_telemetry, gpu_monitor_available, concurrent_model_count\
    \ (1), runner_selection, health_run, run_spec, service_cost_ready_score, adaptation_cost_ready_score, cost_inventory_ready_score,\
    \ total_live_forwards (600), cross_process_max_abs_drift (0.0), native_decision_parity_rate (1.0), shared_prep_ab_max_abs_diff\
    \ (0.0), amdahl_ceiling_summary, complete_service_latency_summary, adaptation_guard_overhead, external_hardware_rust_map,\
    \ label_access_count (0), evaluator_vault_opened (false), rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\
    \nRun: cd {project_root} && CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10065_v848_codeagent_native_service_cost.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.\n"
  prior_failures:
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
- id: exp10066-ai2science-logits-a
  title: 'Exp10066: Collect TAUTOLOGY-clean deterministic dual-pass L_pad=512 frozen Qwen3.8-27B GPU1 logits for allenai/ai2_arc
    ARC-Challenge Shard A (nested shard_spec 0:450, 450 items, 902 live forwards ~16.7m, 45 raw .npy pairs, sidecar atomic
    resume 0.0 diff, 0.0 spot-check error, label_access_count=0)'
  phase: 2
  track: inference
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 24
  per_unit_rows: true
  milestone: 2026.12.848
  deliverable: results/experiment_10066_v848_ai2science_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10061-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp10062-ai2science-cohort-authority
    artifact_field: ai2science_cohort_authority_ready_score
    op: ==
    value: 1
  prompt: 'CONTEXT:

    In V847, Exp10052 (sha256:f246b3b054bda961a2fc08b635eff6f8b1fdc68c5b5fee7e33bfa20264f78b0c) pre-gate blocked on Exp10048''s
    3-char train SHA256 typo. Exp10062 fixes that digest programmatically and seals 900 balanced ARC-Challenge items (<=512
    tokens) in 2 equal 450-item shards.

    Exp10066 runs Shard A (items [0, 450), 450 items = 900 dual-pass forwards + 2 determinism spot-check forwards = 902 live
    forwards, ~16.7 min on GPU1) under the retained Exp9774 L_pad=512 runtime config (flash_attn=True, n_ctx=512, n_batch=512,
    n_ubatch=512, CUDA_VISIBLE_DEVICES=1, frozen unsloth/Qwen3.8-27B-GGUF sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169,
    generated_tokens=0, label_access_count=0, evaluator_vault_opened=false).


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/truthfulqa_logits_a_10022.py (READ-ONLY passed V845 nested-shard_spec L_pad=512 reference)

    - scripts/experiments/experiment_10022_v845_truthfulqa_logits_a.py (READ-ONLY)

    - tests/python/test_v845_truthfulqa_logits_a_10022.py (READ-ONLY)


    TASK:

    Collect deterministic dual-pass L_pad=512 GPU1 logits for ARC-Challenge Shard A (nested shard_spec {{"shard_id":"a","start":0,"end":450,"item_count":450}},
    45 raw .npy pairs, 902 live forwards, sidecar atomic resume 0.0 diff, 0.0 spot-check logit error, label_access_count=0,
    evaluator_vault_opened=false). Store shard boundaries strictly inside nested `shard_spec` (NEVER emit top-level slice_start/slice_end
    or requested_live_forwards).


    Create ONLY new V848-owned files:

    - openspec/capabilities/v848-ai2science-logits-a-10066/spec.md

    - python/carnot/reporting/ai2science_logits_a_10066.py

    - scripts/experiments/experiment_10066_v848_ai2science_logits_a.py

    - tests/python/test_v848_ai2science_logits_a_10066.py


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):

    - Gating checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified
    module (discovered via AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any
    pre-existing shared module.

    - Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure, and
    every timeout). health_run never changes a gate, verdict, or readiness score.

    - Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget
    is the sole timing gate).

    - Emit gate_policy = "current_milestone_only_v1", verdict_class (one of positive|circular_positive|null|blocked|disqualified|partial;
    never emit partial for external upstream blocks), per_unit_rows (non-empty list of per-unit metrics alongside rows), gate_check_summary,
    health_run, integer random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s (initialized at runner
    entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:

    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference cell, pytest, cold replay, cargo build, subprocess), and inside every loop at <=60s heartbeat
    intervals so no silence gap ever approaches 600s.

    - Write any file over ~200 lines in multiple chunks of <=200 lines with a flushed progress message between writes so no
    single tool call stalls.

    - Stop measurement by 3300s to reserve 1200s for owned verification and 300s for publication inside the 4800s hard cap.

    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).

    - Owned unit tests MUST explicitly assert: milestone == "2026.12.848", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, unified verifier_check across all four severity branches (clean -1, info-only 0, warn
    1, crit 2), direct imports from defining modules (strict mypy --strict clean, zero implicit re-exports), and 100.0% owned
    statement coverage.


    ANTI-TAUTOLOGY, COMPACT-JSON & SUBSTRATE_CLASS_MISMATCH PREVENTION (V847 Error Lifecycle Step 6):

    - NEVER emit two equal top-level scalar counts (e.g., NEVER emit `requested_live_forwards` alongside `total_live_forwards`,
    and NEVER emit top-level `slice_start`/`slice_end`). Store planned budgets and slice bounds strictly inside a nested `run_spec`
    or `shard_spec` dictionary.

    - Offload bulky per-cell, per-item, or per-token tables to SHA256-hashed sidecar JSON files so the primary deliverable
    JSON stays strictly under 10 MB.

    - Owned unit tests MUST run `scripts/adversarial_verify.py --json` on BOTH a full-schema production-count synthetic completed
    payload (`inference_substrate_class="model_load_no_generation"`, exact production `total_live_forwards`) expecting `flag_count
    == 0` (zero `TAUTOLOGY`, zero `SUBSTRATE_CLASS_MISMATCH`) AND a synthetic `blocked_*` payload (`inference_substrate_class="blocked_no_run"`)
    expecting zero `SUBSTRATE_CLASS_MISMATCH`.


    CONCRETE STEPS:

    1. Emit a flushed progress line (`print("[exp10066] phase=...", flush=True)`) at every phase boundary, before and after
    model load, every 25 items inside the 450-item GPU1 loop (<=60s heartbeat), before and after pytest/cold_replay, and between
    every <=200-line file-write chunk.

    2. Read the V845 L_pad=512 Shard A reference and authenticate Exp10062''s public roster (never open TEST300 vault).

    3. Write openspec/capabilities/v848-ai2science-logits-a-10066/spec.md (REQ-V848-AI2SCIENCE-LOGITS-A-1..6, SCENARIO-V848-AI2SCIENCE-LOGITS-A-1..6).

    4. Implement python/carnot/reporting/ai2science_logits_a_10066.py and scripts/experiments/experiment_10066_v848_ai2science_logits_a.py
    using nested shard_spec, exclusive GpuLease on GPU1, 45 hashed raw .npy pairs, sidecar atomic resume (0.0 diff), and 0.0
    spot-check error.

    5. Write tests/python/test_v848_ai2science_logits_a_10066.py covering 100.0% owned statements, milestone/task_id/experiment_id/random_seed/reproducibility_checksum
    assertions, all 4 severity branches of unified verifier_check, full-schema 902-forward completed payload AND blocked_no_run
    payload checks against scripts/adversarial_verify.py --json (flag_count==0), and fast CPU outside-checkout cold replay.

    6. Run live GPU1 Shard A (~16.7 min), run owned gating checks (AST importer check, pytest 100.0% owned coverage, ruff
    check/format, mypy --strict, spec coverage, outside-checkout cold replay, adversarial_verify.py --json, verdict_row_consistency_lint.py),
    run bounded non-blocking health_run (<=300s), and publish results/experiment_10066_v848_ai2science_logits_a.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10066), task_id ("exp10066-ai2science-logits-a"), milestone ("2026.12.848"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10066), reproducibility_checksum, inference_substrate, inference_substrate_class
    ("model_load_no_generation" on complete; "blocked_no_run" on blocked_*), MODEL_SPECS (["unsloth/Qwen3.8-27B-GGUF"]), target_model,
    verifier_is_oracle (false), generated_tokens (0), phase_timings_s, task_timestamps, task_clock_reference, runner_identity,
    gpu_telemetry, gpu_monitor_available, concurrent_model_count (1), runner_selection, health_run, ai2science_logits_a_ready_score,
    shard_spec, total_live_forwards (902), raw_pair_count (45), spot_check_max_abs_logit_error (0.0), checkpoint_resume_max_abs_diff
    (0.0), sidecar_manifest_reference, label_access_count (0), evaluator_vault_opened (false), rows, per_unit_rows, owned_statement_coverage,
    gate_check_summary.


    Run: cd {project_root} && CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10066_v848_ai2science_logits_a.py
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
- id: exp10067-ai2science-logits-b
  title: 'Exp10067: Collect TAUTOLOGY-clean deterministic dual-pass L_pad=512 frozen Qwen3.8-27B GPU1 logits for allenai/ai2_arc
    ARC-Challenge Shard B (nested shard_spec 450:900, 450 items, 902 live forwards ~16.7m, 45 raw .npy pairs, sidecar atomic
    resume 0.0 diff, 0.0 spot-check error, label_access_count=0)'
  phase: 2
  track: inference
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 24
  per_unit_rows: true
  milestone: 2026.12.848
  deliverable: results/experiment_10067_v848_ai2science_logits_b.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10061-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp10062-ai2science-cohort-authority
    artifact_field: ai2science_cohort_authority_ready_score
    op: ==
    value: 1
  prompt: 'CONTEXT:

    In V847, Exp10053 (sha256:ac55a1b052c14556bacee67d54db6b02b9cb9e3ad5645beed6341e080e6b29b5) pre-gate blocked on Exp10048''s
    3-char train SHA256 typo. Exp10062 fixes that digest programmatically and seals 900 balanced ARC-Challenge items (<=512
    tokens) in 2 equal 450-item shards.

    Exp10067 runs Shard B (items [450, 900), 450 items = 900 dual-pass forwards + 2 determinism spot-check forwards = 902
    live forwards, ~16.7 min on GPU1) under the retained Exp9774 L_pad=512 runtime config (flash_attn=True, n_ctx=512, n_batch=512,
    n_ubatch=512, CUDA_VISIBLE_DEVICES=1, frozen unsloth/Qwen3.8-27B-GGUF sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169,
    generated_tokens=0, label_access_count=0, evaluator_vault_opened=false).


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/ai2science_logits_a_10066.py (READ-ONLY V848 Shard A sibling if present)

    - python/carnot/reporting/truthfulqa_logits_b_10023.py (READ-ONLY passed V845 nested-shard_spec L_pad=512 reference)

    - scripts/experiments/experiment_10023_v845_truthfulqa_logits_b.py (READ-ONLY)

    - tests/python/test_v845_truthfulqa_logits_b_10023.py (READ-ONLY)


    TASK:

    Collect deterministic dual-pass L_pad=512 GPU1 logits for ARC-Challenge Shard B (nested shard_spec {{"shard_id":"b","start":450,"end":900,"item_count":450}},
    45 raw .npy pairs, 902 live forwards, sidecar atomic resume 0.0 diff, 0.0 spot-check logit error, label_access_count=0,
    evaluator_vault_opened=false). Store shard boundaries strictly inside nested `shard_spec` (NEVER emit top-level slice_start/slice_end
    or requested_live_forwards).


    Create ONLY new V848-owned files:

    - openspec/capabilities/v848-ai2science-logits-b-10067/spec.md

    - python/carnot/reporting/ai2science_logits_b_10067.py

    - scripts/experiments/experiment_10067_v848_ai2science_logits_b.py

    - tests/python/test_v848_ai2science_logits_b_10067.py


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):

    - Gating checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified
    module (discovered via AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any
    pre-existing shared module.

    - Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure, and
    every timeout). health_run never changes a gate, verdict, or readiness score.

    - Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget
    is the sole timing gate).

    - Emit gate_policy = "current_milestone_only_v1", verdict_class (one of positive|circular_positive|null|blocked|disqualified|partial;
    never emit partial for external upstream blocks), per_unit_rows (non-empty list of per-unit metrics alongside rows), gate_check_summary,
    health_run, integer random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s (initialized at runner
    entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:

    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference cell, pytest, cold replay, cargo build, subprocess), and inside every loop at <=60s heartbeat
    intervals so no silence gap ever approaches 600s.

    - Write any file over ~200 lines in multiple chunks of <=200 lines with a flushed progress message between writes so no
    single tool call stalls.

    - Stop measurement by 3300s to reserve 1200s for owned verification and 300s for publication inside the 4800s hard cap.

    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).

    - Owned unit tests MUST explicitly assert: milestone == "2026.12.848", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, unified verifier_check across all four severity branches (clean -1, info-only 0, warn
    1, crit 2), direct imports from defining modules (strict mypy --strict clean, zero implicit re-exports), and 100.0% owned
    statement coverage.


    ANTI-TAUTOLOGY, COMPACT-JSON & SUBSTRATE_CLASS_MISMATCH PREVENTION (V847 Error Lifecycle Step 6):

    - NEVER emit two equal top-level scalar counts (e.g., NEVER emit `requested_live_forwards` alongside `total_live_forwards`,
    and NEVER emit top-level `slice_start`/`slice_end`). Store planned budgets and slice bounds strictly inside a nested `run_spec`
    or `shard_spec` dictionary.

    - Offload bulky per-cell, per-item, or per-token tables to SHA256-hashed sidecar JSON files so the primary deliverable
    JSON stays strictly under 10 MB.

    - Owned unit tests MUST run `scripts/adversarial_verify.py --json` on BOTH a full-schema production-count synthetic completed
    payload (`inference_substrate_class="model_load_no_generation"`, exact production `total_live_forwards`) expecting `flag_count
    == 0` (zero `TAUTOLOGY`, zero `SUBSTRATE_CLASS_MISMATCH`) AND a synthetic `blocked_*` payload (`inference_substrate_class="blocked_no_run"`)
    expecting zero `SUBSTRATE_CLASS_MISMATCH`.


    CONCRETE STEPS:

    1. Emit a flushed progress line (`print("[exp10067] phase=...", flush=True)`) at every phase boundary, before and after
    model load, every 25 items inside the 450-item GPU1 loop (<=60s heartbeat), before and after pytest/cold_replay, and between
    every <=200-line file-write chunk.

    2. Read the V848 Shard A sibling / V845 Shard B reference and authenticate Exp10062''s public roster (never open TEST300
    vault).

    3. Write openspec/capabilities/v848-ai2science-logits-b-10067/spec.md (REQ-V848-AI2SCIENCE-LOGITS-B-1..6, SCENARIO-V848-AI2SCIENCE-LOGITS-B-1..6).

    4. Implement python/carnot/reporting/ai2science_logits_b_10067.py and scripts/experiments/experiment_10067_v848_ai2science_logits_b.py
    using nested shard_spec, exclusive GpuLease on GPU1, 45 hashed raw .npy pairs, sidecar atomic resume (0.0 diff), and 0.0
    spot-check error.

    5. Write tests/python/test_v848_ai2science_logits_b_10067.py covering 100.0% owned statements, milestone/task_id/experiment_id/random_seed/reproducibility_checksum
    assertions, all 4 severity branches of unified verifier_check, full-schema 902-forward completed payload AND blocked_no_run
    payload checks against scripts/adversarial_verify.py --json (flag_count==0), and fast CPU outside-checkout cold replay.

    6. Run live GPU1 Shard B (~16.7 min), run owned gating checks (AST importer check, pytest 100.0% owned coverage, ruff
    check/format, mypy --strict, spec coverage, outside-checkout cold replay, adversarial_verify.py --json, verdict_row_consistency_lint.py),
    run bounded non-blocking health_run (<=300s), and publish results/experiment_10067_v848_ai2science_logits_b.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10067), task_id ("exp10067-ai2science-logits-b"), milestone ("2026.12.848"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10067), reproducibility_checksum, inference_substrate, inference_substrate_class
    ("model_load_no_generation" on complete; "blocked_no_run" on blocked_*), MODEL_SPECS (["unsloth/Qwen3.8-27B-GGUF"]), target_model,
    verifier_is_oracle (false), generated_tokens (0), phase_timings_s, task_timestamps, task_clock_reference, runner_identity,
    gpu_telemetry, gpu_monitor_available, concurrent_model_count (1), runner_selection, health_run, ai2science_logits_b_ready_score,
    shard_spec, total_live_forwards (902), raw_pair_count (45), spot_check_max_abs_logit_error (0.0), checkpoint_resume_max_abs_diff
    (0.0), sidecar_manifest_reference, label_access_count (0), evaluator_vault_opened (false), rows, per_unit_rows, owned_statement_coverage,
    gate_check_summary.


    Run: cd {project_root} && CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10067_v848_ai2science_logits_b.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.

    '
  prior_failures:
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
- id: exp10068-ai2science-admission
  title: 'Exp10068: Admit all 900 unexposed allenai/ai2_arc ARC-Challenge items across Exp10066-Exp10067 L_pad=512 shards,
    cold-recompute all 90 raw .npy logit pairs in float64 (<=1e-12), derive symmetric CGM + Semantic/Spilled/CORTEX/GURI/SHARS/PACE/BCEA/SCRC-I/CTRC
    features, and publish hashed static and online views (label_access_count=0)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 16
  per_unit_rows: true
  milestone: 2026.12.848
  deliverable: results/experiment_10068_v848_ai2science_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10062-ai2science-cohort-authority
    artifact_field: ai2science_cohort_authority_ready_score
    op: ==
    value: 1
  - upstream: exp10066-ai2science-logits-a
    artifact_field: ai2science_logits_a_ready_score
    op: ==
    value: 1
  - upstream: exp10067-ai2science-logits-b
    artifact_field: ai2science_logits_b_ready_score
    op: ==
    value: 1
  prompt: 'CONTEXT:

    Exp10062 seals 900 balanced unique-question ARC-Challenge items (100% official TRAIN360/CAL240/TEST300), and Exp10066-Exp10067
    collect all 900 dual-pass L_pad=512 logits across 2 equal 450-item shards (90 raw .npy pairs total).

    Exp10068 admits all 900 items purely on CPU with label_access_count=0 and evaluator_vault_opened=false, cold-recomputes
    all 90 raw .npy pairs in float64 (<=1e-12), derives all contrastive energy, probability, length, symmetric CGM, Semantic/Spilled,
    CORTEX, GURI, SHARS, PACE, and BCEA/SCRC-I/CTRC uncertainty features, and writes SHA256-hashed static and online feature
    views.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/truthfulqa_admission_10025.py (READ-ONLY passed V845 L_pad=512 admission reference)

    - python/carnot/reporting/codeagent_admission_10039.py (READ-ONLY passed V846 admission reference)

    - scripts/experiments/experiment_10025_v845_truthfulqa_admission.py (READ-ONLY)

    - tests/python/test_v845_truthfulqa_admission_10025.py (READ-ONLY)


    TASK:

    Admit all 900 ARC-Challenge items across Exp10066 and Exp10067, cold-recompute all 90 raw .npy pairs in float64 (max_abs_recompute_diff
    <= 1e-12), derive full feature vectors without ever opening TEST300 labels (label_access_count=0, evaluator_vault_opened=false),
    verify 0 duplicate item IDs and exact split sizes (TRAIN360/CAL240/TEST300), and publish compact SHA256-hashed static
    and online view sidecars (primary JSON <10 MB).


    Create ONLY new V848-owned files:

    - openspec/capabilities/v848-ai2science-admission-10068/spec.md

    - python/carnot/reporting/ai2science_admission_10068.py

    - scripts/experiments/experiment_10068_v848_ai2science_admission.py

    - tests/python/test_v848_ai2science_admission_10068.py


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):

    - Gating checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified
    module (discovered via AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any
    pre-existing shared module.

    - Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure, and
    every timeout). health_run never changes a gate, verdict, or readiness score.

    - Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget
    is the sole timing gate).

    - Emit gate_policy = "current_milestone_only_v1", verdict_class (one of positive|circular_positive|null|blocked|disqualified|partial;
    never emit partial for external upstream blocks), per_unit_rows (non-empty list of per-unit metrics alongside rows), gate_check_summary,
    health_run, integer random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s (initialized at runner
    entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:

    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference cell, pytest, cold replay, cargo build, subprocess), and inside every loop at <=60s heartbeat
    intervals so no silence gap ever approaches 600s.

    - Write any file over ~200 lines in multiple chunks of <=200 lines with a flushed progress message between writes so no
    single tool call stalls.

    - Stop measurement by 3300s to reserve 1200s for owned verification and 300s for publication inside the 4800s hard cap.

    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).

    - Owned unit tests MUST explicitly assert: milestone == "2026.12.848", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, unified verifier_check across all four severity branches (clean -1, info-only 0, warn
    1, crit 2), direct imports from defining modules (strict mypy --strict clean, zero implicit re-exports), and 100.0% owned
    statement coverage.


    CONCRETE STEPS:

    1. Emit a flushed progress line (`print("[exp10068] phase=...", flush=True)`) at every phase boundary, every 15 raw .npy
    pairs during float64 recompute, before and after pytest/cold_replay, and between every <=200-line file-write chunk.

    2. Read the V845/V846 admission references and authenticate Exp10062, Exp10066, and Exp10067 artifacts (never open TEST300
    vault).

    3. Write openspec/capabilities/v848-ai2science-admission-10068/spec.md (REQ-V848-AI2SCIENCE-ADMISSION-1..6, SCENARIO-V848-AI2SCIENCE-ADMISSION-1..6).

    4. Implement python/carnot/reporting/ai2science_admission_10068.py and scripts/experiments/experiment_10068_v848_ai2science_admission.py
    performing 90-pair float64 recompute (<=1e-12), full feature extraction, and hashed static/online view publication.

    5. Write tests/python/test_v848_ai2science_admission_10068.py covering 100.0% owned statements, milestone/task_id/experiment_id/random_seed/reproducibility_checksum
    assertions, all 4 severity branches of unified verifier_check, zero-TAUTOLOGY check, and outside-checkout cold replay.

    6. Run owned gating checks (AST importer check, pytest 100.0% owned coverage, ruff check/format, mypy --strict, spec coverage,
    outside-checkout cold replay, adversarial_verify.py --json, verdict_row_consistency_lint.py), run bounded non-blocking
    health_run (<=300s), and publish results/experiment_10068_v848_ai2science_admission.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10068), task_id ("exp10068-ai2science-admission"), milestone ("2026.12.848"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10068), reproducibility_checksum, inference_substrate, inference_substrate_class
    ("no_model_load"), MODEL_SPECS ([]), target_model, verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, health_run, ai2science_admission_ready_score, admitted_item_count (900), raw_pair_count (90), max_abs_recompute_diff,
    static_view_reference, online_view_reference, label_access_count (0), evaluator_vault_opened (false), rows, per_unit_rows,
    owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10068_v848_ai2science_admission.py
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
- id: exp10069-ai2science-prospective-energy
  title: 'Exp10069: Fit and seal 26 prospective ARC-Challenge item arms (10 in-domain + 16 unchanged zero-shot heads from
    all 15 retained upstream authorities Exp10040 Code-Agent through Exp9799 General) on official TRAIN360/CAL240 with SCRC-I
    (2512.12844), CTRC L-statistic CVaR (2502.20285), BB-CRC/RBWA-CRC (2509.23007), BCEA 3-way abstention (2606.16667), Betting
    e-CRC (2606.29054), SLICE (2610.13855), and Pure-CAL240 FST-CP strictly before TEST300 access'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 18
  per_unit_rows: true
  milestone: 2026.12.848
  deliverable: results/experiment_10069_v848_ai2science_prospective_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10068-ai2science-admission
    artifact_field: ai2science_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: v846_codeagent_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: v845_truthfulqa_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: v844_wiki_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: v842_acl_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: v840_mmlupro_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: v838_nlifever_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: v837_tool_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: v836_readme_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: v835_summ_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: v834_gsmplus_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: v833_prmbench_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: v831_fever_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: v830_qa_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: v829_dialogue_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: v828_general_heads_retained_score
    op: ==
    value: 1
  prompt: 'CONTEXT:

    Exp10069 fulfills CLAUDE.md''s Energy-Based Calibrated-Decision Training Floor on official TRAIN360/CAL240 of allenai/ai2_arc
    ARC-Challenge without touching frozen generator weights or opening TEST300 labels.

    In addition to Carnot''s established 26-head prospective stack (10 in-domain arms including localized_contrastive_energy,
    probability_length_rich, combined_rich, symmetric CGM energy vs prob control, KAN spline, plus 16 unchanged zero-shot
    transfer heads from all 15 retained upstream authorities Exp10040 Code-Agent through Exp9799 General), Exp10069 calibrates
    strictly on official CAL240:

    - SCRC-I (arXiv:2512.12844): two-stage selective conformal risk control (calibration-only PAC variant, zero TEST access).

    - CTRC (arXiv:2502.20285): conformal upper-tail distortion / CVaR risk control via L-statistics.

    - BB-CRC / RBWA-CRC (arXiv:2509.23007): batched bootstrap & randomized weighted-average CRC.

    - BCEA (arXiv:2606.16667): 3-way accept / abstain / escalate-evidence conformal policy.

    - Betting e-CRC & Kotte feasibility floor (arXiv:2606.29054), SLICE (arXiv:2610.13855), and Pure-CAL240 FST-CP (n_min=29).


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/truthfulqa_prospective_energy_10026.py (READ-ONLY passed V845 L_pad=512 prospective reference)

    - python/carnot/reporting/codeagent_prospective_energy_10040.py (READ-ONLY passed V846 25-head prospective reference)

    - scripts/experiments/experiment_10040_v846_codeagent_prospective_energy.py (READ-ONLY)


    TASK:

    Fit all 10 in-domain item heads on official TRAIN360, load all 16 unchanged zero-shot transfer heads from all 15 retained
    authorities (Exp10040 through Exp9799), calibrate SCRC-I (2512.12844), CTRC CVaR (2502.20285), BB-CRC/RBWA-CRC (2509.23007),
    BCEA 3-way (2606.16667), Betting e-CRC (2606.29054), SLICE (2610.13855), and Pure-CAL240 FST-CP strictly on official CAL240,
    and seal SHA256-hashed fitted_heads.json + prospective TEST300 predictions strictly before TEST300 vault opening (test_label_access_count=0,
    evaluator_vault_opened=false).


    Create ONLY new V848-owned files:

    - openspec/capabilities/v848-ai2science-prospective-energy-10069/spec.md

    - python/carnot/reporting/ai2science_prospective_energy_10069.py

    - scripts/experiments/experiment_10069_v848_ai2science_prospective_energy.py

    - tests/python/test_v848_ai2science_prospective_energy_10069.py


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):

    - Gating checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified
    module (discovered via AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any
    pre-existing shared module.

    - Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure, and
    every timeout). health_run never changes a gate, verdict, or readiness score.

    - Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget
    is the sole timing gate).

    - Emit gate_policy = "current_milestone_only_v1", verdict_class (one of positive|circular_positive|null|blocked|disqualified|partial;
    never emit partial for external upstream blocks), per_unit_rows (non-empty list of per-unit metrics alongside rows), gate_check_summary,
    health_run, integer random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s (initialized at runner
    entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:

    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference cell, pytest, cold replay, cargo build, subprocess), and inside every loop at <=60s heartbeat
    intervals so no silence gap ever approaches 600s.

    - Write any file over ~200 lines in multiple chunks of <=200 lines with a flushed progress message between writes so no
    single tool call stalls.

    - Stop measurement by 3300s to reserve 1200s for owned verification and 300s for publication inside the 4800s hard cap.

    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).

    - Owned unit tests MUST explicitly assert: milestone == "2026.12.848", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, unified verifier_check across all four severity branches (clean -1, info-only 0, warn
    1, crit 2), direct imports from defining modules (strict mypy --strict clean, zero implicit re-exports), and 100.0% owned
    statement coverage.


    CONCRETE STEPS:

    1. Emit a flushed progress line (`print("[exp10069] phase=...", flush=True)`) at every phase boundary, before and after
    fitting/calibration/pytest/cold_replay, and between every <=200-line file-write chunk.

    2. Read the V845/V846 prospective references and authenticate Exp10068''s static view plus all 15 retained upstream transfer
    head authorities (Exp10040 through Exp9799).

    3. Write openspec/capabilities/v848-ai2science-prospective-energy-10069/spec.md (REQ-V848-AI2SCIENCE-STATIC-1..6, SCENARIO-V848-AI2SCIENCE-STATIC-1..6).

    4. Implement python/carnot/reporting/ai2science_prospective_energy_10069.py and scripts/experiments/experiment_10069_v848_ai2science_prospective_energy.py
    fitting 10 in-domain heads on TRAIN360, loading 16 zero-shot heads, calibrating SCRC-I/CTRC/BB-CRC/RBWA-CRC/BCEA/e-CRC/SLICE/FST-CP
    on CAL240, and sealing hashed fitted_heads.json and prospective TEST300 predictions without opening TEST300 labels.

    5. Write tests/python/test_v848_ai2science_prospective_energy_10069.py covering 100.0% owned statements, milestone/task_id/experiment_id/random_seed/reproducibility_checksum
    assertions, all 4 severity branches of unified verifier_check, SCRC-I/CTRC/BB-CRC/BCEA mathematical properties, and outside-checkout
    cold replay.

    6. Run owned gating checks (AST importer check, pytest 100.0% owned coverage, ruff check/format, mypy --strict, spec coverage,
    outside-checkout cold replay, adversarial_verify.py --json, verdict_row_consistency_lint.py), run bounded non-blocking
    health_run (<=300s), and publish results/experiment_10069_v848_ai2science_prospective_energy.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10069), task_id ("exp10069-ai2science-prospective-energy"), milestone ("2026.12.848"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10069), reproducibility_checksum, inference_substrate, inference_substrate_class
    ("no_model_load"), MODEL_SPECS ([]), target_model, verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, health_run, ai2science_static_predictions_ready_score, head_count (26), fitted_heads_reference, static_predictions_reference,
    scrc_i_calibration_summary, ctrc_calibration_summary, bbcrc_calibration_summary, bcea_calibration_summary, ecrc_and_slice_calibration_summary,
    fst_cp_calibration_summary, test_label_access_count (0), evaluator_vault_opened (false), rows, per_unit_rows, owned_statement_coverage,
    gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10069_v848_ai2science_prospective_energy.py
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
- id: exp10070-ai2science-shifted-self-learning
  title: 'Exp10070: Run TAUTOLOGY-clean causal delayed-block FR-11 shifted continuous self-learning (V840 MMLU-Pro same-stratum
    prior vs V845 TruthfulQA cross-domain prior -> ARC-Challenge STREAM360, 12 delayed blocks of 30) with KAN-CL (2605.12306),
    non-interfering SCRC-I (2512.12844) + CTRC (2502.20285) + CSA Ville e-process (2605.20270) + BB-CRC + BCEA + SLICE + e-GAI
    + CARE + PACE shadows (0.0 diff), and real E2E-020 exit-73 crash recovery (0.0 diff)'
  phase: 3
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 18
  per_unit_rows: true
  milestone: 2026.12.848
  deliverable: results/experiment_10070_v848_ai2science_shifted_self_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10068-ai2science-admission
    artifact_field: ai2science_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: v840_mmlupro_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10061-contract
    artifact_field: v845_truthfulqa_heads_retained_score
    op: ==
    value: 1
  prompt: "CONTEXT:\nExp10070 advances FR-11 continuous self-learning on Carnot's first 100%-official-3-split science-reasoning\
    \ stream (ARC-Challenge STREAM360 = official TRAIN360 presented causally in 12 delayed blocks of 30), contrasting a same-stratum\
    \ Expert/Science MCQA prior (V840 MMLU-Pro) against a cross-domain open-domain prior (V845 TruthfulQA) at matched L_pad=512\
    \ (zero pad-length confound per Exp10060's reopen condition!).\nIt pairs KAN-CL (2605.12306) continual spline adaptation\
    \ with non-interfering online shadows \u2014 SCRC-I (2512.12844), CTRC (2502.20285), CSA anytime-valid Ville e-process\
    \ (2605.20270), BB-CRC (2509.23007), BCEA (2606.16667), SLICE (2610.13855), e-GAI, CARE, and PACE (0.0 interference diff)\
    \ \u2014 and verifies real E2E-020 hard-exit (exit code 73) crash recovery with 0.0 bit diff. TEST300 vault stays strictly\
    \ unopened.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/truthfulqa_shifted_self_learning_10027.py (READ-ONLY\
    \ passed V845 online self-learning reference)\n- python/carnot/reporting/codeagent_shifted_self_learning_10041.py (READ-ONLY\
    \ passed V846 online self-learning reference)\n- scripts/experiments/experiment_10041_v846_codeagent_shifted_self_learning.py\
    \ (READ-ONLY)\n\nTASK:\nRun causal delayed-block shifted continuous self-learning on ARC-Challenge STREAM360 (12 blocks\
    \ of 30, feedback released only AFTER scoring each block; zero TEST300 label access), comparing V840 MMLU-Pro vs V845\
    \ TruthfulQA priors, KAN-CL spline adaptation, non-interfering SCRC-I/CTRC/CSA/BB-CRC/BCEA/SLICE/e-GAI/CARE/PACE shadows\
    \ (assert shadow_non_interference_max_abs_diff == 0.0), and real E2E-020 subprocess exit-73 crash recovery (assert crash_recovery_max_abs_diff\
    \ == 0.0). Seal prospective online predictions on TEST300 without opening TEST300 labels.\n\nCreate ONLY new V848-owned\
    \ files:\n- openspec/capabilities/v848-ai2science-shifted-self-learning-10070/spec.md\n- python/carnot/reporting/ai2science_shifted_self_learning_10070.py\n\
    - scripts/experiments/experiment_10070_v848_ai2science_shifted_self_learning.py\n- tests/python/test_v848_ai2science_shifted_self_learning_10070.py\n\
    \nVALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):\n- Gating checks cover\
    \ ONLY files created or modified by THIS task plus existing tests that directly import a modified module (discovered via\
    \ AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any pre-existing shared\
    \ module.\n- Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure,\
    \ and every timeout). health_run never changes a gate, verdict, or readiness score.\n- Wall-clock timing is a reported\
    \ measurement only (never assert timing in new tests; external Victris 1000 ms reply budget is the sole timing gate).\n\
    - Emit gate_policy = \"current_milestone_only_v1\", verdict_class (one of positive|circular_positive|null|blocked|disqualified|partial;\
    \ never emit partial for external upstream blocks), per_unit_rows (non-empty list of per-unit metrics alongside rows),\
    \ gate_check_summary, health_run, integer random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s\
    \ (initialized at runner entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle\
    \ = false.\n\nLIVENESS, CHUNKING, AND STE100 DISCIPLINE:\n- Flush a timestamped progress line (`print(..., flush=True)`)\
    \ at EVERY phase boundary, BEFORE and AFTER every minute-scale call (model load, inference cell, pytest, cold replay,\
    \ cargo build, subprocess), and inside every loop at <=60s heartbeat intervals so no silence gap ever approaches 600s.\n\
    - Write any file over ~200 lines in multiple chunks of <=200 lines with a flushed progress message between writes so no\
    \ single tool call stalls.\n- Stop measurement by 3300s to reserve 1200s for owned verification and 300s for publication\
    \ inside the 4800s hard cap.\n- Write all new prose, docstrings, comments, and spec text in Simplified Technical English\
    \ (STE100-spirit: short active sentences, <=20 words per instruction, plain words, no emojis).\n- Owned unit tests MUST\
    \ explicitly assert: milestone == \"2026.12.848\", exact task_id, exact experiment_id, integer random_seed, sha256 reproducibility_checksum,\
    \ unified verifier_check across all four severity branches (clean -1, info-only 0, warn 1, crit 2), direct imports from\
    \ defining modules (strict mypy --strict clean, zero implicit re-exports), and 100.0% owned statement coverage.\n\nCONCRETE\
    \ STEPS:\n1. Emit a flushed progress line (`print(\"[exp10070] phase=...\", flush=True)`) at every phase boundary, after\
    \ every 3 delayed blocks, before and after the E2E-020 exit-73 subprocess and pytest/cold_replay, and between every <=200-line\
    \ file-write chunk.\n2. Read the V845/V846 shifted self-learning references and authenticate Exp10068's online view plus\
    \ V840 MMLU-Pro and V845 TruthfulQA prior authorities.\n3. Write openspec/capabilities/v848-ai2science-shifted-self-learning-10070/spec.md\
    \ (REQ-V848-AI2SCIENCE-ONLINE-1..6, SCENARIO-V848-AI2SCIENCE-ONLINE-1..6).\n4. Implement python/carnot/reporting/ai2science_shifted_self_learning_10070.py\
    \ and scripts/experiments/experiment_10070_v848_ai2science_shifted_self_learning.py executing the 12-block causal stream,\
    \ KAN-CL, all 9 non-interfering shadows (0.0 diff), real E2E-020 exit-73 recovery (0.0 diff), and sealed online TEST300\
    \ predictions.\n5. Write tests/python/test_v848_ai2science_shifted_self_learning_10070.py covering 100.0% owned statements,\
    \ milestone/task_id/experiment_id/random_seed/reproducibility_checksum assertions, all 4 severity branches of unified\
    \ verifier_check, shadow non-interference, E2E-020 exit-73 recovery, and outside-checkout cold replay.\n6. Run owned gating\
    \ checks (AST importer check, pytest 100.0% owned coverage, ruff check/format, mypy --strict, spec coverage, outside-checkout\
    \ cold replay, adversarial_verify.py --json, verdict_row_consistency_lint.py), run bounded non-blocking health_run (<=300s),\
    \ and publish results/experiment_10070_v848_ai2science_shifted_self_learning.json.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id\
    \ (10070), task_id (\"exp10070-ai2science-shifted-self-learning\"), milestone (\"2026.12.848\"), gate_policy (\"current_milestone_only_v1\"\
    ), honest_verdict, verdict_class, random_seed (10070), reproducibility_checksum, inference_substrate, inference_substrate_class\
    \ (\"no_model_load\"), MODEL_SPECS ([]), target_model, verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference,\
    \ runner_identity, health_run, ai2science_online_predictions_ready_score, stream_item_count (360), block_count (12), prior_comparison_summary,\
    \ shadow_non_interference_max_abs_diff (0.0), csa_eprocess_shadow_summary, scrc_ctrc_shadow_summary, crash_recovery_exit_code\
    \ (73), crash_recovery_max_abs_diff (0.0), online_predictions_reference, test_label_access_count (0), evaluator_vault_opened\
    \ (false), rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_10070_v848_ai2science_shifted_self_learning.py --date {date}. Do\
    \ NOT push. Do NOT modify scripts/research_conductor.py.\n"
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
- id: exp10071-ai2science-decision-audit
  title: 'Exp10071: Authenticate Exp10069/Exp10070 seals, open Exp10062 official allenai/ai2_arc ARC-Challenge test-00000
    TEST300 vault once (N=300, 10,000 paired bootstrap draws, seed=10062), audit Science-MCQA GAP-ORACLE-DISTINCT, combined_rich
    incremental energy fusion, symmetric CGM, SCRC-I (2512.12844) + CTRC tail-risk (2502.20285) + BB-CRC/RBWA-CRC (2509.23007)
    + BCEA 3-way (2606.16667) + Betting e-CRC & Kotte feasibility floor (2606.29054) + SLICE + Pure-CAL240 FST-CP, TRACT length
    tertiles, 15-source transfer, and shifted self-learning'
  phase: 3
  track: evaluation
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 16
  per_unit_rows: true
  milestone: 2026.12.848
  deliverable: results/experiment_10071_v848_ai2science_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10068-ai2science-admission
    artifact_field: ai2science_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10069-ai2science-prospective-energy
    artifact_field: ai2science_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp10070-ai2science-shifted-self-learning
    artifact_field: ai2science_online_predictions_ready_score
    op: ==
    value: 1
  prompt: 'CONTEXT:

    Exp10071 is Carnot''s one-shot sealed evaluation of official allenai/ai2_arc ARC-Challenge test-00000 TEST300 (N=300,
    closing Carnot''s final Mycelium singleton stratum Expert/Science MCQA k=1->2).

    Before reading TEST300 labels, Exp10071 SHA256-authenticates Exp10069''s sealed 26-head prospective predictions and Exp10070''s
    sealed online predictions. Zero parameter or threshold updates are allowed after opening the TEST300 vault.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/truthfulqa_decision_audit_10028.py (READ-ONLY passed V845 L_pad=512 audit reference)

    - python/carnot/reporting/codeagent_decision_audit_10042.py (READ-ONLY passed V846 audit reference)

    - scripts/experiments/experiment_10028_v845_truthfulqa_decision_audit.py (READ-ONLY)


    TASK:

    Authenticate Exp10068, Exp10069, and Exp10070 seals, open Exp10062''s official TEST300 vault once (N=300, 10,000 paired
    bootstrap draws, seed=10062), and emit an honest verdict (`positive` ONLY if pre-specified primary gate beats probability_length_rich
    with 95% CI > 0 on BOTH AUROC and Brier, else honest `null`) auditing:

    1. Primary GAP-ORACLE-DISTINCT: standalone localized_contrastive_energy vs probability_length_rich.

    2. Incremental Energy Fusion: combined_rich vs probability_length_rich.

    3. Secondary symmetric CGM: cgm_semantic_energy vs cgm_prob_control.

    4. Conformal certification frontier: SCRC-I (2512.12844), CTRC upper-tail CVaR (2502.20285), BB-CRC/RBWA-CRC (2509.23007),
    BCEA 3-way accept/abstain/escalate (2606.16667), Betting e-CRC & Kotte feasibility abstention floor (2606.29054), SLICE
    (2610.13855), and Pure-CAL240 FST-CP.

    5. TRACT length-tertile stratification, all 15-source zero-shot transfer heads (16 arms), and Exp10070 shifted self-learning.

    Record every per-item / per-arm comparison row in per_unit_rows/rows so headlines are mechanically auditable.


    Create ONLY new V848-owned files:

    - openspec/capabilities/v848-ai2science-decision-audit-10071/spec.md

    - python/carnot/reporting/ai2science_decision_audit_10071.py

    - scripts/experiments/experiment_10071_v848_ai2science_decision_audit.py

    - tests/python/test_v848_ai2science_decision_audit_10071.py


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):

    - Gating checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified
    module (discovered via AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any
    pre-existing shared module.

    - Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure, and
    every timeout). health_run never changes a gate, verdict, or readiness score.

    - Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget
    is the sole timing gate).

    - Emit gate_policy = "current_milestone_only_v1", verdict_class (one of positive|circular_positive|null|blocked|disqualified|partial;
    never emit partial for external upstream blocks), per_unit_rows (non-empty list of per-unit metrics alongside rows), gate_check_summary,
    health_run, integer random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s (initialized at runner
    entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:

    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference cell, pytest, cold replay, cargo build, subprocess), and inside every loop at <=60s heartbeat
    intervals so no silence gap ever approaches 600s.

    - Write any file over ~200 lines in multiple chunks of <=200 lines with a flushed progress message between writes so no
    single tool call stalls.

    - Stop measurement by 3300s to reserve 1200s for owned verification and 300s for publication inside the 4800s hard cap.

    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).

    - Owned unit tests MUST explicitly assert: milestone == "2026.12.848", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, unified verifier_check across all four severity branches (clean -1, info-only 0, warn
    1, crit 2), direct imports from defining modules (strict mypy --strict clean, zero implicit re-exports), and 100.0% owned
    statement coverage.


    CONCRETE STEPS:

    1. Emit a flushed progress line (`print("[exp10071] phase=...", flush=True)`) at every phase boundary, before and after
    the 10,000-draw paired bootstrap and pytest/cold_replay, and between every <=200-line file-write chunk.

    2. Read the V845/V846 audit references and authenticate Exp10068, Exp10069, and Exp10070 seals before touching the TEST300
    vault.

    3. Write openspec/capabilities/v848-ai2science-decision-audit-10071/spec.md (REQ-V848-AI2SCIENCE-AUDIT-1..6, SCENARIO-V848-AI2SCIENCE-AUDIT-1..6).

    4. Implement python/carnot/reporting/ai2science_decision_audit_10071.py and scripts/experiments/experiment_10071_v848_ai2science_decision_audit.py
    executing the one-shot 10,000-draw paired bootstrap audit across all 26 heads, conformal/tail-risk/3-way policies, TRACT
    tertiles, 15-source transfer, and shifted learning with Holm-Bonferroni multiplicity control.

    5. Write tests/python/test_v848_ai2science_decision_audit_10071.py covering 100.0% owned statements, milestone/task_id/experiment_id/random_seed/reproducibility_checksum
    assertions, all 4 severity branches of unified verifier_check, pre-seal tamper rejection, honest null vs positive verdict
    branches, and outside-checkout cold replay.

    6. Run owned gating checks (AST importer check, pytest 100.0% owned coverage, ruff check/format, mypy --strict, spec coverage,
    outside-checkout cold replay, adversarial_verify.py --json, verdict_row_consistency_lint.py), run bounded non-blocking
    health_run (<=300s), and publish results/experiment_10071_v848_ai2science_decision_audit.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10071), task_id ("exp10071-ai2science-decision-audit"), milestone ("2026.12.848"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10071), reproducibility_checksum, inference_substrate, inference_substrate_class
    ("no_model_load"), MODEL_SPECS ([]), target_model, verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, health_run, ai2science_audit_complete_score, test_item_count (300), bootstrap_draws (10000), primary_gap_oracle_distinct_summary,
    combined_rich_fusion_summary, secondary_cgm_summary, conformal_and_tail_risk_audit_summary, bcea_three_way_summary, tract_tertile_summary,
    fifteen_source_transfer_summary, shifted_self_learning_audit_summary, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10071_v848_ai2science_decision_audit.py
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
- id: exp10072-ai2science-rust-parity
  title: 'Exp10072: Implement TAUTOLOGY-clean, Kani-disciplined panic-free (2607.01504), zero-unsafe pure-Rust ARC-Challenge
    26-head item scorer + SCRC-I (2512.12844) + CTRC tail-risk (2502.20285) + BB-CRC/RBWA-CRC (2509.23007) + BCEA 3-way (2606.16667)
    + Betting e-CRC (2606.29054) + SLICE (2610.13855) + Pure-CAL240 FST-CP in crates/carnot-core/src/bin/contrastive_energy_10072.rs
    proving <=1e-12 float64 parity across all 900 items'
  phase: 4
  track: rust_parity
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 18
  per_unit_rows: true
  milestone: 2026.12.848
  deliverable: results/experiment_10072_v848_ai2science_rust_parity.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10068-ai2science-admission
    artifact_field: ai2science_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10069-ai2science-prospective-energy
    artifact_field: ai2science_static_predictions_ready_score
    op: ==
    value: 1
  prompt: 'CONTEXT:

    Exp10072 advances FR-05/FR-08/NFR-01/NFR-02 by implementing a zero-unsafe, panic-free (Kani-disciplined arXiv:2607.01504
    checked indexing & finite-float guards, zero unwrap/expect in scoring paths) pure-Rust CLI binary at crates/carnot-core/src/bin/contrastive_energy_10072.rs
    that scores all 900 admitted ARC-Challenge items across all 26 item heads plus SCRC-I, CTRC L-statistic CVaR, BB-CRC/RBWA-CRC,
    BCEA 3-way, Betting e-CRC, SLICE, and Pure-CAL240 FST-CP, matching Exp10069 Python float64 outputs to <=1e-12 with 100%
    decision agreement and zero unsafe blocks. Parity alone does not claim efficacy or hardware speedup.


    EXISTING CODE TO READ FIRST:

    - crates/carnot-core/src/bin/contrastive_energy_10044.rs (READ-ONLY passed V846 zero-unsafe Rust reference)

    - python/carnot/reporting/truthfulqa_rust_parity_10030.py (READ-ONLY passed V845 L_pad=512 Rust parity reference)

    - python/carnot/reporting/codeagent_rust_parity_10044.py (READ-ONLY passed V846 Rust parity reference)


    TASK:

    Implement crates/carnot-core/src/bin/contrastive_energy_10072.rs (zero `unsafe`, zero panicking indexing/unwrap in scoring
    paths, compiles cleanly under `cargo build --release -p carnot-core --bin contrastive_energy_10072`, `cargo test -p carnot-core
    --bin contrastive_energy_10072`, and `cargo clippy -p carnot-core --bin contrastive_energy_10072 -- -D warnings`) and
    its Python parity harness proving <=1e-12 float64 parity across all 900 items and all 26 heads + SCRC-I + CTRC + BB-CRC
    + BCEA + e-CRC + SLICE + FST-CP with 100% decision agreement and test_label_access_count=0.


    Create ONLY new V848-owned files:

    - openspec/capabilities/v848-ai2science-rust-parity-10072/spec.md

    - crates/carnot-core/src/bin/contrastive_energy_10072.rs

    - python/carnot/reporting/ai2science_rust_parity_10072.py

    - scripts/experiments/experiment_10072_v848_ai2science_rust_parity.py

    - tests/python/test_v848_ai2science_rust_parity_10072.py


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):

    - Gating checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified
    module (discovered via AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any
    pre-existing shared module.

    - Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure, and
    every timeout). health_run never changes a gate, verdict, or readiness score.

    - Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget
    is the sole timing gate).

    - Emit gate_policy = "current_milestone_only_v1", verdict_class (one of positive|circular_positive|null|blocked|disqualified|partial;
    never emit partial for external upstream blocks), per_unit_rows (non-empty list of per-unit metrics alongside rows), gate_check_summary,
    health_run, integer random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s (initialized at runner
    entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:

    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference cell, pytest, cold replay, cargo build, subprocess), and inside every loop at <=60s heartbeat
    intervals so no silence gap ever approaches 600s.

    - Write any file over ~200 lines in multiple chunks of <=200 lines with a flushed progress message between writes so no
    single tool call stalls.

    - Stop measurement by 3300s to reserve 1200s for owned verification and 300s for publication inside the 4800s hard cap.

    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).

    - Owned unit tests MUST explicitly assert: milestone == "2026.12.848", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, unified verifier_check across all four severity branches (clean -1, info-only 0, warn
    1, crit 2), direct imports from defining modules (strict mypy --strict clean, zero implicit re-exports), and 100.0% owned
    statement coverage.


    CONCRETE STEPS:

    1. Emit a flushed progress line (`print("[exp10072] phase=...", flush=True)`) at every phase boundary, before and after
    cargo build/test/clippy and pytest/cold_replay, and between every <=200-line file-write chunk.

    2. Read the V846/V845 Rust parity references and authenticate Exp10068 static view and Exp10069 fitted_heads.json (TEST300
    vault stays unopened).

    3. Write openspec/capabilities/v848-ai2science-rust-parity-10072/spec.md (REQ-V848-AI2SCIENCE-RUST-1..6, SCENARIO-V848-AI2SCIENCE-RUST-1..6).

    4. Implement crates/carnot-core/src/bin/contrastive_energy_10072.rs (<=200-line chunks, zero unsafe, checked arithmetic/indexing),
    python/carnot/reporting/ai2science_rust_parity_10072.py, and scripts/experiments/experiment_10072_v848_ai2science_rust_parity.py.

    5. Write tests/python/test_v848_ai2science_rust_parity_10072.py covering 100.0% owned Python statements, milestone/task_id/experiment_id/random_seed/reproducibility_checksum
    assertions, all 4 severity branches of unified verifier_check, zero-unsafe & zero-TAUTOLOGY checks, and outside-checkout
    cold replay.

    6. Run Rust gates (cargo build --release, cargo test, cargo clippy -D warnings, cargo fmt --check on the new bin) and
    Python owned gating checks (AST importer check, pytest 100.0% owned coverage, ruff check/format, mypy --strict, spec coverage,
    outside-checkout cold replay, adversarial_verify.py --json, verdict_row_consistency_lint.py), run bounded non-blocking
    health_run (<=300s), and publish results/experiment_10072_v848_ai2science_rust_parity.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10072), task_id ("exp10072-ai2science-rust-parity"), milestone ("2026.12.848"), gate_policy ("current_milestone_only_v1"),
    honest_verdict, verdict_class, random_seed (10072), reproducibility_checksum, inference_substrate, inference_substrate_class
    ("no_model_load"), MODEL_SPECS ([]), target_model, verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference,
    runner_identity, health_run, ai2science_rust_parity_ready_score, head_count (26), item_count (900), unsafe_block_count
    (0), max_abs_prob_diff_all_heads, max_abs_scrc_ctrc_diff, max_abs_bbcrc_bcea_diff, max_abs_ecrc_slice_diff, decision_agreement_rate
    (1.0), test_label_access_count (0), evaluator_vault_opened (false), rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10072_v848_ai2science_rust_parity.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.

    '
  prior_failures:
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
- id: exp10073-sixteen-benchmark-regime-synthesis
  title: 'Exp10073: Execute SHA256-authenticated 16-benchmark cross-domain, cross-length, 4-cell causal-factorial & incremental
    energy-fusion synthesis (V828-V848, N=4,580 sealed TEST items, label_access_count=0): integrate V846 lettucedetect-code-agent
    (Exp10042) & V848 allenai/ai2_arc ARC-Challenge (Exp10071) eliminating ALL singleton Mycelium strata (Expert/Science MCQA
    k=1->2, L_pad=1024 k=3, span k=4, CGM k=5, combined_rich k=14), integrate Exp10064''s TAUTOLOGY-clean 4-cell 2x2 causal
    factorial disentanglement (TBIK/BlockLock Zero-Shift C2) & Exp10065 Code-Agent native cost, synthesize SCRC-I/CTRC/BB-CRC/BCEA/e-CRC/e-BH/Smoothed-CT/FST-CP
    frontiers + Kotte feasibility floor, leave-one-out sensitivity, and 16x16 transfer'
  phase: 4
  track: analysis
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 18
  per_unit_rows: true
  milestone: 2026.12.848
  deliverable: results/experiment_10073_v848_sixteen_benchmark_regime_synthesis.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10061-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  - upstream: exp10064-causal-factorial-pad-vs-batch
    artifact_field: causal_factorial_shift_ready_score
    op: ==
    value: 1
  - upstream: exp10065-codeagent-native-service-cost
    artifact_field: service_cost_ready_score
    op: ==
    value: 1
  - upstream: exp10071-ai2science-decision-audit
    artifact_field: ai2science_audit_complete_score
    op: ==
    value: 1
  prompt: 'CONTEXT:

    With Exp10064 (TAUTOLOGY-clean 4-cell 2x2 causal factorial), Exp10065 (TAUTOLOGY-clean native Code-Agent cost), and Exp10071
    (sealed official ARC-Challenge TEST300 audit) all qualified, Exp10073 delivers Carnot''s complete, SHA256-authenticated
    16-benchmark cross-domain, cross-length, causal-factorial, and incremental energy-fusion meta-synthesis (V828-V848, N=4,580
    sealed TEST items, ZERO singleton Mycelium strata).

    Exp10073 reads ONLY published sealed audit JSONs plus Exp10029, Exp10064, and Exp10065 with label_access_count=0 and evaluator_vault_opened=false.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/fourteen_benchmark_regime_synthesis_10031.py (READ-ONLY passed V845 14-benchmark synthesis reference)

    - scripts/experiments/experiment_10031_v845_fourteen_benchmark_regime_synthesis.py (READ-ONLY)

    - tests/python/test_v845_fourteen_benchmark_regime_synthesis_10031.py (READ-ONLY)


    TASK:

    Execute a pure-CPU, read-only, SHA256-authenticated 16-benchmark DerSimonian-Laird meta-synthesis (V828-V848, N=4,580
    sealed TEST items, label_access_count=0, evaluator_vault_opened=false):

    1. Integrate all 15 prior sealed audits (Exp9801 through Exp10042) plus Exp10071 (ARC-Challenge), proving singleton_mycelium_strata_count
    == 0 across all Mycelium strata.

    2. Synthesize primary GAP-ORACLE-DISTINCT (k=16), combined_rich incremental energy fusion (k=14), symmetric CGM (k=5),
    4-corpus Span-FDR (CiteGuard vs Smoothed-CT vs Betting e-BH), and SCRC-I/CTRC/BB-CRC/BCEA/e-CRC/FST-CP certification frontiers
    + Kotte (2606.29054) feasibility abstention floor.

    3. Integrate Exp10064''s 4-cell 2x2 causal factorial disentanglement (pure L_pad, pure n_batch/n_ubatch, 2x2 interaction,
    TBIK/BlockLock Zero-Shift Chunked-1024 C2==C0 finding) and Exp10065''s native L_pad=1024 Code-Agent service cost.

    4. Compute leave-one-benchmark-out sensitivity, online learning regime summary, 16x16 zero-shot transfer matrix, and explicit
    scientific limitations (dependent cohorts, missing cells, honest nulls preserved, no unverified replication claims). Keep
    primary JSON strictly <10 MB via hashed sidecars.


    Create ONLY new V848-owned files:

    - openspec/capabilities/v848-sixteen-benchmark-regime-synthesis-10073/spec.md

    - python/carnot/reporting/sixteen_benchmark_regime_synthesis_10073.py

    - scripts/experiments/experiment_10073_v848_sixteen_benchmark_regime_synthesis.py

    - tests/python/test_v848_sixteen_benchmark_regime_synthesis_10073.py


    VALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):

    - Gating checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified
    module (discovered via AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or any
    pre-existing shared module.

    - Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record what ran, every failure, and
    every timeout). health_run never changes a gate, verdict, or readiness score.

    - Wall-clock timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget
    is the sole timing gate).

    - Emit gate_policy = "current_milestone_only_v1", verdict_class (one of positive|circular_positive|null|blocked|disqualified|partial;
    never emit partial for external upstream blocks), per_unit_rows (non-empty list of per-unit metrics alongside rows), gate_check_summary,
    health_run, integer random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s (initialized at runner
    entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle = false.


    LIVENESS, CHUNKING, AND STE100 DISCIPLINE:

    - Flush a timestamped progress line (`print(..., flush=True)`) at EVERY phase boundary, BEFORE and AFTER every minute-scale
    call (model load, inference cell, pytest, cold replay, cargo build, subprocess), and inside every loop at <=60s heartbeat
    intervals so no silence gap ever approaches 600s.

    - Write any file over ~200 lines in multiple chunks of <=200 lines with a flushed progress message between writes so no
    single tool call stalls.

    - Stop measurement by 3300s to reserve 1200s for owned verification and 300s for publication inside the 4800s hard cap.

    - Write all new prose, docstrings, comments, and spec text in Simplified Technical English (STE100-spirit: short active
    sentences, <=20 words per instruction, plain words, no emojis).

    - Owned unit tests MUST explicitly assert: milestone == "2026.12.848", exact task_id, exact experiment_id, integer random_seed,
    sha256 reproducibility_checksum, unified verifier_check across all four severity branches (clean -1, info-only 0, warn
    1, crit 2), direct imports from defining modules (strict mypy --strict clean, zero implicit re-exports), and 100.0% owned
    statement coverage.


    CONCRETE STEPS:

    1. Emit a flushed progress line (`print("[exp10073] phase=...", flush=True)`) at every phase boundary, before and after
    DerSimonian-Laird synthesis and pytest/cold_replay, and between every <=200-line file-write chunk.

    2. Read the V845 14-benchmark synthesis reference and SHA256-authenticate all 16 sealed audit artifacts plus Exp10029,
    Exp10064, and Exp10065.

    3. Write openspec/capabilities/v848-sixteen-benchmark-regime-synthesis-10073/spec.md (REQ-V848-SYNTH16-1..6, SCENARIO-V848-SYNTH16-1..6).

    4. Implement python/carnot/reporting/sixteen_benchmark_regime_synthesis_10073.py and scripts/experiments/experiment_10073_v848_sixteen_benchmark_regime_synthesis.py
    computing all pooled/stratified summaries, causal factorial synthesis, conformal/tail-risk frontiers, leave-one-out sensitivity,
    and 16x16 transfer matrix.

    5. Write tests/python/test_v848_sixteen_benchmark_regime_synthesis_10073.py covering 100.0% owned statements, milestone/task_id/experiment_id/random_seed/reproducibility_checksum
    assertions, all 4 severity branches of unified verifier_check, zero-singleton assertion, and outside-checkout cold replay.

    6. Run owned gating checks (AST importer check, pytest 100.0% owned coverage, ruff check/format, mypy --strict, spec coverage,
    outside-checkout cold replay, adversarial_verify.py --json, verdict_row_consistency_lint.py), run bounded non-blocking
    health_run (<=300s), and publish results/experiment_10073_v848_sixteen_benchmark_regime_synthesis.json.


    REQUIRED ARTIFACT FIELDS:

    experiment_id (10073), task_id ("exp10073-sixteen-benchmark-regime-synthesis"), milestone ("2026.12.848"), gate_policy
    ("current_milestone_only_v1"), honest_verdict, verdict_class, random_seed (10073), reproducibility_checksum, inference_substrate,
    inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model, verifier_is_oracle (false), phase_timings_s,
    task_timestamps, task_clock_reference, runner_identity, health_run, sixteen_benchmark_synthesis_ready_score, benchmark_count
    (16), total_sealed_test_items (4580), singleton_mycelium_strata_count (0), label_access_count (0), evaluator_vault_opened
    (false), primary_pooled_summary, combined_rich_fusion_meta_summary, secondary_cgm_pooled_summary, mycelium_regime_stratification,
    length_regime_and_4cell_causal_factorial_summary, span_and_ebh_fdr_synthesis, conformal_scrc_ctrc_bbcrc_ecrc_bcea_certification_summary,
    leave_one_benchmark_out_summary, online_learning_regime_summary, transfer_matrix_16x16_summary, scientific_limitations,
    rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10073_v848_sixteen_benchmark_regime_synthesis.py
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
- id: exp10074-capstone
  title: 'Exp10074: Unconditionally reconcile all 14 V848 outcomes (Exp10061-Exp10074), recompute stable G1-G4 via publication_gate.py
    --json, preserve V789-V847 lineage read-only (59 milestones), integrate TAUTOLOGY-clean 4-cell 2x2 causal factorial disentanglement
    (Exp10064), native L_pad=1024 Code-Agent service cost (Exp10065), 100%-official-3-split ARC-Challenge audit (Exp10071)
    + SCRC-I/CTRC/BB-CRC/BCEA + Kani-disciplined zero-unsafe 26-head pure-Rust parity (Exp10072), 16-benchmark synthesis (Exp10073,
    N=4,580, zero singleton strata), and Victris v49 (Exp10063), assert milestone==2026.12.848, task_id & random_seed on every
    row, and freeze honest continuation boundaries for V849'
  phase: 4
  track: capstone
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 16
  per_unit_rows: true
  milestone: 2026.12.848
  deliverable: results/experiment_10074_v848_capstone.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prompt: "CONTEXT:\nExp10074 unconditionally reconciles all 14 V848 outcomes (Exp10061-Exp10074) regardless of upstream pass/null/block\
    \ status (never emit verdict_class=\"partial\" for external upstream blocks \u2014 use \"blocked\" if any upstream is\
    \ missing/blocked, or \"positive\"/\"null\" matching the milestone's administrative reconciliation discipline).\nPreserves\
    \ V789-V847 capstone lineage read-only (historical_lineage_count=59) anchored on V847 Exp10060 (sha256:c65cce10e396f44183fa4e0cb9994c8fb564ffb78e32a57157e164749a7c29e9)\
    \ and openspec/change-proposals/v847-capstone-inputs.json (sha256:838d459fbbc1cf9db1719604b96073b385333f3a7e9eb24958bbdb892273590f).\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v847_capstone.py (READ-ONLY passed V847 capstone reference)\n\
    - openspec/change-proposals/v847-capstone-inputs.json (READ-ONLY)\n- scripts/experiments/experiment_10060_v847_capstone.py\
    \ (READ-ONLY)\n- tests/python/test_v847_capstone_10060.py (READ-ONLY)\n\nTASK:\nReconcile all 14 V848 outcomes (Exp10061-Exp10074),\
    \ recompute stable G1-G4 via scripts/publication_gate.py --json (never emit deprecated publication_blocker_count; report\
    \ unmet_gates), preserve V789-V847 lineage read-only in openspec/change-proposals/v848-capstone-inputs.json (historical_lineage_count=59),\
    \ authenticate every producer's milestone == \"2026.12.848\", exact task_id, exact experiment_id, integer random_seed,\
    \ sha256 reproducibility_checksum, and gate_policy == \"current_milestone_only_v1\", integrate Exp10063, Exp10064, Exp10065,\
    \ Exp10071, Exp10072, and Exp10073 without inferring unmeasured scientific success, enforce <10 MB primary JSON via hashed\
    \ sidecars, and freeze honest V849 continuation boundaries.\n\nCreate ONLY new V848-owned files:\n- openspec/capabilities/v848-capstone-10074/spec.md\n\
    - openspec/change-proposals/v848-capstone-inputs.json\n- python/carnot/reporting/v848_capstone.py\n- scripts/experiments/experiment_10074_v848_capstone.py\n\
    - tests/python/test_v848_capstone_10074.py\n\nVALIDATION GATE POLICY (operator decision 2026-11-30; gate_policy = current_milestone_only_v1):\n\
    - Gating checks cover ONLY files created or modified by THIS task plus existing tests that directly import a modified\
    \ module (discovered via AST import inspection). Never modify python/carnot/reporting/historical_contract_inputs.py or\
    \ any pre-existing shared module.\n- Older milestone suites run ONLY in a bounded, post-gate non-blocking health_run (record\
    \ what ran, every failure, and every timeout). health_run never changes a gate, verdict, or readiness score.\n- Wall-clock\
    \ timing is a reported measurement only (never assert timing in new tests; external Victris 1000 ms reply budget is the\
    \ sole timing gate).\n- Emit gate_policy = \"current_milestone_only_v1\", verdict_class (one of positive|circular_positive|null|blocked|disqualified|partial;\
    \ never emit partial for external upstream blocks), per_unit_rows (non-empty list of per-unit metrics alongside rows),\
    \ gate_check_summary, health_run, integer random_seed, sha256 reproducibility_checksum, structured dict phase_timings_s\
    \ (initialized at runner entry), task_timestamps, task_clock_reference, runner_identity, target_model, and verifier_is_oracle\
    \ = false.\n\nLIVENESS, CHUNKING, AND STE100 DISCIPLINE:\n- Flush a timestamped progress line (`print(..., flush=True)`)\
    \ at EVERY phase boundary, BEFORE and AFTER every minute-scale call (model load, inference cell, pytest, cold replay,\
    \ cargo build, subprocess), and inside every loop at <=60s heartbeat intervals so no silence gap ever approaches 600s.\n\
    - Write any file over ~200 lines in multiple chunks of <=200 lines with a flushed progress message between writes so no\
    \ single tool call stalls.\n- Stop measurement by 3300s to reserve 1200s for owned verification and 300s for publication\
    \ inside the 4800s hard cap.\n- Write all new prose, docstrings, comments, and spec text in Simplified Technical English\
    \ (STE100-spirit: short active sentences, <=20 words per instruction, plain words, no emojis).\n- Owned unit tests MUST\
    \ explicitly assert: milestone == \"2026.12.848\", exact task_id, exact experiment_id, integer random_seed, sha256 reproducibility_checksum,\
    \ unified verifier_check across all four severity branches (clean -1, info-only 0, warn 1, crit 2), direct imports from\
    \ defining modules (strict mypy --strict clean, zero implicit re-exports), and 100.0% owned statement coverage.\n\nCONCRETE\
    \ STEPS:\n1. Emit a flushed progress line (`print(\"[exp10074] phase=...\", flush=True)`) at every phase boundary, before\
    \ and after scripts/publication_gate.py --json and pytest/cold_replay, and between every <=200-line file-write chunk.\n\
    2. Read the V847 capstone references and authenticate V847 Exp10060 (sha256:c65cce10e396f44183fa4e0cb9994c8fb564ffb78e32a57157e164749a7c29e9)\
    \ and openspec/change-proposals/v847-capstone-inputs.json (sha256:838d459fbbc1cf9db1719604b96073b385333f3a7e9eb24958bbdb892273590f).\n\
    3. Write openspec/capabilities/v848-capstone-10074/spec.md (REQ-V848-CAPSTONE-1..6, SCENARIO-V848-CAPSTONE-1..6) and openspec/change-proposals/v848-capstone-inputs.json\
    \ preserving V789-V847 lineage (59 milestones).\n4. Implement python/carnot/reporting/v848_capstone.py and scripts/experiments/experiment_10074_v848_capstone.py\
    \ reconciling all 14 outcomes, recomputing G1-G4, offloading bulky tables to hashed sidecars (<10 MB primary JSON), and\
    \ freezing honest V849 continuation boundaries.\n5. Write tests/python/test_v848_capstone_10074.py covering 100.0% owned\
    \ statements, milestone/task_id/experiment_id/random_seed/reproducibility_checksum assertions, all 4 severity branches\
    \ of unified verifier_check, upstream blocked vs complete disposition branches, and outside-checkout cold replay.\n6.\
    \ Run owned gating checks (AST importer check, pytest 100.0% owned coverage, ruff check/format, mypy --strict, spec coverage,\
    \ outside-checkout cold replay, adversarial_verify.py --json, verdict_row_consistency_lint.py), run bounded non-blocking\
    \ health_run (<=300s), and publish results/experiment_10074_v848_capstone.json.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id\
    \ (10074), task_id (\"exp10074-capstone\"), milestone (\"2026.12.848\"), gate_policy (\"current_milestone_only_v1\"),\
    \ honest_verdict, verdict_class, random_seed (10074), reproducibility_checksum, inference_substrate, inference_substrate_class\
    \ (\"no_model_load\"), MODEL_SPECS ([]), target_model, verifier_is_oracle (false), phase_timings_s, task_timestamps, task_clock_reference,\
    \ runner_identity, health_run, reconciliation_ready_score, g1, g2, g3, g4, paper_ready, unmet_gates, identity_issues,\
    \ authentication_issues, historical_lineage_count (59), causal_factorial_4cell_summary, codeagent_native_cost_summary,\
    \ ai2science_cohort_and_shards_summary, ai2science_science_summary, ai2science_rust_parity_summary, sixteen_benchmark_synthesis_summary,\
    \ shifted_learning_summary, victris_summary, outcome_rows, continuation_decisions, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10074_v848_capstone.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.\n"
  prior_failures:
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
