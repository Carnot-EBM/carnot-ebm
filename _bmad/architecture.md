# Carnot — Architecture

## V855 planned execution, retained V854 7/8 passed assets (triple runtimes `C0`/`C3`/`C2`, dual native `C2` costs `Exp10106`/`Exp10138`, four `C2` Rust parities `Exp10093`/`10120`/`10121`/`10139`, passed `MuSR` shard `Exp10145` / admission `Exp10146` / shifted self-learning `Exp10148`, unopened `HaluEval/summarization-Long` authority `Exp10153`, & 20-source transfer heads `Exp10135`–`Exp9799`), clean `TAUR-Lab/MuSR` closure (31-arm static seal fixing `Exp10147` missing `duration_s` + `CIC` `2607.04430`, sealed `TEST90` audit, 3rd-family native `MuSR C2` cost + `2607.16183`/`2506.15121`/`2602.15985` map, & zero-unsafe 31-head pure-Rust parity), full `HaluEval/summarization-Long` Zero-Shift `C2` replication (2x300 shards, 600-item admission with `2605.18909` decoupling, 32-arm prospective energy + `CIC`, shifted self-learning with `2511.12828` `KAN-Forgetting` shadow, & sealed `TEST180` audit), landmark 22-benchmark 4-family-`C2` & short-vs-long synthesis (`V828`–`V855`, `N=5,690`, exact `C0 k=13 / C3 k=3 / C2 k=6`), and Victris v56 — 2026-12-12

V855 (`2026.12.855`) proposes fourteen tasks, `Exp10155`–`Exp10168`, across four phases. Planning changes no runtime code.
In V854 (`results/operational_retro_2026_12_854.json`, `sha256:bc79dca954ad16a35f101b6684828353cbc43d35c1136363adc33f73649bf797`, `experiments_completed=8`, `60.7 min`), seven of eight executed tasks passed cleanly under `gate_policy = current_milestone_only_v1` with zero adversarial flags: `Exp10143` contract, `Exp10144` Victris `v55_exp10144` (`max_tick_ms=2.6523`, offline `null`), `Exp10145` `TAUR-Lab/MuSR` single Zero-Shift `C2` shard (`602` GPU1 fwds, `0.0` spot-check diff), `Exp10146` `MuSR` 300-item admission, `Exp10148` `MuSR` shifted self-learning (`TEST90` unopened), `Exp10153` pre-sealed unopened `HaluEval/summarization-Long` 600-item authority (`100.0%` >512 tokens, `answer_len_auroc=0.4801`, `0` overlap vs `57` rosters, 2x300 shards, `evaluator_vault_unopened=true`), and `Exp10154` capstone (`reconciliation_ready_score=1`, `G1–G4` all `true`, `unmet_gates=[]`, `historical_lineage_count=65`). Forensic audit isolated one mechanical defect: `Exp10147` (`sha256:fe368a52...`) passed 9 of 10 gates (`100.0%` coverage across `458/458` statements, `cold_replay` exit `0`, `row_lint` exit `0`, `test_label_access_count=0`) and disqualified solely on `verifier_check` (`METHODOLOGY_MISSING` warn: missing top-level `duration_s`), pre-gate blocking `Exp10149`–`Exp10152` cleanly with zero wasted GPU time and keeping `Exp10141` `TEST90` unopened.

V855 preserves V854 byte-for-byte (`research-roadmap-v854-preserved-20261212.md` and `research-roadmap-v854-queue-preserved-20261212.yaml`) and executes all V854 continuation boundaries. `Exp10155` retains all thirty-four passed upstream scientific assets (`Exp9774` `C0`, `Exp9981` `C3`, `Exp10078` `Zero-Shift C2`, `Exp10106`/`Exp10138` native `C2` costs, `Exp10093`/`Exp10120`/`Exp10121`/`Exp10139` `C2` pure-Rust parities, `Exp10141`/`Exp10145`/`Exp10146`/`Exp10148` passed `MuSR` assets, `Exp10153` unopened `HaluEval/summarization-Long` authority, and all 20 transfer head authorities `Exp10135`–`Exp9799`) plus all 20 prior sealed audits, `Exp10140` synthesis, `Exp10144` Victris v55, and `Exp10154` capstone while keeping `historical_contract_inputs.py` read-only, `Exp10147` diagnostic-only, and `Exp10149`–`Exp10152` blocked-only. `Exp10156` advances Victris to `v56_exp10156` (`CIC` `2607.04430`, `KAN-Forgetting` `2511.12828`, `Thermodynamic-Decoupling` `2605.18909`, `Equilibrium-Thermodynamic` `2607.16183`, 56-gen Conformal Elo under external 1000 ms budget only). `Exp10157`–`Exp10160` close `TAUR-Lab/MuSR` end-to-end: `Exp10157` cleanly seals all 31 static arms with positive float `duration_s > 0` + missing-`duration_s` fail-closed unit tests + `<=1e-12` diagnostic parity vs `Exp10147` + `CIC` (`2607.04430`), `Exp10158` opens sealed `TEST90` once (`N=90`, 10k draws, `seed=10141`), `Exp10159` benchmarks 3rd-family native `MuSR C2` complete-service cost (`600` GPU1 fwds, `<2s` Real-Heads Pre-Flight Parity vs `Exp10157`), and `Exp10160` proves zero-unsafe 31-head pure-Rust parity on `MuSR` (`<=1e-12`, `0` unsafe). `Exp10161`–`Exp10166` execute pre-sealed `HaluEval/summarization-Long` end-to-end (2x300 Zero-Shift `C2` shards `602` fwds each with `2605.18909` decoupling, 600-item admission `<=1e-12`, 32-arm prospective energy + `CIC` incl. `Exp10157` `MuSR` & `Exp9894` `HaluEval/summ C0`, FR-11 shifted self-learning `HaluEval/summ C0` vs `RAGTruth/Summary C2 -> Summ-Long C2 STREAM240` with `2511.12828` `KAN-Forgetting` shadow & E2E-020 exit-73, and sealed `TEST180` audit testing >512-token replication of V835's flagship `+13.62pp` win). `Exp10167` delivers the landmark 22-benchmark 4-family-`C2` & paired short-vs-long synthesis (`V828`–`V855`, `N=5,690`, exact `C0 k=13 / C3 k=3 / C2 k=6`), and `Exp10168` unconditionally reconciles all 14 outcomes (`milestone == "2026.12.855"`, `historical_lineage_count=66`) under `gate_policy = current_milestone_only_v1`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V854 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V854 planned execution, retained V853 clean 12/12 assets (triple runtimes `C0`/`C3`/`C2`, dual native `C2` costs `Exp10106`/`Exp10138`, four `C2` Rust parities `Exp10093`/`10120`/`10121`/`10139`, unopened `TAUR-Lab/MuSR` authority `Exp10141`, & 20-source transfer heads `Exp10135`–`Exp9799`), `TAUR-Lab/MuSR` long-context Zero-Shift `C2` execution (single shard `0:300`, 300-item admission, 31-arm prospective energy + `SHIFT-JEV` `2610.34329` + `GeoCA` + `TECP` + `CPR`), zero-runtime-confound shifted self-learning (`cais/mmlu C2` vs `RAGTruth/Summary C2 -> MuSR C2 STREAM120` with `COP` `2512.07770` & `OCIRA` `2511.04275` shadows), sealed `TEST90` audit, 3rd-family native `C2` complete-service cost (`MuSR` long-context + `2610.03972`/`2602.05595` map), zero-unsafe 31-head pure-Rust parity (`MuSR`), landmark 21-benchmark 3-family-`C2` synthesis (`V828`–`V854`, `N=5,510`, exact `C0 k=13 / C3 k=3 / C2 k=5`), pre-sealed 22nd unexposed long-context authority (`HaluEval/summarization-Long`, 600 length-neutral items, `100%` >512 tokens, `0` overlap vs 57 rosters), and Victris v55 — 2026-12-12

V854 (`2026.12.854`) proposes twelve tasks, `Exp10143`–`Exp10154`, across four phases. Planning changes no runtime code.
In V853 (`results/operational_retro_2026_12_853.json`, `sha256:ef0bba008fc895ae79bd5a982f55c035965b44ada00e494e9a88f13825e5c911`, `experiments_completed=12`, `96.4 min`), all twelve tasks passed cleanly under `gate_policy = current_milestone_only_v1` with zero failures, zero adversarial flags, and `identity_issues=[]`: `Exp10131` contract, `Exp10132` Victris `v54_exp10132` (`max_tick_ms=2.3853`, offline `null`), `Exp10133` clean `cais/mmlu` Zero-Shift `C2` Shard B, `Exp10134`–`Exp10137` `cais/mmlu` admission + 30-arm seal + shifted self-learning + official `TEST300` audit (honest `null`, `kan_cl_from_mmlupro` `+9.90pp` over `kan_cl_from_ragtruth_qa`), `Exp10138` second-family native `cais/mmlu C2` complete-service cost (`0.0` drift, `1.0` parity, `2.518s` mean, `13.995x` Amdahl, `16,746 MB` peak VRAM), `Exp10139` zero-unsafe 30-head `cais/mmlu` pure-Rust parity (`5.68e-14`, `0` unsafe), `Exp10140` landmark 20-benchmark synthesis (`N=5,420`, `combined_rich` `+1.02pp` AUROC / `+0.0052` Brier, `CGM` `+4.13pp` AUROC / `+0.0067` Brier, `CI95` excluding zero), `Exp10141` pre-sealed unopened `TAUR-Lab/MuSR` cohort authority (`300` unique narratives, `99.67%` >512 tokens, `0` overlap vs 56 rosters, `evaluator_vault_unopened=true`), and `Exp10142` capstone (`reconciliation_ready_score=1`, `G1–G4` all `true`, `unmet_gates=[]`, `historical_lineage_count=64`).

V854 preserves V853 byte-for-byte (`research-roadmap-v853-preserved-20261212.md` and `research-roadmap-v853-queue-preserved-20261212.yaml`) and executes all V853 continuation boundaries. `Exp10143` retains all thirty passed upstream scientific assets (`Exp9774` `C0`, `Exp9981` `C3`, `Exp10078` `Zero-Shift C2`, `Exp10106`/`Exp10138` native `C2` costs, `Exp10093`/`Exp10120`/`Exp10121`/`Exp10139` `C2` pure-Rust parities, `Exp10141` unopened `TAUR-Lab/MuSR` cohort authority, and all 20 transfer head authorities `Exp10135`–`Exp9799`) plus all 20 prior sealed audits and `Exp10140` synthesis while keeping `historical_contract_inputs.py` read-only. `Exp10144` advances Victris to `v55_exp10144` (`SHIFT-JEV` `2610.34329`, `COP` `2512.07770`, `OCIRA` `2511.04275`, `Metacognitive EBM` `2610.00399`, 55-gen Conformal Elo under external 1000 ms budget only). `Exp10145`–`Exp10146` collect the single `TAUR-Lab/MuSR` Zero-Shift `C2` shard (`0:300`, `602` GPU1 fwds, `CARNOT_LOGITS_RETENTION=hash_only` outside 30 raw `.npy` pairs) and admit all `300` items (`<=1e-12`). `Exp10147`–`Exp10149` seal 31 item arms (`SHIFT-JEV`/`GeoCA`/`TECP`/`CPR`/full conformal suite), run zero-runtime-confound FR-11 shifted self-learning (`cais/mmlu C2` vs `RAGTruth/Summary C2 -> MuSR C2 STREAM120`, `COP`/`OCIRA`/`SHIFT-JEV` shadows `0.0` diff, E2E-020 exit-73 recovery), and open sealed `TEST90` once (`N=90`, 10k draws, `seed=10141`). `Exp10150` benchmarks 3rd-family native `C2` complete-service cost on long-context `TAUR-Lab/MuSR` (`600` GPU1 fwds, `<2s` Real-Heads Pre-Flight Parity vs `Exp10147`, 3-family Amdahl vs `Exp10106`/`Exp10138`), and `Exp10151` proves `PAIRED_METRIC_COLLAPSE`-free zero-unsafe 31-head pure-Rust parity on `TAUR-Lab/MuSR` (`<=1e-12`, `0` unsafe). `Exp10152` delivers the landmark 21-benchmark 3-family-`C2` synthesis (`V828`–`V854`, `N=5,510`, exact `C0 k=13 / C3 k=3 / C2 k=5`), `Exp10153` pre-seals Carnot's 22nd unexposed long-context authority (`HaluEval/summarization-Long`, `600` length-neutral 513..1024-token documents, `100.0%` >512 tokens, `0` overlap vs 57 rosters, `evaluator_vault_unopened=true` ready for V855), and `Exp10154` unconditionally reconciles all 12 outcomes (`milestone == "2026.12.854"`, `historical_lineage_count=65`) under `gate_policy = current_milestone_only_v1`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V853 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V853 planned execution, retained V852 8/9 passed assets (triple runtimes C0/C3/C2, `Exp10106` native `C2` cost, qualified `RAGTruth/Summary` 28+4 `Exp10120` & `RAGTruth/QA` 29+5 `Exp10121` pure-Rust parity, unopened `cais/mmlu` authority `Exp10118`, passed Shards A `Exp10122` & C `Exp10124`, & 19-source transfer heads), clean `cais/mmlu` Zero-Shift `C2` Shard B closure (fixing `Exp10123` `flag_count==0` override) & 900-item admission, 30-arm prospective energy + `GeoCA` (`2604.27914`) + `TECP` (`2509.00461`) + `HalluField` + `CPR`, disentangled shifted self-learning (`ExAUL` `2506.14067` shadow), official `TEST300` audit, second-family native `C2` complete-service cost (`cais/mmlu` + `EnerGNN` `2610.33930` map), 30-head pure-Rust parity (`cais/mmlu`), landmark 20-benchmark synthesis (`V828`–`V853`, `N=5,420`, exact `C0 k=13 / C3 k=3 / C2 k=4`), pre-sealed 21st unexposed long-context authority (`TAUR-Lab/MuSR`, 300 unique narratives, `99.7%` >512 tokens, `0` overlap vs 56 rosters), and Victris v54 — 2026-12-12

V853 (`2026.12.853`) proposes twelve tasks, `Exp10131`–`Exp10142`, across four phases. Planning changes no runtime code.
In V852 (`results/operational_retro_2026_12_852.json`, `sha256:a6fb01c3d49956579cd8f3f6da139b25d112f283fb1eacdd2e098f963ed7b21d`, `experiments_completed=9`, `110.4 min`), eight of nine executed tasks passed cleanly under `gate_policy = current_milestone_only_v1` with zero adversarial flags: `Exp10117` contract, `Exp10118` unopened 900-item `cais/mmlu` cohort authority (`prior_exposure_overlap_count=0`, `evaluator_vault_unopened=true`), `Exp10119` Victris `v53_exp10119` (`max_tick_ms=1.9567`, offline `null`), `Exp10120` `RAGTruth/Summary` 28+4 pure-Rust parity (`<=2.13e-14`, `0` unsafe, `17/17` gates), `Exp10121` `RAGTruth/QA` 29+5 pure-Rust parity (`<=5.68e-14`, `0` unsafe, `17/17` gates), `Exp10122` `cais/mmlu` Zero-Shift `C2` Shard A (`0:300`, `11/11` gates), `Exp10124` `cais/mmlu` Zero-Shift `C2` Shard C (`600:900`, `11/11` gates), and `Exp10130` capstone (`reconciliation_ready_score=1`, `G1–G4` all `true`, `unmet_gates=[]`, `historical_lineage_count=63`). Forensic audit isolated one exact 1-line mechanical bug: `Exp10123` (`sha256:b89d27f2...`, Shard B `300:600`) completed 100% of its `602` GPU1 forwards (`0.0` spot-check/resume diff, `10/11` gates) and disqualified solely because `python/carnot/reporting/mmlu_logits_b_10123.py:963-966` appended `and report["flag_count"] == 0` onto unified `verifier_check`, rejecting one benign `severity="info"` notice on bare float `spot_check_max_abs_logit_error=0.0`, which pre-gate blocked `Exp10125`–`Exp10129` with zero wasted GPU time.

V853 preserves V852 byte-for-byte (`research-roadmap-v852-preserved-20261212.md` and `research-roadmap-v852-queue-preserved-20261212.yaml`) and closes all four V852 continuation boundaries. `Exp10131` retains all twenty-eight passed upstream scientific assets (`Exp9774` `C0`, `Exp9981` `C3`, `Exp10078` `Zero-Shift C2`, `Exp10106` native `C2` cost, `Exp10120` Summary Rust parity, `Exp10121` QA Rust parity, `Exp10118` unopened `cais/mmlu` cohort authority, `Exp10122` Shard A, `Exp10124` Shard C, and all 19 transfer head authorities `Exp10112`–`Exp9799`) plus all 19 prior sealed audits while keeping `historical_contract_inputs.py` read-only, `Exp10123` diagnostic-only, and `Exp10125`–`Exp10129` blocked-only. `Exp10132` advances Victris to `v54_exp10132` (`GeoCA` `2604.27914`, `ExAUL` `2506.14067`, `TECP` `2509.00461`, `EnerGNN` `2610.33930`, 54-gen Conformal Elo under external 1000 ms budget only). `Exp10133` cleanly re-collects only `cais/mmlu` Shard B (`300:600`, `602` fwds, `<=1e-12` parity vs diagnostic `Exp10123`, structured `spot_check_max_abs_logit_error` dict, no `flag_count==0` override, unit-tested info-only `verifier_check`), and `Exp10134` admits all `900` items combining retained `Exp10122`/`Exp10124` with fresh `Exp10133` (`<=1e-12`). `Exp10135`–`Exp10137` seal 30 item arms (`GeoCA`/`TECP`/`CPR`/`HalluField`/full conformal suite), run disentangled FR-11 shifted self-learning (`MMLU-Pro C0` vs `RAGTruth/QA C2 -> cais/mmlu C2 STREAM360`, `ExAUL`/`GeoCA` shadows `0.0` diff, E2E-020 exit-73 recovery), and open official `TEST300` once (`N=300`, 10k draws, `seed=10118`). `Exp10138` benchmarks second-family native `C2` complete-service cost on `cais/mmlu` (`600` GPU1 fwds, `<2s` Real-Heads Pre-Flight Parity vs `Exp10135`, Amdahl vs `Exp10106`, `EnerGNN` `2610.33930` HW/Rust map), and `Exp10139` proves `PAIRED_METRIC_COLLAPSE`-free zero-unsafe 30-head pure-Rust parity on `cais/mmlu` (`<=1e-12`, `0` unsafe). `Exp10140` delivers the landmark 20-benchmark zero-singleton synthesis (`V828`–`V853`, `N=5,420`, exact `C0 k=13 / C3 k=3 / C2 k=4` across 2 families), `Exp10141` pre-seals Carnot's 21st unexposed long-context authority (`TAUR-Lab/MuSR`, `300` unique narratives, `99.7%` >512 tokens, `0` overlap vs 56 rosters, `evaluator_vault_unopened=true` ready for V854), and `Exp10142` unconditionally reconciles all 12 outcomes (`milestone == "2026.12.853"`, `historical_lineage_count=64`) under `gate_policy = current_milestone_only_v1`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V852 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V852 planned execution, retained V851 13/14 triple runtimes (`Exp9774` `C0`, `Exp9981` `C3`, `Exp10078` `Zero-Shift C2`), first qualified native `C2` complete-service cost (`Exp10106`), & 19-source transfer heads (`Exp10112` `RAGTruth/QA` through `Exp9799` `General`), `PAIRED_METRIC_COLLAPSE`-free `Kani`-disciplined pure-Rust parity for both `RAGTruth/Summary` (28+4 heads, fixing `Exp10107` `row_lint`) and `RAGTruth/QA` (29+5 heads incl. Rank-Gap `2612.12950` & `CompCRC` `2611.11114`), first non-`RAGTruth` Zero-Shift `C2` authority (`cais/mmlu` 57-subject official `validation`/`test` split, `900` balanced items, `0` overlap vs 54 rosters, `token_len_auroc=0.5025`, breaking `C2==RAGTruth` family confound), 3-shard `C2` logits & 900-item admission with `HalluField` (`arXiv:2509.10753`) & `Fes` proxy (`arXiv:2606.19404`), sealed official `TEST300` audit with `HalluField` + `CPR` (`arXiv:2605.08077`) + 4 macro-disciplines + 19-source transfer, disentangled runtime-vs-domain shifted self-learning (`MMLU-Pro C0` vs `RAGTruth/QA C2 -> cais/mmlu C2`), landmark 20-benchmark synthesis (`V828`–`V852`, `N=5,420`, exact `C0 k=13 / C3 k=3 / C2 k=4`), and Victris v53 — 2026-12-12

V852 (`2026.12.852`) proposes fourteen tasks, `Exp10117`–`Exp10130`, across four phases. Planning changes no runtime code.
In V851 (`results/operational_retro_2026_12_851.json`, `sha256:b7bf111c1f54b59c7056bba05c0db442dbbb651c1a77dd6b96b9aacfb1a22500`, `experiments_completed=14`, `161.5 min`), thirteen of fourteen tasks passed cleanly under `gate_policy = current_milestone_only_v1` with zero adversarial flags: `Exp10103` contract, `Exp10104` `RAGTruth/QA` 600-item cohort authority, `Exp10105` Victris `v52_exp10105` (`max_tick_ms=1.5469`, offline `null`), `Exp10106` first qualified native Zero-Shift `C2` complete-service cost (`600` GPU1 fwds, `0.0` drift, `1.0` parity, `4.140s` mean, `2.423x` Amdahl, `16,746 MB` peak VRAM), `Exp10108`–`Exp10113` `C2` shards, admission, 29+5 head seal, and shifted self-learning, `Exp10114` sealed `RAGTruth/QA` `TEST180` audit (honest `null`, `N=180`, `token_rank_gap_attribution` `0.7841` span AUROC), `Exp10115` 19-benchmark synthesis (`N=5,120`, `C0=13/C3=3/C2=3`, `combined_rich` `+1.21pp`/`+0.0064`, `CGM` `+4.28pp`/`+0.0078`), and `Exp10116` capstone (`reconciliation_ready_score=1`, `G1–G4` all `true`, `historical_lineage_count=62`). Forensic audit isolated one exact mechanical defect: `Exp10107` (`sha256:7a56b460...`) passed 16 of 17 gates (`<=2.1316e-14`, `0` unsafe) and failed solely on `row_lint` (`PAIRED_METRIC_COLLAPSE`) because per-row `parity_summary` named sibling diff keys `score` (for `SCoRE`) and `token_scores`.

V852 preserves V851 byte-for-byte (`research-roadmap-v851-preserved-20261212.md` and `research-roadmap-v851-queue-preserved-20261212.yaml`) and closes all three V851 continuation boundaries. `Exp10117` retains all twenty-two passed upstream scientific assets (`Exp9774` `C0`, `Exp9981` `C3`, `Exp10078` `Zero-Shift C2`, `Exp10106` native `C2` cost, plus all 19 transfer head authorities `Exp10112` `RAGTruth/QA` through `Exp9799` `General`) plus all 19 prior sealed audits while keeping `historical_contract_inputs.py` read-only and `Exp10107` diagnostic-only. `Exp10118` seals `900` strictly unexposed balanced `cais/mmlu` items across 57 subjects and 4 macro-disciplines (`TRAIN360/CAL240` exclusively from official `validation-00000`, `TEST300` 100% from official `test-00000`, `0` overlap vs all 54 V823–V851 rosters and disjoint `val` vs `test`, `token_len_auroc=0.5025`, 3x300 Zero-Shift `C2` shards), breaking the `Zero-Shift C2 == RAGTruth` family confound. `Exp10119` advances Victris to `v53_exp10119` (`HalluField` `2509.10753`, `CPR` `2605.08077`, `FunKANLite` `2609.36134`, `Fes` `2606.19404`, 53-gen Conformal Elo under external 1000 ms budget only). `Exp10120` and `Exp10121` prove `PAIRED_METRIC_COLLAPSE`-free, ULP-tie-safe, `Kani`-disciplined zero-unsafe pure-Rust parity on `RAGTruth/Summary` (28+4 heads, fixing `Exp10107`) and `RAGTruth/QA` (29+5 heads) with mandatory `verdict_row_consistency_lint.py --strict` unit tests on mixed `1e-14`/`0.0` rows. `Exp10122`–`Exp10125` collect 3 Zero-Shift `C2` `cais/mmlu` shards (`602` fwds each + `HalluField` & top-5 rank-gap) and admit all `900` items (`<=1e-12`). `Exp10126`–`Exp10128` seal 30 item arms (11 in-domain adding `hallufield_thermo_energy` + 19 zero-shot) with `CPR`/`CompCRC`/full conformal suite, run disentangled FR-11 shifted self-learning (`MMLU-Pro C0` vs `RAGTruth/QA C2 -> cais/mmlu C2 STREAM360`, E2E-020 exit-73 recovery), and open official `TEST300` once (`N=300`, 10k draws, `seed=10118`). `Exp10129` delivers the landmark 20-benchmark zero-singleton synthesis (`V828`–`V852`, `N=5,420`, exact `C0 k=13 / C3 k=3 / C2 k=4` across 2 families), and `Exp10130` unconditionally reconciles all 14 outcomes (`milestone == "2026.12.852"`, `historical_lineage_count=63`) under `gate_policy = current_milestone_only_v1`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V851 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V851 planned execution, retained V850 12/14 triple runtimes (`Exp9774` `C0`, `Exp9981` `C3` & `Exp10078` `Zero-Shift C2`) & 18-source transfer heads (`Exp10098` `RAGTruth/Summary` through `Exp9799` `General`), clean native Zero-Shift Chunked-1024 (`C2`) complete-service cost benchmark with mandatory `<2s` Real-Heads CPU Pre-Flight Parity (`Exp10106`, fixing `Exp10092` `KeyError` + `arXiv:2604.03345` KAN complexity & `2611.23883` distributed Ising map), ULP-tie-safe `Kani`-disciplined 28-head + 4-token-head pure-Rust parity (`Exp10107`, `RAGTruth/Summary`), third Zero-Shift `C2` span & high-`Subtle` severity authority (`RAGTruth/QA`, `600` balanced items, `47.1%` >512 tokens, `0` overlap vs 53 rosters, `231` `Subtle` sources, completing all 3 `RAGTruth` tasks), 3-shard `C2` logits & 600-item admission with Top-5 Rank-Gap Attribution (`arXiv:2612.12950`) & RAG Retrieval-Coverage (`arXiv:2610.22615`), sealed `TEST180` audit (`CompCRC` `2611.11114` + `2612.12950` + `2610.22615` + `SCoRE` + `SCOPE` + Severity-`CTRC` + 3-way Span-FDR + `combined_rich`), cross-task vs cross-family shifted self-learning (`RAGTruth/Summary C2` vs `HaluEval/qa C0 -> RAGTruth/QA C2`), 19-benchmark zero-singleton full-`RAGTruth` synthesis (`V828`–`V851`, `N=5,120`), and Victris v52 — 2026-12-11

V851 (`2026.12.851`) proposes fourteen tasks, `Exp10103`–`Exp10116`, across four phases. Planning changes no runtime code.
In V850 (`results/operational_retro_2026_12_850.json`, `sha256:8eb8bddc4a8a10c1413207de87e593ece7a733adbf0efea69faef5b310dedc2c`, `experiments_completed=13`, `123.0 min`), twelve of fourteen tasks passed cleanly under `gate_policy = current_milestone_only_v1` with zero adversarial flags: `Exp10089` contract, `Exp10090` `RAGTruth/Summary` cohort authority (`510` items, `85.8%` >512 tokens), `Exp10091` Victris `v51_exp10091` (`max_tick_ms=1.1771`, offline `null`), `Exp10093` `RAGTruth Data2txt` 27-head + 3-token-head pure-Rust parity (`<=3.55e-14`, `0` unsafe), `Exp10094`–`Exp10099` `C2` shards, admission, 28-head + 4-token-head seal, and shifted self-learning, `Exp10100` sealed `RAGTruth/Summary` `TEST180` audit (honest `null`, `N=180`), and `Exp10102` capstone (`reconciliation_ready_score=1`, `G1–G4` all `true`, `unmet_gates=[]`, `historical_lineage_count=61`). Forensic audit isolated one exact mechanical defect: `Exp10092` (`sha256:7923adac...`) crashed on `KeyError: 'symmetric_cgm_probability_control'` after item 0 GPU1 forward passes because mocked unit tests skipped checking worker feature keys against actual `Exp10084` `fitted_heads.json`, pre-gate blocking `Exp10101` (`blocked_gate_check_failed`).

V851 preserves V850 byte-for-byte (`research-roadmap-v850-preserved-20261211.md` and `research-roadmap-v850-queue-preserved-20261211.yaml`) and closes all three V850 continuation boundaries. `Exp10103` retains all twenty-one passed upstream scientific assets (`Exp9774` `C0`, `Exp9981` `C3`, `Exp10078` `Zero-Shift C2`, plus all 18 passed transfer head authorities `Exp10098` `RAGTruth/Summary` through `Exp9799` `General`) plus all 18 prior sealed audits while keeping `historical_contract_inputs.py` read-only and `Exp10092`/`Exp10101` diagnostic-only. `Exp10104` seals `600` unexposed balanced `RAGTruth/QA` items (`<=1024` tokens, `47.1%` >512 tokens, `0` overlap vs all 33 V823–V850 authorities across 53 rosters, Range-Checked Official-Holdout `[5, 25]` admitting all `10` clean official test sources, `TRAIN240/CAL180/TEST180`, 3x200 shards, `231` `Subtle` unique sources, `2610.22615` lexical retrieval coverage). `Exp10105` advances Victris to `v52_exp10105` (`CompCRC` `2611.11114`, Rank-Gap Guard `2612.12950`, RAG Coverage Guard `2610.22615`, KAN Hardware-Complexity Guard `2604.03345`, 52-gen Conformal Elo under external 1000 ms budget only). `Exp10106` cleanly benchmarks native Zero-Shift `C2` complete-service cost (`600` GPU1 fwds on `RAGTruth Data2txt` `TRAIN240`, mandatory `<2s` Real-Heads CPU Pre-Flight Parity Test against actual `Exp10084` `fitted_heads.json`, `0.0` drift, `100%` parity, Amdahl ceiling vs `C3`, `2604.03345`/`2611.23883` external HW/Rust map). `Exp10107` proves ULP-tie-safe `Kani`-disciplined zero-unsafe 28-head + 4-token-head pure-Rust parity on `RAGTruth/Summary` (`crates/carnot-core/src/bin/contrastive_energy_10107.rs`). `Exp10108`–`Exp10111` collect 3 Zero-Shift `C2` `RAGTruth/QA` shards (`402` fwds each + UTF-8 token traces + top-5 rank-gap vectors per `2612.12950`) and admit all `600` items (`<=1e-12`). `Exp10112`–`Exp10114` seal 29 item arms + 5 token/span heads (adding `2612.12950` `token_rank_gap_attribution`) with `CompCRC`/`SCoRE`/`SCOPE`/Severity-`CTRC`/3-way Span-FDR, run causal FR-11 shifted self-learning (`RAGTruth/Summary C2` vs `HaluEval/qa C0 -> RAGTruth/QA C2 STREAM240`, E2E-020 exit-73 recovery), and open `TEST180` once (`N=180`, 10k draws, `seed=10104`, `2610.22615` retrieval-coverage tertiles). `Exp10115` delivers the dedicated 19-benchmark zero-singleton synthesis (`V828`–`V851`, `N=5,120`, `C0 k=12` / `C3 k=4` / `C2 k=3`, severity `k=3`, completing all 3 `RAGTruth` tasks), and `Exp10116` unconditionally reconciles all 14 outcomes (`milestone == "2026.12.851"`, `historical_lineage_count=62`) under `gate_policy = current_milestone_only_v1`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V850 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V850 planned execution, retained V849 clean 14/14 triple runtimes (`Exp9774` `C0`, `Exp9981` `C3` & `Exp10078` `Zero-Shift C2`) & 17-source transfer heads (`Exp10084` `RAGTruth Data2txt` through `Exp9799` `General`), first native Zero-Shift Chunked-1024 (`C2`) complete-service cost benchmark (`Exp10092`, `600` GPU1 fwds + `arXiv:2611.23883` distributed Ising cost map), ULP-tie-safe `Kani`-disciplined 27-head + 3-token-head pure-Rust parity (`Exp10093`, `RAGTruth Data2txt`), length-neutral second Zero-Shift `C2` span & severity authority (`RAGTruth/Summary`, `510` items, `85.8%` >512 tokens, `ans_len_auroc=0.503`, `0` overlap vs 52 rosters), 3-shard `C2` logits & 510-item admission with Critical-Token Attribution (`arXiv:2612.12952`), sealed `TEST180` audit (`SCoRE` `2603.24704` + `SCOPE` `2602.13110` + `2612.12952` + Severity-`CTRC` + `CFC-PAC` + `CAELUM` + 3-way Span-FDR + `combined_rich`), cross-task vs cross-family shifted self-learning (`Data2txt C2` vs `HaluEval/summ C0 -> RAGTruth/Summary C2`), 18-benchmark zero-singleton synthesis (`V828`–`V850`, `N=4,940`), and Victris v51 — 2026-12-11

V850 (`2026.12.850`) proposes fourteen tasks, `Exp10089`–`Exp10102`, across four phases. Planning changes no runtime code.
In V849 (`results/operational_retro_2026_12_849.json`, `sha256:85be20be6056e83483c66a32268eb13f08f667bdfb497f404691a44a72d36535`, `experiments_completed=14`, `183.9 min`), all fourteen tasks (`Exp10075`–`Exp10088`) passed cleanly under `gate_policy = current_milestone_only_v1` with zero failures, zero adversarial flags, and `identity_issues=[]`: `Exp10078` qualified Carnot's first Zero-Shift Unified Chunked-1024 GPU1 runtime (`C2`: `L_pad=1024, n_batch=512`, `0/200` canary glitches, `0.0` `C2`-vs-`C0`/3-process/dual-pass diff, CPU fp32 `r=0.99726` / `top1=98.09%`, `16,746 MB` peak VRAM), `Exp10079` cleanly closed V848 `Exp10072` `ARC-Challenge` 26-head pure-Rust parity (`<=5.68e-14`, `0` unsafe), `Exp10086` (`RAGTruth Data2txt` `TEST180`, `N=180`) showed `combined_rich` beating `probability_length_rich` by `+2.20pp` AUROC (`CI95 [+0.0006, +0.0459]`) and `+0.0165` Brier (`CI95 [+0.0058, +0.0279]`) and `cgm_semantic_energy` beating `cgm_prob_control` by `+3.05pp` AUROC (`CI95 [+0.0032, +0.0613]`) while standalone energy tied `-1.21pp` honest `null`, `Exp10087` (`17` benchmarks, `N=4,760`) confirmed `combined_rich` (`k=15`, `+1.38pp` AUROC / `+0.0075` Brier) and `CGM` (`k=6`, `+5.49pp` AUROC / `+0.0086` Brier) with `CI95` excluding 0 on both metrics, and `Exp10088` passed capstone (`G1–G4` all `true`, `unmet_gates=[]`, `historical_lineage_count=60`).

V850 preserves V849 byte-for-byte (`research-roadmap-v849-preserved-20261211.md` and `research-roadmap-v849-queue-preserved-20261211.yaml`) and closes all three V849 continuation boundaries. `Exp10089` retains all twenty passed upstream scientific assets (`Exp9774` `C0`, `Exp9981` `C3`, `Exp10078` `Zero-Shift C2`, plus all 17 passed transfer head authorities `Exp10084` `RAGTruth Data2txt` through `Exp9799` `General`) plus all 17 prior sealed audits while keeping `historical_contract_inputs.py` read-only. `Exp10090` seals `510` unexposed length-neutral `RAGTruth/Summary` items (`<=1024` tokens, `85.8%` >512 tokens, `flex_ans_len_auroc=0.5029`, `0` overlap vs all 32 V823–V849 authorities across 52 rosters, Range-Checked Official-Holdout `[15, 45]` admitting all `23` clean official test sources, `TRAIN180/CAL150/TEST180`, 3x170 shards, human spans + `Evident`/`Subtle` severity vault). `Exp10091` advances Victris to `v51_exp10091` (Critical-Token Attribution Guard `2612.12952`, `SCOPE` `2602.13110`, `SCoRE` `2603.24704`, Distributed Digital Ising Cost Guard `2611.23883`, 51-gen Conformal Elo under external 1000 ms budget only). `Exp10092` runs Carnot's first native Zero-Shift `C2` complete-service cost benchmark (`600` GPU1 forwards on `RAGTruth Data2txt` `TRAIN240`, `0.0` drift, `100%` parity, Amdahl ceiling vs `C3`, `2611.23883` external HW/Rust map). `Exp10093` proves ULP-tie-safe `Kani`-disciplined zero-unsafe 27-head + 3-token-head pure-Rust parity on `RAGTruth Data2txt` (`crates/carnot-core/src/bin/contrastive_energy_10093.rs`). `Exp10094`–`Exp10097` collect 3 Zero-Shift `C2` `RAGTruth/Summary` shards (`342` fwds each + UTF-8 token traces) and admit all `510` items (`<=1e-12`). `Exp10098`–`Exp10100` seal 28 item arms + 4 token/span heads (adding `arXiv:2612.12952` `token_critical_attribution`) with `SCoRE`/`SCOPE`/Severity-`CTRC`/`CFC-PAC`/`CAELUM`/3-way Span-FDR, run causal FR-11 shifted self-learning (`Data2txt C2` vs `HaluEval/summ C0 -> RAGTruth/Summary C2 STREAM180`, E2E-020 exit-73 recovery), and open `TEST180` once (`N=180`, 10k draws, `seed=10090`). `Exp10101` delivers the dedicated 18-benchmark zero-singleton synthesis (`V828`–`V850`, `N=4,940`, `C0 k=12` / `C3 k=4` / `C2 k=2`, severity `k=2`), and `Exp10102` unconditionally reconciles all 14 outcomes (`milestone == "2026.12.850"`, `historical_lineage_count=61`) under `gate_policy = current_milestone_only_v1`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V849 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V848 planned execution, retained dual runtimes (`Exp9774` `L_pad=512` & `Exp9981` `L_pad=1024`) & 15-source transfer heads (`Exp10040` Code-Agent through `Exp9799` General), TAUTOLOGY-clean decoupled GPU1 closures (4-cell 2x2 causal factorial verifying `TBIK`/`BlockLock` Zero-Shift Chunked-1024 `C2==C0` vs `C3` [`2511.17826`/`2601.17768`/`2611.06977`] & native `L_pad=1024` Code-Agent cost with `<30s` CPU cold replay), programmatically digested 100%-official-3-split science-reasoning authority (`allenai/ai2_arc` `ARC-Challenge`, `900` balanced items, `0` overlap, closing final *Mycelium* singleton `Expert/Science MCQA k=1->2`), 2-shard `L_pad=512` logits & 900-item admission, sealed official `TEST300` audit with `SCRC-I` (`2512.12844`) + `CTRC` tail-risk (`2502.20285`) + `BB-CRC`/`RBWA-CRC` (`2509.23007`) + `BCEA` (`2606.16667`) + Betting `e-CRC` + `SLICE` + `combined_rich` fusion, shifted self-learning (`MMLU-Pro` vs `TruthfulQA -> ARC-Challenge` + `CSA` `2605.20270`), `Kani`-disciplined zero-unsafe 26-head pure-Rust parity (`2607.01504`), 16-benchmark synthesis (`V828`–`V848`, `N=4,580`, zero singleton strata), and Victris v49 — 2026-12-10

V848 (`2026.12.848`) proposes fourteen tasks, `Exp10061`–`Exp10074`, across four phases. Planning changes no runtime code.
In V847 (`results/operational_retro_2026_12_847.json`, `sha256:7e70d34a21c5b31bf4cad89c4a50f825490ff36afa222ba8bbfd6148fa6bf16b`, `experiments_completed=6`, `89.0 min`), three tasks passed cleanly under `gate_policy = current_milestone_only_v1`: `Exp10047` contract (`contract_ready_score=1`), `Exp10049` Victris `v48_exp10049` (`max_tick_ms=0.7316`, offline `null`), and `Exp10060` capstone (`reconciliation_ready_score=1`, `G1–G4` all `true`, `unmet_gates=[]`, `historical_lineage_count=58`). Forensic audit isolated two exact mechanical defects: (1) `Exp10048` (`sha256:d116f027f53e695eaa3dadb67e07f0a863b0e5faf1b44bbca0cea26007cd80a7`) blocked on a 3-character hand-transcribed SHA256 typo in `ARC-Challenge` `train-00000-of-00001.parquet` (`55c6` vs on-disk `916c`), cascade-blocking `Exp10052`–`Exp10059`; (2) `Exp10050` (`800` GPU1 forwards in `877.6s`, `0.0` drift, diagnostic lead `C0==C1==C2` to `0.0` vs `C3` `+15.8917` logit shift) and `Exp10051` (`600` GPU1 forwards in `1,680.3s`, `0.0` drift, `7.77e-16` Rust parity) completed 100% of live GPU1 work and flagged `CRITICAL: TAUTOLOGY` solely for emitting equal top-level `requested_live_forwards` and `total_live_forwards` (with `Exp10050` writing a `12.1 MB` primary JSON and `Exp10051` taking `670.5s` in `cold_replay`).

V848 preserves V847 byte-for-byte (`research-roadmap-v847-preserved-20261210.md` and `research-roadmap-v847-queue-preserved-20261210.yaml`) and resolves both defects programmatically. `Exp10061` retains all seventeen passed upstream scientific assets (`Exp9774` `L_pad=512`, `Exp9981` `L_pad=1024`, plus all 15 passed transfer head authorities `Exp10040` Code-Agent through `Exp9799` General) plus `Exp10041`, all 15 prior sealed audits, `Exp10044`, `Exp10049`, and `Exp10060` while keeping `historical_contract_inputs.py` read-only and V847 `Exp10048`/`Exp10050`–`Exp10059` diagnostic-only. `Exp10062` seals `900` unexposed balanced `ARC-Challenge` items using programmatically verified on-disk parquet digests (`train` `sha256:e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb`), closing the final *Mycelium* singleton (`Expert/Science MCQA k=1 -> k=2`). `Exp10063` advances Victris to `v49_exp10063` (`SCRC-I` `2512.12844`, `CTRC` `2502.20285`, `TBIK` `2511.17826`, `CSA` `2605.20270`, 49-gen Conformal Elo under external 1000 ms budget only). `Exp10064`–`Exp10065` cleanly re-qualify the 4-cell 2x2 causal factorial (verifying Zero-Shift Chunked-1024 `C2==C0` vs `C3`, `<10 MB` sidecars) and native `L_pad=1024` Code-Agent service cost (`<30s` CPU cold replay, `TBIK`/`Kani` external HW/Rust map) with nested `run_spec` preventing `TAUTOLOGY`. `Exp10066`–`Exp10068` collect both `L_pad=512` `ARC-Challenge` shards (`902` fwds each) and admit all `900` items (`<=1e-12`). `Exp10069`–`Exp10071` seal 26 item arms with `SCRC-I`/`CTRC`/`BB-CRC`/`BCEA`/`e-CRC`/`SLICE`/`FST-CP`, run FR-11 shifted self-learning (`MMLU-Pro` vs `TruthfulQA -> ARC-Challenge STREAM360`, `CSA` shadow, E2E-020 exit-73 recovery), and open official `TEST300` once (`N=300`, 10k draws, `seed=10062`). `Exp10072` proves `Kani`-disciplined (`2607.01504`), panic-free, zero-unsafe 26-head pure-Rust parity (`crates/carnot-core/src/bin/contrastive_energy_10072.rs`), `Exp10073` delivers the dedicated 16-benchmark synthesis (`V828`–`V848`, `N=4,580`, zero singleton strata), and `Exp10074` unconditionally reconciles all 14 outcomes (`milestone == "2026.12.848"`, `historical_lineage_count=59`) under `gate_policy = current_milestone_only_v1`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V847 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V847 planned execution, retained dual runtimes (`Exp9774` `L_pad=512` & `Exp9981` `L_pad=1024`) & 15-source transfer heads (`Exp10040` Code-Agent through `Exp9799` General), decoupled GPU1 closures of V846 `Exp10043` (complete 4-cell 2x2 causal factorial `L_pad` vs `n_batch/n_ubatch` `2610.28937`/`2601.17768`/`2611.06977` & native `L_pad=1024` Code-Agent service cost), first 100%-official-3-split science-reasoning authority (`allenai/ai2_arc` `ARC-Challenge`, `900` balanced items, `0` overlap, closing final *Mycelium* singleton `Expert/Science MCQA k=1->2`), 2-shard `L_pad=512` logits & 900-item admission, sealed official `TEST300` audit with `BB-CRC`/`RBWA-CRC` (`2509.23007`) + `BCEA` (`2606.16667`) + Betting `e-CRC` + `SLICE` + `combined_rich` fusion, shifted self-learning (`MMLU-Pro` vs `TruthfulQA -> ARC-Challenge`), zero-unsafe 26-head pure-Rust parity, 16-benchmark synthesis (`V828`–`V847`, `N=4,580`, zero singleton strata), and Victris v48 — 2026-12-10

V847 (`2026.12.847`) proposes fourteen tasks, `Exp10047`–`Exp10060`, across four phases. Planning changes no runtime code.
In V846 (`results/operational_retro_2026_12_846.json`, `sha256:c6959ca9b9ec9833e8a9df4fbc483848fb9bce9a2dd9d47c8823c0979520f513`, `experiments_completed=13`, `242.6 min`), twelve of fourteen tasks (`Exp10033`–`Exp10042`, `Exp10044`, `Exp10046`) passed cleanly under `gate_policy = current_milestone_only_v1`: `Exp10042` (`lettucedetect-code-agent`, `N=180`) completed all 5 `lettucedetect` subcorpora with an honest null (standalone `+0.44pp` AUROC, `combined_rich` `-0.21pp` AUROC / `-0.0091` Brier, `CGM` `+1.17pp`, all three Span-FDR methods `0/3,137` on `CAL150`), `Exp10044` proved zero-unsafe 25-head + token/span + `e-BH`/`e-CRC`/`SLICE` pure-Rust parity (`7.77e-16` prob, `2.22e-16` token, `8.88e-15` e-BH, `0` unsafe), `Exp10035` qualified Victris `v47_exp10035` (`max_tick_ms=2.2231`, offline `null`), and `Exp10046` passed capstone (`reconciliation_ready_score=1`, `G1–G4` all `true`, `unmet_gates=[]`, `historical_lineage_count=57`). Forensic audit isolated one exact capacity/schema defect: `Exp10043` bundled 1,200 live GPU1 forwards (`1,664.5s` Code-Agent cost + TruthfulQA factorial cells) into one 3300s deadline, stopping mid-cell C2 (`145/200`, `compute=3328.7s`) and triggering `SUBSTRATE_CLASS_MISMATCH` (`model_load_no_generation` with `blocked_*`), which pre-gate blocked `Exp10045` (`15-benchmark synthesis`).

V847 preserves V846 byte-for-byte (`research-roadmap-v846-preserved-20261210.md` and `research-roadmap-v846-queue-preserved-20261210.yaml`) and fixes all three gaps directly. `Exp10047` retains all seventeen passed upstream scientific assets (`Exp9774` `L_pad=512`, `Exp9981` `L_pad=1024`, plus all 15 passed transfer head authorities `Exp10040` Code-Agent through `Exp9799` General) plus `Exp10041`, all 15 prior sealed audits, `Exp10044`, and `Exp10046` while keeping `historical_contract_inputs.py` read-only and `Exp10043`/`Exp10045` diagnostic-only. `Exp10048` seals `900` unexposed unique-question balanced `allenai/ai2_arc` (`ARC-Challenge`) items (`<=512` tokens, 100% official 3-way split `TRAIN360/CAL240/TEST300`, `ans_tok_auroc ~ 0.49`, `0` overlap vs all 51 V823–V846 rosters, 2 equal `450`-item shards, sealed `TEST300` vault), closing the final *Mycelium* singleton (`Expert/Science MCQA k=1 -> k=2`). `Exp10049` advances Victris to `v48_exp10049` (`BB-CRC`/`RBWA-CRC` `2509.23007`, `BCEA` `2606.16667`, `LLM-42`/`BlockLock` `2601.17768`/`2611.06977`, 48-gen Conformal Elo under external 1000 ms budget only). `Exp10050` and `Exp10051` decouple V846 `Exp10043` into two right-sized GPU1 tasks (`Exp10050` complete 4-cell 2x2 causal factorial `C0=(512,512)`, `C1=(512,1024)`, `C2=(1024,512)`, `C3=(1024,1024)`, `800` fwds `~31.7m`; `Exp10051` native `L_pad=1024` Code-Agent complete-service cost, `600` fwds `~27.7m` + 2026 external HW/Rust map), each >1,300s below 3300s with owned `adversarial_verify.py` unit tests on both completed and `blocked_no_run` payloads. `Exp10052`–`Exp10054` collect both nested-`shard_spec` `L_pad=512` `ARC-Challenge` shards (`902` fwds each) and admit all `900` items (`<=1e-12`). `Exp10055`–`Exp10057` seal 26 item arms with `BB-CRC`/`RBWA-CRC` + `BCEA` + Betting `e-CRC` + `SLICE` + `Pure-CAL240` `FST-CP`, run FR-11 shifted self-learning (`MMLU-Pro` vs `TruthfulQA -> ARC-Challenge STREAM360`, E2E-020 exit-73 recovery), and open official `TEST300` once (`N=300`, 10k draws, `seed=10048`). `Exp10058` proves zero-unsafe 26-head + `BB-CRC` + `BCEA` + `e-CRC` + `SLICE` pure-Rust parity (`crates/carnot-core/src/bin/contrastive_energy_10058.rs`), `Exp10059` delivers the dedicated 16-benchmark synthesis (`V828`–`V847`, `N=4,580`, zero singleton *Mycelium* strata, 4-cell causal factorial integration, 16x16 transfer matrix), and `Exp10060` unconditionally reconciles all 14 outcomes (`milestone == "2026.12.847"`, `historical_lineage_count=58`) under `gate_policy = current_milestone_only_v1`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V846 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V845 planned execution, retained dual runtimes (`Exp9774` `L_pad=512` & `Exp9981` `L_pad=1024`) & 13-source transfer heads (`Exp10012` Wikipedia through `Exp9799` General), unexposed `TruthfulQA` open-domain authority (`816` balanced unique-question items, 38 categories, `token_len_auroc=0.5142`, closing open-domain `k=1 -> k=2`), nested-`shard_spec` 3-shard `L_pad=512` logits & 816-item admission, sealed `TEST300` audit with Betting `e-CRC` (`arXiv:2606.29054`) + `SLICE` conformal e-values (`arXiv:2610.13855`) + incremental energy fusion, shifted self-learning (`General` vs `Wikipedia -> TruthfulQA`), native cost + first causal same-cohort `L_pad=512 -> 1024` Configuration-Shift audit (`arXiv:2610.28937`), zero-unsafe 24-head pure-Rust parity, 14-benchmark regime & energy-fusion synthesis (`V828`–`V845`, `N=4,100`), and Victris v46 — 2026-12-09

V845 (`2026.12.845`) proposes fourteen tasks, `Exp10019`–`Exp10032`, across four phases. Planning changes no runtime code.
In V844 (`results/operational_retro_2026_12_844.json`, `sha256:738392555f934c90493a273f0df56814a358107a3edf4b613e797b31cffe12b3`, `experiments_completed=13`, `190.1 min`), all thirteen tasks (`Exp10006`–`Exp10018`) passed cleanly under `gate_policy = current_milestone_only_v1` with zero adversarial flags and `identity_issues=[]`. `Exp10008`–`Exp10010` proved the nested-`shard_spec` TAUTOLOGY fix across all three `L_pad=1024` Wikipedia GPU1 shards; `Exp10014` (`lettucedetect-wikipedia`, 100%-official-holdout `TEST300`, `N=300`) showed `combined_rich` (`0.9758`/`0.0614`) beating `probability_length_rich` (`0.9536`/`0.0856`) by `+2.23pp` AUROC (`CI95 [+0.0082, +0.0382]`) and `+0.0242` Brier (`CI95 [+0.0093, +0.0394]`) while certifying `alpha=0.10` `FST-CP` (`120/300` at `2.50%` error), `cgm_semantic_energy` beating `cgm_prob_control` by `+14.15pp` AUROC (`CI95 [+0.0702, +0.2121]`), and `acl_localized_transfer` beating `fever_localized_transfer` by `+35.68pp` AUROC, while primary `localized_contrastive_energy` tied `-2.12pp` honest null and both discrete `CiteGuard` and Smoothed-CT (`2611.27315`) yielded `0/1,947` discoveries under `CAL240` `n_null=120`. `Exp10015` closed Carnot's first qualified native `L_pad=1024` complete-service cost (`0.0` drift, `100%` parity, `5.78x` Amdahl ceiling, `17,200 MB` peak GPU1 VRAM / `6,946 MB` free), `Exp10016` proved zero-unsafe 23-head pure-Rust parity (`6.66e-16` item, `2.22e-16` token, `0` unsafe), `Exp10017` synthesized all 13 benchmarks (`N=3,800`), and `Exp10018` passed capstone (`G1–G4` all `true`, `unmet_gates=[]`, `historical_lineage_count=55`).

V845 preserves V844 byte-for-byte (`research-roadmap-v844-preserved-20261209.md` and `research-roadmap-v844-queue-preserved-20261209.yaml`) and targets three gaps exposed by `Exp10014` and `Exp10017`. `Exp10019` retains all fifteen passed upstream scientific assets (`Exp9774` `L_pad=512` runtime, `Exp9981` `L_pad=1024` runtime, plus all 13 passed transfer head authorities `Exp10012`–`Exp9799`) and authenticates all 13 prior sealed audits while keeping `historical_contract_inputs.py` read-only. `Exp10020` seals `816` unexposed unique-question balanced `TruthfulQA` items (`<=512` tokens, 38 misconception categories, `Adversarial` vs `Non-Adversarial`, deterministic closest-length incorrect pairing with `token_len_auroc=0.5142`, `max_tok=71`, `0` overlap vs all V823–V844 rosters, `TRAIN300/CAL216/TEST300`, 3 equal `272`-item shards, sealed `TEST300` vault), closing `Exp10017`'s open-domain singleton (`k=1 -> k=2`). `Exp10021` advances Victris to `v46_exp10021` (Betting `e-CRC` `arXiv:2606.29054`, `SLICE` conformal e-value martingale `arXiv:2610.13855`, Inference-Time Model Shift auditor `arXiv:2610.28937`, Neuromorphic Constraint-Compilation guard `arXiv:2611.25352`, 46-gen Conformal Elo under external 1000 ms budget only). `Exp10022`–`Exp10025` collect nested-`shard_spec` TAUTOLOGY-clean `L_pad=512` GPU1 shards (`546` live forwards and `28` raw `.npy` pairs per shard) and admit all `816` items (`<=1e-12` cold recompute, `label_access_count=0`). `Exp10026`–`Exp10028` seal 24 item arms with Betting `e-CRC` + Empirical Bernstein (`2606.29054`) and `SLICE` (`2610.13855`) alongside `Pure-CAL216` `FST-CP`, run causal shifted self-learning (`V828 General` vs `V844 Wikipedia -> TruthfulQA STREAM300`, E2E-020 exit-73 recovery), and open `TEST300` once (`N=300`, 10k draws, `seed=10020`). `Exp10029` benchmarks native `L_pad=512` service cost AND executes Carnot's first causal same-cohort `L_pad=512 -> L_pad=1024` Configuration-Shift audit (`arXiv:2610.28937` + `2608.01460`) on the exact same `100` `TruthfulQA` items (`label_access_count=0`, `800` live forwards) plus updates the external hardware/Rust map (`2611.25352`). `Exp10030` proves zero-unsafe 24-head + `e-CRC` + `SLICE` pure-Rust parity (`crates/carnot-core/src/bin/contrastive_energy_10030.rs`), `Exp10031` delivers the 14-benchmark cross-domain, cross-length & incremental energy-fusion synthesis (`V828`–`V845`, `N=4,100`, adding the first 14-benchmark `combined_rich` meta-analysis and causal pad-shift integration), and `Exp10032` unconditionally reconciles all 14 outcomes (`milestone == "2026.12.845"`, `historical_lineage_count=56`) under `gate_policy = current_milestone_only_v1`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V844 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V844 planned execution, retained `L_pad=1024` GPU1 runtime (`Exp9981`), unopened 100%-official-holdout `lettucedetect-wikipedia` cohort authority (`Exp9994`) & 12-source transfer heads (`Exp9987` ACL through `Exp9799` General), nested-`shard_spec` TAUTOLOGY-clean 3-shard `L_pad=1024` logits (fixing V843 `Exp9996`–`Exp9998` top-level `slice_start`/`slice_end` collision with `<=1e-12` parity & sidecar atomic resume) & 900-item admission, sealed official `TEST300` audit + Smoothed Conformal Testing (`arXiv:2611.27315`) + `TOUCKAN` `alpha=0.10` replication, cross-length vs cross-domain shifted self-learning (`FEVER L_pad=512` vs `ACL L_pad=1024 -> Wikipedia L_pad=1024` with Configuration-Shift `2608.01460` & `PACE` shadows), first qualified native `L_pad=1024` service cost & zero-unsafe 23-head pure-Rust parity, dedicated 13-benchmark cross-domain & cross-length regime synthesis (`V828`–`V844`, `N=3,800`), and Victris v45 — 2026-12-09

V844 (`2026.12.844`) proposes thirteen tasks, `Exp10006`–`Exp10018`, across four phases. Planning changes no runtime code.
In V843 (`results/operational_retro_2026_12_843.json`, `sha256:fb6fe7090f811cea13232f1f39eb4168574317142a3c16191d3528dc7309f6ee`, `experiments_completed=7`, `130.5 min`), four non-shard tasks passed cleanly under `gate_policy = current_milestone_only_v1` with `identity_issues=[]`: `Exp9993` contract (`contract_ready_score=1`), `Exp9994` `lettucedetect-wikipedia` 100%-official-holdout 900-item cohort authority (`wiki_cohort_authority_ready_score=1`, `300/300` official `test-00000` holdout in `TEST300`, `91.78%` >512 tokens, `prior_exposure_overlap_count=0`, `100.0%` coverage, `cold_replay` exit `0`, `evaluator_vault_unopened=true`), `Exp9995` Victris `v44_exp9995` (`max_tick_ms=0.5225`, offline `null`, external 1000 ms budget passed), and `Exp10005` capstone (`reconciliation_ready_score=1`, `verdict_class="blocked"`, `paper_ready=true`, `unmet_gates=[]`). Forensic audit isolated ONE exact mechanical schema bug across `Exp9996`–`Exp9998`: all three shards finished 100 percent of their live GPU1 work (`300` items, `600` forwards, `30` raw `.npy` pairs, `spot_check_max_abs_logit_error=0.0`, `checkpoint_resume max_abs_diff=0.0`, `label_access_count=0`, `100.0%` coverage, `cold_replay` exit `0`, `9/10` gates passed) and disqualified solely on `adversarial_verify.py` `CRITICAL: TAUTOLOGY` because top-level integer `slice_start` and `slice_end` (`0/300`, `300/600`, `600/900`) collided with `item_count=300`, `shard_item_count=300`, and `live_forward_count=600`. `Exp9999`–`Exp10004` pre-gate blocked cleanly with zero wasted GPU time, keeping `Exp9994`'s `TEST300` vault strictly unopened.

V844 preserves V843 byte-for-byte (`research-roadmap-v843-preserved-20261209.md` and `research-roadmap-v843-queue-preserved-20261209.yaml`) and fixes the TAUTOLOGY collision mechanically (Error Lifecycle Step 6). `Exp10006` retains all fifteen passed upstream scientific assets (`Exp9981` `L_pad=1024` runtime, `Exp9774` `L_pad=512` runtime, `Exp9994` unopened 100%-official-holdout `lettucedetect-wikipedia` cohort authority, plus all 12 passed transfer head authorities `Exp9987`–`Exp9799`) and authenticates all 12 prior sealed audits while keeping `historical_contract_inputs.py` read-only and `Exp9996`–`Exp9998` diagnostic-only. `Exp10007` advances Victris to `v45_exp10007` (Configuration-Shift Bound-Inspired Recalibration & Fragility-Aware Calibration Ensembling `arXiv:2608.01460`, Multi-Agent Score-Mechanism Shift Guard `arXiv:2609.04445`, `CRAM` Recurrent Energy-Bound Controller, `TRACT` Invariance Guard, 45-gen Conformal Elo under external 1000 ms budget only). `Exp10008`–`Exp10011` cleanly re-collect all 3 `L_pad=1024` GPU1 shards under nested `shard_spec` (forbidding top-level `slice_start`/`slice_end`, proving `<=1e-12` parity vs diagnostic `Exp9996`–`Exp9998`, storing checkpoint refs in a compact sidecar, unit-testing `adversarial_verify.py` across all three slice ranges `0:300`, `300:600`, `600:900`) and admit all `900` items (`<=1e-12` cold recompute, `label_access_count=0`). `Exp10012`–`Exp10014` seal 23 item heads + 3 token/span heads (`Pure-CAL240` `FST-CP` + Smoothed Conformal Testing `2611.27315` vs discrete `CiteGuard` Span-FDR), run cross-length vs cross-domain shifted self-learning (`FEVER L_pad=512` vs `ACL L_pad=1024 -> Wikipedia L_pad=1024` with `2608.01460` & `PACE` shadows, E2E-020 exit-73 recovery), and open official `TEST300` once (`N=300`, 10k draws, `seed=9994`, `TRACT` length-tertile invariance). `Exp10015`–`Exp10016` close Carnot's first qualified native `L_pad=1024` complete-service cost (unit-tested `random_seed=10015`, `CN101` `2608.00754` external HW/Rust map) and zero-unsafe 23-head + token/span + Smoothed-CT pure-Rust parity (`crates/carnot-core/src/bin/contrastive_energy_10016.rs`). Using the freed 13th slot, `Exp10017` delivers a dedicated SHA256-authenticated 13-benchmark cross-domain & cross-length regime synthesis (`V828`–`V844`, `N=3,800`, `L_pad=512` `k=11` vs `L_pad=1024` `k=2`, `2608.01460` coverage bounds, 3-corpus Span-FDR smoothing, 13x13 transfer matrix), and `Exp10018` unconditionally reconciles all 13 outcomes (`milestone == "2026.12.844"`, `historical_lineage_count=55`) under `gate_policy = current_milestone_only_v1`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V843 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V843 planned execution, retained `L_pad=1024` GPU1 runtime (`Exp9981`) & 12-source transfer heads (`Exp9987` ACL through `Exp9799` General), 100%-official-holdout `lettucedetect-wikipedia` long-context contradiction authority (`900` items, `90.65%` >512 tokens, `0` overlap), 3-shard `L_pad=1024` logits with verified atomic resume & 900-item admission, sealed official `TEST300` audit + Smoothed Conformal Testing (`arXiv:2611.27315`) + `TOUCKAN` `alpha=0.10` replication + 13-benchmark *Mycelium* meta-update (`N=3,800`), cross-length vs cross-domain shifted self-learning (`FEVER` vs `ACL -> Wikipedia` with `PACE` proactive shift detection), qualified native `L_pad=1024` service cost (fixing `Exp9990` missing `random_seed`) & zero-unsafe 23-head pure-Rust parity, and Victris v44 — 2026-12-08

V843 (`2026.12.843`) proposes thirteen tasks, `Exp9993`–`Exp10005`, across four phases. Planning changes no runtime code.
In V842 (`results/operational_retro_2026_12_842.json`, `sha256:537cc916bef0ba021fa82aad04b2dcbe6833a4a34e1e8ad9581d67430829937a`, `experiments_completed=14`, `206.1 min`), thirteen of fourteen tasks passed cleanly under `gate_policy = current_milestone_only_v1`, including Carnot's first qualified `L_pad=1024` deterministic GPU1 runtime (`Exp9981`, `sha256:dce10001...`, `0/200` canary glitches, `0.0` parity/isolation, pooled CPU `r=0.9954..0.9992`, `oom_count=0`), `Exp9980` `lettucedetect-acl` cohort authority (`840` items), `Exp9982` Victris `v43_exp9982` (`max_tick_ms=0.5743`), `Exp9983`–`Exp9986` shards and admission, `Exp9987` 22-head seal, `Exp9988` shifted self-learning, `Exp9989` sealed `TEST300` audit + 12-benchmark *Mycelium* `k=3` meta-update (`touckan_energy` sole `alpha=0.10` `Pure-CAL240` `FST-CP` certifier at `61/300` and `3.28%` error; `cgm_semantic_energy` beat `cgm_prob_control` by `+5.74pp` AUROC `CI95 [+0.0110, +0.1027]`; `token_contrastive_energy` beat `token_prob_entropy` by `+8.60pp` token AUROC; primary `localized_contrastive_energy` lost `-4.51pp` honest null; discrete `CiteGuard` Span-FDR yielded `0/4,410` discoveries), `Exp9991` zero-unsafe pure-Rust parity (`7.77e-16` item, `3.33e-16` token, `0` unsafe), and `Exp9992` capstone (G1–G4 all `true`, `identity_issues=[]`). Forensic audit isolated one single-line operational defect: `Exp9990` (`sha256:ac6e6696...`) passed all 10 technical gates (`0.0` drift, `100%` parity, `3.246x` Amdahl ceiling, `100.0%` coverage) and disqualified solely on `verifier_check` (`METHODOLOGY_MISSING` warn: missing top-level integer `random_seed`).

V843 preserves V842 byte-for-byte (`research-roadmap-v842-preserved-20261208.md` and `research-roadmap-v842-queue-preserved-20261208.yaml`) and fixes `Exp9990`'s defect mechanically across all 13 tasks (explicit unit-tested `random_seed` and `reproducibility_checksum`). `Exp9993` retains all fourteen passed upstream scientific assets (`Exp9981` `L_pad=1024` runtime, `Exp9774` `L_pad=512` runtime, plus all 12 passed transfer head authorities `Exp9987`–`Exp9799`) plus V842 lineage while keeping `historical_contract_inputs.py` read-only and `Exp9990` diagnostic-only. `Exp9994` seals `900` unexposed unique-context span-labeled `lettucedetect-wikipedia` items (`<=1024` tokens, `90.65%` >512 tokens, `answer_len_auroc=0.5361`, `0` shingle overlap vs all 42 prior rosters) with **100% official `test-00000` holdout `TEST300`** (`150/150` from `353` eligible official test rows) and disjoint `train-00001/00002` `TRAIN360/CAL240` (`seed=9994`). `Exp9995` advances Victris to `v44_exp9995` (`PACE` proactive shift detection, Cost-Aware ACI `2605.24463`, Certified Process Verification trajectory CRC, Smoothed Conformal Testing `2611.27315`, 44-gen Conformal Elo under external 1000 ms budget only). `Exp9996`–`Exp9999` collect all 3 `L_pad=1024` GPU1 shards with verified atomic checkpoint resume (`0.0` diff per V842 retro) and admit all `900` items (`<=1e-12` cold recompute, `label_access_count=0`). `Exp10000`–`Exp10002` seal 23 prospective item arms + 3 token/span heads (`Pure-CAL240` `FST-CP` + deterministic tie-block Smoothed Conformal Testing `2611.27315` vs discrete `CiteGuard` Span-FDR), run cross-length vs cross-domain shifted self-learning (`V831 FEVER` vs `V842 ACL -> Wikipedia STREAM360`, `KAN-CL`, `PACE`/Cost-Aware-ACI shadows, E2E-020 exit-73 recovery), open official `TEST300` once (`N=300`, 10k draws, `seed=9994`), and update *Mycelium* synthesis to 13 benchmarks (`N=3,800`, `L_pad=512` `k=11` vs `L_pad=1024` `k=2`). `Exp10003`–`Exp10004` close qualified native `L_pad=1024` complete-service cost (unit-tested `random_seed=10003`, strict-`mypy` clean, shared-prep A/B `0.0` diff, GPU telemetry, updated 2026 external HW/Rust map) and zero-unsafe 23-head + token/span + Smoothed-CT pure-Rust parity (`crates/carnot-core/src/bin/contrastive_energy_10004.rs`), and `Exp10005` unconditionally reconciles all 13 outcomes (`milestone == "2026.12.843"`, `historical_lineage_count=54`) under `gate_policy = current_milestone_only_v1`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V842 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V842 planned execution, retained V826–V841 lineage & 11-source transfer heads, Range-Checked All-Eligible-Official-Holdout `lettucedetect-acl` authority (fixing V841 `Exp9966` brittle `len==78` check to admit all `79` measured official test rows across `840` items), first `L_pad=1024` GPU1 runtime qualification (`Exp9981`), 3-shard `L_pad=1024` logits & 840-item admission, sealed `TEST300` long-form audit + token/span localization + 12-benchmark *Mycelium* `k=3` meta-update (`N=3,500`), cross-regime self-learning (`Summ` vs `README -> ACL`), qualified native `L_pad=1024` service cost & zero-unsafe 22-head pure-Rust parity, fine-grained subphase profiling, and Victris v43 (`UP-OCP`/`OLCP`/`CPC`/`SHARS`) — 2026-12-08

V842 (`2026.12.842`) proposes fourteen tasks, `Exp9979`–`Exp9992`, across four phases. Planning changes no runtime code.
In V841 (`results/operational_retro_2026_12_841.json`, `sha256:154715af08daf29d0e08e6484918c26e8147c3f08cdacdbdc2987c51bb24e52f`, `experiments_completed=4`, `25.8 min`, zero adversarial warnings or criticals), `Exp9965` contract (`contract_ready_score=1`), `Exp9968` Victris `v42_exp9968` (`victris_v42_ready_score=1`, offline `null`, `max_tick_ms=0.6745`, external 1000 ms budget passed), and `Exp9978` capstone (`reconciliation_ready_score=1`, G1–G4 all `true`, `unmet_gates=[]`, `identity_issues=[]`) passed cleanly under `gate_policy = current_milestone_only_v1`. Forensic audit isolated one exact mechanical blocker: `Exp9966` (`sha256:cfa80062...`) passed all 10 technical gates (`100.0%` owned coverage across `376/376` statements, `outside_checkout_cold_replay` exit `0`, zero warnings/criticals) and blocked solely because `acl_cohort_authority_9966.py:295` asserted exact equality `len(official) != 78` when the authenticated frozen `Qwen3.8-27B` tokenizer + corpus-bounded 12-word shingle filter measured **`79` eligible official `test-00000` rows** (one MORE clean row) and `903` total eligible unique-context items (`448` faith, `455` hallu, `excluded_shingle_overlap_count=1`, `gt512_fraction=0.7885`, `answer_len_auroc=0.5366`, `ctx_len_auroc=0.5074`, `median_hallu_span_fraction=0.1433`). Because `Exp9966` materialized no `public_roster.json` and no evaluator vault, `lettucedetect-acl` remains completely unexposed, and `Exp9967` and `Exp9969`–`Exp9977` pre-gate blocked cleanly with zero wasted GPU time.

V842 preserves V841 byte-for-byte (`research-roadmap-v841-preserved-20261208.md` and `research-roadmap-v841-queue-preserved-20261208.yaml`) and fixes `Exp9966` mechanically with zero label-driven reselection. `Exp9979` retains all twelve passed upstream scientific assets (`Exp9774` `L_pad=512` runtime + all 11 passed transfer head authorities `Exp9958`–`Exp9799`) plus V841 passed lineage (`Exp9965`/`Exp9968`/`Exp9978`) and V840 `Exp9963`/`Exp9964`, keeping `historical_contract_inputs.py` read-only and blocked `Exp9966` / disqualified `Exp9961` diagnostic-only. `Exp9980` enforces the **Range-Checked All-Eligible-Official-Holdout Rule** (`75 <= len(official) <= 150`, algebraic class-pool feasibility, boundary unit tests for `78`/`79`/`80`), sealing `840` unexposed unique-context span-labeled `lettucedetect-acl` items (`<=1024` tokens, all `79` measured official test rows + `221` disjoint train rows inside balanced `TEST300`, `TRAIN300/CAL240/TEST300`, fresh `seed=9980`, sealed `TEST300` vault). `Exp9981` qualifies Carnot's first `L_pad=1024` deterministic GPU1 runtime (`gpu1_fa_fp32_nographs_nb1024`, `0/200` canary glitches, `0.0` pad/3-process/dual-pass parity, pooled CPU `r>=0.99`, explicit VRAM telemetry). `Exp9982` advances Victris FR-11 self-learning to `v43_exp9982` (`UP-OCP` Liu et al. Feb 2026, `OLCP` Lai et al. May 2026, `CPC` Stanton et al. Aug 2026, `SHARS` prefix-drift guard, 43-gen Conformal Elo under external 1000 ms reply budget only). `Exp9983`–`Exp9986` collect all 3 `L_pad=1024` GPU1 shards (`560` forwards and `28` raw `.npy` pairs per shard + UTF-8 byte-offset token traces including Yamada & Arase predictability and `GURI` logit-margin stability) and admit all `840` items (`<=1e-12` cold recompute, `SHARS` prefix-drift diagnostics, `label_access_count=0`). `Exp9987`–`Exp9989` seal 22 prospective item arms + token/span heads (`Pure-CAL240` `FST-CP`/`CiteGuard` Span-FDR/`HG-CRC`/`DS-CP`/`CSA`/`CLIFT`/`e-Closure`), run cross-regime shifted self-learning (`V835 Summ` vs `V836 README -> ACL STREAM300`, `KAN-CL`, `UP-OCP`/`OLCP`/Counterfactual IPW-OCP shadows, E2E-020 exit-73 recovery), open `TEST300` labels and spans once (`N=300`, 10k draws, `seed=9980`), and update V840 `Exp9963` to a 12-benchmark *Mycelium* `k=3` long-form synthesis meta-analysis (`N=3,500`). `Exp9990`–`Exp9991` close qualified native `L_pad=1024` complete-service cost (strict-`mypy` clean, shared-prep A/B `0.0` diff, GPU telemetry, 2026 external HW/Rust map incl. `KLIMA` `2501.07733`, GNN-SAT `2504.01173`/`2602.08745`, `2610.13368`, `2610.40522`, `KANELÉ`, Extropic `Z1`/`THRML`, Logical Intelligence `Kona 1.0`/`Aleph`) and zero-unsafe 22-head + token/span pure-Rust parity (`crates/carnot-core/src/bin/contrastive_energy_9991.rs`). Per V841 operational retro, every V842 task and `Exp9992` capstone emit fine-grained runner-entry subphase spans (`launch`, `input_load`, `compute`, `owned_gates`, `cold_replay`, `artifact_gates`, `health_run`, `publication`) and explicit `task_timestamps`, reconciling all 14 outcomes (`milestone == "2026.12.842"`, `historical_lineage_count=53`) under `gate_policy = current_milestone_only_v1`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V841 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V841 planned execution, retained V826–V840 runtime & 11-source transfer heads, first `L_pad=1024` GPU1 runtime qualification (`Exp9967`), unexposed span-labeled `lettucedetect-acl` long-form scientific-paper synthesis authority (`840` items, `78.8%` >512 tokens, `med_ans_chars=567`), 3-shard `L_pad=1024` logits & 840-item admission, sealed `TEST300` long-form audit + token/span localization + 12-benchmark *Mycelium* `k=3` regime meta-update (`N=3,500`), cross-regime self-learning (`Summ` vs `README -> ACL`), qualified native `L_pad=1024` service cost (fixing V840 `Exp9961` strict-`mypy` direct-import defect) & zero-unsafe 22-head pure-Rust parity, and Victris v42 — 2026-12-08

V841 (`2026.12.841`) proposes fourteen tasks, `Exp9965`–`Exp9978`, across four phases. Planning changes no runtime code.
In V840 (`results/operational_retro_2026_12_840.json`, `sha256:3288ca843d1bab131375b59c015eb038f82084943522c8ab06919a5b5af5ba05`, `experiments_completed=13`, `81.1 min`), twelve tasks passed cleanly under `gate_policy = current_milestone_only_v1`, including `Exp9952` contract, `Exp9953` Victris `v41_exp9953`, `Exp9954`–`Exp9956` `MMLU-Pro` shards, `Exp9957` admission, `Exp9958` 21-arm heads (`fitted_heads` `sha256:a479a708...`), `Exp9959` shifted learning, `Exp9960` sealed `MMLU-Pro` `TEST300` honest null (`-0.96pp` AUROC; `prmbench_transfer` beat `nlifever_transfer` by `+4.87pp` `CI95 [+0.0160, +0.0818]`), `Exp9962` zero-unsafe 21-head pure-Rust parity (`8.88e-16`, `0` unsafe), `Exp9963` 11-benchmark cross-domain regime synthesis (`N=3,200` sealed `TEST` items), and `Exp9964` capstone (G1–G4 all `true`, `unmet_gates=[]`, `identity_issues=[]`). Forensic audit isolated one mechanical defect (`Exp9961` passed 100 percent of its GPU1 complete-service checks and `100.0%` coverage and disqualified solely on a 1-line `mypy --strict` implicit re-export error on `dialogue_complete_cost_9815.code_importers`) and one decisive scientific gap (`Exp9963` showed pooled `k=11` AUROC delta `-0.0073` `CI95 [-0.0245, +0.0099]` with `grounded long-form synthesis` as the sole positive *Mycelium* regime at `+0.0697` AUROC / `+0.0299` Brier, yet underpowered at `k=2` because `L_pad=512` excluded longer synthesis corpora).

V841 preserves V840 byte-for-byte (`research-roadmap-v840-preserved-20261208.md` and `research-roadmap-v840-queue-preserved-20261208.yaml`) and fixes both gaps directly. `Exp9965` retains all twelve passed upstream assets (`Exp9774` `L_pad=512` runtime + all 11 passed transfer head authorities `Exp9958`–`Exp9799`) plus `Exp9963`/`Exp9964` V840 lineage while keeping `historical_contract_inputs.py` read-only, keeping disqualified `Exp9961` diagnostic-only, and enforcing direct-import strict-`mypy` hygiene + unified `verifier_check` across all 14 tasks. `Exp9966` seals `840` strictly unexposed unique-context span-labeled scientific-paper synthesis items from cached `lettucedetect-acl` (`arXiv:2607.00895`, `<=1024` tokens, `78.8%` >512 tokens, `med_ans_chars=567`, `answer_len_auroc=0.5342`, `0` 12-word shingle overlap vs V823–V840, `TRAIN300/CAL240/TEST300`, sealed `TEST300` vault). `Exp9967` qualifies Carnot's first `L_pad=1024` deterministic GPU1 runtime (`gpu1_fa_fp32_nographs_nb1024`, `0/200` canary glitches, `0.0` pad/3-process/dual-pass parity, pooled CPU `r>=0.99`, explicit VRAM telemetry). `Exp9968` advances Victris FR-11 self-learning to `v42_exp9968` (Counterfactual IPW/DR-OCP, `CONCOR` `CGM`, Distributional EBM constraint energy, `EBR` intrinsic stopping, 42-gen Conformal Elo under external 1000 ms reply budget only). `Exp9969`–`Exp9972` collect all 3 `L_pad=1024` GPU1 shards (`560` forwards and `28` raw `.npy` pairs per shard + UTF-8 byte-offset token traces) and admit all `840` items (`<=1e-12` cold recompute, `label_access_count=0`). `Exp9973`–`Exp9975` seal 22 prospective item arms + token/span heads (`Pure-CAL240` `FST-CP`/`CiteGuard` Span-FDR/`HG-CRC`/`DS-CP`/`CSA`/`CLIFT`/`e-Closure`), run cross-regime shifted self-learning (`V835 Summ` vs `V836 README -> ACL STREAM300`, `KAN-CL`, Counterfactual IPW-OCP shadow, E2E-020 exit-73 recovery), open `TEST300` labels and spans once (`N=300`, 10k draws, `seed=9966`), and update V840 `Exp9963` to a 12-benchmark *Mycelium* `k=3` long-form synthesis meta-analysis (`N=3,500`). `Exp9976`–`Exp9977` close qualified native `L_pad=1024` complete-service cost (strict-`mypy` clean, shared-prep A/B `0.0` diff, GPU telemetry, 2026 external HW/Rust map incl. `2610.13368` Onsager FPGA Ising & `2610.40522` PUBO Versal FPGA Ising) and zero-unsafe 22-head + token/span pure-Rust parity (`crates/carnot-core/src/bin/contrastive_energy_9977.rs`), and `Exp9978` unconditionally reconciles all 14 outcomes (`milestone == "2026.12.841"`) under `gate_policy = current_milestone_only_v1`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V840 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V840 planned execution, retained V826–V839 runtime, unopened 8-domain `TIGER-Lab/MMLU-Pro` cohort authority (`Exp9940`) & 10-source transfer heads, unified `verifier_check` predicate (fixing V838 `Exp9936` `-1` and V839 `Exp9942`–`Exp9944` info-only `0`), clean 3-shard `L_pad=512` GPU1 `MMLU-Pro` logits & 900-item admission, sealed `TEST300` expert-domain audit (`TOUCKAN` + Multi-Alpha Monotone `FST-CP` + 8-domain `HG-CRC`), shifted self-learning (`PRMBench` vs `NLI-FEVER -> MMLU-Pro`), native service cost & zero-unsafe 21-head pure-Rust parity, 11-benchmark cross-domain regime synthesis (`V828`–`V840`, `N=3,200`), and Victris v41 — 2026-12-08

V840 (`2026.12.840`) proposes thirteen tasks, `Exp9952`–`Exp9964`, across four phases. Planning changes no runtime code.
In V839 (`results/operational_retro_2026_12_839.json`, `sha256:eac0cc064d8f7e34a8464e0355b848906178c8039ddd5249f13f9cbbbad336b6`, `experiments_completed=7`, `48.6 min`), `Exp9939` contract, `Exp9940` `TIGER-Lab/MMLU-Pro` 8-domain 900-item cohort authority (`answer_len_auroc=0.4872`, `question_len_auroc=0.4988`, `cold_replay` passed, `TEST300` strictly unopened), `Exp9941` Victris `v40_exp9941` (offline `null`, external 1000 ms reply budget passed), and `Exp9951` capstone (`reconciliation_ready_score=1`, G1–G4 all `true`, `identity_issues=[]`) passed cleanly under `gate_policy = current_milestone_only_v1`. Forensic audit proved `Exp9942`–`Exp9944` completed 100% of their GPU1 shard collection cleanly (`300` items, `600` forwards, `30` raw `.npy` pairs, `spot_check_max_abs_logit_error=0.0`, `label_access_count=0`, `100.0%` owned coverage, `cold_replay` passed, `9/10` gates passed) and disqualified solely on `verifier_check` because V839 required `exit_code==0 and flagged_count==0`, rejecting `adversarial_verify.py`'s single `severity="info"` notice (`max_severity=0, warning_count=0, critical_count=0, exit_code=1`). `Exp9945`–`Exp9950` pre-gate blocked cleanly with zero wasted compute, keeping `Exp9940`'s `TEST300` vault strictly unopened.

V840 preserves V839 byte-for-byte (`research-roadmap-v839-preserved-20261208.md` and `research-roadmap-v839-queue-preserved-20261208.yaml`) and fixes `verifier_check` mechanically across all 13 tasks (`not timed_out and loaded and max_severity<=0 and warning_count==0 and critical_count==0 and all severity=="info" and exit_code in (0, 1)`, unit-tested across all four severity branches). `Exp9952` retains all twelve passed upstream assets (`Exp9774` runtime, `Exp9940` unopened `MMLU-Pro` cohort authority, plus all 10 passed transfer head authorities `Exp9933`–`Exp9799`) plus `Exp9951` V839 lineage while keeping `historical_contract_inputs.py` read-only and disqualified `Exp9942`–`Exp9944` diagnostic-only. `Exp9953` advances Victris FR-11 continuous self-learning to `v41_exp9953` with Online Monotone Multi-Alpha Conformal Prediction (May 2026), Corrupted-Feedback OCP Guard (Wang et al., May 2026), Paraphrase-Aware Conformal Scoring Stability (Xin et al., Oct 2026), Differentiable Coherent Factuality (`DCF`, OpenReview 2026), and 41-generation Conformal Elo under the external 1000 ms reply gate only. `Exp9954`–`Exp9957` cleanly re-collect and admit all 900 `MMLU-Pro` items under the unified predicate (verifying `<=1e-12` cross-run parity vs diagnostic `Exp9942`–`Exp9944`, `90`-pair float64 cold recompute `<=1e-12`, Semantic/Spilled/CORTEX/free-energy-dispersion features, `label_access_count=0`). `Exp9958`–`Exp9960` seal 21 prospective arms (`TOUCKAN` `2610.29909`, `Pure-CAL240` `FST-CP` + Multi-Alpha Monotonicity + 8-domain `HG-CRC`/`DS-CP`/`CSA`/`CLIFT`/`e-Closure`), run TAUTOLOGY-clean cross-domain shifted self-learning (`PRMBench` vs `NLI-FEVER -> MMLU-Pro STREAM360`, `KAN-CL`, Corrupted-Feedback OCP shadow, real E2E-020 exit-73 recovery), and open `TEST300` once (`N=300`, 10,000 draws, `seed=9940`). `Exp9961`–`Exp9962` close qualified native complete-service cost (shared-prep A/B `0.0` diff, GPU telemetry, 2026 external HW/Rust map incl. `Duchstf/KANELE` FPGA'26 Best Paper) and zero-unsafe 21-head pure-Rust parity (`crates/carnot-core/src/bin/contrastive_energy_9962.rs`). Using the freed 13th slot, `Exp9963` executes a SHA256-authenticated, read-only 11-benchmark cross-domain regime synthesis (`V828`–`V840`, `N=3,200` sealed `TEST` items, DerSimonian-Laird random-effects meta-analysis, `Mycelium` typology stratification, leave-one-out sensitivity, 11-regime transfer matrix), and `Exp9964` unconditionally reconciles all 13 outcomes (`milestone == "2026.12.840"`) under `gate_policy = current_milestone_only_v1`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V839 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V836 planned execution, retained V826–V835 runtime & 7-source transfer heads (`Summ`+`GSM-Plus`+`PRMBench`+`FEVER`+`QA`+`Dialogue`+`General`), unexposed span-labeled `lettucedetect-readme` authority (`TRAIN360/CAL240/TEST300`, official test split) & 3-shard `L_pad=512` GPU1 logits with per-token byte-offset traces, 900-item admission & sealed `TEST300` oracle-distinct replication + first token/span localization + `Pure-CAL240` `FST-CP` (`alpha=0.10`)/`CFC-PAC`/`CiteGuard` Span-FDR/`e-Closure` audit, cross-benchmark shifted self-learning (`summ -> readme`), README native service cost (with prep-reuse A/B) & pure-Rust parity, and Victris v37 — 2026-12-06

V836 (`2026.12.836`) proposes thirteen tasks, `Exp9900`–`Exp9912`, across four phases. Planning changes no runtime code.
In V835 (`results/operational_retro_2026_12_835.json`, `sha256:cbfc2beef253bd390d13dd835b4d3bd1228be65d002d75ee120fe2f8f845c141`, `experiments_completed=13`, `102.2 min`, zero adversarial flags, zero identity issues), all 13 tasks (`Exp9887`–`Exp9899`) passed cleanly under `gate_policy = current_milestone_only_v1`, delivering **Carnot's first complete oracle-distinct north-star win (`GAP-ORACLE-DISTINCT` closed on `HaluEval/summarization` `TEST300`, `Exp9896`, `N=300`, `verifier_is_oracle=false`, zero cheap executable oracle)**: `prospective_energy_increment_score=1`, `independent_generalization_score=1`, and `shifted_learning_signal_score=1`. Static `localized_contrastive_energy` (`0.8651` AUROC / `0.1518` Brier) beat matched `probability_length_rich` (`0.7288` / `0.2099`) by **`+13.62pp` AUROC (`CI95 [+0.0779, +0.1961]`)** and **`+0.0582` Brier (`CI95 [+0.0364, +0.0801]`)**, beat `legacy_raw_energy` by `+15.67pp`, won every summary-length tertile by `+11.52pp` to `+17.60pp`, and `combined_rich` reached `0.9224` AUROC / `0.1104` Brier. In online shifted self-learning (`QA -> Summarization`), `adaptive_localized_energy` (`0.7327` / `0.2305`) beat matched online control `adaptive_probability_length_rich` (`0.5169` / `0.3743`) by **`+21.58pp` AUROC (`CI95 [+0.1594, +0.2746]`)** and **`+0.1439` Brier (`CI95 [+0.1095, +0.1787]`)**. `Exp9897` proved `0.0` drift, `100%` native parity, `4.94x` frozen-LLM Amdahl ceiling, and `7.66-8.07s` cold loads; `Exp9898` proved `1.11e-15` pure-Rust parity, `18.75x` descriptive batch speedup, and `0` unsafe blocks; and `Exp9899` capstone confirmed G1-G4 all `true` and `identity_issues=[]` across all 13 rows. Primary-First `FST-CP` (`n_min=29`) certified `alpha=0.20` (`89/300` at `15.73%` error; `combined_rich` `122/300` at `7.38%`; `probability_length_rich` `0/300` at all alphas) and `alpha=0.40`, missing only `alpha=0.10` on `CAL150` (`3/41` errors `UCB=0.1784`; `combined_rich` `1/36` errors `UCB=0.1251 > 0.10`).

V836 preserves V835 byte-for-byte (`research-roadmap-v835-preserved-20261206.md` and `research-roadmap-v835-queue-preserved-20261206.yaml`) and advances directly to independent non-HaluEval replication, ground-truth token/span localization, and `Pure-CAL240` `alpha=0.10` certification. `Exp9900` retains all eight passed upstream assets (`Exp9774` runtime, `Exp9894` HaluEval/summarization heads, `Exp9881` GSM-Plus heads, `Exp9868` PRMBench heads, `Exp9838` FEVER heads, `Exp9825` QA heads, `Exp9812` dialogue heads, `Exp9799` general heads) plus `Exp9899` V835 lineage while keeping `historical_contract_inputs.py` read-only. `Exp9901` seals 900 completely unexposed unique-context span-labeled technical-documentation items from cached `lettucedetect-readme` (`arXiv:2607.00895`, CC-BY-4.0, never touched by V659-V835, zero cheap executable oracle): `TEST300` exclusively from official `test-00000-of-00001.parquet` (`495` clean `<=512`-token items, `raw_ans_len_auroc=0.6282`, median span fraction `0.222`) and `TRAIN360/CAL240` exclusively from strictly disjoint `train-00000-of-00003.parquet` (`5,359` clean `<=512`-token items, `0` 12-word shingle overlap vs `test-00000` and all prior V823-V835 cohorts). `Exp9902` advances Victris continuous self-learning (FR-11) to `v37_exp9902` with `TokenHD` span-aware conformal control (`2605.12384`/`2607.00895`), `FORETOKEN` anytime-valid streamed risk control (OpenReview 2026), `SOPO` turn-based scaling (NeurIPS 2026), `KAC` continual stability guard (arXiv 2025), and 37-generation Conformal Elo under the external 1000 ms reply gate only. `Exp9903`–`Exp9906` collect all three deterministic GPU1 `L_pad=512` shards (`1,800` forwards, `90` raw `.npy` pairs, plus per-answer-token UTF-8 byte-offset contrastive energy vs probability/entropy traces with zero extra GPU passes) and admit all 900 items (`diff<=1e-12`, zero label access). `Exp9907`–`Exp9909` seal 16 prospective item arms (8 README + 8 zero-shot 7-source transfer including V835 `HaluEval/summarization`) plus token-localization heads under **Pure-`CAL240` Primary-First `FST-CP`** (`q_start=0.15`, `n=36..72`, `n_min=29` at `alpha=0.10`, `CFC-PAC` 80-item strata, `CiteGuard` 120-null item & token-level BH-FDR, `e-Closure`), run true cross-benchmark shifted self-learning (`V835 HaluEval/summarization prior -> lettucedetect-readme STREAM360`, 12 blocks of 30, E2E-020 exit-73 recovery), and open official-split `TEST300` labels and character spans once (`N=300`, 10,000 draws, `seed=9901`). `Exp9910`–`Exp9911` close native README complete-service cost (with V835 retro controlled tokenization/prep-reuse A/B verifying `0.0` diff + `2602.15985` ICCAD 2026 external HW/Rust map) and TAUTOLOGY-clean zero-unsafe pure-Rust parity (`crates/carnot-core/src/bin/contrastive_energy_9911.rs`, `<=1e-12` across 16 heads + token localization), and `Exp9912` unconditionally reconciles all 13 outcomes (`milestone == "2026.12.836"`) under `gate_policy = current_milestone_only_v1`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V835 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V834 planned execution, retained V826–V833 runtime & 5-source transfer heads (`PRMBench`+`FEVER`+`QA`+`Dialogue`+`General`), unexposed `qintongli/GSM-Plus` mathematical-perturbation authority & 3-shard `L_pad=512` GPU1 logits, 900-item admission & sealed `TEST300` Minimum-Support Pure-`CAL150` OOF-Quantile `FST-CP`/`e-Closure`/`SAFER`/`SCoRE` audit, math-to-math shifted self-learning (`prmbench -> gsmplus`), GSM-Plus native service cost & pure-Rust parity, and Victris v35 — 2026-12-06

V834 (`2026.12.834`) proposes thirteen tasks, `Exp9874`–`Exp9886`, across four phases. Planning changes no runtime code.
In V833 (`results/operational_retro_2026_12_833.json`, `sha256:3474f95a...`, `experiments_completed=13`, `74.2 min`, zero adversarial flags), `Exp9861` contract, `Exp9863` Victris `v34_exp9863` (`max_tick_ms=4.69716`), `Exp9864`/`Exp9866` shards, `Exp9867` 600-item admission (`diff<=1e-12`), `Exp9868` `PRMBench_Preview` static & 4-source transfer heads (`fitted_heads` `sha256:56beb380...`, `disposition=passed`, `identity_issues=[]`), `Exp9869` shifted self-learning (`FEVER -> PRMBench`, `0.0` exit-73 resume diff), `Exp9870` sealed `TEST200` audit (`localized_contrastive_energy` reached `0.9148` AUROC / `0.1131` Brier, beating `probability_length_rich` `0.1322` by **`+0.0191` Brier `CI95 [+0.0045, +0.0335]`** and `legacy_raw_energy` `0.1378` by **`+0.0247` Brier `CI95 [+0.0077, +0.0418]`**, while AUROC tied `-0.46pp` honest null; `Pure-CAL100 e-Closure` `2610.35821` certified all three alphas with lower accepted error on `localized_contrastive_energy` at every alpha `11.58%` vs `14.85%` at `a=0.1`; `adaptive_localized_energy` jumped `+12.54pp` AUROC over `frozen_fever_prior` and `adaptive_kan_tsl_refit` beat 1D legacy by `+12.63pp`), `Exp9871` native service cost (`0.0` drift, `100%` parity, frozen-LLM Amdahl ceiling `7.93x`), `Exp9872` TAUTOLOGY-clean zero-unsafe pure-Rust parity (`8.88e-16` max diff, `12.37x` descriptive batch speedup, `0` unsafe), and `Exp9873` capstone (`milestone=2026.12.833`, G1–G4 all `true`, `unmet_gates=[]`) passed cleanly under `gate_policy = current_milestone_only_v1`. Forensic audit isolated two exact V833 lessons: (1) `Exp9873` disqualified `Exp9862` (`milestone="2026.12.832"`) and `Exp9865` (`task_id="exp9865-prmbench-logits-a"`) on copy-paste metadata typos; and (2) `Exp9868`'s `Pure-CAL100 OOF-Quantile FST-CP` halted on step 1 (`q=0.10`, `n_acc=9`) because Clopper-Pearson at `alpha=0.10, delta=0.05` is mathematically impossible below `n_min = ceil(ln(0.05)/ln(0.90)) = 29`.

V834 preserves V833 byte-for-byte (`research-roadmap-v833-preserved-20261206.md` and `research-roadmap-v833-queue-preserved-20261206.yaml`) and resolves both defects while advancing to a verified cached unexposed mathematical-perturbation benchmark. `Exp9874` retains all six passed upstream assets (`Exp9774` runtime, `Exp9868` PRMBench heads, `Exp9838` FEVER heads, `Exp9825` QA heads, `Exp9812` dialogue heads, `Exp9799` general heads) plus `Exp9873` V833 lineage while keeping `historical_contract_inputs.py` read-only and `Exp9862`/`Exp9865` strictly diagnostic-only; every V834 task adds explicit owned tests asserting `milestone=="2026.12.834"`, exact `task_id`, and exact `experiment_id`. `Exp9875` seals 900 completely unexposed unique-`seed_question` items from cached `qintongli/GSM-Plus` (`test` split, `1,317` eligible unique seeds `<=512` `Qwen3.8-27B` tokens on both arms, `0` 12-word shingle overlap against `Exp9738`–`Exp9862`, `50/50` balanced correct vs fluent unperturbed seed derivation across all 5 perturbation types, `TRAIN450/CAL150/TEST300`, passing in-run cold replay). `Exp9876` advances Victris continuous self-learning (FR-11) to `v35_exp9876` with Conformal Calibration Transfer (`CCT`, `2609.10737`), Conformal Thinking (`2602.03814`), Online Reasoning Calibration (`ORCA`, `2604.01170`), `CSPO` (OpenReview 2026), and 35-generation Conformal Elo under the external 1000 ms reply gate only. `Exp9877`–`Exp9880` collect all three deterministic GPU1 `L_pad=512` shards (`1,800` forwards, `90` raw `.npy` pairs, monotonic phase profiler spans & explicit GPU telemetry per V833 retro) and admit all 900 items (`diff<=1e-12`, zero label access, `PACR`/`CoLD` diagnostic features). `Exp9881`–`Exp9883` seal 14 prospective arms (8 GSM-Plus + 6 zero-shot 5-source transfer heads) testing **Minimum-Support Pure-`CAL150` OOF-Quantile `FST-CP`** (starting strictly at `q_start(alpha)` derived from `n_min(alpha, 0.05) = 29`, zero `CAL150` leakage) plus `2610.35821` `e-Closure` vs `SAFER`/`SCoRE`/`SCRC`, run math-to-math shifted self-learning (`PRMBench -> GSM-Plus STREAM450`, E2E-020 exit-73 recovery, V834–V825 shadows), and open `TEST300` once (`N=300`, 10,000 draws, `seed=9875`). `Exp9884`–`Exp9885` close native `GSM-Plus` complete-service cost (plus `P-dit PIM` / `2606.25313` / `AndresCdo/kan-rust` / `ferrotherm` external hardware/Rust mapping) and TAUTOLOGY-clean zero-unsafe pure-Rust parity (`crates/carnot-core/src/bin/contrastive_energy_9885.rs`), and `Exp9886` unconditionally reconciles all 13 outcomes (`milestone == "2026.12.834"`) under `gate_policy = current_milestone_only_v1`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V833 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V833 planned execution, retained V826–V832 runtime & 4-source transfer heads, Authenticated-Exposure `PRMBench_Preview` step-level reasoning authority & 3-shard `L_pad=512` GPU1 logits, 600-item admission & sealed `TEST200` Pure-`CAL100` OOF-Quantile `FST-CP`/`e-Closure`/`SAFER`/`SCoRE` audit, shifted self-learning (`fever -> prmbench`), PRMBench native service cost & pure-Rust parity, and Victris v34 — 2026-12-06

V833 (`2026.12.833`) proposes thirteen tasks, `Exp9861`–`Exp9873`, across four phases. Planning changes no runtime code.
In V832 (`results/operational_retro_2026_12_832.json`, `sha256:b4b94438...`, `experiments_completed=4`, `13.8 min`, zero adversarial flags), `Exp9848` contract, `Exp9850` Victris `v33_exp9850` (`max_tick_ms=6.082807`), and `Exp9860` capstone (`milestone=2026.12.832`, G1–G4 all `true`) passed cleanly under `gate_policy = current_milestone_only_v1`. `Exp9849` (`PRMBench_Preview` cohort authority) passed every technical gate — including owned tests, `100.0%` coverage, lint, mypy, spec coverage, verifier check, row lint, and `outside_checkout_cold_replay` (`returncode=0`) — and failed solely on `cohort_admission` (`eligible_candidate_count=88 < 600`) because its exposure scan swept in `Exp9843`'s un-evaluated, label-unopened, zero-forward `public_roster.json` (`sha256:4eb1c021...`), pre-gate blocking `Exp9851`–`Exp9859` cleanly with zero wasted GPU time.

V833 preserves V832 byte-for-byte (`research-roadmap-v832-preserved-20261206.md` and `research-roadmap-v832-queue-preserved-20261206.yaml`) and resolves both `Exp9849` and the V832 operational retro actions directly. `Exp9861` retains all five passed upstream assets (`Exp9774` runtime, `Exp9838` FEVER heads, `Exp9825` QA heads, `Exp9812` dialogue heads, `Exp9799` general heads) plus `Exp9860` V832 lineage while keeping `historical_contract_inputs.py` read-only and profiling disjoint phase spans and cached manifest parsing. `Exp9862` enforces the **Authenticated Evaluated-Exposure Rule** — keeping every actually-evaluated prior cohort (`Exp9738`–`Exp9830`) strictly rejected while excluding `Exp9843`'s roster ONLY after cryptographically proving zero GPU forwards and unopened labels (`Exp9843`, `Exp9844`–`Exp9846`, `Exp9849`, `Exp9851`–`Exp9853`) — sealing 600 untouched unique-question `hitsmy/PRMBench_Preview` items across all 8 reasoning error categories with passing in-run cold replay. `Exp9863` advances Victris continuous self-learning (FR-11) to `v34_exp9863` with `CA-OCRC` (`2611.17059`), `BayesianPRM` (`2610.23223`), Online Conformal Shielding (`OCS`, OpenReview Sep 2026), and 34-generation Conformal Elo under the external 1000 ms reply gate only. `Exp9864`–`Exp9867` collect all three deterministic GPU1 `L_pad=512` shards (`1,200` forwards, `60` raw `.npy` pairs, full `gpu_telemetry`, `concurrent_model_count=1`) and admit all 600 items (`diff<=1e-12`, zero label access, Stepwise `MIG` + `DeltaPRM` features). `Exp9868`–`Exp9870` seal 13 prospective arms (`kan_tsl_energy` anchored by `2503.01195` & `KAEM` `2506.14167`, 4-source transfer, Zero-Leakage Pure-`CAL100` `TRAIN300`-OOF-Quantile `FST-CP` + `2610.35821` `e-Closure` vs `SAFER`/`SCoRE`/`SCRC`), run cross-domain shifted self-learning (`FEVER -> PRMBench STREAM300`, E2E-020 exit-73 recovery, V833–V825 shadows), and open `TEST200` once (`N=200`, 10,000 draws, `seed=9862`). `Exp9871`–`Exp9872` close native PRMBench complete-service cost (plus `KAEM`/`ferrotherm` external hardware/Rust mapping) and TAUTOLOGY-clean zero-unsafe pure-Rust parity (`crates/carnot-core/src/bin/contrastive_energy_9872.rs`), and `Exp9873` unconditionally reconciles all 13 outcomes (`milestone == "2026.12.833"`) with profiled phase spans under `gate_policy = current_milestone_only_v1`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V832 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V831 planned execution, retained V826–V830 `FEVER Gold Evidence` assets (all 3 shards + `L_pad=512` runtime + V830 QA, V829 dialogue & V828 general heads), clean 900-item FEVER admission & sealed `TEST300` Zero-Leakage Pure-`CAL150` `FST-CP`/`SAFER`/`SCoRE`/`SCRC` audit, shifted self-learning (`qa -> fever`), FEVER native service cost & pure-Rust parity, `PRMBench_Preview` step-level reasoning authority + 3-shard logits, and Victris v32 — 2026-12-05

V831 (`2026.12.831`) proposes thirteen tasks, Exp9835–Exp9847, across four phases. Planning changes no runtime code.
In V830 (`results/operational_retro_2026_12_830.json`, `experiments_completed=13`, `169.9 min`, zero adversarial flags), all 13 tasks passed cleanly under `gate_policy = current_milestone_only_v1`: `Exp9822` contract, `Exp9823` `HaluEval/qa` admission, `Exp9824` Victris `v31_exp9824` (`max_tick_ms=1.6508`), `Exp9825` QA static/transfer heads (`fitted_heads` `sha256:acabf2de...`), `Exp9826` QA shifted self-learning, `Exp9827` QA `TEST300` audit (in-domain heads saturated at `0.9912`–`0.9960` AUROC with `kan_tsl_energy` leading at `0.9960`; grounded `dialogue -> qa` transfer reached `0.9563` AUROC beating ungrounded `general -> qa` `0.1737` by **`+77.08pp`** `CI95 [+0.7110, +0.8276]`; `SAFER` Clopper-Pearson `149/300` at `1.34%` error and `SCoRE` `146/300` at `0.68%` error broke Hoeffding `SCRC`'s `alpha=0.2` dead-zone; full-vector `adaptive_kan_tsl_refit` cured V829's 1D stall by `+4.29pp` AUROC / `+0.0640` Brier; primary static/online contrasts stayed honest null at `>0.99` ceiling), `Exp9828` QA native service cost (`0.0` drift, `100%` parity, frozen-LLM Amdahl ceiling `13.13x`), `Exp9829` TAUTOLOGY-clean pure-Rust QA parity (`0` unsafe, `max_abs_prob_diff_all_heads=0.0`, closing V829 `Exp9816`), `Exp9830` fast-bounded `FEVER Gold Evidence` cohort (`900` claims, `<=305` tokens, `0.77s` scan, unopened labels), `Exp9831`–`Exp9833` all three FEVER GPU1 shards (`0.0` spot-check error, 1,800 live forwards, 90 raw `.npy` pairs), and `Exp9834` capstone (`milestone=2026.12.830`, G1–G4 all `true`). Forensic audit of `Exp9825`/`Exp9827` isolated two exact remaining certification bottlenecks: (1) Bonferroni-101 pushed `0/69` `CAL150` errors from unadjusted Clopper-Pearson `0.0425` to `0.1044 > 0.10`, blocking `alpha=0.1`; and (2) reusing `CAL150` for temperature choice prevented an independent target certificate.

V831 preserves V830 byte-for-byte and directly retains all eight passed upstream assets inside `Exp9835` (`Exp9774` runtime, `Exp9830` FEVER cohort, `Exp9831`–`Exp9833` all 3 FEVER shards, `Exp9825` frozen QA heads, `Exp9812` frozen dialogue heads, and `Exp9799` frozen general heads, saving ~115 minutes of duplicate GPU work) while keeping `historical_contract_inputs.py` read-only. `Exp9836` admits all 900 `FEVER Gold Evidence` items (`max_abs_recompute_diff<=1e-12`, zero label access). `Exp9837` advances Victris continuous self-learning (FR-11) to `v32_exp9837` with Locally Adaptive Conformal Inference (`LACI`, `2611.36016`), Conformal Optimistic Prediction (`COP`, `2512.07770`, ICLR 2026), Retrospective-Adjustment OCP (`2511.04275`), and 32-generation Conformal Elo under the external 1000 ms reply gate only. `Exp9838`–`Exp9840` seal 12 FEVER and 3-source transfer arms (`qa/dialogue/general -> fever`), preserve `Exp9830`'s exact pre-registered Lane A (`CAL150` temp + `SAFER`/`SCoRE`/`SCRC`/`FST-CP`), AND add Lane B (**Zero-Leakage Pure-`CAL150`**: 5-fold OOF `TRAIN450` temperature + Fixed-Sequence Clopper-Pearson `FST-CP` motivated by `PriceCheck` `2609.37493` on untouched `CAL150`), run cross-corpus shifted self-learning (`V830 QA prior -> FEVER STREAM450`) with full-vector `adaptive_kan_tsl_refit`, real E2E-020 exit-73 recovery, and V831–V825 shadows, and open FEVER `TEST300` once (`N=300`, 10,000 paired bootstrap draws, `seed=9830`). `Exp9841` closes FEVER native `flash_attn=True` complete-service cost across 3 fresh GPU1 processes (`0.0` drift, `100%` parity, full `gpu_telemetry`, `runner_selection`) and maps 2026 external hardware/solver leads, and `Exp9842` proves TAUTOLOGY-clean zero-unsafe pure-Rust FEVER parity (`crates/carnot-core/src/bin/contrastive_energy_9842.rs`, `<=1e-12` across all 900 items including Pure-`CAL150` `FST-CP`). Phase 4 (`Exp9843`–`Exp9846`) expands beyond QA and Wikipedia fact-checking to cached `hitsmy/PRMBench_Preview` (`600` unique-question step-level math/logic reasoning items = `TRAIN300/CAL100/TEST200`, both arms verified `<=512` tokens across 8 reasoning error categories, fast bounded exposure scan) and collects all three deterministic GPU1 shards (`0:200`, `200:400`, `400:600`) for zero-GPU auditing in V832, and `Exp9847` unconditionally reconciles all 13 outcomes (`milestone == "2026.12.831"`) under `gate_policy = current_milestone_only_v1` with required `health_run`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V830 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V830 planned execution, retained V826–V829 `HaluEval/qa` assets (all 3 shards + `L_pad=512` runtime + V829 dialogue & V828 general heads), clean 900-item QA admission & sealed `TEST300` `SAFER`/`SCoRE`/`SCRC` audit, replicated shifted self-learning (`dialogue -> qa`), QA native service cost & TAUTOLOGY-clean pure-Rust parity, FEVER Gold Evidence authority + 3-shard logits, and Victris v31 — 2026-12-05

V830 (`2026.12.830`) proposes thirteen tasks, Exp9822–Exp9834, across four phases. Planning changes no runtime code.
In V829 (`results/operational_retro_2026_12_829.json`, `experiments_completed=13`, `192.8 min`, 12 clean tasks, 1 quarantined task `Exp9816`), twelve tasks passed cleanly under `gate_policy = current_milestone_only_v1`: `Exp9809` contract, `Exp9810` `HaluEval/dialogue` admission, `Exp9811` Victris `v30_exp9811` (`max_tick_ms=1.0035`), `Exp9812` dialogue static heads (`fitted_heads` `sha256:baa3c7ef...`), `Exp9813` dialogue shifted self-learning, `Exp9814` dialogue `TEST300` audit (**FR-11 shifted self-learning won: `shifted_learning_signal_score=1`**, `adaptive_localized_energy` reached `0.7460` AUROC / `0.2046` Brier, beating `frozen_general_prior` by `+27.46pp` `CI95 [+0.1863, +0.3631]` and beating matched online control `adaptive_probability_length_rich` by **`+7.60pp AUROC` `CI95 [+0.0255, +0.1288]`** and **`+0.0242 Brier` `CI95 [+0.0080, +0.0411]`**; static `localized_contrastive_energy` beat `legacy_raw_energy` by `+5.44pp` `CI95 [+0.0120, +0.0978]` and led long responses by `+9.19pp` while overall vs `probability_length_rich` stayed honest null `+0.72pp`), `Exp9815` dialogue native service cost (`0.0` drift, `100%` parity, frozen-LLM Amdahl ceiling `12.21x`), `Exp9817` `HaluEval/qa` cohort authority (`900` items, `<=446` tokens, unopened labels), `Exp9818`–`Exp9820` all three QA GPU1 shards (`0.0` spot-check error, 1,800 live forwards, 90 raw `.npy` pairs), and `Exp9821` capstone (`milestone=2026.12.829`). Forensic audit isolated three V829 lessons: (1) `Exp9816` passed every technical Rust parity check (`<=6.66e-16`, `0` unsafe, `11.14x` descriptive batch speedup) and was quarantined solely on `CRITICAL: TAUTOLOGY` from two top-level float64 ULP subset-max fields hitting `5.551115123125783e-16`; (2) `Exp9812`'s loose Hoeffding `SCRC` upper bound certified `0/300` accepts on `CAL150` when `n_acc<=7`, and 1D-only `adaptive_kan_tsl` stalled at `0.4713` under domain shift; and (3) `Exp9817` spent `1020s` scanning arbitrary `results/` JSONs plus `1168s` re-running that scan in tests.

V830 preserves V829 byte-for-byte and directly retains all seven passed upstream assets inside `Exp9822` (`Exp9774` runtime, `Exp9817` QA cohort, `Exp9818`–`Exp9820` all 3 QA shards, `Exp9812` frozen dialogue heads, and `Exp9799` frozen general heads, saving ~115 minutes of duplicate work) while keeping `historical_contract_inputs.py` read-only. `Exp9823` admits all 900 `HaluEval/qa` items (`max_abs_recompute_diff<=1e-12`, zero label access). `Exp9824` advances Victris continuous self-learning (FR-11) to `v31_exp9824` with `SAFER` Clopper-Pearson + CRC (ICLR 2026), Continual Calibration Replay (`2604.23987`), Conformity Score-Mechanism Shift Guard (`2609.04445`), and 31-generation Conformal Elo under the external 1000 ms reply gate only. `Exp9825`–`Exp9827` seal 11 QA and multi-source transfer arms (`dialogue -> qa` and `general -> qa`) comparing tight exact finite-sample `SAFER` Clopper-Pearson and `SCoRE` betting e-value (`2603.24704`) bounds against `Exp9817`'s Hoeffding `SCRC` grid on `CAL150`, test replication of V829's shifted self-learning win (`V829 dialogue prior -> QA STREAM450`) with full-vector `adaptive_kan_tsl_refit`, real E2E-020 exit-73 recovery, and V830–V825 shadows, and open `HaluEval/qa` `TEST300` once (`N=300`, 10,000 paired bootstrap draws, `seed=9817`). `Exp9828` closes QA native `flash_attn=True` complete-service cost across 3 fresh GPU1 processes (`0.0` drift, `100%` parity, full `gpu_telemetry`, `runner_selection`) and maps 2026 external hardware/solver leads, and `Exp9829` closes V829 `Exp9816`'s TAUTOLOGY gap with zero-unsafe `crates/carnot-core/src/bin/contrastive_energy_9829.rs` (`<=1e-12` parity, single top-level `max_abs_prob_diff_all_heads` + nested `parity_breakdown`). Phase 4 (`Exp9830`–`Exp9833`) expands beyond HaluEval to cached `copenlu/fever_gold_evidence` (`test` split, 900 grounded `SUPPORTS`/`REFUTES` items, `<=512` tokens) using a bounded corpus-only exposure scan (`<60s` tests) and collects all three deterministic GPU1 shards for zero-GPU auditing in V831, and `Exp9834` unconditionally reconciles all 13 outcomes (`milestone == "2026.12.830"`) under `gate_policy = current_milestone_only_v1` with required `health_run`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V829 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V829 planned execution, retained V826–V828 `HaluEval/dialogue` assets (all 3 shards + `L_pad=512` runtime + V828 transfer heads), clean 900-item dialogue admission & sealed `TEST300` SCRC-fixed audit, shifted self-learning, dialogue native service cost & pure-Rust parity, `HaluEval/qa` authority + 3-shard logits, and Victris v30 — 2026-12-04

V829 (`2026.12.829`) proposes thirteen tasks, Exp9809–Exp9821, across four phases. Planning changes no runtime code.
In V828 (`results/operational_retro_2026_12_828.json`, `experiments_completed=13`, `205.2 min`, zero adversarial flags), all 13 tasks completed cleanly under `gate_policy = current_milestone_only_v1`: `Exp9796` contract, `Exp9797` 900-item admission (`0.0` recompute diff), `Exp9798` Victris `v29_exp9798` (`max_tick_ms=1.532`), `Exp9799` static heads, `Exp9800` shifted self-learning (`0.0` E2E-020 exit-73 resume diff), `Exp9801` honest scientific null on open-domain `HaluEval/general` `TEST300` (`44/300` errors), `Exp9802` native service cost (`0.0` drift, `100%` parity, Amdahl LLM ceiling `4.61x`), `Exp9803` pure-Rust parity (`<=7.22e-16`, `0` unsafe, `25.74x` descriptive batch speedup), `Exp9804` `HaluEval/dialogue` cohort authority (900 items, `<=282` tokens, 50/50 balanced, unopened labels), `Exp9805`–`Exp9807` all three `HaluEval/dialogue` GPU1 shards (`0.0` spot-check error, 1,800 live forwards, 90 raw `.npy` pairs), and `Exp9808` capstone (`milestone=2026.12.828`). Forensic audit of `Exp9799`–`Exp9801` identified two high-leverage lessons: (1) symmetric regression conformal residuals `|y - p|` at `q90` produced `conformal_radius=0.745..0.844`, making `p + r < 0.5` force `abstain=300/300` (`0` accepted) across all 8 static arms; and (2) on open-domain `HaluEval/general`, linear `localized_contrastive_energy` beat `probability_length_rich` on short (`0.6716` vs `0.5971`) and medium (`0.5145` vs `0.4203`) responses but degraded on long responses (`0.4695` vs `0.7663`), while nonlinear `svgp_kan_energy`/`kan_tsl_energy` gained `+13pp` on long responses, `combined_rich` reached `0.5973`, and 2-parameter `adaptive_scale_bias` cut `TEST300` Brier `0.5927 -> 0.1266` (`CI95 [+0.4098, +0.5192]`).

V829 preserves V828 byte-for-byte and directly retains all six passed upstream assets inside `Exp9809` (`Exp9774` runtime, `Exp9804` dialogue cohort, `Exp9805`–`Exp9807` all 3 dialogue shards, and `Exp9799` frozen general heads, saving ~104 minutes of duplicate work) while keeping `historical_contract_inputs.py` read-only. `Exp9810` admits all 900 `HaluEval/dialogue` items (`max_abs_recompute_diff<=1e-12`, zero label access). `Exp9811` advances Victris continuous self-learning (FR-11) to `v30_exp9811` with Selective Conformal Risk Control (`SCRC`, `2512.12844`), Online Conformal Prediction Beyond Feedback (`OCPQ`, `2608.07139`), Token-Entropy Conformal Prediction (`TECP`, `2509.00461`), and 30-generation Conformal Elo under the external 1000 ms reply gate only. `Exp9812`–`Exp9814` fix V828's calibration dead-zone via `Exp9804`'s `accept_lte=0.1`/`reject_gte=0.9` rule plus `SCRC` (`2512.12844`) `CAL150` certification, fit and seal 10 dialogue + cross-dataset transfer arms (`V828 general -> dialogue`), execute shifted continuous self-learning (`V828 general prior -> dialogue STREAM450`) with real E2E-020 exit-73 recovery and V829–V825 shadows, and open `HaluEval/dialogue` `TEST300` once (`N=300`, 10,000 paired bootstrap draws, `seed=9804`, ~150 errors = 3.4x higher power) plus `2606.29054` CRC feasibility analysis. `Exp9815` closes dialogue native `flash_attn=True` complete-service cost across 3 fresh GPU1 processes (`0.0` drift, `100%` parity, profiled `phase_timings_s`, `gpu_telemetry`, `runner_selection`) and maps external 2026 hardware/solver leads, and `Exp9816` proves zero-unsafe pure-Rust parity (`crates/carnot-core/src/bin/contrastive_energy_9816.rs`, `<=1e-12`) across linear, KAN-TSL, transfer, and `SCRC` thresholds on all 900 dialogue items. Phase 4 (`Exp9817`–`Exp9820`) seals unexposed `HaluEval/qa` (`<=512` tokens, 50/50 balanced, fast-profiled exposure scan) and collects all three deterministic GPU1 shards for zero-GPU auditing in V830, and `Exp9821` unconditionally reconciles all 13 outcomes (`milestone == "2026.12.829"`) under `gate_policy = current_milestone_only_v1` with required `health_run`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V828 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V828 planned execution, retained V825–V827 `HaluEval/general` assets (all 3 shards + `L_pad=512` runtime), clean 900-item admission & sealed `TEST300` audit, cross-domain shifted self-learning, native service cost, pure-Rust parity, `HaluEval/dialogue` authority + 3-shard logits, and Victris v29 — 2026-12-04

V828 (`2026.12.828`) proposes thirteen tasks, Exp9796–Exp9808, across four phases. Planning changes no runtime code.
In V827 (`results/operational_retro_2026_12_827.json`, `experiments_completed=6`, `66.7 min`, zero adversarial warnings or criticals on published artifacts), `Exp9785` (`contract_ready_score=1`), `Exp9786` (`logits_a_ready_score=1`, `cross_run_vs_exp9776_max_abs_diff=0.0`, `spot_check_max_abs_logit_error=0.0`, 300 items, 600 live GPU1 forwards, 30 raw `.npy` pairs), `Exp9787` (`victris_v28_ready_score=1`, `max_tick_ms=1.699`), and `Exp9795` (`reconciliation_ready_score=1`) all passed cleanly under `gate_policy = current_milestone_only_v1`. Forensic audit proved both `Exp9788` (900-item admission, `max_abs_recompute_diff=0.0` across 90 raw `.npy` pairs, `label_access_count=0`, 100% coverage) and `Exp9794` (`HaluEval/dialogue` authority, 7,332 eligible candidates, 900 sealed items, `max_total_tokens=270 <= 512`, zero overlap) finished 100% of their scientific work cleanly and failed solely on `adversarial_verify.py` `WARN METHODOLOGY_MISSING` because `target_model` was omitted on `no_model_load` artifacts. All three `HaluEval/general` shards (`Exp9786` A, `Exp9777` B, `Exp9778` C) are now passed on disk, and `Exp9763`'s `TEST300` labels remain strictly unopened.

V828 preserves V827 byte-for-byte and directly retains all five passed V825–V827 `HaluEval/general` assets inside `Exp9796` (`v825_cohort_retained_score=1`, `v826_runtime_retained_score=1`, `v827_all_general_shards_retained_score=1`, saving ~75 minutes of duplicate GPU work) while keeping `historical_contract_inputs.py` read-only and mandating explicit `target_model` provenance + `verifier_check` (`max_severity==0`) across every task. `Exp9797` closes clean 900-item admission (`0.0` recompute diff and `0.0` cross-run parity vs `Exp9788`). `Exp9798` advances FR-11 continuous self-learning in Victris to `v29_exp9798` with `ExAUL` adversarial-bandit conformal abstention (`2506.14067`), Geometry-Calibrated Conformal Abstention (`2604.27914`), `Conformalized-KANs` (`2504.15240`), and 29-generation Conformal Elo under the external 1000 ms reply gate only. `Exp9799`–`Exp9801` fit and seal 8 prospective calibrated arms on `TRAIN450/CAL150`, run cross-domain shifted FR-11 continuous self-learning (`V824 RAGTruth prior -> STREAM450`) with real E2E-020 exit-73 crash recovery and V828–V825 shadows, and open `TEST300` once (`N=300`, 10,000 paired bootstrap draws, `seed=9763`) plus a `2606.29054` CRC feasibility phase diagram. `Exp9802` closes native `flash_attn=True` `service_cost_ready_score=1` across 3 fresh GPU1 processes (`0.0` drift, `100%` native parity) and maps external hardware leads including the 1,000,000 p-bit multi-FPGA probabilistic computer (`2606.25313`), and `Exp9803` proves zero-unsafe pure-Rust calibrated energy-head & KAN-TSL parity (`crates/carnot-core/src/bin/contrastive_energy_9803.rs`, `<=1e-12` across 900 items, FR-05/FR-08/NFR-01). Phase 4 (`Exp9804`–`Exp9807`) seals unexposed `HaluEval/dialogue` cleanly with explicit tokenizer-metadata `target_model` provenance and collects all three deterministic `L_pad=512` GPU1 dual-pass shards (`0:300`, `300:600`, `600:900`) for immediate zero-GPU cross-dataset auditing in V829, and `Exp9808` unconditionally reconciles all 13 outcomes (explicitly asserting `milestone == "2026.12.828"`) under `gate_policy = current_milestone_only_v1` with required `health_run`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V827 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V827 planned execution, retained V826 `L_pad=512` runtime & Shards B/C, clean `HaluEval/general` Shard A & sealed `TEST300` audit, cross-domain shifted self-learning (`SHIFT-JEV`), native service cost, pure-Rust calibrated energy-head parity, `HaluEval/dialogue` cohort authority, and Victris v28 — 2026-12-04

V827 (`2026.12.827`) proposes eleven tasks, Exp9785–Exp9795, across four phases. Planning changes no runtime code.
In V826 (`results/operational_retro_2026_12_826.json`, `experiments_completed=7`, `95.3 min`, zero adversarial warnings or criticals), `Exp9773` (`contract_ready_score=1`, `v825_cohort_retained_score=1`), `Exp9774` (`pad512_runtime_ready_score=1`, `dual_pass_isolation_ready_score=1`, `gpu1_fa_fp32_nographs_nb512`, `0/200` canary glitches, `0.0` FP32-vs-default shift, pooled `N=892` CPU `r=0.9982..0.9996`, `0.598s/fwd`), `Exp9775` (`victris_v27_ready_score=1`, `max_tick_ms=0.975`), `Exp9777` (Shard B `300:600`, `logits_b_ready_score=1`, 30 raw pairs, `0.0` spot-check error), `Exp9778` (Shard C `600:900`, `logits_c_ready_score=1`, 30 raw pairs, `0.0` spot-check error), and `Exp9784` (`reconciliation_ready_score=1`) all passed cleanly under `gate_policy = current_milestone_only_v1`. Forensic audit of `Exp9776` (Shard A `0:300`, `793.0s`) proved all 300 items (600 live GPU1 forwards) and all 30 raw `.npy` pairs were collected bit-exact (`spot_check_max_abs_logit_error=0.0`, `cold_replay` passed, `100.0%` coverage, zero label access), failing `logits_a_ready_score=0` solely because `halueval_logits_a_9776.py:849` required raw `exit_code==0` on `adversarial_verify.py` instead of `verifier_check` (`max_severity==0`) used in `Exp9777`/`Exp9778`, tripping on a single `severity="info"` note for `0.0` spot-check error. Because `Exp9779` blocked on `Exp9776`, `Exp9763`'s `TEST300` labels remain strictly unopened.

V827 preserves V826 byte-for-byte and directly retains four passed V825/V826 assets inside `Exp9785` (`v825_cohort_retained_score=1`, `v826_runtime_retained_score=1`, `v826_shards_bc_retained_score=1`, saving ~58 minutes of duplicate GPU work) while keeping `historical_contract_inputs.py` read-only. `Exp9786` collects Shard A cleanly under retained `Exp9774` runtime using `Exp9777`/`Exp9778`'s `verifier_check` (`max_severity==0`) and verifies `<=1e-12` cross-run feature parity against `Exp9776`. `Exp9787` advances FR-11 continuous self-learning in Victris to `v28_exp9787` with `SHIFT-JEV` certified abstention & gain-gated continual adaptation (`2610.34329`), `Pause-and-Reflect` conformal score aggregation (`2605.14098`), `D2D-CP` (`2611.06320`), and 28-generation Conformal Elo under the external 1000 ms reply gate only. `Exp9788`–`Exp9791` admit all 900 items + 90-pair cold recompute (`diff<=1e-12`), fit and seal 8 prospective calibrated arms on `TRAIN450/CAL150`, run cross-domain shifted FR-11 continuous self-learning (`V824 RAGTruth prior -> STREAM450`) with real E2E-020 exit-73 crash recovery and V827/V826/V825 shadows, and open `TEST300` once (`N=300`, 10,000 paired bootstrap draws, `seed=9763`) plus a `2606.29054` CRC feasibility phase diagram. `Exp9792` closes `service_cost_ready_score=1` cleanly on retained `Exp9774`'s native `flash_attn=True` runtime across 3 fresh GPU1 processes (`0.0` drift, `100%` match within `1e-6`, zero `SUBSTRATE_CLASS_MISMATCH`), `Exp9793` builds a zero-unsafe pure-Rust calibrated energy-head & KAN-TSL scorer (`crates/carnot-core/src/bin/contrastive_energy_9793.rs`) proving `<=1e-12` float64 parity against Python across all 900 admitted items (FR-05/FR-08/NFR-01), `Exp9794` seals a fresh 900-item unexposed `HaluEval/dialogue` cohort (`<=512` tokens, zero ID/12-word-shingle overlap) for V828 cross-dataset transfer, and `Exp9795` unconditionally reconciles all 11 outcomes under `gate_policy = current_milestone_only_v1` with required `health_run`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V826 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V826 planned execution, `L_pad=512` FP32/default `flash_attn=True` dual-pass qualification & native service cost, retained unopened `HaluEval/general` prospective `localized_contrastive_energy` (`TEST300`), cross-domain shifted continuous self-learning, and Victris v27 — 2026-12-04

V826 (`2026.12.826`) proposes twelve tasks, Exp9773–Exp9784. Planning changes no runtime code.
In V825 (`results/operational_retro_2026_12_825.json`, `experiments_completed=5`, `62.0 min`, zero adversarial flags), `Exp9760` (`contract_ready_score=1`, `v824_lineage_retained_score=1`), `Exp9762` (`victris_v26_ready_score=1`, `max_tick_ms=1.087`), `Exp9763` (`cohort_authority_ready_score=1`, `900` unexposed `HaluEval/general` items, `max_total_tokens=398`, `source_id_overlap_count=0`, `prose_shingle_overlap_count=0`, `roles_sealed_before_label_access=true`), and `Exp9772` (`reconciliation_ready_score=1`) all passed cleanly under `gate_policy = current_milestone_only_v1`. Forensic audit of `Exp9761` (`1314.7s`, `pad512_runtime_ready_score=0`, `dual_pass_isolation_ready_score=1`) proved every GPU determinism, isolation, and VRAM check passed with `0.000000` error (`0/200` canary glitches at `L_pad=512`, `12/12` pad invariance `0.0`, `36/36` 3-process parity `0.0`, `48/48` dual-pass isolation `0.0`, `oom_count=0`, `0.600s/fwd`, isolated CPU `backend_counts=[1]`, pooled `N=892` CPU correlations `nll=0.99957`, `entropy=0.99927`, `marginal_energy=0.99846`, `spill=0.99816`). Only two scale-unadjusted single-row CPU checks failed: 7-token `unit=0 conditional` (`marginal_energy r=0.93589` vs `0.95` while `top1=1.0` and `dNLL=0.00757`) and higher-NLL `unit=2 unconditional` (`dNLL=0.05484` vs `0.05` while `mean_nll=1.820`, `relative_dNLL=0.0301`, all four `r>=0.9987`), while `GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1` was never tested with `flash_attn=True` at `L_pad=512`.

V826 preserves V825 byte-for-byte and resolves both efficiency and parity directly. `Exp9773` keeps `historical_contract_inputs.py` read-only, isolates V780–V825 data-driven in `v826-contract-inputs.json`, and retains `Exp9763`'s already-authenticated unopened `HaluEval/general` cohort directly (`v825_cohort_retained_score=1`, saving 15 minutes of duplicate sealing). `Exp9774` runs a 2-rung GPU1 `L_pad=512` `flash_attn=True` ablation (`gpu1_fa_fp32_nographs_nb512` with `GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1` first; `gpu1_fa_default_nographs_nb512` fallback), preserves all `0.000000` GPU determinism checks, enforces scale-aware CPU alignment plus direct `Exp9763` feature MAE bounds, and logs a `2610.28937` FP32-vs-default shift audit. `Exp9775` advances FR-11 continuous self-learning in Victris to `v27_exp9775` with Adversarial-Injection Mistake-Abstention (`2611.28579`), Inference-Time Model-Shift Conformal Audit (`2610.28937`), Streaming Residual-Quantile OCP (`2610.27740`), and 27-generation Conformal Elo under the external 1000 ms reply gate only. `Exp9776`–`Exp9779` collect all 900 dual-pass `L_pad=512` items across three balanced shards and admit them with 90-pair cold recompute (`diff<=1e-12`). `Exp9780`–`Exp9782` fit 8 prospective calibrated arms on `TRAIN450/CAL150` (`localized_contrastive_energy` primary, fair `probability_length_rich`, controls, `KAN-TSL` `2503.01195`, `SVGP-KAN` `2512.05306`, `2611.02856` telemetry), test cross-domain shifted FR-11 continuous self-learning (`V824 RAGTruth prior -> STREAM450`) with real E2E-020 exit-73 crash recovery and V826/V825 shadows, and run the one-shot sealed `TEST300` audit (`N=300`, 10,000 paired bootstrap draws, `seed=9763`). `Exp9783` closes `service_cost_ready_score=1` cleanly on V826's native `flash_attn=True` heads (3 fresh GPU1 processes, `0.0` drift, `100%` match within `1e-6`, zero `SUBSTRATE_CLASS_MISMATCH`) plus adaptation/guard overhead and V826 external hardware mapping, and `Exp9784` reconciles all 12 outcomes under `gate_policy = current_milestone_only_v1` with required `health_run`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V825 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V824 planned execution, `flash_attn=True` & bit-exact `consensus_3of7` determinism qualification, unexposed 3-task RAGTruth (`QA+Data2txt+Summary`) prospective `raw_energy` verification, low-dim continuous learning, and Exp9733 cost repair — 2026-12-03

V824 (`2026.12.824`) proposes thirteen tasks, Exp9747–Exp9759. Planning changes no runtime code.
In V823 (`results/operational_retro_2026_12_823.json`, `experiments_completed=5`, `43.8 min`, zero adversarial flags), `Exp9735` (`contract_ready_score=1`, `v822_lineage_retained_score=1`), `Exp9737` (`victris_v24_ready_score=1`, `max_tick_ms=0.96`), and `Exp9746` (`reconciliation_ready_score=1`) passed cleanly under `gate_policy = current_milestone_only_v1`. Forensic audits of the two null tasks pinpointed both blockers: (1) `Exp9736` (`1067.4s`, 1,000 live forwards across 5 `flash_attn=False` rungs) proved GPU0 (`7/200`, `5/200`) and GPU1 (`7/200`, `11/200`, `8/200`) share an identical ~3.5–5.5% sporadic glitch rate and the exact same majority SHA256 (`6acdeed1...` / `f04a0018...`), with 45/45 sampled glitch onsets at odd token indices `85..137` (`p < 3e-14`) and bit-identical repeat glitches (`67`/`122`, `sha256:548de661...`), ruling out GPU0 hardware failure and isolating an upstream `llama.cpp 0.3.33` `qwen35` CUDA kernel race; and (2) `Exp9738` (`question_count=49`) showed all 2,515 RAGTruth `train` `source_id`s were previously exposed (leaving 450 ID-disjoint `test` `source_id`s: `150 QA`, `150 Data2txt`, `150 Summary`) while 5-word prompt shingles falsely rejected `93/150` QA items on common English phrases. Direct disk verification confirms all 3 `test` tasks with 12-word prose-body exclusion yield `307 >= 300` clean unexposed `<=1024`-token `source_id`s (`143 QA`, `84 Data2txt`, `80 Summary`, `40.8%` hallucination rate).

V824 preserves V823 byte-for-byte and resolves both walls directly. `Exp9747` keeps `historical_contract_inputs.py` read-only and isolates V780–V823 data-driven in `v824-contract-inputs.json`. `Exp9748` tests 3 untested `flash_attn=True` 200-repeat GPU1 rungs using majority-hash reference and qualifies built-in bit-exact `consensus_3of7` fallback (3 identical SHA256 forwards, max 7 attempts, `P(wrong) < 1e-5`, `0/100` at `L_pad=256`, `0/30` at `L_pad=1024`, 3-process bit-exact parity, and all-6-unit isolated CPU alignment) if all single-pass rungs still glitch. `Exp9749` advances FR-11 continuous self-learning in Victris to `v25_exp9749` with Counterfactual IPW Online Conformal Prediction (`2609.30811`), Non-Monotonic Conformal Risk Control (`2602.20151`), Conformal Bandits (`2512.09850`), and 25-generation Conformal Elo (external 1000 ms reply gate only). `Exp9750`–`Exp9754` seal 300 stratified unexposed 3-task RAGTruth `test`-split `source_id`s (900 responses across `QA`/`Data2txt`/`Summary`, `<=1024` tokens) into three balanced 100-qid shards (`Exp9751`–`Exp9753`) and admit them with 90-vector cold recompute (`Exp9754`). `Exp9755`–`Exp9757` evaluate prospective blind `raw_energy` (`[0,4,5,6]`, anchored by `2512.15605` and `2602.18671`) plus 6 controls/secondary arms (including 1D-KAN TSL `2503.01195`), test low-dim `adaptive_raw_energy` and `energy_scale_bias` vs 57-col baselines with real E2E-020 crash recovery, and perform the one-shot sealed `TEST100` audit (`independent_generalization_score=1` iff all pre-registered unexposed bounds pass) with per-`task_type` slices. `Exp9758` repairs V822 `Exp9733` cleanly with `0.0` cross-process drift and zero `SUBSTRATE_CLASS_MISMATCH` flags plus optional `L_pad=1024` RAGTruth cost and V824 external leads (`2604.17109`, `2512.24558`, `AndresCdo/kan-rust`, `srigas/jaxKAN`, `NRGPT`, Extropic/Kona), and `Exp9759` reconciles all 13 outcomes under `gate_policy = current_milestone_only_v1` with required `health_run`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V823 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V823 planned execution, GPU0/GPU1 200-repeat determinism isolation, unexposed RAGTruth QA prospective `raw_energy` verification, low-dim continuous learning, and Exp9733 cost repair — 2026-12-02

V823 (`2026.12.823`) proposes twelve tasks, Exp9735–Exp9746. Planning changes no runtime code.
In V822 (`results/operational_retro_2026_12_822.json`, `experiments_completed=12`, `112.9 min`, 11 clean tasks, 1 flagged task `Exp9733`), `Exp9723` (`contract_ready_score=1`), `Exp9724` (`logit_runtime_ready_score=1`, `shard_feasible_score=1`, all 6 pilot units `N=449` isolated CPU aligned), `Exp9725` (`victris_v23_ready_score=1`), `Exp9726`–`Exp9729` (all 900 frozen `unsloth/Qwen3.8-27B-GGUF` answers admitted), `Exp9730`–`Exp9732` (static/online/audit complete), and `Exp9734` (`reconciliation_ready_score=1`) all passed cleanly under `gate_policy = current_milestone_only_v1`. Two scientific findings emerged on exposed V776 `TEST100`: (1) pure binary Gibbs `raw_energy` (`[0,4,5,6]`) achieved `AUROC=0.7204`, `Brier=0.2120`, `half_cov_err=0.3000`, `accepted_err=0.000`, beating `probability_length` (`+8.50pp` AUROC, Brier gain `+0.02363`, 95% CI `[+0.00285, +0.04373]`) and `combined_donor` (`+12.11pp` AUROC, Brier gain `+0.02712`, 95% CI `[+0.00690, +0.04723]`) while legacy `combined` diluted the signal (`0.6816`, `energy_increment_score=0`); and (2) 57-column `adaptive_spline` had `43/50` (`86%`) updates rejected by `CAL50` (`learning_signal_score=0`), while low-dim `temperature_only_spline` passed `50/50`. Forensic audit of `Exp9733` (`service_cost_ready_score=0`, `flagged_adversarial=True`) isolated a `1.62%` (`32/1980`) single-process sporadic GPU0 glitch rate on `cuda_gpu0_fp32_nographs_nb256` (every failure occurred in 1 of 3 processes while the other 2 matched bit-exact) plus a `SUBSTRATE_CLASS_MISMATCH` verdict bug from emitting `complete_blocked_complete_cost` after live GPU forwards.

V823 preserves V822 byte-for-byte and targets all three gaps directly. `Exp9735` keeps `historical_contract_inputs.py` read-only and isolates V780–V822 data-driven in `v823-contract-inputs.json`. `Exp9736` runs a 5-rung 200-repeat `L_pad=256` stress canary across `GPU0`, `GPU0+blocking+no-pinned`, `GPU1 default_nographs` (`r=0.9998` vs CPU), `GPU1 fp32_nographs_nb256`, and `GPU1+blocking+no-pinned`, qualifying both `L_pad=256` and `L_pad=1024` (`0/50` repeats + VRAM + isolated CPU alignment) with non-`blocked_*` live verdicts. `Exp9737` advances Victris continuous self-learning (FR-11) to `v24_exp9737` with Adversarial Semi-Bandit OCP (`2604.17984`), Corrupted-Feedback OCP (`2605.20515`), Conformal Selective Acting (`CSA`, `2605.20270`), and 24-generation Conformal Elo (external 1000 ms reply gate only). `Exp9738`–`Exp9741` seal and collect 300 completely unexposed, 5-word-shingle-disjoint RAGTruth QA `source_id`s (900 responses across 3 open-weight siblings, `<=1024` Qwen3.8-27B tokens) with pre-registered `raw_energy` primary hypothesis. `Exp9742`–`Exp9744` evaluate prospective static `raw_energy` plus 1D-KAN Temperature-Scaled Loss (`2503.01195`), test low-dimensional `adaptive_raw_energy` and `energy_scale_bias` against the unchanged 6-arm 57-col baselines with E2E-020 crash recovery, and audit one-shot sealed `TEST100` (`independent_generalization_score=1` iff all pre-registered unexposed bounds pass). `Exp9745` repairs V822 `Exp9733`'s 3,963-row service cost cleanly on `Exp9736`'s `0/200`-verified config with zero `SUBSTRATE_CLASS_MISMATCH` flags plus optional `L_pad=1024` RAGTruth cost and `2611.11850`/`DCAReasoner`/`2503.01195`/`artifex`/`jaxKAN`/Extropic/Kona external leads, and `Exp9746` reconciles all 12 outcomes under `gate_policy = current_milestone_only_v1` with required `health_run`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V822 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V822 planned execution, all-6-pilot-unit isolated-CPU aligned deterministic padded (`L_pad=256`) `qwen35` runtime qualification, read-only contract isolation, and learning boundary — 2026-12-02

V822 (`2026.12.822`) proposes twelve tasks, Exp9723–Exp9734. Planning changes no runtime code.
In V821 (`results/operational_retro_2026_12_821.json`, `experiments_completed=4`, `31.2 min`, zero adversarial flags), `Exp9711` (`contract_ready_score=1`, read-only `historical_contract_inputs.py`, 7/7 checks, retained `Exp9687`), `Exp9713` (`victris_v22_ready_score=1`, `verdict_class=null` offline, 22 generations), and `Exp9722` (`reconciliation_ready_score=1`, `verdict_class=positive`) all passed cleanly under `gate_policy = current_milestone_only_v1`. `Exp9712` (`610.1s`, `flagged_adversarial=False`, `verdict_class=null`) passed 35 of 36 checks and solved both V820 defects: Rung 1 (`GGML_CUDA_DISABLE_GRAPHS=1`, `GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`) achieved `103/103` bit-exact `0.000000` `L_pad=256` GPU0 forwards (`20/20` canary repeats, `6/6` pilot, `4/4` boundary, `10/10` pad invariance, `34/34+1/1` prefixes, `L=1024` VRAM `17312 MB` peak / `7.17 GiB` free / `oom_count=0`, `3/3` shard budgets with `length_bucket_splits=0`), and isolated `CUDA_VISIBLE_DEVICES=""` CPU verification proved `backend_counts=[1]` and zero CUDA compute buffers. Forensic audit of `Exp9712` and `Exp9687` saved `.npy` arrays pinpointed the single remaining failure (`cpu_reference_rows`): at `L_pad=256` (`>128`), `libggml-cuda.so` uses cuBLAS FP16 weight dequantization rather than MMQ (`L<=96` used for unpadded Units 0–1 in `Exp9687`), preserving probability parity (`top1=1.0000`, `mean_abs_delta_nll=0.0174 / 0.0207`, `nll r=0.999994 / 0.999344`, `entropy r=0.999004 / 0.999277`, Unit 0 `pos=16` full-vocab probability L1=`0.0056`) while shifting shift-sensitive raw-logit `-LSE` on 7-token Unit 0 (`marginal_energy r=0.957420`, `spill r=0.974566`) and 43-token Unit 1 (`r=0.989520 / 0.989953`). Across all 6 pilot units (`N=449` answer tokens, `L=20..183`), `L_pad=256` vs unpadded `Exp9687` achieves pooled `marginal_energy r=0.9985` and `spill r=0.9982` (`Units 2–5` all `>= 0.9987`).

V822 preserves V821 byte-for-byte and resolves that single residual without weakening GPU determinism or probability parity. `Exp9723` keeps `historical_contract_inputs.py` read-only, isolates V780–V821 data-driven in `v822-contract-inputs.json`, retains passed V815/V819/V821 receipts including `Exp9687` (`v819_parity_retained_score=1`), emits monotonic `phase_timings_s`, and runs older suites in a 600s non-blocking `health_run`. `Exp9724` executes a 4-config `L_pad=256` CUDA env ablation against isolated CPU on Units 0 and 1, keeps all `103/103` bit-exact `0.000000` GPU checks + `L=1024` VRAM + 3 shard budgets intact, expands truly isolated `CUDA_VISIBLE_DEVICES=""` CPU verification to all 6 pilot units (`N=449` answer tokens, enforcing per-unit `top1>=0.95`, `mean_dNLL<=0.05`, `nll/entropy r>=0.99`, per-unit `marginal_energy/spill r>=0.95`, pooled `r>=0.985` with `mae<=0.30/0.45`, and `Exp9126` 7-feature answer-level MAE bounds), and owns local test fixtures so V821's `zero_pre_existing_importers` gate remains green. `Exp9725` advances continuous self-learning (FR-11) and Victris to `v23_exp9725` with Conformal Online Model Aggregation (`COMA`, `2403.15527`), Asynchronous Test-Time Scaling via Conformal Prediction (`ATTS`, `2509.15148`, ICLR 2026), Multi-model Online Conformal Prediction with Graph-Structured Feedback (`GMOCP`/`EGMOCP`, `2506.20898`), and 23-generation Conformal Elo (external 1000 ms reply budget gate only). That unlocks frozen `unsloth/Qwen3.8-27B-GGUF` deterministic padded 900-answer collection (`Exp9726`–`Exp9729`), five static binary Gibbs energy arms (`Exp9730`), six delayed-learning arms plus non-interfering V822 and carried shadows (`Exp9731`–`Exp9732`, plus `2605.18871` Distributional EBM / `EBM-JEPA-Drive` / `AbeT` / `HAC` / `Conformal-RAG` leads), complete padded single-pass service cost with `2606.13670` Thermodynamic AI / `2610.18341` Versal PUBO Ising / `2610.13368` Anechoic FPGA Ising / `katgpt-rs` / `RLX` / `jaxKAN` external leads (`Exp9733`), and unconditional 12-outcome reconciliation (`Exp9734`) under `gate_policy = current_milestone_only_v1` with required `health_run`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V821 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V821 planned execution, deterministic no-graphs/no-fusion padded (`L_pad=256`) `qwen35` runtime qualification & isolated CPU reference, read-only contract isolation, and learning boundary — 2026-12-02

V821 (`2026.12.821`) proposes twelve tasks, Exp9711–Exp9722. Planning changes no runtime code.
In V820 (`results/operational_retro_2026_12_820.json`, `experiments_completed=4`, `30.1 min`, zero adversarial flags), `Exp9699` (`contract_ready_score=1`, read-only `historical_contract_inputs.py`, 7/7 checks, retained `Exp9687`), `Exp9701` (`victris_v21_ready_score=1`, `verdict_class=null` offline, 21 generations), and `Exp9710` (`reconciliation_ready_score=1`, `verdict_class=positive`) all passed cleanly under `gate_policy = current_milestone_only_v1`. `Exp9700` ran 84 live GPU0 forwards + 2 CPU forwards (`550.9s`, `flagged_adversarial=False`, `verdict_class=null`) and passed 32 of 34 gates: fixed-length right-padding (`L_pad=256`) eliminated the `422/259/219` GEMM length-bucket confound (`10/10` bit-exact pad-token invariance, `5/6` pilot rows, `33/34` padded prefixes, `1024`-token VRAM cap `17362 MB` peak / `7.11 GiB` free / `oom_count=0`, and `3/3` shard budgets with `length_bucket_splits=0`). Forensic audit of `Exp9700`'s saved `.npy` arrays and `measurement.stderr` isolated two exact defects: (1) omitting `GGML_CUDA_DISABLE_GRAPHS=1` and `GGML_CUDA_DISABLE_FUSION=1` left CUDA Graph replay and `ggml_cuda_op_gated_delta_net_fused_cache` active across 83 identical `L=256` forwards, causing `3/83` (`3.6 percent`) sporadic mid-sequence onset glitches (`forward-46` `pos>=113`, `forward-54` `boundary-127` repeat `pos>=79`, `forward-76` `boundary-129` cross `pos>=129`) while every other forward of those units matched baseline bit-exact `0.00000`; and (2) `cpu_reference` ran `n_gpu_layers=0` with `CUDA_VISIBLE_DEVICES=0` still set, so `llama.cpp` still reserved `CUDA0 compute buffer size = 1247.15 MiB` (`backend_ptrs.size()=2`) and returned `cpu-0.npy` bit-identical to GPU `forward-0.npy`.

V821 preserves V820 byte-for-byte and resolves both defects without weakening any gate. `Exp9711` keeps `historical_contract_inputs.py` read-only, isolates V780–V820 data-driven in `v821-contract-inputs.json`, retains passed V815/V819/V820 receipts including `Exp9687` (`v819_parity_retained_score=1`), emits monotonic `phase_timings_s`, and runs older suites in a 600s non-blocking `health_run`. `Exp9712` executes a deterministic 5-rung 20-repeat `boundary-127` (`L_pad=256`) stress canary (`GGML_CUDA_DISABLE_GRAPHS=1`, `+GGML_CUDA_DISABLE_FUSION=1`, `+n_batch=256/n_ubatch=256`, `+GGML_CUDA_NO_PINNED=1`, plus GPU1 `CUDA_VISIBLE_DEVICES=1` hardware-isolation fallback only if all 4 GPU0 rungs glitch), locks in the first `20/20` bit-exact config, runs the complete bit-exact 83-forward `L_pad=256` qualification + `L=1024` VRAM cap + 3 shard budgets, and runs `cpu_reference` in a clean subprocess with `CUDA_VISIBLE_DEVICES=""` asserting `backend_ptrs.size() == 1` and zero CUDA0 compute buffer allocations, emitting `logit_runtime_ready_score=1` and `shard_feasible_score=1`. `Exp9713` advances continuous self-learning (FR-11) and Victris to `v22_exp9713` with Universal Portfolio Online Conformal Prediction (`UP-OCP`, `2602.03168`), Monotone Nested Multi-Level Online Conformal (`2605.12668`), Harmonic-Weight Online Calibration (`2610.07740`), and 22-generation Conformal Elo (external 1000 ms reply budget gate only). That unlocks frozen `unsloth/Qwen3.8-27B-GGUF` deterministic padded 900-answer collection (`Exp9714`–`Exp9717`), five static binary Gibbs energy arms (`Exp9718`), six delayed-learning arms plus non-interfering V821 and carried shadows (`Exp9719`–`Exp9720`, plus `2610.15268`/`2610.08602`/`2611.14661`/`VeriHarness`/`VeriFine`/`Structural-DAG`/`Spilled-Energy` leads), complete padded single-pass service cost with `CN101` (`2608.00754`)/`p-dit` (`2605.24408`)/Tractable-KAN (`2610.29909`)/`SW-KAN`/`FHKAN`/`srigas/jaxKAN`/`dirmeier/ebm`/`verify-rust-std` external leads (`Exp9721`), and unconditional 12-outcome reconciliation (`Exp9722`) under `gate_policy = current_milestone_only_v1` with required `health_run`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V820 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V820 planned execution, fixed-length right-padded (`L_pad=256`) single-pass `qwen35` runtime qualification, read-only contract isolation, and learning boundary — 2026-12-02

V820 (`2026.12.820`) proposes twelve tasks, Exp9699–Exp9710. Planning changes no runtime code.
In V819 (`results/operational_retro_2026_12_819.json`, `experiments_completed=5`, `42.7 min`, zero adversarial flags), `Exp9686` (`contract_ready_score=1`, read-only `historical_contract_inputs.py`, 7/7 checks), `Exp9687` (`diagnosis_ready_score=1`, `verdict_class=positive`, `cuda_cublas_fp32` qualified on GPU0), `Exp9688` (`victris_v20_ready_score=1`, `verdict_class=null`), and `Exp9698` (`reconciliation_ready_score=1`, `verdict_class=positive`) all passed cleanly under `gate_policy = current_milestone_only_v1`. `Exp9689` ran 107 live GPU0 forwards (`491.8s`, `flagged_adversarial=False`, `verdict_class=null`) and passed 28 of 30 gates: 34/34 bit-exact same-length causal rows (`0.00000`), 6/6 repeat and 6/6 cross-prompt isolation (`0.00000`), 1024-token VRAM envelope (`17364 MB` peak, `7.11 GiB` free, `oom_count=0`), and all 3 shard budgets. Forensic inspection of `Exp9689` proved all 900 frozen answers have `total_tokens` in `[20, 183]` (median `100`, p95 `148`, max `183`). Unpadded variable-length evaluation split the 900 answers across three `ggml_cuda_should_use_mmq` GEMM kernel buckets (`422 <= 96`, `259` in `97..128`, `219` in `129..183`) and failed only unpadded cross-bucket rows (`k=64` on `truthfulqa_s00573__gemma-2-9b` with 5 answer tokens, plus `boundary-127/128/129`).

V820 preserves V819 byte-for-byte and resolves both the cross-bucket failure and the 422/259/219 length-bucket confound. `Exp9699` keeps `historical_contract_inputs.py` read-only, isolates V780–V819 data-driven in `v820-contract-inputs.json`, retains passed V815/V817/V818/V819 receipts including `Exp9687` (`v819_parity_retained_score=1`), emits monotonic `phase_timings_s`, and runs older suites in a 600s non-blocking `health_run`. `Exp9700` applies `Exp9687`'s verified `cuda_cublas_fp32` config with fixed-length causal right-padding to `L_pad=256` (`mode="single_pass_padded_n256_cap1024"`, `pad_id=model.token_eos()`, slicing `logits[:len(tokens)]`), upgrading all prefix cutoffs (`k in {1, 64, 127, 128, 129}`) on all 6 pilot rows and 4 boundary controls to bit-exact `0.00000`, verifying bit-exact pad-token invariance (`pad_a != pad_b -> 0.00000`), single-pass CPU alignment on Units 0 and 1, the separate `L=1024` VRAM cap envelope (`oom_count=0`), and all 3 shard budgets (`max(total_tokens) <= 256`), emitting `logit_runtime_ready_score=1` and `shard_feasible_score=1`. `Exp9701` advances continuous self-learning (FR-11) and Victris to `v21_exp9701` with Continual Calibration (`2604.23987`), `Ledger` Noisy-Constraint Online Learning (`2609.06921`), Verify-to-Amplify (`2603.03538`), and 21-generation Conformal Elo (external 1000 ms reply budget gate only). That unlocks frozen `unsloth/Qwen3.8-27B-GGUF` padded 900-answer collection (`Exp9702`–`Exp9705`), five static binary Gibbs energy arms (`Exp9706`), six delayed-learning arms plus non-interfering V820 and carried shadows (`Exp9707`–`Exp9708`, plus `DiffuTruth`/`ERM`/`sAwMIL` deferred leads), complete padded single-pass service cost with `2506.17477`/`2610.15174`/`2610.01622`/`2611.23883`/`KANELÉ`/`GreatDrake/jem-jax`/`cryptopatrick/jax-rs`/`dbittman/ising-rust`/`lockwo/isax` external leads (`Exp9709`), and unconditional 12-outcome reconciliation (`Exp9710`) under `gate_policy = current_milestone_only_v1` with required `health_run`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V819 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V819 planned execution, same-length causal & cross-bucket `qwen35` parity qualification (FP32 cuBLAS), read-only contract isolation, and learning boundary — 2026-12-01

V819 (`2026.12.819`) proposes thirteen tasks, Exp9686–Exp9698. Planning changes no runtime code.
In V818 (`results/operational_retro_2026_12_818.json`, `experiments_completed=4`, `23.9 min`, zero retries, zero adversarial flags), `Exp9673` (`contract_ready_score=1`, read-only `historical_contract_inputs.py`, 7/7 checks), `Exp9675` (`victris_v19_ready_score=1`, `verdict_class=null`), and `Exp9685` (`reconciliation_ready_score=1`, `verdict_class=positive`) all passed cleanly under `gate_policy = current_milestone_only_v1`. `Exp9674` ran 92 live GPU0 + CPU forwards (`540.5s`, `flagged_adversarial=False`, `verdict_class=null`), passed single-pass CPU-vs-GPU alignment (`Unit 0 top1=1.0, mean_dNLL=0.00427, r>=0.999`; `Unit 1 top1=1.0, mean_dNLL=0.01678, r>=0.994`), passed the 1024-token VRAM envelope (`17302 MB` peak, `6844 MB` free headroom, `oom_count=0`), and passed bit-exact repeat/cross-prompt isolation (`12/12 cuda_default` rows `0.00000`). Forensic inspection of `Exp9674`'s saved `.npy` arrays proved the sole remaining blocker: `tok_pos=0` (identical first token `14162` with zero prior context) takes four discrete bit-identical regimes purely by sequence length `L` (`{20,64,77,89}` vs `{116,128}` vs `{143,183}` vs `1024`) from `ggml_cuda_should_use_mmq` batch-size kernel dispatch, while answer-slice statistics across buckets already pass (`top1=0.9855..0.9895`, `mean_dNLL=0.0226..0.0340`, `r=0.9982..0.9996`). Inspection of `libggml-cuda.so` also confirmed `GGML_CUDA_FORCE_CUBLAS` and `GGML_CUDA_FORCE_MMQ` are absent at runtime while `GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F` and `GGML_CUDA_DISABLE_FUSION` are real compiled runtime flags.

V819 preserves V818 byte-for-byte and closes that exact final parity wall. `Exp9686` keeps `historical_contract_inputs.py` read-only with `--diff-filter=a` module discovery, isolates V780–V818 data-driven in `v819-contract-inputs.json`, retains passed V815/V817/V818 receipts, emits monotonic `phase_timings_s` per V818 retro, and runs 47+ historical suites in the post-gate 600s non-blocking `health_run`. `Exp9687` separates **same-length causal prefix invariance** (`eval(tokens[:k] + alt_suffix_to_L)[:k]` vs `eval(tokens[:L])[:k]` at fixed `L`, requiring bit-exact `raw_parity=True` to prove zero future leakage) from **cross-bucket metric invariance** (`top1 >= 0.95`, `mean_abs_delta_nll <= 0.05`, Pearson `r >= 0.99`), ablates the real compiled runtime flags (`cuda_default`, `cuda_cublas_fp32` with `GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1` + `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cuda_no_fusion_fp32`) against single-pass `CPU(c=1024)`, and emits `diagnosis_ready_score=1` with `mode="single_pass_unchunked_n1024"`. `Exp9688` advances continuous self-learning (FR-11) and Victris to `v20_exp9688` with Calibrated Collective Oversight (`CCO`, `2605.28807`, ICML 2026), Inference-Time Conformal Reasoning (`ITCR`, `2606.08831`), ProbeGuard Certified Consensus Abstention (`2610.07570`), and 20-generation Conformal Elo (external 1000 ms reply budget gate only). `Exp9689` fixes V818 `Exp9676`'s stale mode strings to qualify `Exp9687`'s verified `mode="single_pass_unchunked_n1024"` config (`logit_runtime_ready_score=1`, `shard_feasible_score=1`), unlocking frozen `unsloth/Qwen3.8-27B-GGUF` 900-answer collection (`Exp9690`–`Exp9693`), five static energy arms (`Exp9694`), six delayed-learning arms plus non-interfering `CCO`/`ITCR`/`ProbeGuard`/`ORCA`/`2606.27409`/Retrospective/COP/PACE/`PITMonitor` shadows (`Exp9695`–`Exp9696`, plus `VERSE`/`EDIT`/`REVERSE` deferred leads), complete single-pass service cost with `2611.23883` Distributed Digital Ising / `KANELÉ` / `FuncCode` / `jd11111/ising` / `sc-neurocore` / `srigas/jaxKAN` external leads (`Exp9697`), and unconditional 13-outcome reconciliation with monotonic `phase_timings_s` (`Exp9698`) under `gate_policy = current_milestone_only_v1` with required `health_run`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V818 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V818 planned execution, single-pass `qwen35` parity qualification, read-only contract isolation, and learning boundary — 2026-12-01

V818 (`2026.12.818`) proposes thirteen tasks, Exp9673–Exp9685. Planning changes no runtime code.
In V817 (`results/operational_retro_2026_12_817.json`, `experiments_completed=4`, `51.8 min`), `Exp9660` (`contract_ready_score=1`, read-only `historical_contract_inputs.py`, 7/7 checks), `Exp9662` (`victris_v18_ready_score=1`, `verdict_class=null`), and `Exp9672` (`reconciliation_ready_score=1`, `verdict_class=positive`) all passed cleanly under `gate_policy = current_milestone_only_v1`. `Exp9661` ran 72 controlled GPU0 + CPU conditions (`2220.93s`, 487 comparisons), ruled out reset leakage, CUDA Graphs, and `n_ubatch` (`0.00000` across 288 repeat/cross-prompt controls), and located the exact `qwen35` chunk-boundary cliff: `c=64` vs `c=128` on Unit 1 (`77` tokens) matched bit-for-bit (`0.00000`) on all 30 answer positions before token 64 (`tok_pos=34..63`), then jumped at `tok_pos=64` (`0.40903..5.80457`). It returned `diagnosis_ready_score=0` (and was flagged `SUBSTRATE_CLASS_MISMATCH`) because its gate required `<= 0.001` simultaneously against `CPU(c=1)` and `CPU(c=128)` (mathematically impossible by the triangle inequality since `CPU(c=1)` vs `CPU(c=128)` differs by `0.17448`) and because it emitted `complete_blocked_*` after live GPU execution.

V818 preserves V817 byte-for-byte and resolves `Exp9661`'s wall directly. `Exp9673` keeps `historical_contract_inputs.py` read-only with `Exp9660`'s repaired `--diff-filter=a` module discovery, isolates V780–V817 data-driven in `v818-contract-inputs.json`, retains passed V815/V817 receipts, and runs 46+ historical suites in the post-gate 600s non-blocking `health_run`. `Exp9674` exploits the 900-answer panel's `<= 1024`-token cap (`256 + 768`) to qualify **single-pass unchunked evaluation (`n_batch=1024, n_ubatch=1024, chunk_size=1024`, zero chunk boundaries)** across all 6 pilot units, exact causal prefix invariance (`k=64, 128`), a 1024-token VRAM envelope check, and `cuda_default` vs `GGML_CUDA_FORCE_CUBLAS=1` vs `GGML_CUDA_FORCE_MMQ=1` strictly against single-pass `CPU(c=1024)`, adding monotonic `phase_timings_s` + `gpu_telemetry` and clean `complete_positive_*`/`complete_null_*` verdict naming. `Exp9675` advances continuous self-learning (FR-11) and Victris to `v19_exp9675` with ORCA Online Reasoning Calibration (`2604.01170`, COLM 2026), Delayed Verification Instability Gain-Damping (`2606.27409`), Conformal Sequential Error-Attribution Rollback, and 19-generation Conformal Elo (external 1000 ms reply budget gate only). `Exp9676` qualifies `Exp9674`'s verified single-pass config (`logit_runtime_ready_score=1`, `shard_feasible_score=1`), unlocking frozen `unsloth/Qwen3.8-27B-GGUF` 900-answer collection (`Exp9677`–`Exp9680`), five static energy arms (`Exp9681`), six delayed-learning arms plus non-interfering `ORCA`/`2606.27409`/Attribution/Retrospective/COP/PACE/`PITMonitor` shadows (`Exp9682`–`Exp9683`, plus `2606.19404` Thermodynamic Signatures), complete single-pass service cost with `KANELÉ` (`2512.12850`), `2512.18921`, `2604.03345`, `2509.05937`, `2602.15985`, and `2604.13985` external leads (`Exp9684`), and unconditional 13-outcome reconciliation (`Exp9685`) under `gate_policy = current_milestone_only_v1` with required `health_run`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V817 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V817 planned execution, read-only contract isolation, `qwen35` chunk-parity diagnosis, and learning boundary — 2026-12-01

V817 (`2026.12.817`) proposes thirteen tasks, Exp9660–Exp9672. Planning changes no runtime code.
In V816 (`results/operational_retro_2026_12_816.json`, `experiments_completed=3`, `44.4 min`), `Exp9649` (`victris_v17_ready_score=1`, `verdict_class=null`, 88 tests passed) and `Exp9659` (`reconciliation_ready_score=1`, `verdict_class=positive`, 91 tests passed) both passed cleanly under `gate_policy = current_milestone_only_v1`. `Exp9647` passed 7 of 8 gating checks (`owned_tests`, `ruff_check`, `ruff_format`, `mypy`, `spec_coverage`, `owned_coverage`, `cold_replay`) plus all five authority scores (`replay_authority=1`, `v815_validation_retained=1`, `source=1`, `static_methods=1`, `online_methods=1`), and failed solely on `direct_importers` (`1800.08s`, `exit=-9`) because editing `python/carnot/reporting/historical_contract_inputs.py` (+26 lines) pulled all 44 older historical test files (`test_v780_*`–`test_v815_*`) into one `-n 4` gating subprocess, setting `contract_ready_score=0` and cascade-blocking `Exp9648`–`Exp9658`.

V817 preserves V816 byte-for-byte and closes that exact failure by enforcing a hard non-mutation rule on `historical_contract_inputs.py` (mirroring V815 `Exp9633`'s 26.7s pass and V816 `Exp9659`'s clean pass). `Exp9660` isolates V780–V816 data-driven inside `openspec/change-proposals/v817-contract-inputs.json` + `v817_contract_evidence.py`, retains passed V815 Phase 1 receipts (`Exp9633`–`Exp9635`) and V816 passed receipts (`Exp9649`, `Exp9659`), keeps 0 pre-existing importers in gating checks, and runs all 45+ historical test suites in the post-gate 600s non-blocking `health_run`. That immediately unlocks `Exp9661` on GPU0 to diagnose `Exp9637`'s `qwen35` `serial`-vs-`chunk128` divergence (incorporating V817 `llama.cpp` `llama_memory_recurrent` and CUDA Graph invalidation evidence) against a 20-token CPU reference anchor and emit `recommended_runtime_config`. `Exp9662` builds on `Exp9649` (`v17_exp9649`) without touching older Victris files to advance continuous self-learning (FR-11) and Victris to `v18_exp9662` with Retrospective Adjustment Online Conformal Inference (`2511.04275`), Distribution-Informed Conformal Optimistic Prediction (`COP`, `2512.07770`), No-Regret/Swap-Regret Conformal Duality (`2502.10947`), and 18-generation Conformal Elo (keeping only the external Victris 1000 ms reply budget as a timing gate). `Exp9663` applies `Exp9661`'s verified config to qualify `logit_runtime_ready_score=1` and `shard_feasible_score=1`, unlocking frozen `unsloth/Qwen3.8-27B-GGUF` 900-answer collection (`Exp9664`–`Exp9667`), five static energy arms (`Exp9668`), six delayed-learning arms plus non-interfering `2511.04275`/`2512.07770`/`2502.10947`/PACE/Recursive-Selection/`PITMonitor`/e-value shadows (`Exp9669`–`Exp9670`), complete service cost with `2611.32931`/`2611.25352`/`2608.11804`/`2610.02084`/`KANELÉ`/`BiKA`/`AndresCdo/kan-rust`/`srigas/jaxKAN` external leads (`Exp9671`), and unconditional 13-outcome reconciliation (`Exp9672`) under `gate_policy = current_milestone_only_v1` with required `health_run`.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V816 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V816 planned execution, `qwen35` hybrid-SSM chunk-parity diagnosis, and learning boundary — 2026-12-01

V816 (`2026.12.816`) proposes thirteen tasks, Exp9647–Exp9659. Planning changes no runtime code.
In V815 (`results/operational_retro_2026_12_815.json`, `experiments_completed=6`, `46.9 min`), all three Phase 1 gates passed under `gate_policy = current_milestone_only_v1`: `Exp9633` (`contract_ready_score=1`), `Exp9634` (`union_remediation_ready_score=1`), and `Exp9635` (`forward_validation_ready_score=1`), plus `Exp9636` (`victris_v16_ready_score=1`) and `Exp9646` (`reconciliation_ready_score=1`). `Exp9637` loaded frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`, `architecture=qwen35`: 48 Gated DeltaNet SSM + 16 full-attention layers + 1 MTP layer) 66/66 layers onto GPU0 in `7.70s`, passed bit-exact repeated `chunk=128` `context_reset` and all three shard resource budgets, and isolated one exact blocker: `serial (chunk=1)` vs `chunk=128` diverged (`max_abs_error 0.7608..6.5525`), setting `logit_runtime_ready_score=0` and cascade-blocking `Exp9638`–`Exp9645`.

V816 preserves V815 byte-for-byte and retains passed V815 Phase 1 receipts directly inside `Exp9647` (`v815_validation_retained_score=1`), freeing a Phase 1 slot for `Exp9648`. `Exp9648` diagnoses the exact `qwen35` `serial`-vs-`chunk128` cause via controlled GPU0 factor ablation (hybrid `llama_memory_clear` vs `kv_cache_clear` + cross-prompt isolation, `GGML_CUDA_DISABLE_GRAPHS=1`, `flash_attn`, chunk sizes `1/2/16/64/128`, raw logits vs `Exp9126` reduced `NLL/H/M/D` deltas) anchored against a 20-token CPU (`n_gpu_layers=0`) reference, deterministically emitting `recommended_runtime_config`. `Exp9649` builds on `Exp9636` (`v16_exp9636`) to advance continuous self-learning (FR-11) and Victris to `v17_exp9649` with PACE Proactive Adaptive Conformal Inference (`OpenReview ICML 2026`), Sequential Conformal Calibration under Recursive Selection (`2610.12937`), Conformal Abstention Policy Learning (`2502.03159`), and 17-generation Conformal Elo (keeping only the external Victris 1000 ms reply budget as a timing gate). `Exp9650` applies `Exp9648`'s verified config to qualify `logit_runtime_ready_score=1` and `shard_feasible_score=1`, unlocking frozen `unsloth/Qwen3.8-27B-GGUF` 900-answer collection (`Exp9651`–`Exp9654`), five static energy arms (`Exp9655`), six delayed-learning arms plus non-interfering PACE/Recursive-Selection/Abstention/`PITMonitor`/e-value shadows (`Exp9656`–`Exp9657`), complete service cost with `KANELÉ`/Concurrent-NK-KAN/`BiKA`/Parallel-Inertia-Ising/`KAEM`/`wwillchen/ebr`/`srigas/jaxKAN` external leads (`Exp9658`), and unconditional 13-outcome reconciliation (`Exp9659`) with `gate_policy = current_milestone_only_v1` and required `health_run` across every readiness artifact.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V815 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V815 planned execution, current-milestone gate policy, and anytime-valid calibration boundary — 2026-12-01

V815 (`2026.12.815`, calendar-month rollover from `2026.11.814`) proposes fourteen tasks, Exp9633–Exp9646. Planning changes no runtime code.
In V814 (`results/operational_retro_2026_11_814.json`, `experiments_completed=2`), Exp9619 skipped pre-tests three times before `23:04 UTC` because a stale `.git/index.lock` blocked checkpoint commits. At `23:04 UTC` (`commit 7eba13f760`), the operator cleared the stale lock, added full process-tree termination (`REQ-CONDUCTOR-KILLTREE-1`), and enacted the Validation Gate Policy (`gate_policy = current_milestone_only_v1`, `REQ-CONDUCTOR-GATESCOPE-1`). Both remaining ungated V814 tasks then passed: Exp9622 (`victris_v15_ready_score=1`) and Exp9632 (`reconciliation_ready_score=1`).

V815 preserves V814 byte-for-byte and implements `gate_policy = current_milestone_only_v1` natively across every task. Phase 1 (`Exp9633`–`Exp9635`) gates readiness scores strictly on checks of V815-created or V815-changed code plus every existing test importing a changed module. Older milestone shards run afterward inside a time-limited non-blocking `health_run` recorded in `health_run`, and wall-clock timing is reported only (no new wall-clock test assertions).

Exp9636 builds on Exp9622 (`v15_exp9622`) to advance continuous self-learning (FR-11) and the Victris floor to `v16_exp9636` with `PITMonitor` anytime-valid calibration monitoring (`2603.13156`), anytime-valid e-value robustness margins (`2610.23746`), confounded and batch conformal e-prediction (`2603.11134`, `2503.13050`), end-to-end decision-loss conformal calibration (`2409.20534`), and 16-generation Conformal Elo (keeping only the external Victris 1000 ms reply budget as a timing gate). Frozen `unsloth/Qwen3.8-27B-GGUF` forward collection (`Exp9637`–`Exp9641`), five static energy arms (`Exp9642`), six delayed-learning arms plus non-interfering `PITMonitor`/e-value/`OCS`/`CES`/`CAELUM`/`CARM`/`TRACE` shadows (`Exp9643`–`Exp9644`), complete service cost with Higher-Order Ising (`2504.18486`, `2507.23621`), `dirmeier/ebm`, and `extropic-ai/codon_opt` external leads (`Exp9645`), and unconditional reconciliation (`Exp9646`) retain all frozen bounds and claim boundaries.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V814 design and queue are preserved byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are unchanged.

## V814 planned execution, thin-wrapper contract reuse, and coupled conformal shield boundary — 2026-11-30

V814 proposes fourteen tasks, Exp9619–Exp9632. Planning changes no runtime code.
In V813 (`results/operational_retro_2026_11_813.json`, `experiments_completed=0`,
`timing_integrity_mismatch=true`), `git HEAD` stayed at `84522c99f7` so the five
uncommitted V811–V812 test files timed out the conductor's 1200s sequential `-n 0`
smart-subset pre-test across all three attempts of Exp9605, Exp9608, and Exp9618,
writing zero `v813_*` files. V814 preserves V813 byte-for-byte, flags the required
pre-activation checkpoint commit of those five V811–V812 test files, reuses on-disk
`v812_contract.py` directly as lean `<200`-line `v814_contract` thin wrappers
(`max_workers=12`, non-owning `--no-cov`, 50 balanced consumer shards = 38 parallel
reporting + 12 serial no-trace Victris), isolates V812–V813 zero-execution lineage,
and keeps `test_v814_contract_9619.py` strictly `<180s` sequential `-n 0` with
100.0 percent owned coverage. Exp9620–Exp9621 run the three-lane clean-env union
remediation and complete union once with `<180s` owned tests.

Exp9622 closes Exp9580's clean-env `COVERAGE_*` defect in `direct_consumers` and
advances continuous self-learning (FR-11) and the Victris floor to `v15_exp9622`
with Online Conformal Shielding under Coupled Distribution Shifts (`NeurIPS 2026`),
Two-Sided Conformal Evidence Sets (`2611.10335`), Matchability-Aware Conformal
Prediction (`CAELUM`, `2611.10738`), Adaptive Conformal Risk Masking (`CARM`,
`2611.06151`), and Conformal Context Eviction (`TRACE`, `2611.34954`) under
`<5.0 ms/tick` GC-guarded timing. Frozen `unsloth/Qwen3.8-27B-GGUF` forward
collection (`Exp9623`–`Exp9627`), five static energy arms (`Exp9628`), six
delayed-learning arms plus non-interfering `OCS`/`CES`/`CAELUM`/`CARM`/`TRACE`
shadows (`Exp9629`–`Exp9630`), complete service cost with Neuromorphic Constraint
Compilation, `HyperIsing`, Constitutive KANs (`2611.26528`), and `KANHard`
external leads (`Exp9631`), and unconditional reconciliation (`Exp9632`) retain
all frozen bounds and claim boundaries.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V813 design and queue are preserved
byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are
unchanged.

## V813 planned execution, thin-wrapper contract reuse, and learning boundary — 2026-11-30

V813 proposes fourteen tasks, Exp9605–Exp9618. Planning changes no runtime code.
In V812 (`results/operational_retro_2026_11_812.json`, `experiments_completed=0`),
Exp9591 Attempt 1 wrote all five V812 contract/evidence/test files cleanly before
hitting the 4802s hard cap, and leaving `test_v812_contract_9591.py` untracked next
to four uncommitted V811 test files pushed the conductor's sequential `-n 0`
smart-subset pre-test over 1200s across all remaining attempts. Exp9605 closes both
walls without weakening any assertion or memory watchdog: it flags the pre-activation
checkpoint commit, reuses `v812_contract.py` (`max_workers=12`, non-owning `--no-cov`,
split `v805`–`v807`/`v811` halves) as lean `<200`-line thin wrappers, adds balanced
`v812_contract_a`/`_b` halves (50 balanced consumer shards = 38 parallel reporting
+ 12 serial no-trace Victris), and keeps `test_v813_contract_9605.py` strictly `<180s`
sequential `-n 0` with 100.0 percent owned coverage. Exp9606–Exp9607 run the three-lane
clean-env union remediation and complete union once with `<180s` owned tests.

Exp9608 closes Exp9580's clean-env `COVERAGE_*` defect in `direct_consumers` and
advances continuous self-learning (FR-11) to Victris `v14_exp9608` with
Stability-Compensated Threshold Calibration (`2611.21384`), Smoothed Small-Set
Conformal Testing (`2611.27315`), False-Abstention Control (`2611.21379`),
Capacity-Aware Delayed OCRC (`CA-OCRC`, `2611.17059`), and Universal Delayed OCO
(`2610.28058`) under `<5.0 ms/tick` GC-guarded timing. Frozen `unsloth/Qwen3.8-27B-GGUF`
forward collection (`Exp9609`–`Exp9613`), five static energy arms (`Exp9614`), six
delayed-learning arms plus non-interfering `2611.21384`/`2611.27315`/`2611.17059`/
`2610.28058` shadows (`Exp9615`–`Exp9616`), complete service cost with `KAN-SAs`
(`2512.00055`), `BiKA` (`2602.23455`), `Quantum Ising Otto` (`2611.08025`),
`1M p-bit` (`2606.25313`), and `Parallel Inertia PIM` (`2604.17109`) external leads
(`Exp9617`), and unconditional reconciliation (`Exp9618`) retain all frozen bounds
and claim boundaries.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V812 design and queue are preserved
byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are
unchanged.

## V811 planned execution, three-residual union remediation, and learning boundary — 2026-11-29

V811 proposes fourteen tasks, Exp9577–Exp9590. Planning changes no runtime code.
V810 passed Exp9563 (37/37 shards, `contract_ready_score=1`), cut `shard_target_corpus`
from `1800.67s` to `587.24s` in Exp9564, qualified Victris `v11_exp9566` offline in
Exp9566, and surfaced three exact scheduling and budget residuals in Exp9564.
Exp9577 scales LPT contract qualification to 41 balanced shards (30 parallel reporting
+ 11 serial no-trace Victris) with a `<15s` pre-flight CLI coverage gate and `<10 MB`
sidecars. Exp9578 closes all three Exp9564 residuals without weakening any assertion
or memory watchdog: a three-lane scheduler that runs private-CLI capstone shards
(`shard_consumers_v788_capstone`, `historical_module_2`) in Lane 2 after `shard_target_corpus`
finishes, an honest multi-subprocess budget on `historical_module_2`, and balanced
opposite-half heavy contract partitions (`v809`, `v810`, `v811`). Exp9579 runs the
complete three-lane clean-env union once.

Exp9580 advances continuous self-learning (FR-11) to Victris `v12_exp9580` with
Optimal Alternating Regret (`2608.24731`), Pooled Cost Projection (`OpenReview 2026`),
and Audit-Certified Conformal Routing (`OpenReview 2026`) under `<5.0 ms/tick`
GC-guarded timing. Frozen `unsloth/Qwen3.8-27B-GGUF` forward collection (`Exp9581`–`Exp9585`),
five static energy arms (`Exp9586`), six delayed-learning arms plus non-interfering
`ACR`/`PCP`/`2606.29054` shadows (`Exp9587`–`Exp9588`), complete service cost with
`PCP`/`OCPQ`/`FuncCode` (`2609.26067`)/`discopt` leads (`Exp9589`), and unconditional
reconciliation (`Exp9590`) retain all frozen bounds and claim boundaries.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V810 design and queue are preserved
byte-for-byte in `openspec/change-proposals/`. The active queue and conductor are
unchanged.

## V810 planned execution, union remediation, and learning boundary — 2026-11-29

V810 proposes fourteen tasks, Exp9563–Exp9576. Planning changes no runtime code.
V809 passed both Exp9549 (33/33 shards, `contract_ready_score=1`) and Exp9550
(`shard_remediation_ready_score=1`), then surfaced four mechanical forward-union
defects in Exp9551. Exp9563 scales LPT contract qualification to 37 balanced
shards (27 parallel reporting + 10 serial no-trace Victris) with a `<15s`
pre-flight CLI coverage gate and `<10 MB` sidecars. Exp9564 closes all four
Exp9551 defects without weakening any assertion or memory watchdog: `--cov` on
owned checks only (`--no-cov` and unset `COVERAGE_RCFILE` on non-owning shards),
unified 8-worker LPT pool, split heavy contract node-list halves, and lossless
`scan_corpus` throughput optimization. Exp9565 runs the complete union once.

Exp9566 advances continuous self-learning (FR-11) to Victris `v11_exp9566` with
Constrained RM+ KKT (`2510.17067`), `IREG-PRM+` (`2510.04407`), `NP-OGD`
(`2605.21107`), and `OCPQ` (`2608.07139`) under `<5 ms/tick` GC-guarded timing.
Frozen `unsloth/Qwen3.8-27B-GGUF` forward collection (`Exp9567`–`Exp9571`), five
static energy arms (`Exp9572`), six delayed-learning arms plus non-interfering
`NP-OGD`/`OCPQ`/Helmholtz-Energy (`2602.19498`) shadows (`Exp9573`–`Exp9574`),
complete service cost with `OCPQ`/`QuantKAN`/`2604.03345`/`2602.07518` leads
(`Exp9575`), and unconditional reconciliation (`Exp9576`) retain all frozen
bounds and claim boundaries.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. V809 design and queue are
preserved byte-for-byte in `openspec/change-proposals/`. The active queue and
conductor are unchanged.

## V780 planned execution and calibration boundary — 2026-11-16

V780 proposes fourteen tasks, Exp9152–Exp9165. Planning changes no runtime code.
Measured validation costs stay separate from watchdog ceilings. Complete original
and added obligations must pass before frozen Qwen forward work can begin.
Three 100-question execution shards preserve the original 900-answer population,
TRAIN/CAL/TEST roles, token caps and independent question counts.

The five static energy arms and six delayed-learning arms remain unchanged.
Only the small verifier learns. Predictions precede feedback; research retention
cannot select an update. Descriptive scale, ranking and calibration diagnostics
do not replace the original two static or seven learning acceptance bounds.
Complete raw-text and durable-update costs retain their actual hardware boundary.
The human panel remains exposed development; independent verification stays open.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`. Preserved V779 authority remains in
change-proposals. The active queue and conductor are unchanged.

## V779 planned evidence and learning boundary — 2026-11-16

V779 proposes fourteen tasks, Exp9138–Exp9151. Planning changes no runtime code.
The new forward-validation schedule retains every original assertion and node.
It replaces the measured 2100-minus-1800 budget defect and repeated whole-suite
execution with authenticated obligations executed once per qualification.
A separate complete qualification gates model work. Historical readers and
quarantines keep their original authority.

Qualified Exp9126 and Exp9132 methods feed frozen Qwen logit extraction, five
static energy arms and six causal learning arms. Qwen weights stay fixed.
Original TRAIN/CAL/TEST roles remain separate. Delayed learning seals predictions
before feedback and persists state with acknowledgments. Research retention
never selects an update. Descriptive calibration slices cannot change promotion.

Complete raw-text service and durable adaptation costs remain separate from
head-only timing. Hardware mappings require actual supported operations.
The exposed human panel cannot establish independent generalization. ARC remains
opportunistic. The V778 design and queue are preserved in change-proposals.
Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Execution proposal: `research-roadmap-next.yaml`; active V778 is unchanged.

## V764 planned evidence boundary — 2026-11-08

V764 stages fourteen tasks, Exp8930–Exp8943. It implements no runtime change
during planning. Independent BFS final-answer truth stays outside the learned
detector's two response-confidence features. Fresh graph seeds define all
training, calibration and evaluation roles. The paired depth control can stop
collection; the separate CPU learning branch continues independently.

Continuous learning tests compatible replay of released train feedback in the
existing signed energy head. Uniform replay and repeated-current updates use
the same memory, label and two-gradient budgets. Operational guards never see
untouched research retention. Complete durable-service outer clocks measure
the changed work without the failed inline observer. Hardware component
fractions remain unknown. ARC stays suspended; Qwen weights stay frozen.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Execution proposal: `research-roadmap-next.yaml`; active V763 is unchanged.

## Planned V756 evidence and learning boundaries — 2026-11-04

The thirteen-task V756 plan retains the existing causal template store, small
energy head and live ARC agent. Complete original replay must qualify before
an opt-in normalized categorical objective can run. A linear-energy control
stays visible. Predictions precede delayed feedback; atomic updates include
verified template additions and state acknowledgments.

Independent calibration support is measured at the world level. Ordered exact
witness checks are evaluated for cost at retained decision quality; encoded
truth remains circular evidence. Complete adaptation cost uses the already
qualified store independently of new learning benefit. Optional Qwen generation
and ARC analysis require new authenticated external evidence. Hardware mappings
retain actual per-operation support. This describes planned work only; no
runtime behavior, native speedup or scientific result is newly established.

## Planned V737 revision and evidence boundaries — 2026-10-16

The twelve-task plan preserves the small energy head, resident workers and live
ARC agent. A qualified current count-validator receipt feeds an explicit new
accounting adapter. Historical readers retain their original pins. The validator
algorithm and shared publication checks do not change under this plan.

Fixed delayed-feedback learning, retention and complete resident cost follow
their own readiness fields. The HalluTruthQA release audit remains separate from
the exposed learning corpus. Optional bounded Qwen3.8 generation requires changed
causal CUDA evidence. Actual ARC publication closure precedes the four-game live
panel. Hardware evidence remains operation-specific. This is staged research,
not deployed behavior or a new scientific result.

## Planned V735 evidence boundaries — 2026-10-15

The thirteen-task staged plan retains the existing learner and live agent.
It proposes immutable primitive snapshots before each native candidate and
measured test-node partitions under original historical authority. Exact ARC
statement execution remains required despite coverage-report normalization.
Neither change relaxes shared validators or clears historical quarantines.

A separate HALLMARK release audit evaluates label admissibility. Constructed
citation labels cannot establish independent sentence-verification truth.
Continuous small-head updates retain sealed predictions before delayed feedback.
Complete native inference includes feature extraction and startup. Optional
CUDA and physical board evidence do not gate independent CPU branches.
This describes planned work, not deployed behavior or a scientific result.

**Last Reconciled:** 2026-10-11

## Planned V734 qualification boundary — 2026-10-15

The staged twelve-task V734 plan retains the current architecture. Original
learning test families get isolated sealed authority; event accounting qualifies
before causal energy-head training. Native parity qualifies the real loaded
extension and private CLI before timing the complete nine-input inference path.
ARC terminal replay and real child coverage qualify before a new application
panel. No new learner, source refit, hidden solver or hardware backend is implied.

Prediction sealing precedes delayed label release, and atomic update commits
advance state and feedback acknowledgments together. Complete native inference
includes feature extraction, scaling, offset, residual evaluation, normalization,
typed decisions, serialization and startup; feedback/durable storage remain
outside that specific boundary. Independent gate branches keep optional CUDA
and board absence from blocking CPU evidence. This section is planned, not a
claim of deployed behavior. Older planned vNEXT links below are historical.

Exp8084 publication custody was reviewed for SCENARIO-REPORT-8084-WORKER-OUTPUT.
The seal worker owns its explicit output independently of the primary publisher.
The publisher retains its existing-terminal guard and validates prospective
bytes before atomic replacement. Repair revalidation retains original primitive
evidence, archives the previous primary, and binds current code and validation
logs to the published result. The source grouping and numerical methods are
unchanged; the cohort remains blocked by its original history and pool operands.

## Planned V724 qualification boundary — 2026-10-10

The next milestone stages fourteen tasks, Exp8402–Exp8415, in
`openspec/change-proposals/research-roadmap-vNEXT.md` and
`research-roadmap-next.yaml`. It keeps the existing direct sparse head and
PyO3 kernel. Historical authority is supplied through independently sealed
family receipts, so mutable current roadmap files cannot stand in for original
consumer inputs. Missing historical authority remains explicitly missing.

The proposed complete-service boundary includes feature gathering, typed
prediction, causal delayed feedback, sparse coefficient writes, serialization,
file/directory fsync and response. Matched Python/native costs include the
feedback tail drain and distinguish scheduled attempts from applied updates.
Durable trajectory equivalence is separate from beneficial online learning.
Released-label criterion analysis is retrospective; strict independent
question custody remains a separate gate. The Qwen canary requires changed
CUDA evidence, and board mappings retain actual supported-operation limits.

These are planned checks, not deployed changes or new scientific results.
The active V723 roadmap and historical protocols are preserved.

## Overview

Carnot is a dual-language (Rust + Python/JAX) Energy Based Model framework organized as a Cargo workspace with a companion Python package. The Rust side provides performance-critical compute; the Python side provides JAX-based research workflows and exposes Rust internals via PyO3.

*Position Paper Note:* See `docs/position_paper_nexus.md` for the latest strategic roadmap and architectural updates related to Phase 3 hardware acceleration and verification pipelines.

## System Architecture

```
carnot/
├── crates/                    # Rust workspace
│   ├── carnot-core/           # Core energy function traits, types
│   ├── carnot-boltzmann/      # Large-tier EBM
│   ├── carnot-gibbs/          # Medium-tier EBM
│   ├── carnot-ising/          # Small-tier EBM
│   ├── carnot-samplers/       # MCMC samplers (Langevin, HMC)
│   ├── carnot-training/       # Training algorithms (CD, SM, NCE)
│   └── carnot-python/         # PyO3 bindings
├── python/
│   └── carnot/                # Python package
│       ├── core/              # JAX energy functions
│       ├── models/            # Boltzmann, Gibbs, Ising in JAX
│       ├── phase3/            # Phase 3 seed — bridging Ising to Kona continuous latent space
│       │   ├── continuous_ebm.py  # ContinuousEBM, sample_continuous, sample_langevin,
│       │   │                  #   sample_energy_matching, compare_samplers, compare_minima
│       │   │                  #   (Exp 435a baseline; Exp 446 Langevin+EnergyMatching)
│       │   └── __init__.py    # Exports all 8 public symbols
│       ├── samplers/          # JAX MCMC samplers
│       │   ├── parallel_ising.py  # Parallel Ising Gibbs (checkerboard, annealing, thrml-compatible)
│       │   └── backend.py     # SamplerBackend protocol (CPU, TSU stub)
│       ├── training/          # JAX training loops
│       ├── pipeline/          # Production verify-repair pipeline (Exp 74-75)
│       │   ├── extract.py     # ConstraintExtractor: Arithmetic, Code, Logic, NL, Auto
│       │   ├── verify_repair.py  # VerifyRepairPipeline — main user API
│       │   ├── errors.py      # CarnotError hierarchy, timeouts, degradation
│       │   ├── env_autofix.py # EnvironmentAutoFix — self-inject CARNOT_FORCE_LIVE (RETRO-022)
│       │   ├── experiment_watchdog.py  # ExperimentTimeoutWatchdog — hard wall-clock cap (RETRO-003)
│       │   └── long_run_executor.py   # LongRunBenchmarkExecutor — batched checkpoint-resume (RETRO-026)
│       ├── mcp/               # Production MCP server (Exp 76)
│       │   └── server.py      # verify_llm_output, verify_and_repair, health_check
│       ├── verify/            # ComposedEnergy, ConstraintTerm, repair
│       ├── inference/         # EBM loader, composite scorer, LLM solver
│       └── bindings/          # PyO3 bridge to Rust
├── crates/carnot-constraints/ # Rust constraint verification (Exp 70)
├── examples/                  # 5 integration examples (Exp 79)
├── tests/
│   ├── rust/                  # Rust integration tests
│   ├── python/                # Python/pytest tests (21,955 items collected; 3 import errors pending)
│   └── integration/           # Full pipeline integration tests (Exp 81)
├── openspec/                  # Capability specs
├── _bmad/                     # Strategic docs
├── ops/                       # Operational docs
├── epics/                     # Epics and stories
├── research-program.md        # Declarative research goals and priorities
├── research-references.md     # Technologies and ideas for future milestones
├── research-roadmap.yaml      # Active research roadmap
└── research-complete.yaml     # Completed research milestones (113 archived through 2026.04.103)
```

## ARC-AGI-3 Harness Architecture

The current north-star architecture is a live ARC-AGI-3 hidden-game discovery agent, not a public-game replay package. `ops/north-star.md` defines the two first-class metrics as live solve-rate / official score and action/compute efficiency. Public-game replay depth remains useful development evidence, but the scored competition path is the live `E3AgentPolicy` cascade in `python/carnot/agentic/arc_competition_agent.py`.

The architecture has two distinct but coupled execution paths:

| Path | Entry point | Purpose | Claim boundary |
|---|---|---|---|
| Offline development twin | `scripts/arc_loop_solve.py` | Runs deterministic no-quota public environments, adaptered verifier-routed solves, adapter-free first contact, checkpoint refresh, and reproducibility capture. | Development proxy unless the result comes from live-agent self-discovery and passes the reproduction gate. |
| Scored live cascade | `E3AgentPolicy` via the submitted competition kernel | Runs the hidden-game `choose_action` / `is_done` loop with exploration, routing, DSL/world-model induction, trust energy for hidden-state world models, optional active probes, and model-planned execution. | Authoritative hidden leaderboard path; the registry records a current scored baseline of `0.08`, while replay scorecards are not leaderboard evidence. |

Exp7708 adds a bounded qualification path through the same scored
`make_carnot_agent` wrapper. The runner freezes two public SDK games, withholds
stored routes and per-game adapters, and records actual observations and SDK
transitions on scripted CPU fixtures. Its private validation uses temporary
paths outside `results/`; raw logs, cold reduction, and terminal readers bind
the published receipt. This path establishes fixture readiness only and grants
no live solve credit or hidden-game benefit claim.

The shared search substrate is verifier-routed best-first exploration. `python/carnot/agentic/arc_graph_explore.py` provides adapter-free graph exploration with salience/candidate ordering, A*-style frontier priority, goal-energy hooks, action-effect frontier priority, MAP frontier seeding, QD sequence injection, and move-pruner hooks. `python/carnot/agentic/arc_solver_kit.py` provides the durable `OfflineSolver`: adaptered best-first search ordered by a hand or learned verifier, fresh-env branching for non-idempotent reset games, reusable primitive operators, and `reproduce()` as the executable reproduction gate. A solve only counts when the captured action labels replay through this gate.

`ops/arc_solve_registry.yaml` is the knowledge-capture mechanism. It records general gotchas, reusable primitive operators, per-game mechanics, dead ends, learned verifier checkpoints, reproduction artifacts, and live-submission provenance. As of the current registry it reports `reproducible_total_levels: 69` and `reproducible_total_games: 24`; those totals are a development proxy, not a substitute for the live hidden score. The registry also preserves the practical gotchas that make the architecture work: level progress lives on frames, fresh-env replay is required for some games, coordinates must be derived from the environment, animation/facing can be state, and same-action level transitions must be counted only through the reproduction gate.

This division is intentional: the offline twin is where mechanisms are made reproducible and reusable; the `E3AgentPolicy` cascade is where those mechanisms are tested as a hidden-game runtime discovery process.

## Key Design Decisions

### DD-01: Cargo Workspace
Each logical component is a separate crate for compile-time isolation, independent versioning, and clear dependency boundaries.

### DD-02: Trait-Based Core
`carnot-core` defines traits (`EnergyFunction`, `Sampler`, `Trainer`) that all tiers implement. This enables generic algorithms over any tier.

### DD-03: JAX for Python
JAX is chosen over PyTorch for the Python side because JAX is the first-class citizen of EBM research — its functional transform model (vmap, grad, jit) maps naturally to energy function composition.

### DD-04: PyO3 Bindings
A dedicated `carnot-python` crate exposes Rust implementations to Python via PyO3/maturin, enabling researchers to use Rust performance from familiar Python workflows.

### DD-05: Tier Separation
Each tier (Boltzmann, Gibbs, Ising) is a separate crate/module to enable independent development, testing, and deployment. Users can depend on only the tier they need.

### DD-06: Autoresearch Two-Phase Loop

Self-improvement is structured as two phases running inside the research conductor:

1. **JAX Prototype Phase.** An agent (currently a local Qwen 3 variant, orchestrated via the ZeroClaw / agntcy.org framework) proposes EBM improvements — architecture tweaks, noise schedules, activation functions — and runs them in an isolated Python/JAX sandbox. Evaluation is done against the energy landscape on a held-out validation split, so "success" is an objective energy delta, not a subjective judgment.
2. **Rust Transpilation Phase.** Proven JAX improvements are translated to Rust, benchmarked for wall-clock performance, and auto-merged only if they pass both math equivalence (Rust vs. JAX produce equal energies bit-for-bit on the same seed) and performance baselines.

**Safety guardrails baked into the loop:** immutable validation data (the held-out set cannot be overwritten by a run), hard wall-clock and memory timeouts per hypothesis (see `ExperimentTimeoutWatchdog`), and rollback energy thresholds that refuse to merge any change that worsens held-out energy.

**Why this structure works for Carnot specifically:** the dual Rust + JAX layout is uniquely suited to this loop — JAX for fast math experimentation with `vmap`/`grad`/`jit`, Rust for production performance validation and deployability. Crucially, the EBM itself provides a mathematical ground truth for evaluating proposed improvements, so the loop does not need a human judge in the critical path. The IPC path between the Python orchestrator and the Rust EBM is still open (options: gRPC, shared memory, PyO3 direct) — the decision is deferred until the transpilation phase is exercised on a real improvement candidate.

This design decision is what makes REQ-AUTO-* (autonomous self-learning) a first-class requirement rather than an afterthought. Phase 3 — the open-source EBM/EBT foundation model — depends on this loop compounding.

## PHASE D Lifecycle And Retirement

PHASE D was commissioned on 2026-06-30 as the off-ARC distributional-energy verifier-moat program: LoRA-EBM holistic scoring, uPRM-style generated-text/logprob process rewards, EBRM-style post-hoc reward refinement, and closely equivalent distributional-energy rankers against genuine tuned self-consistency on headroom-present reasoning corpora.

The lifecycle is now closed. Across seven milestones the external generated-text/logprob scorer family produced null or marginal evidence rather than a decision-grade verifier moat over tuned self-consistency. `ops/exclusion_manifest.yaml` records `phase_d_external_text_scorer_retired_exp5163_v474`, with Exp 5163 as the terminal continuation and Exp 5170 as the retirement record. `ops/verifier_gaps.md` records the 2026-07-02 retirement note and the MuSR residual: headroom existed, but the clean EBRM arm tied tuned self-consistency with delta `0.0`, CI95 including zero, and McNemar `p=1.0`.

The formal retirement date is 2026-07-02/03. Future reruns of this external-text scorer construction class require an operator override citing a genuinely different mechanism. The retirement is deliberately narrow: hidden-state/internal-representation verifiers, ARC oracle-distinct verifier work, and the FoVer production ensemble are explicitly outside the retired scope.

Architecturally, PHASE D retired one mechanism class, not the verifier thesis. The lesson carried forward is that a fluent generated-text/logprob reranker is insufficient as a moat unless it beats matched tuned self-consistency under paired confidence intervals and survives the circularity/oracle-distinctness checks.

## Hidden-State Verifier Research Frontier

Hidden-state/internal-representation verifiers are the current live verifier-research frontier precisely because they are not the retired PHASE D mechanism. They score or steer a generator's internal representations rather than reranking generated text/logprobs after the fact. `ops/verifier_gaps.md` explicitly preserves TrajSelector-style hidden-state scoring and VerifySteer/PHSV-class internal-representation probes as sanctioned open mechanisms.

The current evidence is honest and still open. Exp 5200 (`results/experiment_5200_hidden_state_verifier_v2_mmlu_pro_v476.json`) produced a negative MMLU-Pro hidden-state probe result: the trained probe did not beat tuned self-consistency and left oracle-recoverable candidates unselected. The gap entry keeps the missing discriminator live: a candidate-internal correctness signal that separates correct traces from dense wrong-answer clusters, potentially requiring a stronger supervised probe or transformer-layer sweep once practical `output_hidden_states` access is available.

For ARC, this frontier connects to two open architectural gaps:

| Gap | Current status | Architectural implication |
|---|---|---|
| `GAP-4891` | Goal detection improved through relational target-match, but Stage-2/3/4 did not bank new levels; the binding wall is trajectory enumeration/generation. | Verifier energy can identify goal-shaped states, but the harness still needs a generator/search process that enumerates the winning trajectory. |
| `GAP-4` | Same-shape rule-application consistency has a preliminary positive via execution/program-synthesis verification, but the result is not yet statistically/decentralization complete. | The strongest selector signal is rule execution: induce a program from demos, execute it on test input, and gate candidate promotion by exact or graded consistency. |

The hidden-state program therefore remains architecturally distinct from PHASE D and is still a live path toward an oracle-distinct verifier moat, but it is not yet a production claim.

## Technology Stack

| Layer | Technology |
|-------|-----------|
| Core compute (Rust) | Rust stable, ndarray, rayon |
| Core compute (Python) | Python 3.11+, JAX, Flax/NNX |
| Bindings | PyO3, maturin |
| Testing (Rust) | cargo test, cargo-tarpaulin |
| Testing (Python) | pytest, pytest-cov |
| Linting (Rust) | rustfmt, clippy |
| Linting (Python) | ruff, mypy |
| Pre-commit | pre-commit framework |
| CI | GitHub Actions |

## Data Flow

```
Training:
  Data → Sampler(energy_fn) → Gradient Estimator → Parameter Update → Model

Inference:
  Model + Noise → MCMC Sampler(energy_fn) → Samples
```

## Cross-Cutting Concerns

- **Logging**: `tracing` (Rust), `logging` (Python)
- **Serialization**: `serde` (Rust), `safetensors` (both)
- **Numerics**: `f32` default, `f64` configurable
- **Parallelism**: `rayon` (Rust), `jax.pmap` (Python)

## thrml Integration

The `parallel_ising.py` sampler provides a `parallel_sample_states` function that wraps thrml's `IsingEBM` interface. It extracts coupling matrices and biases from an `IsingEBM` instance and runs the parallel checkerboard Gibbs sampler (with optional simulated annealing) as a drop-in replacement for thrml's built-in sampling — achieving 183x speedup on CPU at 100 variables and 572x at 500 variables.

## Verification Pipeline Tiers

The LLM output verification pipeline still uses a cascade architecture where cheaper tiers run first. The current `python/carnot/pipeline/verify_repair.py` path has expanded since the 2026-05-16 table; the current operational view is:

| Tier | Name | Class / hook | Runtime role | Short-circuit / certificate behavior |
|---|---|---|---|---|
| Pre-IR | Typed + semantic grounding | `extract_typed_reasoning`, `SemanticGroundingVerifier`, `SemanticVerifierV2` | Extract typed reasoning and semantic evidence before cheap gates. | Adds semantic constraints/certificate fields; no fast-path by itself. |
| 0 | Pipeline JEPA fast path | `jepa_fast_path_predictor` / `JEPA_FAST_PATH` | Predicts low violation probability from response features before extraction. | `verified=True`, `skipped=True` when below threshold. |
| 0 | Per-call JEPA fast path | `jepa_predictor` / `FAST_PATH` | Embeds the first response tokens and skips full verification when domain risk is low. | `verified=True`, `skipped=True` when max risk is below threshold. |
| 0 advisory | HalluField / semantic energy / StreamingCoT / spectral | `HalluFieldDetector`, `semantic_energy_probe`, `tier_0g_streaming_cot`, `tier_0h_spectral` | Records thermodynamic, semantic, streaming, and spectral instability signals. | Advisory certificate only. |
| 0 violation fast path | ThinkProbe | `CarnotThinkProbe` / `THINK_PROBE_FAST_PATH` | Generative 3-step CoT verdict. | Returns a violation immediately when the probe is confident the response is incorrect. |
| 0 clean fast path | NUP | `NUPProbeV4` / `NUP_PROBE_FAST_PATH` | Contrastive energy probe for cheap likely-correct responses. | `verified=True`, `skipped=True` when risk is below threshold. |
| Router | ODAR | `FreeEnergyRouter` / `ODAR_FAST_PATH` | Fuses cheap Tier-0 evidence with expected-free-energy routing. | Fast-paths low-risk cases; missing evidence falls through. |
| Hot path | Rust arithmetic/logic | `RustVerifyPipeline` | Optional arithmetic/logic verifier when the configured domain is supported. | Falls back to Python on unsupported domains or errors. |
| Core | Constraint extraction + Ising | `AutoExtractor`, `ComposedEnergy`, metadata energy | Main verification pass over static, learned, retrieved, injected, and semantic constraints. | Produces `VerificationResult` violations and energy certificate. |
| Memory additions | Constraint memory/template/embedding | `ConstraintMemory`, `ConstraintTemplateLibrary`, `EmbeddingConstraintStore`, `IsingConstraintInjector` | Adds learned/retrieved constraints and optional spin-bias injection. | Additive only; static constraints are not removed. |
| Post-core advisory | CASAL / InterWhen / AND-compose | `CASALTier`, `InterwhenMonitor`, `and_compose_k5` | Continuous-attribute, mid-stream arithmetic, and k=5 ensemble certificates. | Advisory certificate only; does not override `verified`. |

Historical 2026-05-16 table preserved below for provenance:

| Tier | Name | Class | Cost | Signal Source | Skip Condition |
|------|------|-------|------|---------------|----------------|
| 0a | CarnotThinkProbe | `CarnotThinkProbe` | ~0 ms (CI stub) / ~50-200 ms (GPU) | Generative 3-step CoT verdict (ThinkPRM, arXiv 2504.16828) | `verdict == 'incorrect'` → skip all downstream (fast-path violation) |
| 0b | SpilledEnergyDetector | `SpilledEnergyDetector` | ~0 ms (text hash) | Per-token logit-discrepancy (arXiv 2602.18671) | `high_spill_fraction <= threshold` (confident model) |
| 0c | NUP Probe v4 | `NUPProbeV4` | ~0 ms (bigram dot product) | Contrastive energy probe; max E(incorrect)-E(correct) gap (Exp 523, AUC=1.0) | `score(response) <= nup_probe_threshold` (low energy = likely correct) |
| 0d | HallucinationBasinDetector | `HallucinationBasinDetector` | ~0 ms | Latent-space basin depth via finite-difference perturbation (Exp 521, arXiv 2604.04743) | `basin_risk_score <= basin_threshold` (deep basin = stable reasoning) |
| 0e | HalluField | `HalluFieldDetector` | ~1 ms (CPU) | Token-path ensemble partition-function variance (arXiv 2509.10753); thermodynamic instability signal orthogonal to Tiers 0b/0d | Advisory signal: `is_unstable` recorded in certificate; no short-circuit (Exp 571, AUC=0.97 synthetic) |
| 1 | SinkProbe | `SinkProbe` | ~0 ms (attention reuse) | Attention sink concentration (arXiv 2604.10697) | `mean_sink_score >= sink_threshold` |
| 2 | SC-Energy | `SCEnergyEnergyAdapter` | ~1 ms (CPU, no GPU required) | SetConsistency energy: contrastive TF-IDF + 2-layer MLP trained on coherent vs incoherent CoT pairs (AUROC >= 0.75, Exp 944/969, deployed 2026-04-28); VJEPA v2 available as explicit fallback override | `coherent_score >= sc_threshold` (high score = coherent) |
<!-- Tier 2 updated: SC-Energy (SCEnergyEnergyAdapter, AUROC>=0.75) replaces VJEPA v2 as default Tier 2 OOD detector (Exp 1001, milestone .78, 2026-04-28); VJEPA v2 (OOD AUC=0.9211, Exp 884) remains available as explicit override via _load_jepa_model() -->
<!-- Tier 2 history: VJEPA v2 ood_auc=0.9211 (Exp 884, milestone .68, 2026-04-26); prior Tier 2 was EORMModel (55M-param CoT energy reward model, trained in Exps 340/341/355/359) -->
| 2.5 | SymCodeVerifier | `SymCodeVerifier` | ~1-5 ms/step (regex) / ~100-500 ms/step (LLM) | Executable Python verification of CoT arithmetic; distribution-invariant (Exp 619, AUC=0.804 live) | `detection_score == 0.0` (no arithmetic violations) |
| 2.6 | HermesVerifierAdapter (candidate) | `HermesVerifierAdapter` | ~1-5 ms/step (CI regex) / ~100-500 ms/step (LLM) | HERMES step-boundary feedback loop (arXiv 2511.18760): LLMAsExtractorV1 translator + SymCodeVerifier prover + correction hint injection before next step (Exp 633, CPU prototype) | `prover_verdict == 'correct'` for all steps |
| 2.7 | CausalReasoningVerifier | `CausalReasoningVerifier` | ~1 ms/step-pair (regex) | Causal entailment checking across CoT step boundaries (arXiv 2601.21210): orthogonal to Tier 2.5 arithmetic checking. Detects "correct arithmetic, wrong carry-forward" errors. (Exp 642, causal_recall=0.36 > baseline=0.12) | `any_violation(response) == False` |
| 3 | Ising | `VerifyRepairPipeline` | ~0.006 ms/constraint | Full constraint verification | Always runs if tiers 0-2 pass |

 Tier 2 updated to SC-Energy (SCEnergyEnergyAdapter, AUROC>=0.75) by Exp 1001 on 2026-04-28; prior Tier 2 was VJEPA v2 (VariationalJEPAPredictor, OOD AUC=0.9211, Exp 884, 2026-04-25); prior to that was EORMModel (55M-param CoT energy reward model, Exps 340/341/355/359). Each tier returns early if it can clear the response, avoiding subsequent more expensive tiers. Tier 0a (CarnotThinkProbe) was added in Exp 444 (arXiv 2504.16828, ThinkPRM). Tier 0b was added in Exp 433 (arXiv 2602.18671, ICLR 2026). Tiers 0c and 0d were wired in Exp 530 (REQ-VERIFY-111, REQ-VERIFY-112). Tier 0e (HalluField) was added in Exp 571 (arXiv 2509.10753) as an advisory thermodynamic instability signal. Tiers 1-3 were designed in Exps 346-348/360. Tier 2.5 (SymCodeVerifier) was added in Exp 619 (REQ-VERIFY-122, AUC=0.804 live). Tier 2.6 (HermesVerifierAdapter, candidate) was prototyped in Exp 633 (REQ-VERIFY-136, arXiv 2511.18760 HERMES) as a step-boundary feedback adapter using LLMAsExtractorV1 + SymCodeVerifier. Tier 2.7 (CausalReasoningVerifier) was added in Exp 642 (REQ-VERIFY-139, arXiv 2601.21210) as an orthogonal causal-break detector checking numeric carry-forward across step boundaries.

CarnotThinkProbe is optional in VerifyRepairPipeline.verify() — pass `think_probe=CarnotThinkProbe(llm_caller=caller)` to enable. When enabled: if verdict='incorrect', returns VerificationResult(verified=False, mode='THINK_PROBE_FAST_PATH', skipped=True) without running Ising. CI stub (llm_caller=None, the default) returns 'uncertain' and falls through to Ising.

## KAN Fast-Path Tier — KAEMEnergy (Exp 447)

`python/carnot/models/kaem_energy.py` adds a **KAEMEnergy** model that replaces the iterative Ising/Gibbs MCMC inner loop with exact inverse-transform sampling (arXiv 2506.14167, June 2025).

| Component | Class | Key property |
|-----------|-------|--------------|
| Per-variable splines | `UnivariateKAEMLayer` | Energy = sum_i e_i(x_i); variables are independent under Gibbs distribution |
| Marginal CDF | `marginal_cdf(var_idx, x)` | Numerical integration (trapezoidal, 256-point grid) |
| Exact sampling | `sample_exact(n_samples, rng_key)` | Inverse-transform via binary search on precomputed CDF table; O(log 256) per variable |
| Full model | `KAEMEnergy` | energy() / sample() / fit(); no MCMC required |
| Benchmark | `benchmark_kaem_vs_mcmc` | Wall-clock comparison vs ParallelIsingSampler; returns speedup_ratio |

**Why this matters:** The Kolmogorov-Arnold theorem decomposes the energy into univariate per-variable terms. Each marginal CDF can be computed and inverted in closed form — no burn-in, no autocorrelation. Target speedup: 10-100x for sub-100-variable problems. Hardware path: bisection is pure arithmetic, FPGA-native. Exported from `carnot.models.__init__`.

Spec: REQ-SAMPLE-015, REQ-SAMPLE-016, SCENARIO-SAMPLE-027/028/029.

## Asymptotic Hardware Mandate (Phase 2 → Phase 3)

**Core insight:** Hardware acceleration via the continuous-to-Ising transpiler is **not a performance optimisation** for the EBM verifier. It is a **mathematical requirement** for self-distillation to avoid divergent sample budgets as the model converges.

### The stochastic bottleneck

In a deterministic framework, error contracts geometrically. With finite-sample noise from MCMC (PT-PCD / Gibbs), the variance scales as $\sigma^2 \tau_{\text{int}} / N$ where $\tau_{\text{int}}$ is integrated autocorrelation time. To maintain strict contractivity (signal exceeds noise floor):

$$
N > \frac{\sigma^2 \, T \, \tau_{\text{int}}}{2 \, \Phi \, \delta_t}
$$

where $T$ = filter temperature, $\Phi$ = structural restorative force in $L^2(\mu_P)$, $\delta_t$ = current model error. Derivation in `docs/research-notes/zenil-alpha-verifier-derivation.md`.

### Implications

1. **Asymptotic divergence.** As $\delta_t \to 0$, required $N$ diverges to infinity.
2. **Phase-transition blowup.** At critical points in the energy landscape, $\tau_{\text{int}} \to \infty$, further exploding $N$.
3. **The Phase 2 mandate.** CPU/GPU caps at $\sim 10^6$ samples/sec — sufficient for $\delta_t \gtrsim 10^{-3}$. Phase 3 foundation-model regime requires $\delta_t \to 10^{-9}$ or beyond, which mathematically forbids the $10^6$ ceiling.

### Hardware path

| Phase | Hardware | Samples/sec | Convergence depth |
|-------|----------|-------------|-------------------|
| 1 | CPU / ROCm | $10^6$ | $\delta_t \gtrsim 10^{-3}$ |
| 2 | KV260 / FPGA Ising | $10^9$ | $\delta_t \gtrsim 10^{-6}$ |
| 2+ | Extropic XTR-0 (TSU) | $10^{11}$–$10^{12}$ | $\delta_t \gtrsim 10^{-9}$ |
| 3 | photonic / Ising-machine cluster | $\gtrsim 10^{13}$ | foundation-model regime |

### Sampler-Optimization Decision Record

SpecAnn rejected for Phase 3 inference-time argmin. Rationale: (a)
HUBO→QUBO reduction injects gadgets+penalties that fracture SpecAnn's spectral
homotopy path; (b) phase-transition level-crossings during training force
catastrophic cold-restarts; (c) three-paper composition
(SpecAnn+BRAIN+MCMC Layers) triggers Gadget-Induced Mean-Field Collapse (Deep
Think DT-COMPOSITION (f), 2026-05-08). Carnot retains existing
Gibbs-heuristic argmin on unreduced HUBO energy.

### Active hardware tracks (Exp 1460)

As of the 20260507 scope-reduction decision, Carnot keeps exactly three
active hardware tracks. "Active" means a milestone may spend work on the
track now without adding another speculative branch; it does not imply
that hardware execution has happened.

### 2026-07-03 Hardware Continuity Update

The current hardware state is narrower than the Exp 1460 portfolio table:

| Board | Current status | Architectural implication |
|---|---|---|
| KV260 | Near-terminal / terminal-continuity board. Exp 5201 checked it by SSH only (`ssh -o ConnectTimeout=5 -o BatchMode=yes kria true`) and recorded a hash-verified smoke with no speedup claim. | Keep as the sovereignty-story anchor for edge deployability and hardware-energy-evaluator continuity, but do not infer speedup or inspect host block devices as a KV260 precondition. |
| PolarFire | Reachable by SSH and hash-verified smoke in Exp 5201, but `polarfire_workload_validated=false`; the terminal bar remains an end-to-end Carnot dispatch run. | Opportunistic continuity only; reachability is not a terminal workload claim. |
| GateMate | Blocked on DirtyJTAG / GM1Ax IDCODE detection. Exp 5201 narrowed the failure to `jtag_protocol_level`: USB enumeration, permissions, tool version, and 100 kHz..15 MHz clock-rate hypotheses were mechanically eliminated; the leading untested physical hypothesis is cable/port/JTAG-side wiring or board power. | Keep the blocker visible, but do not burn milestones on repeated identical `openFPGALoader -c dirtyJtag --detect` runs without a new operator-side physical angle. |

The historical Exp 1460 active/deferred tables remain below as portfolio provenance; the dated row above is the current operational state.

| Active track | Current scope | Claim boundary |
|---|---|---|
| Dual RTX 3090 CUDA local SOTA runtime repair | Repair the local GGUF/llama.cpp CUDA runtime for cached Qwen/Gemma models visible in Exp 1442. | No live SOTA inference claim until a smoke run records `usable_response=true` on the target runtime. |
| KV260/FPGA Discrete SB RTL lint and simulation | Continue source-level RTL, Verilator/Icarus/Yosys lint, and simulator evidence from Exp 1451. | No KV260 board, bitfile, or latency claim until Vivado synthesis, bitfile flashing, and board commands are captured. |
| THRML/Extropic TSU compatibility simulation | Keep TSU readiness at the THRML/JAX compatibility, sampler-interface parity, and CPU-simulation layer. | No Extropic hardware access, Z1/XTR-0 execution, or TSU latency claim until an authenticated hardware run is captured. |

### Deferred hardware tracks (Exp 1460)

These tracks remain architecturally relevant but are out of active scope
until their reopen condition is met.

| Deferred track | Reason deferred | Reopen condition |
|---|---|---|
| KV260 board execution and latency claims | Vivado is absent, no bitfile was produced, and no board commands ran. | Vivado synthesis produces a bitfile, `CARNOT_KV260_BITFILE` points to it, and a KV260/PYNQ board run records real latency. |
| AMD Strix/XDNA NPU acceleration | VitisAI and IRON paths remain blocked by missing packages or wheels. | `mlir-aie` or AMD's VitisAI onnxruntime wheel is installed and a local NPU benchmark reports real speedup. |
| Extropic Z1/XTR-0 hardware execution | No local Extropic hardware or authenticated execution transcript exists. | Carnot has early-access credentials or hardware and a THRML/SDK run records model, device, latency, and sample-quality evidence. |
| Photonic or optical Ising-machine substrates | No local optical hardware or provider run exists. | A concrete photonic provider, simulator-to-hardware API, or collaborator run can evaluate Carnot Ising cases. |
| D-Wave QPU cloud experiments | Cloud QPU access is not the current blocker for repair/runtime evidence. | A specific Ising/QUBO benchmark cannot be answered by CPU, GPU, or KV260 simulation and a Leap token plus budget are available. |
| Large production FPGA boards | Production FPGA purchases do not help until the KV260 RTL path closes. | KV260 lint, synthesis, and board execution produce a measured sampler result that justifies larger fabric. |
| RX 7900 XTX Thunderbolt eGPU path | The local CUDA RTX 3090 pair is currently more ready for SOTA runtime repair. | The RTX CUDA path is exhausted or ROCm/JAX on the eGPU is connected and verified with a real Carnot benchmark. |

### Mitigations against $\tau_{\text{int}}$ blowup

The continuous-to-Ising transpiler ships three structural mitigations against autocorrelation explosion at phase transitions:

- **Gray-code visible-spin encoder** (`python/carnot/hardware/transpiler/gray_code.py`): Hamming-distance-1 between adjacent quantization cells eliminates artificial barriers from binary-encoding cliffs.
- **Persistent Parallel Tempering with replica exchange** (`python/carnot/hardware/transpiler/distill.py`): high-T mode discovery bridges to low-T precision via swap acceptance.
- **In-loop $\tau_{\text{int}}$ diagnostics** (`python/carnot/hardware/transpiler/diagnostics.py`): explicit autocorrelation tracking flags mixing degradation before contractivity is lost.

### Decentralisation-respecting consequence

This argument compounds with rule 5 (hardware portability as political requirement). Sovereign access to high-throughput EBM sampling is a *prerequisite* for sovereign Phase 3 training, not an optional accelerator. Carnot's KV260/Extropic/photonic tracks are sovereignty infrastructure on this argument.

Cross-refs:
- `docs/research-notes/zenil-alpha-verifier-derivation.md` (full derivation)
- `memory/project_zenil_alpha_grounding.md`
- `research-references.md` → "Zenil 2026 self-improvement limits"
- `openspec/change-proposals/continuous-to-ising-transpiler.md` (Phase 2 module)

## Phase-3 → Phase-7 Defence-Layer Stack

**Last reconciled:** 2026-04-29 (after a six-round Deep Think
derivation chain). Canonical reference for the active architectural
defence layers. Publication framing in
`docs/position-paper-outline.md`; per-round derivations in
`docs/research-notes/*-deep-think-*.md`.

### Stack overview

| Phase | Threat | Mechanism | Status |
|---|---|---|---|
| 3 | Static specification gaming | Rotation defence + AND-composition + transversality | Closed-form bounds |
| 4 | Concept drift | Factorized per-verifier curriculum + UCM + DVS | Closed-form bounds |
| 5 | Detection latency | Predictive Local Linear Trend UCM | Information-Action Bottleneck |
| 6 | Whip Attack + Shadow Boundary | Multi-scale half-octave ensemble + $\theta_F^*$-rejection + Manifold Substitution | Closed-form bounds |
| 7 (proposed) | Cyclic Recurrence (FIFO Churn Gap) | Continuum memory (Hope-inspired) | Pending Deep Think Round-7 |

### Key closed-form theorems (canonical)

**Round-12 (corrected) saturation** (under $Z_t < 1$ normalization):
$\delta_\infty = C_Z \cdot \|\nu_0^\perp\|$, $C_Z = \prod_t Z_t^{-1} > 1$.

**Curriculum exponential gain:** $\Delta C_Z \propto \exp(\|\nu_0^\parallel\|^2)$.

**DVS quality threshold:** $\Lambda^* = Z_{k+1}$.

**PAC-Bayes audit budget:** $K^* = \tilde{O}((d+\log(1/\delta))/Z_{k+1}^2)$.

**Information-Action Bottleneck (Phase-5):**
$\Delta_{\text{lat}}^{\min} = \dot{\rho}(\tau_{\text{action}} - \tau^*)^+ + z\sigma_{\text{pred}}(\tau^*)$.

**Optimal LLT window:** $W^* = (72 \sigma_{\hat{\rho}}^2/\ddot{\rho}^2)^{1/5}$.

**Phase-6 multi-scale parameters:**
- Spacing $b^* = \sqrt{2}$ (half-octave; dyadic leaks 68% Whip evasion)
- Per-scale confidence $z_{1-\delta_m}^* \approx \sqrt{C - 2\ln(W_m)}$ (looser at longer scales)
- Base $W_0^* = (12 z_0^2 \sigma_{\hat{\rho}}^2 / (f_s \dot{\rho}_{\max}^2))^{1/3}$

**Geometric transversality floor:**
$\theta_F^* \approx k \sigma_{\max} \sqrt{\tau_1 / \tau_{\text{mix-budget}}}$
— linear in $k\sigma_{\max}$, not inverse.

**Phase-6 saturation:**
$\delta_\infty^{\text{Phase-6}} = C_Z [\Delta_{\text{churn}} + (12 z_0^2 \sigma_{\hat{\rho}}^2 \dot{\rho}_{\max}/f_s)^{1/3} + z_{M-1}^* \sigma_{\text{pred}}(W_{M-1})]$.

### Hardware portability theorem

> *"Provided individual verifier constraint manifolds intersect
> transversally ($\theta_F > 0$), Carnot's parallel-tempered
> AND-composition architecture guarantees strictly polynomial MCMC
> sampling latency across discrete FPGA Glauber dynamics, continuous
> thermodynamic samplers, and optical photonic substrates."*

Substrate-specific deployment:

| Substrate | Max $k$ | Topology | Bit-width |
|---|---|---|---|
| KV260 / VU9P FPGA | 4–5 | Parallel PT-SB chains | 8–16 bit/chain |
| Extropic XTR-0 | 15+ | Continuous thermodynamic | Analog (no $\kappa$) |
| Photonic Ising | 15+ | Optical interference | Speed-of-light additive |

**Round-9's $k=15$ was hardware-infeasible on single-chain FPGA.**
Geodesic-convexity is *not* preserved under AND-composition;
heterogeneous strictness creates $\kappa = \sigma_{\max}/\sigma_{\min}$
ill-conditioning. Pivot: $k\leq 5$ + Manifold-Substitution + PT-SB
parallel chains on FPGA; $k=15$ acceptable on Extropic / photonic.

### Operational implications

1. **KV260 experiments target $k_{\max} = 5$** (re-scope before
   FPGA prototype tape-out).
2. **DVS enforces three acceptance criteria** ($\Lambda^*$, $K^*$,
   $\theta_F^*$).
3. **Manifold Substitution** replaces FIFO eviction when $\theta_F^*$
   check fails (zero audit inflation).
4. **UCM is multi-scale** — single-window predictive UCM is *worse
   than reactive* against slow-stealth.
5. **Curriculum schedule smoothed** near bang-bang $\sqrt{C}$ to
   avoid first-order phase transition's exponential re-mixing.

### Cross-refs

- `docs/position-paper-outline.md` — publication framing
- `docs/research-notes/concept-drift-deep-think-results.md` (Round-13)
- `docs/research-notes/round12-renormalization-deep-think-results.md`
- `docs/research-notes/dvs-quality-curriculum-deep-think-results.md`
- `docs/research-notes/predictive-ucm-deep-think-results.md`
- `docs/research-notes/and-composition-mixing-deep-think-results.md`
- `docs/research-notes/phase6-ensemble-thetaF-deep-think-results.md`
- `docs/research-notes/phase7-continuum-memory-deep-think-prompt.md` (capstone, pending)
- `docs/research-notes/nested-learning-hope-relevance.md`

## V576 Independent Capstone Evidence (2026-08-26)

**Former evidence date:** 2026-07-03. The architecture record was stale before
this reconciliation. Exp6615 now binds it to the terminal V576 row evidence.

The capstone uses a CPU-only artifact replay. It does not call an LLM. It does
not repeat a scientific experiment. Exact verifiers adjudicate source claims,
but audit completion does not create a positive science claim.

- The two-level decoding path is blocked. No eligible family reached a
  row-complete treatment comparison.
- The live invariant projector is reachable through the stored live import
  path. Its exact next-frame effect is null against both controls. This is not
  an ARC game, level, or leaderboard solve.
- The spectral k-block sampler has partial CPU software evidence and Python/Rust
  parity. It has no FPGA, TSU, PIMI, SpecAnn, or hardware-performance evidence.
- The invariant-memory lifecycle passes its stored conformance checks. The
  prospective online arm has zero held-future benefit against both controls.
  The source verdict field is disqualified because it is outside the closed
  verdict enum.

The architecture keeps oracle, archive, toy, software, hardware, and
publication boundaries separate. The Exp6615 artifact preserves missing and
blocked branches and records all same-roadmap gate contracts.

## 2026-10-11 — Planned V725 criterion and admission study

V725 stages thirteen experiments. It adapts the existing nine-input sparse energy
head to an explicitly retrospective human-factuality target. Whole-question
roles separate fitting, tuning and evaluation within the already exposed release.
The learning experiment admits fixed-size blocks of delayed feedback and compares
FIFO with randomized admission under equal capacity.

The old direct durable store accepts five inputs and34 coefficients. V725's
nine-input109-coefficient learner therefore requires its own small block
checkpoint and causal replay checks. Only atomic write/sync primitives are reused;
old recovery certification does not transfer. Native cost measurement continues
on the old qualified five-input workload as a separate deployment branch.

A supplied causal CUDA repair receipt gates the bounded mandated-Qwen canary.
ARC uses newly qualified supervisor receipts. Hardware work preserves actual
board operation limits. These are planned checks, not deployed capabilities.

## 2026-10-11 — V726 executable criterion and feedback plan

The preceding V725 section describes intentions. Only four tasks activated;
its authority mismatch blocked the scientific chain. V726 stages fourteen
matching tasks (Exp8429–Exp8442), with the full contract in
`openspec/change-proposals/research-roadmap-vNEXT.md` and staged queue in
`research-roadmap-next.yaml`. The active V725 queue is preserved.

The proposed nine-input energy head uses released human labels for exposed
retrospective decisions. Its checkpoint qualification is a separate prerequisite
for bounded online feedback. Two transactions per block seal predictions and
then commit released updates. Recovery distinguishes a sealed checkpoint from
an already committed updated block, using stable acknowledgment IDs.

Native proof reuse is deferred because the existing consumer expects a different
metric name. Complete qualified Python clocks instead support disjoint arithmetic
attribution and conditional acceleration ceilings. No ceiling certifies a native
or FPGA speedup. Current Qwen generation remains a separately gated bounded canary.
Live ARC evidence and board readers preserve their actual support and operations.
These are planned experiments; no new serving capability is deployed here.

## V730 proposed research boundary — 2026-10-13

Planned only: fourteen tasks Exp8485–Exp8498, four phases, defined by the complete
`openspec/change-proposals/research-roadmap-vNEXT.md` / `research-roadmap-next.yaml`
contract. A qualified nine-input/109-coefficient science head and13-coefficient
scalar control feed source-information and delayed proper-loss comparisons.
A separate five-input service experiment tests stable-file append publication
against the snapshot transition oracle with fsync-before-ack and full clocks.
Neither changes the production store merely by being planned.

Optional bounded Qwen3.8-27B evidence/paraphrase calls require changed CUDA
repair evidence. A model-free reachable ARC panel requires actual original-branch
coverage qualification. Board operation mapping remains an evidence reader;
KV260/PolarFire/GateMate deployment limits do not change. Independent source,
learning and service readiness gates prevent optional hardware absence from
blocking CPU science. The unconditional capstone preserves all external blocks
and unchanged G1–G4. See REQ-REPORT-V730-PLAN/STUDIES/LIVE; no new architecture
component is claimed implemented by this planning update.

## V732 proposed execution and action-effect boundary — 2026-10-14

V732 stages fourteen matching tasks, Exp8512–Exp8525. Its complete design and
queue replace V731's incomplete planning document without repairing old authority.
Original V726/V730 family readers remain the source of historical data eligibility.
The separately sealed V731 numerical methods remain unchanged. Fixed fit/tune
optimization curves are diagnostic only; test comparisons and final fits stay fixed.

The learning branch qualifies a new immutable publication before causal Brier
updates and retention measurement. Service work qualifies the explicit store
import before fresh complete append clocks. The ARC branch adds direct receipts
at the reachable supervisor application site, verifies observation parity, then
collects fresh model-free adapter-withheld episodes. Selection and actual effects
remain distinct. Optional bounded Qwen3.8 generation still needs changed CUDA
repair evidence. Board operation limits remain unchanged. These are planned
experiments; no serving behavior or hardware support is deployed by this update.

## V733 proposed decision, learning and inference boundary — 2026-10-14

V733 stages fourteen experiments, Exp8526–Exp8539, in four phases. It retains
original V732 identity-Brier and delayed proper-loss protocols after explicit
source diagnostic and independent update-accounting qualification. Original V726
heads remain the initial state for online learning and the native cost branch.
A new nine-input109-coefficient Rust residual evaluator keeps normalization and
typed policy in Python, with finite parity and counted threshold fallbacks.
Complete cached-request inference includes features, binding, policy, response
serialization and startup. It does not reuse the five-input append speed claim.

The live ARC proposal adds opt-in runtime capability eligibility without changing
curated arm order or game-specific knowledge. A matched adapter-withheld panel
measures actual disabled calls separately from progress. The bounded mandated
Qwen canary remains conditional on changed CUDA evidence. Board operation and
physical recovery limits remain explicit. These are planned studies; no new
runtime component, deployment or scientific benefit is implemented by this plan.

## Planned V738 evidence and execution boundaries — 2026-10-16

V738 stages eleven tasks, Exp8591–Exp8601. It retains the current small energy
head, resident Python/native workers and live ARC agent. An isolated runner
clock qualifies orchestration without changing numerical timing or derivatives.
An authenticated head descriptor qualifies real CPU inference provenance through
unchanged validators. Fresh scientific measurements follow those separate gates.
The V737 learning and cost artifacts remain disqualified.

The fixed delayed-feedback protocol seals predictions before updates and keeps
retention labels out of training. Complete resident costs include setup, features,
transport and shutdown. MedExpert annotation assistance and selection are audited
before any new evaluation. V737 ARC action receipts support cross-game outcome
analysis; zero resolved outcomes do not authorize a policy change or repeat panel.
The optional Qwen canary requires changed CUDA evidence and explicit current
validator custody. Board support stays operation-specific. These are planned
studies, not implementation, deployment or new scientific findings.

## Planned V741 execution and installation boundaries — 2026-10-17

V741 stages thirteen experiments, Exp8627–Exp8639, in four phases. Per-child raw
coverage snapshots qualify the existing delayed-feedback learner. The numerical
head, original causal protocol and historical failures remain unchanged.

A separate streaming lexical reducer tests complete source processing on exposed
Trivia+ data. It preserves old-domain features and does not feed a new input
representation into the learning or deployment branch. Missing judge confidence
remains missing. Complete input coverage does not certify semantic entailment.

The measured lean worker gains an opt-in installed-package entry with lazy exports.
Public import contracts and all affected integration surfaces must qualify before
fresh installed/private cost measurement. The small checkpoint retains its research
scope; packaging does not establish independent calibration. The ARC branch records
fresh real redirect horizons with unchanged actions and adapter-withheld games.
Optional CUDA generation remains conditional. Hardware costs stay operation-specific.
These are planned changes, not implemented behavior or new scientific results.

## Planned V743 execution boundaries — 2026-10-18

V743 stages fourteen experiments, Exp8653–Exp8666, in four phases. The existing
nine-input small head and fixed delayed-feedback protocol remain unchanged.
Original learning execution is partitioned into core and deadline cohorts with
separate task budgets; the complete original test and semantic union still gates
training. Source/config/input changes invalidate cross-task receipt reuse.

Streaming qualification separates historical custody-driver authority from
current execution and actual consumer coverage. Installed qualification gives
historical fixtures privately owned result inputs so cleanup preserves the
tracked-results guard. Complete-source features stay outside the current learner
and installed-cost workload. These independent gates precede fixed studies.

Actual SDK payload/context correction precedes the unchanged adapter-withheld
ARC provenance panel. Policy, horizons and solve credit remain unchanged.
Optional bounded Qwen3.8 generation requires causal CUDA evidence. Hardware
mapping uses only qualified complete costs and actual supported operations.
This is planned work, not deployed behavior or a new scientific result.

## Planned V744 execution boundaries — 2026-11-01 UTC

Milestone 2026.11.744 stages fourteen tasks, Exp8667–Exp8680. The original
39-node core and 25-node deadline cohorts run against frozen transitive source
bundles before any delayed-feedback learning. Fresh source identity, the full
64-node union and original semantic controls qualify the existing nine-input,
109-coefficient typed-decision head; no generator weights change.

An independent constructed relation study tests whether complete eight-feature
lexical evidence loses role, negation or temporal information. It does not feed
new inputs into the historical learner. The installed protocol gains a planned
bounded batch operation using its existing vectorized evaluator, with equal-work
complete costs and same-batch native speed claims kept separate.

The live ARC boundary assigns one owner to each step observation while retaining
conflict checks, original assertions and actions. A fresh adapter-withheld panel
measures horizon support and censoring, with no new solve credit. Optional bounded
Qwen3.8 generation requires changed authenticated runtime evidence. Hardware
mapping and capstone readers run independently of blocked scientific branches.
All changes here are planned; V744 implementation and results remain pending.

## Planned V745 evidence boundaries — 2026-11-01

V745 stages fourteen tasks, Exp8681–Exp8694, in four phases. Immutable report
construction qualifies fresh methods before the original frozen learning cohorts.
The existing nine-input head and delayed-feedback objective remain unchanged.
Independent future-loss and joint-retention audits qualify any learning claim.

Structured-world SQL controls expose relational information lost by lexical
features. A separate bounded Qwen canary measures source-to-record fidelity;
query execution cannot certify extraction. Installed batching reuses the current
vectorized evaluator and retains equal-work complete costs.

A CPU integer emulator tests local spline arithmetic, with host nonlinear and
storage work explicit. It changes no production numerical path. Board support
remains operation-specific. The qualified, fully censored ARC panel stays closed;
its new ledger supports one supervisor continuation decision without another run.
All items here are planned studies, not implemented capabilities or new findings.

## Planned V747 evidence boundaries — 2026-11-02 UTC

V747 stages fourteen tasks, Exp8709–Exp8722, in four phases. Invocation-owned
clocks repair the original causal publication path without replacing historical
measurement timestamps. A freshly sealed original39+25-node union releases the
unchanged delayed-feedback head study and independent future-loss/retention audit.

The eight-feature lexical collision study runs separately from the unavailable
nine-input head comparison. Structured-record verification receives explicit
valid-alternative and perturbation controls, inspired by VerifierBench and
ReLoop. A bounded Qwen3.8-27B canary measures translation fidelity only after
current runtime authority qualifies; exact query execution alone proves neither
extraction nor natural-language correctness.

Installed batching preserves original import assertions through child isolation
and reports matched complete costs. An opt-in Rust/PyO3 fixed-point kernel tests
exact parity with the qualified CPU lifecycle. Host nonlinear, dense and durable
work remains visible. Board support is operation-specific. The closed ARC panel
stays closed; a new-event reader can finish immediately with an empty-delta null.
Independent branches and unconditional readers limit cascading gate failures.
These are planned studies, not new runtime behavior or implemented capabilities.


## Planned V748 execution and cost boundaries — 2026-11-02

V748 stages fourteen tasks, Exp8723–Exp8736. Collection validates complete node
inventories before scratch allocation. Current invocation clocks and the original
39+25-node union qualify the existing nine-input delayed-feedback learner.
Scientific objectives, data, durability and retention thresholds stay fixed.

The relational branch compares two five-probe schedules, with valid alternatives
and unknown evidence. A separate48-call Qwen3.8 support-score pilot requires an
externally repaired CUDA runtime and real logits. It supplies no natural-language
extraction result or missing historical generator probabilities.

An opt-in resident PyO3 state object preserves the qualified fixed-point kernel
while reducing full-state JSON transport. Exact parity and restart precede full
lifecycle timing at equal durability. Installed inference receives non-overlapping
cost attribution, not a new throughput claim. ARC reads only new live outcomes.
Hardware support stays operation-specific. Independent branches and an
unconditional capstone preserve results when another prerequisite is blocked.
These are planned studies; no production behavior changes in this planning task.

## Planned V749 execution and feature ownership — 2026-11-02

V749 retains the nine-input, 109-coefficient learner and original delayed-label
objective. Its deadline-smoke diagnostic measures the failed child before any
repair. The original execution union can reuse normally exited child evidence
only with matching source, test, fixture and configuration identities.
Scientific learning and retention remain behind complete execution qualification.

An opt-in installed path will share one validated request feature vector between
scoring and its digest. Request-local ownership and all existing rejection
semantics precede matched Python/native timing. Separate fixed integer lifecycle
windows preserve per-feedback durability; omitted prefix costs forbid full-run
service claims. Verifier probes stay frozen before new composition-defect tests.

ARC work reads only new live outcomes. Hardware mapping targets KV260, PolarFire
and GateMate without inferring device execution. No generator weights, live ARC
policy, shared validator or conductor change is part of this plan. This describes
planned research, not a deployed capability. The twelve-task contract is in
openspec/change-proposals/research-roadmap-vNEXT.md and research-roadmap-next.yaml.

## Planned V750 execution and evidence boundaries — 2026-11-02

V750 stages fourteen tasks, Exp8749–Exp8762. Historical test inputs move to
private archived roots. New scoped qualification retains all original checks
and records repository health separately. Old disqualified primaries and
shared validators remain intact. An unprofiled control distinguishes original
deadline work from observer failure before any new learning execution.

The nine-input, 109-coefficient head and delayed-feedback protocol stay fixed.
Verifier transfer adds paired equivalent representations with independent
truth evaluation. Existing feature reuse gets new installed qualification
before matched full-process timing. Ordinary durable windows include actual
restart; constructed threshold states remain separate from natural events.

ARC work tests censoring and arm overlap on private copies of reachable
supervisor evidence. It changes no live policy. Hardware readers keep causal
learning, installed inference and ordinary-window cost boundaries separate.
KV260, PolarFire and GateMate retain their actual operation limits. This is
planned research, not a deployed change or scientific result.

## V750 reconciliation implementation — 2026-11-03

Exp8762 reuses the retained capstone driver and historical reducer. New pinned
V750 primitives supply verifier transfer/surface and complete-process feature
cost reductions. Methods custody and scheduling do not create scientific cases.
Exact authenticated health diagnostics remain separate from scoped acceptance.
Learning benefit, retention, ordinary durable costs and physical acceleration
have no admitted V750 result. Old producer bytes and quarantine decisions remain
unchanged. The V750 design is preserved in its dated archive; no next activation
or deployment is part of this change. Conductor owns ops and traceability updates.

## Planned V754 research boundaries — 2026-11-04

The thirteen-task staged plan qualifies the concrete November 4 original-child
and JSON-admission repairs under immutable V752/V753 authorities. Evidence
methods and durable-cost studies remain independent roots; GPU and ARC absence
do not block CPU learning. The original primary verdicts remain unchanged.

The new causal template store and small Gibbs energy policy freeze within-query
reads, seal predictions before delayed feedback, and commit additions between
queries. A separate consensus challenge tests shared wrong answers using new
constructed worlds. The optional Qwen3.8-27B canary is bounded generation.
Observer-qualified complete costs feed compatible-operation acceleration bounds.
This is proposed work, not an implementation change or scientific promotion.

## Planned V755 decision and adaptation boundaries — 2026-11-04

V755 stages thirteen tasks, Exp8814–Exp8826, after the qualified V754 causal
store showed no future benefit. A bounded feature/optimization diagnostic must
show a matched-budget improvement before an opt-in exactly normalized
categorical-energy objective enters the same transactional store. Within-query
state stays frozen; delayed verified labels permit between-query template and
weight commits. Generator weights and the default old objective remain intact.

A separate evidence branch seals graph-structure splits and calibration-only
threshold selection. It measures useful decisive coverage at fixed risk, with
whole-world uncertainty and explicit constructed/exact-oracle claim boundaries.
The Qwen3.8 source-span canary requires authenticated runtime changes. ARC reads
only newly admitted live supervisor outcomes and performs no hidden-game solve.

Complete adaptation cost uses parent clocks around durable work, with restart
and tail drain. Rejected component clocks cannot feed hardware fractions.
KV260, PolarFire and GateMate retain operation-specific limits; the map runs
even when another branch is blocked. Independent CPU methods have no global
CUDA or contract-producer gate. These are planned studies, not deployed changes.

## Planned V757 execution and sampling boundaries — 2026-11-05

V757 stages thirteen tasks, Exp8840–Exp8852, in four phases. Original causal-store
execution qualifies before a bounded24-stream delayed-feedback study. Frozen
and adaptive linear controls remain visible beside the categorical head. The
independent audit measures future loss, actual template use and untouched
retention. The generator and live ARC policy receive no training changes.

A fixed constructed population is frozen before independent with-replacement
calibration and evaluation draws. Certificate availability and conditional
failure remain separate from served error; the claim is limited to that
population. A separate opt-in predicate index must preserve complete witness
semantics before its full request cost is measured. Template occupancy costs
retain durable writes, restart and delayed-feedback tail drain.

New authenticated CUDA evidence gates bounded Qwen3.8 source extraction. New
applied live outcomes gate ARC analysis. Per-board mappings preserve KV260,
PolarFire and GateMate limits. The capstone accounts for every primary or skip.
These are planned studies only, not deployed behavior or scientific results.

## Planned V758 learning and installed verification boundaries — 2026-11-05

The thirteen-task plan, Exp8853–Exp8865, uses the qualified linear energy head
and causal store. Six matched arms isolate calibration, template additions and
delay. Predictions precede feedback. Untouched retention and true-label controls
must qualify alongside future loss. Generator weights remain fixed.

A separate fixed-population diagnostic gates independent rule selection and
certification at equal total label cost. Census feasibility is exposed evidence,
not a selected production rule. The installed indexed evaluator remains opt-in
and preserves exact witness, request ownership and operation-budget semantics.
Complete cold/resident and durable costs precede any native or physical claim.

Only changed authenticated CUDA evidence releases the bounded Qwen3.8 canary.
The November 5 operator suspension removes ARC tasks. Independent CPU branches
retain their own input gates. Hardware mapping and capstone readers run without
a global scientific gate. This section describes planned work only.

## Planned V760 information and cost boundaries — 2026-11-06

V760 stages thirteen tasks, Exp8878–Exp8890, in four phases. Fresh qualification
of the shipped diagnosis repair precedes genuinely distinct query structures
and equal-admission, equal-label-multiset learning controls. The existing linear
energy head and causal store remain; sealed predictions precede delayed updates.
Untouched retention and an independent audit separate correct-label value from
generic query-template activation. Generator weights remain frozen.

Independent finite-look risk certification tests label cost using explicit
family error allocation. A source/view challenge distinguishes exact visible
entailment from fidelity to complete source evidence. Complete-request clocks
must qualify their observer overhead before contributing hardware fractions;
new adaptation costs include durable commits, restart and tail drain.

Only authenticated changed CUDA evidence releases the bounded Qwen3.8 canary.
ARC tasks remain suspended. Board mapping retains KV260, PolarFire and GateMate
operation limits, and capstone readers retain missing branch evidence. These
are planned studies, not deployed behavior or scientific findings. The original
truncated V759 design and complete active queue are preserved separately.

## Planned V761 feature and evidence boundaries — 2026-11-06

The staged thirteen-task plan retains the causal template store, linear energy
head and exact witness evaluator. Two development-frozen relational features
retain explicit refutation and local binding overlap. Eight matched causal arms
separate feature information, correct labels and template admission. Prediction
sealing, delayed feedback, atomic acknowledgment and untouched retention remain.

Independent risk work adds shared final certificate tests to early stopping.
An opt-in wrapper separates record decisions, caller-owned typed-source coverage
and unknown natural-text semantics. Buffered non-overlapping phase clocks must
qualify before complete-cost attribution. Hardware mappings retain actual board
limits and unknown fractions. Optional bounded Qwen generation needs new causal
CUDA evidence. ARC remains suspended. This is planned work only; no runtime
behavior, learning gain, source fidelity or physical speedup is newly established.

## V762 proposed research boundary — 2026-11-07

Planned, not implemented: keep the signed small energy head and introduce
separate candidate/committed states, bounded released-feedback training, an
operational held-out promotion guard and immutable development anchors. Untouched
research retention never enters those guards. A development gate precedes the
fresh24-stream scientific run; durable service costs remain independently useful.

Retain the seven-policy common-final certificate and qualify only a refusal that
cannot remove any future pass under the remaining finite budget. Audit RAGTruth++
original/revised annotation dependence before an optional24-call mandated Qwen
canary. Authenticate original observer operands from retained execution bundles
before the frozen request benchmark. No new sampler, ARC work, hardware probe,
conductor change or generator training is proposed. Full design and exact13-task
contract: `openspec/change-proposals/research-roadmap-vNEXT.md`.
## V763 planned boundary — 2026-11-08

V763 proposes thirteen tasks, Exp8917–Exp8929; no new path is implemented here.
The operator-directed fifty-question graph pilot uses frozen Qwen on GPU 0 and
BFS final-answer labels. It does not create step labels or train a detector.
GPU 1 is detached. An optional natural-source canary follows actual validated
pilot inference and keeps original/revised annotation criteria separate.

The continuous-learning change is an opt-in fast/slow candidate optimizer in
the existing signed-energy memory store. It preserves delayed feedback,
promotion guards and untouched retention. The verification-cost change requests
labels only for the union of unresolved accepting policies while preserving
their original certificate decisions. The timing change moves observer
allocations outside measured requests; qualification retains the original
overhead ceiling. Historical durable costs remain distinct from new optimizer
operation counts. Hardware fractions require qualified complete-service clocks.

The full architecture, exact gates and thirteen-task execution contract are in
`openspec/change-proposals/research-roadmap-vNEXT.md`. ARC remains suspended.

## V765 planned boundary — 2026-11-09

V765 proposes thirteen tasks, Exp8944–Exp8956; this planning change implements
no runtime behavior. The graph source keeps the original shortest-distance
question but conditions random graphs on equal nonzero k2/k3 answer-set sizes.
A fresh paired depth gate precedes two independent source shards. Exact graph
truth remains separate from response-confidence features. The existing small
Gibbs/logistic calibration methods train only after corpus custody and support
qualify. Results apply to the restricted graph population, not general text.

The independent continuous-learning branch replaces signature-distance replay
with released-TRAIN-label gradient alignment in the existing signed energy
head. Candidate and committed states, delayed feedback, promotion guards,
untouched retention and exact restart remain. All prior benefit/retention
conditions remain, with an additional signature-replay contrast. Generator
weights and the suspended ARC agent remain untouched.

Whole durable-service clocks include gradient scans and compare both matched
research work and ordinary current-update service without artificial scans.
GPU/NPU batching is a possible future path; no qualified accelerator, removable
fraction or service speedup is asserted. KV 260 sampler, PolarFire CPU and
GateMate physical limits remain. The unconditional capstone preserves all
thirteen outcomes and separates methods readiness from scientific benefit.

## V766 planned evidence boundary — 2026-11-09

V766 proposes fourteen tasks, Exp8957–Exp8970, without implementing runtime
behavior. It adds raw graph context to learned energy scoring while isolating
BFS truth from inference. All 320 V765 answers become exposed development;
1024 new bounded Qwen answers have frozen calibration/test/online roles.
The graph-energy arm must beat both confidence and same-encoder logistic controls.

The continuous-learning branch updates only a two-scalar calibration adapter
from delayed real-response labels. Predictions precede feedback; development
guards, untouched retention and exact restart remain separate. The synthetic
gradient-replay mechanism stays closed under its original eleven-bound result.
Whole-service clocks include graph work, guard evaluation and durable recovery.
No Rust or accelerator speedup is assumed. The November7 ARC suspension lift
restores one opportunistic task, gated on newly supported live supervisor events.
The oracle-distinct verifier remains the north star; graph-domain gains alone
cannot establish verification where no cheap exact oracle exists.

## Planned V767 representation and evidence boundaries — 2026-11-10

The staged fourteen-task plan freezes one learned graph representation before
comparing energy and linear heads. A fixed development gate precedes fresh Qwen
collection. Original graph roles, oracle exclusion and all five detector bounds
remain intact. Small conditional head updates use sealed predictions and delayed
feedback. An online linear control joins the previous benefit/retention bounds.
Encoder, scaling and generator weights remain fixed.

AuthenHallu source access and annotation eligibility form an independent branch.
Released dialogue IDs alone do not establish usable natural-language evidence.
Complete service costs include raw graph encoding and durable feedback for both
compared model families. ARC analysis requires new supported live receipts.
These are planned experiments, not deployed behavior or new scientific results.
Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Execution proposal: `research-roadmap-next.yaml`; active V766 remains unchanged.

## Planned V768 coefficient and evidence boundaries — 2026-11-10

V768 proposes fourteen tasks, Exp8985–Exp8998. No runtime behavior changes here.
It replaces the failed hidden graph-energy head with fixed cubic basis functions
and a convex binary log-loss coefficient fit. The three historical logistic
encoders remain frozen. A converged linear comparator receives the same fitting
standard. Collection preserves all previous development criteria and adds the
optimized-linear comparison. Fresh confirmation retains five prior bounds and
adds two against that stronger control.

Continuous learning changes only fixed-basis coefficients and AdaGrad state.
Predictions precede released labels. Historical promotion guards and untouched
research retention remain separate. Numerical fit readiness can qualify online
methods even when the offline collection gate fails. Complete service costs
include graph encoding, dense anchors, guards, durable recovery and shutdown.
The operation map makes no claim that existing sampler fabric trains splines.

An independent RAGognize audit distinguishes accessible original responses from
independent label authority. Model-generated golden answers cannot be silently
promoted to human truth. The prior denied AuthenHallu access attempt remains
closed without changed authorization. ARC analysis requires new supported live
receipts. The unconditional capstone preserves absent science as terminal blocked.
Full design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed queue: `research-roadmap-next.yaml`; active V767 is unchanged.

## V769 planned evidence and learning boundary — 2026-11-11

V769 stages fourteen tasks, Exp8999–Exp9012; no runtime change is implemented.
Preserve V768's admitted convex spline and delayed AdaGrad methods. Correct the
shared producer's current-versus-cited invocation serialization, then audit
retained A observations independently and collect only the missing B identities.
The rejected Exp8990 primary remains unchanged. All seven detector bounds and
ten learning bounds remain; online temperature stays 1 under the qualified
objective, separate from offline temperature calibration. Complete service cost
includes encoding, dense guards, durable updates and recovery.

The independent natural branch audits original human RAGTruth labels, source
exposure and 600 fixed groups. It freezes a no-generation Qwen representation
pilot and matched spline/linear/lexical controls before execution. This is a
conditional source-relative test, not an automatic extension of graph evidence
or a claim that human annotations are infallible. Qwen weights remain frozen.
ARC analysis requires newly supported live outcomes. Hardware scope is unchanged.

Full design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed execution: `research-roadmap-next.yaml`. The overview's October 11
reconciliation date is historical; this addition records planning only.

## V771 planned evidence boundaries — 2026-11-11

V771 stages fourteen tasks, Exp9027–Exp9040; planning changes no runtime behavior.
Historical V767 consumer tests must use immutable original authority while keeping
their existing assertions and strict receipt checks. The graph branch reuses the
frozen V768 spline, original 1024 source identities and unchanged seven detector
and ten continuous-learning bounds after current provenance qualification.

The independent natural branch separates checkpointed source-identity acquisition
from original human-label qualification. Complete multilingual and historical
exposure joins precede the same 400-group cohort and matched Qwen-feature heads.
New annotator-disagreement sensitivities are descriptive and do not alter primary
bounds. Prediction sealing precedes delayed feedback; untouched retention labels
never enter guards or updates. Qwen weights, spline knots and live ARC policy stay
fixed. Complete CPU service costs precede any proposed accelerator implementation.
ARC analysis requires new supported live outcomes and remains opportunistic.

Design and full task contract: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Execution proposal: `research-roadmap-next.yaml`. V770 design/queue bytes are
preserved separately; the active queue and conductor are unchanged.

## V772 planned evidence boundary — 2026-11-12

The proposed milestone has thirteen tasks, Exp9041–Exp9053. Exp9028 already
qualified historical provenance; no further repair is proposed. Exp9030's
published TEST outcomes and Exp9031's already-observed B identities require a
new graph evaluation population. Preserve the admitted spline/linear states,
construct disjoint source identities and separate detector views from truth.
Both static and continuous-learning predictions seal before final TEST reduction.
The original seven detector and ten learning bounds remain fixed.

Natural-label work is two independent feasibility studies: classify retained
missing-identity responses and check original annotator/criterion authority.
Neither relaxes source closure or authorizes the deferred embedding pilot.
The online path retains delayed feedback, immutable retention, rollback and exact
resume. Complete service cost precedes any hardware recommendation. ARC analysis
requires new supported live outcomes. Qwen weights and public defaults remain fixed.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Execution proposal: `research-roadmap-next.yaml`. Full V771 design/queue bytes are
preserved separately. This reconciles the planned boundary only; the overview's
October 11 date is not a new verification of the whole runtime architecture.

## V773 planned evidence boundary — 2026-11-12

V773 stages fourteen tasks, Exp9054–Exp9067. Planning changes no runtime behavior.
The complete V772 design and queue are preserved before replacing vNEXT.

The graph source continues the same 414-object prefix after the measured rejection
sampler exhausted 20000 proposals. A fixed 100000-total/300-second limit preserves
population, roles and original seven/ten bounds. Collection cannot run before all
1024 identities and absence of responses qualify. Static and online producers seal
predictions separately; the independent reducer opens TEST truth only after both.

A separate MDH source branch authenticates original human factual-error labels,
release dates, 400 independent groups and exposure. It then freezes matched small
heads before Qwen embedding work. Archived responses are not current Qwen generation.
Graph success remains circular; only qualified human evidence may support a scoped
oracle-distinct result. Failed old Mu-SHROOM authority remains unchanged.

Continuous learning keeps the admitted five-arm delayed-update protocol. Full cost
includes guards, anchors, durable storage and recovery. No new board operation,
bitstream, generator training, product default or external publication is proposed.
ARC remains a structured new-outcome-gated slot; capstone accounting is unconditional.


### Proposed V775 boundary — 2026-11-14

The staged fourteen-task design adds a prospective trusted custodian with enforced
OS worker isolation before new graph collection. Both static and online seals must
exist before shared TEST truth is readable. A separate exposed-LPHB branch uses
frozen Qwen GGUF embeddings and small typed-decision heads. Complete/censored cost
accounting, a CPU susceptibility diagnostic and reconciliation are ungated. These
are proposed experiments, not shipped components; the exact architecture and
protocols are in `openspec/change-proposals/research-roadmap-vNEXT.md`. Independent
human generalization remains open; ARC has no new solve claim in this plan.

## Proposed V776 human decision boundary — 2026-11-15

The next plan contains fourteen tasks, Exp9096–Exp9109. It authenticates original
LPHB producer bytes from Git and retains all historical pins and exposed status.
Frozen Qwen representations feed the existing fixed-basis energy and linear heads.
A separate causal learner reserves future TRAIN groups before its initial fit;
operational CAL guards and evaluator-only TEST retention remain distinct.

The source, embedding and logit gates are independent. Static nulls can reach
complete-cost measurement. Qwen weights remain frozen; teacher-forced Yes/No
scores are predictions, never labels. Full costs include representation, guards,
durable writes and recovery. Existing sampler hardware gains no new operation
claim. Graph recollection remains closed on missing historical topology authority;
ARC stays opportunistic with no new task or solve claim. This is planned work,
not implementation or independent generalization. The old general reconciliation
date is unchanged. Full V775 design/queue bytes are preserved separately.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Execution proposal: `research-roadmap-next.yaml`; active V775 remains unchanged.

## Proposed V777 forward-evidence boundary — 2026-11-15

V777 proposes fourteen tasks, Exp9110–Exp9123; planning changes no runtime behavior.
V776 design/queue bytes are preserved. Source labels and delayed update machinery
qualified; hidden features failed padding parity and the measured judge remains
quarantined. Two scientific branches share authenticated original human roles:
mask-aware ragged hidden features and chunked teacher-forced raw-logit statistics.
Logit readiness is independent of embedding readiness. Neither generates tokens.

Explicit masks govern native token admission; pooling cannot retroactively mask
tokens already evaluated. Receipt semantics distinguish load, forward and
generation work. Raw-logit energy receives probability and offset controls rather
than a claim of physical truth. Static150 and online100 initialization stay
separate; scheduled feedback, CAL guards and TEST retention keep distinct roles.

Complete cost includes frozen-model work, all guards and durable updates. Current
Ising hardware does not implement those operations automatically. The design and
staged queue are normative; no independent generalization, Rust speedup, board
operation or ARC solve is claimed. The global architecture reconciliation date
is unchanged because this is a scoped proposal, not a whole-repository audit.

## Proposed V781 causal qualification boundary — 2026-11-16

The proposed fourteen-task milestone, Exp9166–Exp9179, first requires an observed
validation bottleneck and a demonstrated correction. Exp9153 corrected watchdog
accounting but did not identify the expensive operation. Descendant instrumentation
and controlled reproduction precede the complete unchanged validation union.
Targeted diagnostic success alone cannot authorize model work.

Qualified frozen Qwen3.8-27B forwards feed three complete 100-question shards.
Admission retains all 900 answers and separate static/online initialization views.
Five static arms and six delayed-learning arms retain their original acceptance
bounds. The audit evaluates each eligible branch independently and adds only a
descriptive Brier moment decomposition. Learning retains original pre/post logits,
durable state and real hard-exit recovery evidence.

Complete service costs retain operation-specific hardware limits. An independent
CPU ARC task tests explicit mechanic precedence in the shared selector without
claiming a live solve. Unconditional reconciliation records blocked branches.
Exposed human development evidence cannot close independent-generalization gaps.
These are planned components, not implemented results; no queue is activated.
The V780 design and queue are preserved in change-proposals. See
`openspec/change-proposals/research-roadmap-vNEXT.md` and
`research-roadmap-next.yaml` for the matching V781 contract.

## Proposed V782 validation and entropy-reference boundary — 2026-11-17

V782 stages fourteen tasks, Exp9180–Exp9193; planning changes no runtime code.
V781 design and activated queue bytes are preserved. A lazy invariant structural
predicate inside each synchronous checker invocation replaces repeated per-pair
whole-artifact scanning only if exact flag parity and original mutation controls
pass. Immutable attempt logs and observed sanitized children qualify before the
full original validation union; historical receipts never grant current credit.

Frozen Qwen3.8 forwards retain the900-answer human population, three complete
execution shards, five static arms and six delayed-learning arms. The two static
and seven learning bounds are unchanged. A secondary TRAIN-only entropy-reference
ranking comparison uses existing token statistics and does not alter primary gates.
Prediction sealing, delayed feedback, CAL guards, untouched research retention
and real hard-exit recovery remain. Complete costs retain actual hardware limits.
An independent ARC compatibility study preserves original ordering assertions and
mechanic invariance; fixtures grant no live solve. Independent human generalization
remains unproved. No active-queue change, conductor edit or publication occurs.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed execution: `research-roadmap-next.yaml`.

## Proposed V783 corpus validation and label sensitivity — 2026-11-17

V782 completed scheduling, with four tasks executed and ten skipped. The local
structural optimization passed its targeted controls but full direct-consumer
validation did not finish. ARC ordering compatibility also failed its affected
checks. Neither outcome establishes new scientific or live-solve evidence.

V783 proposes fourteen tasks, Exp9194–Exp9207. A conservative byte prefilter
visits every original corpus path and sends potential sentinel matches and JSON
Unicode escapes through the unchanged decoder/classifier. It preserves original
assertions and requires full-corpus qualification before the complete original
validation union can authorize model work. Old failure gates remain unchanged.

Frozen Qwen3.8 forward features feed the original three complete shards, static
energy heads and continuous delayed-learning service. All original scientific
bounds, feedback ordering, calibration guards and recovery conditions remain.
An independent CPU method freezes human-label ambiguity sets and exact Brier
contrast endpoints. Shared labels across repeated retention prevent artificial
extra freedom. The audit applies that method to available genuine predictions;
it cannot refit or rescue a primary result. Complete costs retain device limits.

These are proposed changes only. No runtime implementation, model inference,
queue activation or independent-generalization claim occurs during planning.
The V782 design/queue are preserved; current contracts are the V783 design and
`research-roadmap-next.yaml`. This scoped update does not attest whole-repository
architecture freshness.

## Proposed V784 replay and target boundary — 2026-11-17

V784 proposes fourteen tasks, Exp9208–Exp9221. V783 closed with two executed
administrative tasks and twelve skips. Full contract equality did not qualify
cold replay or historical consumers. The new plan binds each inherited protocol
to its original owner and isolates historical input roots before corpus and
complete forward validation. Original assertions, pins and failures remain.

The human-method branch authenticates original source custody independently of
administrative readiness. It measures which targets original annotations identify
and proves unchanged ambiguity bounds without model work. Cross-model siblings
cannot identify prompt-recoverable error categories. Missing evidence stays absent.

Frozen Qwen forward features still feed the original five static and six delayed
learning arms. All 900 answers, original roles, primary bounds, guards and recovery
remain fixed. Complete service costs precede accelerator claims. No runtime code,
generator weights, active queue or ARC behavior changes during planning. Exposed
human development evidence cannot close independent generalization. This is a
scoped proposal, not a new whole-repository architecture reconciliation.

Design: `openspec/change-proposals/research-roadmap-vNEXT.md`.
Proposed execution: `research-roadmap-next.yaml`. V783 design/queue bytes are preserved.
