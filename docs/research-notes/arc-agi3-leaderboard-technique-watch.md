# ARC-AGI-3 Leaderboard Technique Watch

Daily automated check (systemd timer `arc-leaderboard-technique-watch.timer`, see `scripts/arc_leaderboard_technique_watch.py`) for what techniques/directions the top ARC-AGI-3 leaderboard contenders are taking, so Carnot can learn from or adopt genuinely useful ideas -- see the 2026-06-20 one-off dive (`docs/research-notes/arc-leaderboard-competitive-intel-2026-06-20.md`) that this watch makes a standing daily practice instead of an occasional manual check. Sibling to `docs/research-notes/arc-agi3-news-watch.md` (rules/announcements/rank movements) -- this log is scoped to HOW top contenders are achieving their scores, not just who is leading with what number. Entries below are appended, never rewritten, per the project's never-prune documentation discipline. This log is read-only research-gathering; it does not itself decide to adopt anything -- that stays an operator/session decision.

## 2026-07-15 07:50 UTC -- check failed

CHECK_TIMED_OUT

## 2026-07-15 08:08 UTC -- NEW

- **Dinesh Kumar Thiyagarajan — current #7 at 1.50:** A team member’s public [`arc-solutions` dataset](https://www.kaggle.com/datasets/dineshkumar0705/arc-solutions) contains exact scripts keyed by game ID and level: 1,844 actions covering 97 levels across 14 public games. These include explicit `ACTION6` click coordinates and fixed action sequences. The current leaderboard submission is private, so its use there is unconfirmed. ([Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard))

  **Classification: (a) EXPLOIT/HARDCODE.** This is per-game/per-level replay logic, not a general-purpose method for unseen hidden games. No evidence establishes that it reads hidden game source.

## 2026-07-15 13:45 UTC -- check failed

CHECK_TIMED_OUT

## 2026-07-16 13:41 UTC -- checked, nothing new

## 2026-07-17 13:37 UTC -- NEW

- **暗黑AGI — current #9:** Its July 16 public notebook run matches its leaderboard submission timestamp within two seconds. The customization hook is empty: it directly runs Tufa Labs’ published Duck/TAAF bundle with Qwen3.6-27B-FP8. Newly exposed implementation detail: the Python REPL receives 4-connected object segmentation with translation-invariant hashes, containment and adjacency—not the raw numeric grid—and explicitly rejects changing border strips as likely HUD/timer state. [Notebook](https://www.kaggle.com/code/boristown/taaf-duck-harness-kaggle-share-reresubmission), [source bundle](https://www.kaggle.com/datasets/jeroencottaar/taaf-kaggle-source-share), [leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

  **Classification: (b) GENERAL-PURPOSE.** The published path operates from observations through the competition gateway; no game-source reading or per-game hardcoded actions are visible.

## 2026-07-19 13:44 UTC -- checked, nothing new

## 2026-07-20 13:43 UTC -- checked, nothing new

## 2026-07-21 13:35 UTC -- NEW

- **DhanaLakshmiMalla** newly entered the top five at **#3, 1.60**; **ippeiogawa** newly entered at **#4, 1.58**. [Current Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

- Neither entrant currently exposes submission-linked code or a technique writeup. DhanaLakshmiMalla has no public notebooks; ippeiogawa’s public notebooks are unrelated to ARC-AGI-3. Therefore, no evidence-based **(a) exploit** or **(b) general-purpose** classification—and no Carnot lever—can yet be assigned. [DhanaLakshmiMalla notebooks](https://www.kaggle.com/dhanalakshmimalla/code), [ippeiogawa notebooks](https://www.kaggle.com/ippeiogawa/code)

## 2026-07-22 13:40 UTC -- NEW

- **ippeiogawa — newly discovered ARC-3 model artifact:** A July 17 Kaggle dataset is explicitly labeled an “arc3 teacher-probe artifact” containing `Qwen3.5-122B-A10B-NVFP4`: a multimodal MoE with 122B total/10B active parameters, NVFP4 quantization, and vLLM deployment support. No public harness links it to the leaderboard submission, so it establishes an ARC-3 experimentation direction—not the score’s mechanism. [Kaggle artifact](https://www.kaggle.com/datasets/ippeiogawa/qwen35-122b-a10b-nvfp4), [model architecture](https://huggingface.co/nvidia/Qwen3.5-122B-A10B-NVFP4)

  **Classification: (b) GENERAL-PURPOSE artifact.** The published checkpoint contains no game-source reading or per-game hardcoding and is plausibly applicable to unseen games; the surrounding teacher-probe procedure remains undisclosed.

## 2026-07-23 13:40 UTC -- NEW

- **Dinesh Kumar Thiyagarajan — newly located public-game exploit artifacts.** His Kaggle dataset contains exact action arrays keyed to 14 named public games—97 levels and 1,844 actions. A separate notebook dynamically imports each game’s `.py`, searches an unscored local instance through direct `perform_action` calls, then replays the solution. No evidence links these artifacts to his current leaderboard submission, so this is not score attribution. [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [hardcoded solutions](https://www.kaggle.com/datasets/dineshkumar0705/arc-solutions), [source-reading solver](https://www.kaggle.com/datasets/dineshkumar0705/brain-v2)

  **Classification: (a) EXPLOIT/HARDCODED.** It depends on known game IDs, stored trajectories, or inspectable game source and would not transfer to a genuinely hidden game.

## 2026-07-25 13:37 UTC -- NEW

- **Dinesh Kumar Thiyagarajan (#10) — newly discovered `brain-v1` artifact.** Its `BrainV2` package implements object-centric parsing, hash-state frontier BFS, an explicit EXPLORE→MODEL→PLAN→RECOVER controller, competing mechanic hypotheses, an LLM-written executable world model backtested against observed transitions, cross-game mechanic memory, and failure reflection. **Classification: (b) GENERAL-PURPOSE components.** However, its prompt also maps known public game prefixes to mechanic classes and accepts pre-solved/analytical prefix lists. **Classification: (a) EXPLOIT/HARDCODED contamination.** No game-source reading appears in this artifact, and nothing links it to the current submission; bundled “Omega Prime” additions are explicitly disabled/unscored. [Dataset](https://www.kaggle.com/datasets/dineshkumar0705/brain-v1), [leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

## 2026-07-26 13:33 UTC -- NEW

- **New top-five entrant:** **Yuchen20** (`yuchen2066`) is now **#5 at 1.58**, tied with ippeiogawa. No submission-linked public code or ARC-AGI-3 writeup was found, so no evidence-based exploit/general-purpose classification or Carnot lever can be assigned. [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [public notebooks](https://www.kaggle.com/yuchen2066/code)

## 2026-07-27 13:35 UTC -- checked, nothing new

## 2026-07-28 13:34 UTC -- checked, nothing new

## 2026-07-29 13:38 UTC -- checked, nothing new

## 2026-07-30 13:38 UTC -- checked, nothing new

## 2026-07-31 13:40 UTC -- NEW

- **New top-five entrant:** **Andy liu** (`codinggodandyliu`, `ichuqinggaove`) is **#2 at 1.69**. No submission-linked public code or writeup was found; **exploit/general-purpose classification: unknown**. [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [member notebooks](https://www.kaggle.com/codinggodandyliu/code)

- **New top-five entrant:** **GeniusYY** (`alexyy`) is **#3 at 1.64**. No submission-linked public code or writeup was found; **exploit/general-purpose classification: unknown**. [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [public notebooks](https://www.kaggle.com/alexyy/code)

- **New top-five entrant:** **DhanaLakshmiMalla** (`dhanalakshmimalla`) is **#5 at 1.60**. No submission-linked public code or writeup was found; **exploit/general-purpose classification: unknown**. [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [public notebooks](https://www.kaggle.com/dhanalakshmimalla/code)

## 2026-08-01 13:41 UTC -- NEW

- **New top-five entrant:** **FOYSAL** (`foysalemonshanto`) is **#5 at 1.61**. The current August 1 submission is not publicly linked to code, so its **exploit/general-purpose classification is unknown**. [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [public notebooks](https://www.kaggle.com/foysalemonshanto/code)

- **Newly discovered artifact, not current-score attribution:** FOYSAL’s older public notebook—an approximately **0.41-scoring light fork** of Ashvin Singh’s agent—imports each game’s `.py` class, probes mutable scalar fields for hidden state, searches unscored game copies with BFS, then replays the solution. **Classification: (a) EXPLOIT/SOURCE-READING.** Its novel general-purpose component first replays the preceding level’s solution, then matches objects by color/area, estimates their mean centroid displacement, and translates all `ACTION6` coordinates accordingly. **Classification: (b) GENERAL-PURPOSE technique**, although this implementation verifies it through the source-reading path. [FOYSAL notebook](https://www.kaggle.com/code/foysalemonshanto/ash-s-arc-agi-3-agent-d83ab9), [upstream notebook](https://www.kaggle.com/code/ashvinsingh/ash-s-arc-agi-3-agent)

  **POSSIBLE CARNOT LEVER:** verifier-gated object-relative trajectory transfer—re-anchor a previously successful level trace to matched objects before invoking expensive LLM world-model induction.

## 2026-08-02 13:37 UTC -- checked, nothing new

## 2026-08-03 13:41 UTC -- checked, nothing new

## 2026-08-04 13:41 UTC -- NEW

- **New top-five entrant:** **Andy liu** (`codinggodandyliu`, with `ichuqinggaove`) is **#2 at 1.69**. No ARC-AGI-3 code or writeup is publicly attached. **Exploit/general-purpose classification: unknown.** [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [Andy’s notebooks](https://www.kaggle.com/codinggodandyliu/code), [teammate’s notebooks](https://www.kaggle.com/ichuqinggaove/code)

- **New top-five entrant:** **GeniusYY** (`alexyy`) is **#3 at 1.64**. Their public notebooks are unrelated to ARC-AGI-3, and no solution writeup is attached. **Exploit/general-purpose classification: unknown.** [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [public notebooks](https://www.kaggle.com/alexyy/code)

## 2026-08-05 13:34 UTC -- NEW

- **New top-five entrant:** **Lord Han Solo** (`lordhansolo`) is **#3 at 1.65**. No public ARC-AGI-3 notebook, dataset, code repository, or technique writeup was found. **Exploit/general-purpose classification: unknown.** [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [public notebooks](https://www.kaggle.com/lordhansolo/code)

## 2026-08-06 13:35 UTC -- checked, nothing new

## 2026-08-07 13:38 UTC -- NEW

- **New top-five entrant:** **Andy liu** (`codinggodandyliu`, `ichuqinggaove`) is **#2 at 1.69**. No public ARC-AGI-3 notebook, dataset, repository, discussion, or technique writeup was found. **Exploit/general-purpose classification: unknown.** [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [member code](https://www.kaggle.com/codinggodandyliu/code), [member code](https://www.kaggle.com/ichuqinggaove/code)

- **New top-five entrant:** **GeniusYY** (`alexyy`) is **#4 at 1.64**. Its public notebooks are unrelated to ARC-AGI-3; no ARC agent code, dataset, repository, discussion, or technique writeup was found. **Exploit/general-purpose classification: unknown.** [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [public notebooks](https://www.kaggle.com/alexyy/code)

## 2026-08-08 13:38 UTC -- checked, nothing new

## 2026-08-09 13:36 UTC -- checked, nothing new

## 2026-08-11 13:37 UTC -- NEW

- **New top-five entrant:** **Lord Han Solo** (`lordhansolo`) is **#3 at 1.65**. No public ARC-AGI-3 notebook, dataset, repository, discussion, or technique writeup was found. **Exploit/general-purpose classification: unknown.** [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [member code](https://www.kaggle.com/lordhansolo/code)

- **New technique disclosure:** Current top-10 team **Helmut AGI** published its **TAAF Anim Agent**. It adds:

  - An exact `(level, board-state hash, action)` no-op cache that blocks already-proven ineffective repetitions before they consume an environment action.
  - Full intermediate-animation perception: every action gets compact metadata—frame count, distinct-frame count, whether the settled board returned to its original state, transient-pixel count, and bounding box.
  - An on-demand `animation()` tool returning deduplicated, token-bounded frame-diff timelines or cropped transient frames, plus a hint when the agent remains stuck amid informative animations.
  - The reported public-game A/B was statistically null: **+1.4% mean score, p=0.92**; context cost rose **17% per action**, and only **2 of 96** informative animations were inspected. This makes selective routing crucial.

  **Classification: (b) general-purpose.** The published code consumes only frames returned by the API; no game-source reading or per-game policy hardcoding was found. [Writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/734369), [notebook](https://www.kaggle.com/code/jakobbrggen/taaf-anim-arc-agi-3-solver), [source bundle](https://www.kaggle.com/datasets/jakobbrggen/taaf-kaggle-source-anim-20260807-anim)

  **POSSIBLE CARNOT LEVER:** Promote Carnot’s existing multi-layer-frame primitive into automatic live transition evidence—cheap transient-animation metadata by default, compressed timelines only when verifier uncertainty or settle-back/no-op ambiguity warrants them.

## 2026-08-12 13:45 UTC -- check failed

CHECK_TIMED_OUT

## 2026-08-13 13:35 UTC -- NEW

- **New top-five entrant:** **cstl** (`gatamaz`, `tehnar`) is **#1 at 2.70**. No public ARC-AGI-3 notebook, dataset, repository, discussion, or writeup was found. **Exploit/general-purpose classification: unknown.** [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [gatamaz code](https://www.kaggle.com/gatamaz/code), [tehnar code](https://www.kaggle.com/tehnar/code)

- **New top-five entrant:** **BambooCopter Analytics** (`cky666`, `kilin173`, `oliverwp`, `paradox23`, `ronglinlu`) is **#5 at 1.64**. No submission-linked ARC-AGI-3 code or technique disclosure was found. **Exploit/general-purpose classification: unknown.** [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [member code](https://www.kaggle.com/cky666/code), [member code](https://www.kaggle.com/kilin173/code), [member code](https://www.kaggle.com/oliverwp/code), [member code](https://www.kaggle.com/paradox23/code), [member code](https://www.kaggle.com/ronglinlu/code)

## 2026-08-15 13:33 UTC -- NEW

- **New top-five entrant:** **Daniel Franzen** (`dfranzen`) is **#2 at 2.58**. No submission-linked ARC-AGI-3 code or writeup was found. **Exploit/general-purpose classification: unknown.** [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [public notebooks](https://www.kaggle.com/dfranzen/code)

- **New top-five entrant:** **Nikita Sorokin** (`nikitasorokin`) is **#3 at 2.10**. No public notebooks, datasets, repositories, discussions, or technique disclosures were found for this submission. **Classification: unknown.** [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [public notebooks](https://www.kaggle.com/nikitasorokin/code)

- **New top-five entrant:** **Yusaku Muroya** (`ymuroya47`) is **#4 at 1.98**. His public notebooks are unrelated to ARC-AGI-3; no submission-linked method was found. **Classification: unknown.** [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [public notebooks](https://www.kaggle.com/ymuroya47/code)

- **New top-five entrant:** **AbeLincoln1865** (`abelincoln1865`) is **#5 at 1.90**. No public ARC-AGI-3 code or technique writeup was found. **Classification: unknown.** [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [public notebooks](https://www.kaggle.com/abelincoln1865/code)

## 2026-08-16 13:31 UTC -- NEW

- **New top-five entrant:** **Fufront-RyanX-AGI-Team** (`ryanxatlasai`) is **#3 at 2.25**. No submission-linked public code or technique disclosure was found. **Exploit/general-purpose classification: unknown.** [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [public notebooks](https://www.kaggle.com/ryanxatlasai/code)

- **New top-five entrant:** **egangu** is **#5 at 2.01**. No submission-linked public code, notebook, dataset, discussion, or writeup was found. **Exploit/general-purpose classification: unknown.** [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [public notebooks](https://www.kaggle.com/egangu/code)

## 2026-08-17 13:39 UTC -- NEW

- **New top-five entrant:** **rellik13** is **#4 at 2.53**. No submission-linked public code or technique disclosure was found. **Classification: unknown.** [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

- **Fufront-RyanX-AGI-Team — newly discovered artifact:** Its public dataset contains **7,525 pre-recorded actions across 25 named public games** plus a `TraceReplayAgent` that loads the matching `{game_id}.json` and executes the fixed sequence. No evidence connects this artifact to its current hidden-game submission. **Classification: (a) EXPLOIT/HARDCODED; not transferable to unseen games.** [Dataset](https://www.kaggle.com/datasets/ryanxatlasai/arc-agi3-traces-v3)

- **Kevin E R MILLE (#6) — newly discovered public “Sophia” notebook:** A CPU-only, model-free online explorer restricts itself to declared legal actions, suppresses `ACTION7` when alternatives exist, retires action arms after eight frame-level no-ops, and chooses the least-tried action for each exact frame hash weighted by its observed effect rate with 10% random exploration. Clicks target small changed regions or one occupied cell per non-background 4×4 block, retaining 25% uniform-random coverage and preferentially revisiting responsive targets. No source reading or per-game policy hardcoding appears; linkage to the current submission is unconfirmed. **Classification: (b) GENERAL-PURPOSE.** [Notebook](https://www.kaggle.com/code/kevinermille/arc3-sophia-no-action7-v1)

## 2026-08-18 13:40 UTC -- NEW

- **New top-five entrant:** **Tanaka Ai24** is now **#5 at 2.35**. Their older public Duck derivatives add:

  - A compact action/outcome ledger—step, level, action, frame change, level change—exposed to the Python tool for detecting repeated no-ops. Its reported 25-game validation averaged 0.83, and a later kernel removed it.
  - A batch guard that stops before repeating a direction after the preceding identical move produced no visible change, plus a 60→90-second analyzer-yield allowance.

  These kernels predate the current submission, so score linkage is unconfirmed. **Classification: (b) GENERAL-PURPOSE; no source reading or per-game hardcoding.** [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [safety kernel](https://www.kaggle.com/code/tanakaai24/arc3-qwen3-6-duck-lb117-safety-v1), [trajectory kernel](https://www.kaggle.com/code/tanakaai24/arc3-qwen3-6-duck-compact-trajectory-v1)

- **Samrish B (#8) — newly discovered TAAF graft stack:** Their public notebook enables a report-only efficiency layer that detects exact net-zero round trips, ≥8-action frame stagnation, and repeated exact-state revisits, then injects quadratic action-cost pressure into the LLM prompt. It also truncates homogeneous action batches after two consecutive zero-reward no-ops with unchanged frames and legal actions. **Classification: (b) GENERAL-PURPOSE; runtime observations only.** Current-submission linkage is unconfirmed. [Notebook](https://www.kaggle.com/code/samrishb/just-resubmission-rn-working-on-experiments), [source bundle](https://www.kaggle.com/datasets/thtennant/taaf-kaggle-source-share-fork)

  **POSSIBLE CARNOT LEVER:** Add session-level cycle/stagnation pressure to generator context; Carnot’s existing filter handles individual known-dead actions but not long net-zero round trips.

  The same bundle contains—but the visible notebook does not enable—an exact-fingerprint cross-clone trace bank: one scout publishes pruned completed-level trajectories, sibling clones replay them, and replay aborts on first divergence. **Classification: (a) NO source/hardcoding; (b) CONDITIONAL—general over runtime-detected repeats, but useless on a singleton unseen game.**

  **POSSIBLE CARNOT LEVER:** A divergence-gated, run-local exact-clone plan bank could reuse solved prefixes across anonymized duplicate evaluation runs.

## 2026-08-19 13:33 UTC -- NEW

- **New top-five entrant:** **Jonathan Wang2022** is now **#3 at 2.59**. No public ARC-AGI-3 notebook, dataset, discussion, repository, or writeup was found. **Classification: unknown.** [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [public notebooks](https://www.kaggle.com/jonathanwang2022/code)

- **New top-five entrant:** **Junhua Yang** is now **#5 at 2.57**. No submission-linked ARC-AGI-3 code or technique disclosure was found. His documented ARC-AGI-1/2 DSL work does not establish the current ARC-AGI-3 method. **Classification: unknown.** [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [public notebooks](https://www.kaggle.com/junhuay/code)

## 2026-08-20 13:37 UTC -- NEW

- **The AGI Boys — newly discovered public agent variant:** Team member Roman Tamrazov’s notebook modifies the known Reki-style policy with transition-contingent replanning: queued actions are discarded after no-op, repeated-state, or level-up transitions; failed click coordinates are cached per state and repaired using deterministic ±1/2/3/5-pixel jitter; fallbacks prefer recent changed pixels and least-used non-stalling actions; timeouts trigger two cheap fallback turns. It replaces Reki’s broader structural dead-signature suppression with exact state/coordinate evidence. The notebook predates the current submission, so score attribution is unconfirmed. **Classification: (b) GENERAL-PURPOSE**—the scored path uses observations and legal-action metadata, with no game-source reading or per-game hardcoding found. [Notebook](https://www.kaggle.com/code/romantamrazov/arc-real-agi-solution), [leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

  **POSSIBLE CARNOT LEVER:** Add verifier-gated neighborhood jitter after an exact click failure; it can rescue coarse near-miss coordinates without RL or unsafe structural-class pruning.

## 2026-08-21 13:38 UTC -- NEW

- **New top-five entrant:** **Akhil Tolani** (`akhiltolani`) is now **#4 at 2.73**. No public ARC-AGI-3 notebook, dataset, repository, discussion, or technique writeup was found. **Classification: unknown**; no Carnot lever can be assigned. [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [Kaggle profile](https://www.kaggle.com/akhiltolani/code)

## 2026-08-22 13:36 UTC -- NEW

- **New top-five entrant:** **AbeLincoln1865** is now **#5 at 2.72**. No public ARC-AGI-3 notebook, repository, discussion, or technique writeup was found. **Exploit vs. transferable classification: unknown**; no Carnot lever can be assigned. [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [Kaggle profile](https://www.kaggle.com/abelincoln1865/code)

## 2026-08-23 13:37 UTC -- NEW

- **Tufa Labs — new model direction:** Dries Smit published a **Qwen3.8-27B-FP8 multimodal checkpoint** on August 18, replacing Qwen3.6 as the team’s latest visible ARC-oriented model artifact. It supports image input, adjustable reasoning effort, persistent multi-turn thinking, and block-FP8 quantization. The artifact predates Tufa’s latest submission, but no public notebook proves it powered that score. **Classification: (b) GENERAL-PURPOSE; no game-source access or per-game hardcoding.** [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [Tufa Kaggle artifact](https://www.kaggle.com/datasets/driessmit1/qwen3-8-27b-fp8-hf-017b9c7a), [model card](https://huggingface.co/Qwen/Qwen3.8-27B-FP8)

- **Akhil Tolani — new Duck/DFlash2 inference stack:** Tolani published the same Qwen3.8-27B-FP8 model family plus an ARC-specific **vLLM 0.27.1/CUDA 12.9 wheelhouse whose README explicitly adds DFlash2 draft-model support to the Duck harness**. DFlash2 drafts an entire token block in parallel, uses dynamic depthwise convolution to propagate within-block context, retains top-K candidates per position, and selects a coherent path for target-model verification. Published H200 tests report **2.67–3.43× single-request throughput** over autoregressive Qwen3.8, though this is not an ARC/RTX-6000 measurement. These artifacts predate Tolani’s current submission, but submission linkage remains unproven. **Classification: (b) GENERAL-PURPOSE; inference optimization only, with no source-reading or per-game logic.** [Wheelhouse](https://www.kaggle.com/datasets/saltb0x/arc3-vllm-wheelhouse-v0271-cu129), [Qwen artifact](https://www.kaggle.com/datasets/saltb0x/qwen3-8-27b-fp8), [DFlash2 implementation](https://github.com/vllm-project/vllm/pull/52816), [DFlash2 model/results](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)

  **POSSIBLE CARNOT LEVER:** Benchmark lossless DFlash2 speculative decoding on the RTX Pro 6000; higher local-generator throughput could buy more verifier-routed candidates and replanning turns within the nine-hour limit without adding RL.

## 2026-08-24 13:36 UTC -- checked, nothing new

## 2026-08-25 13:40 UTC -- NEW

- **Tong Hui Kang — new top-five entrant:** Now **#4 at 3.39**. His public ARC-AGI-3 repository exposes a supervised imitation policy using 384 binary features per cell: current/intermediate/level frames, six action-linked history frames, previous-level endpoints, and positional planes. Legal-action, click-color, and color-conditioned coordinate heads are trained jointly. Public ablations favor a four-block, 128-channel ConvNeXt, although the production architecture and linkage to today’s submission remain unproven. **Classification: (b) GENERAL-PURPOSE; the published code contains no game-source access or per-game branches.** [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [repository](https://github.com/tonghuikang/arc3), [feature/loss code](https://github.com/tonghuikang/arc3/blob/master/autoresearch/model.py), [ablation results](https://github.com/tonghuikang/arc3/blob/master/autoresearch/metrics_export/index.json)

  **POSSIBLE CARNOT LEVER:** Train a lightweight action-and-click imitation prior from recorded trajectories and route its top candidates into verifier search; this extends the existing frame-change predictor from clickability to complete action proposals without requiring RL.

- **Tufa Labs — newly exposed Duck implementation details:** The released Milestone-1 harness makes an object graph—not the raw grid—its primary programmatic representation: four-connected components carry translation-invariant shape/color hashes, boundaries, containment relationships, and edge adjacency. The agent maintains explicit world/goal/action models and cross-level notes, then writes BFS/DFS/beam/shortest-path searches in its sandbox and batches reliable action sequences with terminal-state guards. This is Milestone-1 code, not evidence that Tufa’s current submission is unchanged. **Classification: (b) GENERAL-PURPOSE; the runtime path exposes no game source or game-ID-specific logic.** [Duck harness](https://github.com/Tufalabs/duck-harness), [segmentation implementation](https://github.com/Tufalabs/duck-harness/blob/main/ARC3-Inference/inference/utils/segmentation.py), [runtime/search prompt](https://github.com/Tufalabs/duck-harness/blob/main/ARC3-Inference/inference/agent/prompts.py), [structured memory implementation](https://github.com/Tufalabs/duck-harness/blob/main/ARC3-Inference/inference/agent/tool_agent.py)

## 2026-08-26 13:33 UTC -- NEW

- **New top-five entrant:** **Tony G** (`junvalue`) is now **#5 at 3.17**. No submission-linked public code, notebook, dataset, discussion, repository, or writeup was found. **Exploit/general-purpose classification: unknown**; no Carnot lever can be assigned. [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [Kaggle code profile](https://www.kaggle.com/junvalue/code)

## 2026-08-27 13:39 UTC -- NEW

- **New top-five entrant:** **rfbr** (`romainfabre`) is now **#5 at 3.37**, displacing Tony G to #6. No attributable public code, notebook, discussion, repository, or technique writeup was found. **Exploit/general-purpose classification: unknown**; no **POSSIBLE CARNOT LEVER** can be assigned. [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [Kaggle code profile](https://www.kaggle.com/romainfabre/code)

## 2026-08-28 13:44 UTC -- check failed

CHECK_TIMED_OUT

## 2026-08-29 13:39 UTC -- checked, nothing new

## 2026-08-30 13:37 UTC -- checked, nothing new

## 2026-08-31 13:43 UTC -- check failed

CHECK_TIMED_OUT

## 2026-09-01 13:39 UTC -- NEW

- **New top-five entrant:** **Son Pham & Mark Barney** are now **#5 at 4.42**. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

- **New public artifact; current-score linkage is not proven:** Son Pham published a complete Duck-derived agent bundle using **Qwen3.8-Flash-Next-NVFP4**—a ~180B multimodal MoE with 512 experts/layer and top-10 routing. Its single-GPU configuration uses PLE CPU offload, TP=1, a 32K runtime context, 22 admitted sequences, and 28 concurrent game clients. [Agent/model bundle](https://www.kaggle.com/datasets/sonphamorg/arc3-flashnext-serving-part-a-v1), [model card](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4/blob/main/README.md)

- **New cross-game mechanism:** A non-blocking 29th LLM thread continuously reads the 28 gameplay agents’ current world models. Once at least three games provide new evidence, it synthesizes an atomic replacement ledger of at most six falsifiable cross-game priors. The current ledger is injected into each action prompt but stripped before that prompt enters persistent history, preventing stale duplication and context growth. **Classification: (b) GENERAL-PURPOSE.** The scored branch consumes gateway observations/actions; no game-source imports or per-game policy branches were found. Public `environment_files` are used only during non-submission offline validation. [Source bundle](https://www.kaggle.com/datasets/sonphamorg/arc3-flashnext-serving-part-a-v1)

  **POSSIBLE CARNOT LEVER:** Add an asynchronous curator that distills accepted per-game world models into a small, verifier-labeled prior ledger for later games—cross-game transfer without RL or blocking live search.

- **New animation-evidence routing:** After a five-action warm-up, the agent detects unusually long animation tails using a rolling median/MAD threshold conditioned first on level/action family and then game-wide history. It tracks 8-connected changed regions across consecutive frames, discards one-transition HUD noise without assuming a border location, interrupts action batches only for novel tails, and supplies token-bounded storyboards or agent-selected crops from up to 12 retained native frames. **Classification: (b) GENERAL-PURPOSE; no source-reading or game-specific hardcoding.** [Experiment manifest and implementation bundle](https://www.kaggle.com/datasets/sonphamorg/arc3-flashnext-serving-part-a-v1)

  **POSSIBLE CARNOT LEVER:** Trigger re-induction only on statistically novel, persistent animation tails, adding temporal evidence while keeping frame/token costs bounded.

## 2026-09-02 13:42 UTC -- NEW

- **Newly discovered artifact for current #6 Matija Ludvig (4.17); submission linkage is unproven:** His EVE ARC paper describes a non-LLM neuro-symbolic pipeline combining frame-hash BFS/DFS, reusable mechanic-class solvers, and program transfer. Its “~41%” result is 78/182 levels on the 25 public games—not hidden-leaderboard RHAE; the transfer-only public RHAE was 1.78%. The implementation is available only upon request, preventing source-access auditing. [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [paper](https://zenodo.org/records/19458465)

- **New concrete routing mechanism:** EVE trains a 305,995-parameter `1024→256→128→64→32` task encoder from scratch on 100 solved internal tasks to predict broad strategy classes. It retrieves the nearest solved task by embedding cosine similarity and transfers its executable program. A coarse seven-class representation transferred better than a 36-class version (155 versus 120 ARC-AGI-1 tasks), suggesting that broad functional similarity beats fine mechanic classification. **Classification: (b) GENERAL-PURPOSE AS DESCRIBED**—training is non-ARC, retrieval does not use domain labels, and ARC-AGI-3 search is observation/frame-based; however, unavailable source code prevents independent confirmation. [EVE ARC paper](https://zenodo.org/records/19458465)

  **POSSIBLE CARNOT LEVER:** Add a lightweight coarse-strategy embedding router that retrieves reusable executable programs before LLM induction, cheaply expanding the verifier’s candidate pool without RL.

## 2026-09-03 13:35 UTC -- NEW

- **mostik.ai — newly disclosed latent model cooperation.** WIRED reports that Mostik used its latent-handoff approach for its ARC-AGI-3 system, although the exact ARC models, harness, and code remain undisclosed. A frozen sender passes hidden states through a separately trained bridge directly into a frozen receiver; no textual message is generated between them. Their published non-ARC demonstration uses GLM-5.2 753B for prefill/reasoning and Qwen-3.5 4B for decoding; this pairing is illustrative, not confirmed as the ARC configuration. **Classification: (b) GENERAL-PURPOSE AS DISCLOSED.** No game-source or per-game mechanism is disclosed, but unavailable ARC code prevents an exploit audit. [Mostik technical disclosure](https://mostik.ai/read-more), [ARC linkage reported by WIRED](https://www.wired.com/story/russian-startup-mostik-ai-models-communication/)

  **POSSIBLE CARNOT LEVER:** Investigate a learned hidden-state advisor→generator bridge that preserves Carnot’s verifier routing while transferring richer reasoning than a text-only handoff.

- **MIKE DAN7 — newly discovered ARC-specific Duck variant; current-submission linkage unproven.** The public notebook runs Qwen3.8-27B-FP8 over the known TAAF animation-aware Duck but changes visual perception from the upstream 4× render to an 8× current-grid render: **256×256/64 visual tokens → 512×512/256 visual tokens**. It uses a 65,536-token serving context, 32,768-token agent context, and 28 concurrent game clients. **Classification: (b) GENERAL-PURPOSE.** Its scored branch uses competition-gateway observations; the visible public-game IDs belong only to offline evaluation, with no source-reading or per-game action logic. [Public Kaggle notebook and logs](https://www.kaggle.com/code/mikedan7/arc-agi-3-qwen3-8-27b-fp8-submit/log)

  **POSSIBLE CARNOT LEVER:** A/B an uncertainty-gated 512px frame view, buying finer spatial evidence only when the verifier detects perception ambiguity rather than paying the fourfold visual-token cost every turn.

## 2026-09-04 13:37 UTC -- NEW

- **Third Intelligence — newly disclosed world-model training direction; current-submission linkage unproven.** The current #2 team says it is training world models on `arc-agi-3-wm-traces`: 14.6M state/action/next-state transitions spanning human play, prior-game traces, random/scripted rollouts, mined successful trajectories, novelty/frontier-generated trajectories, and static ARC transformations. Architecture and planning code remain undisclosed. **Classification: (b) GENERAL-PURPOSE AS DISCLOSED.** No game-source reading or per-game hardcoding is shown, although unavailable submission code prevents a full exploit audit. [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [Third Intelligence disclosure](https://huggingface.co/datasets/fredericowieser/arc-agi-3-wm-traces/discussions/2), [dataset details](https://huggingface.co/datasets/fredericowieser/arc-agi-3-wm-traces)

  **POSSIBLE CARNOT LEVER:** Pretrain an action-conditioned transition proposer on the mixed trace corpus, then admit imagined transitions or plans only when Carnot’s executable verifier confirms them.

- **ARC Prize — newly published Astra harness analysis, separate from Kaggle.** The Provider Adapter maintains a continuous native conversation, preserves opaque reasoning state, and compacts long histories; the Standard harness instead relies on model-written visible notes. Across 167 game/reasoning pairs solved by both, Provider Adapter runs used 49% fewer tokens and were 3.66× faster. Astra also created compact symbolic state/plan notation and runtime-generated parsers, world models, search algorithms, and planners. **Classification: (b) GENERAL-PURPOSE.** The tools were synthesized during play; no source reading or prewritten per-game logic was reported. [ARC Prize analysis](https://arcprize.org/blog/astra), [open-source harness](https://github.com/arcprize/arc-agi-3-benchmarking)

  **POSSIBLE CARNOT LEVER:** Benchmark a persistent generator conversation with verifier-triggered compaction, preserving reasoning state while reducing repeated reconstruction and token cost.

## 2026-09-05 13:34 UTC -- NEW

- **Leaderboard change:** Daniel Franzen has re-entered the top five at **#2 with 6.66**, behind mostik.ai (7.51). No submission-linked ARC-AGI-3 code or writeup is public; his visible notebooks cover ARC 2024/2025 only. **Classification: unknown**—no exploit audit or transferable technique attribution is currently possible. [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [public notebooks](https://www.kaggle.com/dfranzen/code)

## 2026-09-06 13:38 UTC -- NEW

- **jinbo wang1 — newly discovered public implementation; current-score linkage unproven.** The current #4 team’s latest documented submission candidate is Tufa’s Duck harness with **Qwen3.8-27B-FP8, multimodal input, and 28 concurrent games**. A September 1 team playbook separately instructs members to reproduce Son Pham’s public **Qwen3.8-Flash-Next-NVFP4** bundle and then test MTP speculative decoding. The September 3 notebook that produced 5.49 is not public, so neither configuration can be attributed to that score. **Classification: (b) GENERAL-PURPOSE candidates**—their competition paths use gateway observations without game-source access or per-game branches. [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [Qwen3.8/Duck submission script](https://github.com/jinbowang1/arc-prize-2026/blob/f00713494053bd3da841829bf60219552c081c1f/kaggle_agent/duck/submit_lb9.sh), [Flash-Next reproduction playbook](https://github.com/jinbowang1/arc3-teammate-playbook/blob/e9f448013b9c9c15ba12f07cc67d5b120187a94a/README.md)

- **New general-purpose REPL mechanisms from the same team:** automatic keyboard/object probes; counter/HUD-cell suppression; color-count and object-movement ledgers; exact pixel-replay validation of model-written transition functions over every observed transition; repeated-code and three-idle-round breakers; six-exchange context truncation; and cross-game persistence of compact notes plus model-written Python analysis tools. **Classification: (b) GENERAL-PURPOSE;** the published Kaggle architecture explicitly notes that hidden games are accessed only through the scored gateway. [REPL implementation](https://github.com/jinbowang1/arc-prize-2026/blob/f00713494053bd3da841829bf60219552c081c1f/kaggle_agent/repl_agent.py), [Kaggle-path documentation](https://github.com/jinbowang1/arc-prize-2026/blob/f00713494053bd3da841829bf60219552c081c1f/kaggle_agent/README.md)

  **POSSIBLE CARNOT LEVER:** Persist verifier-tested, game-agnostic analysis functions—not merely textual hypotheses—across games, giving later inductions an executable tool library without RL training.

- **Exploit audit:** The repository’s impressive public-game perfect-score solvers are separate and non-transferable: rules were manually induced, `sc25` explicitly used white-box source reading, searches used free cloned simulators, and exact per-game solution traces are stored. **Classification: (a) SOURCE-READING/HARDCODED; do not attribute these results to the hidden leaderboard score.** [Repository methodology and limitations](https://github.com/jinbowang1/arc-prize-2026#readme)

## 2026-09-07 13:45 UTC -- check failed

CHECK_TIMED_OUT

## 2026-09-08 13:43 UTC -- check failed

CHECK_TIMED_OUT

## 2026-09-09 13:37 UTC -- NEW

- **New top-five entrant — NVARC3:** #5 at **6.17** as of September 9, 13:31 UTC. Its exact submission remains private. [Current Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

- **Newly attributable public technique lineage; current-score linkage unproven:** NVARC3 member Jean‑François Puget co-authored NVIDIA’s **AVO** ARC-AGI-3 system. It deliberately avoids an explicit programmatic world model: the agent directly consumes exact 64×64 text grids, maintains persistent evidence, and is redirected by a separate supervisor when its trajectory stagnates. No images, game rules, goals, or action descriptions are supplied. **Classification: (b) GENERAL-PURPOSE AS DESCRIBED;** no source-reading or per-game branches are disclosed, although the ARC implementation is not publicly auditable. Its reported result used Claude Opus 5 on the public games, so that exact configuration cannot explain the offline Kaggle score. [NVIDIA AVO writeup](https://developer.nvidia.com/blog/nvidia-avo-reaches-100-on-arc-agi-3-demonstrating-a-frontier-level-general-purpose-architecture-for-long-horizon-autonomous-agents/), [CPMP/J.-F. Puget identity](https://www.kaggle.com/cpmpml)

- Two other NVARC3 members, Gal Kaplun and Elad Sarafian, co-authored the public **NOOA ARC agent**: a CodeAct loop that writes syntax-checked NumPy entity/transition helpers, reloads them as executable world-model modules, and persists discoveries through associative memory or Markdown. Its anti-exploit boundary anonymizes game IDs, separates agent and harness processes, restricts generated file access, and redacts identity-bearing paths. **Classification: (b) GENERAL-PURPOSE.** The published configuration uses hosted GPT-5.5, so current Kaggle-score linkage is again unproven. [ARC community entry](https://arcprize.org/leaderboard/community), [NOOA ARC implementation](https://github.com/NVIDIA-NeMo/labs-OO-Agents/tree/main/examples/arc_agi_3)

  **POSSIBLE CARNOT LEVER:** Add an exact-grid direct-interaction fallback that proposes verifier-routed actions without waiting for executable world-model admission, targeting games where induction itself is the bottleneck.

## 2026-09-10 13:42 UTC -- NEW

- **Newly discovered Kyutai prototype; current-submission linkage unproven:** Current #6 team member Hippolyte Pilchen published an online, per-game **expert-iteration** agent. Round 1 uses hash-pruned BFS/best-first search plus a Go-Explore-style graph explorer; discovered trajectories fine-tune an action-conditioned latent dynamics/reward model. Later rounds use predicted reward to prioritize search, then exploit through hierarchical MPC: MPPI selects latent macro-action subgoals and low-level random shooting selects primitive actions. The public defaults run two search→fine-tune rounds with warm-started weights. [Current leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [public Kaggle notebook](https://www.kaggle.com/code/hippolytepilchen/fork-of-notebooka824efee1d)

  **Classification: (b) GENERAL-PURPOSE AS PUBLISHED.** The vendored implementation operates on observed frames, legal actions, rewards, and state hashes; it contains no game-source access or per-game solution branches. Its external pretrained PLDM checkpoint is not publicly auditable, and the July notebook is not proven to be Kyutai’s current scoring submission.

  **POSSIBLE CARNOT LEVER:** Add lightweight within-game supervised adaptation of a latent transition/reward model so early verifier-confirmed probes become a learned heuristic for later search and MPC.

## 2026-09-11 13:44 UTC -- NEW

- **Son Pham & Mark Barney — newly discovered public development workspace; exact current-submission linkage unproven.** The current #10 team’s best documented single-agent configuration uses Qwen3.8-27B-FP8 with a host-enforced checkpoint after eight environment actions: it returns the settled frame and unexecuted suffix so the model must re-ground before continuing. Their sampling sweep favored `temperature=1.0, top_p=0.95, top_k=20`; the equivalent NVFP4 model generated substantially more actions but scored 19.3% lower than FP8 in two public-set replicas, so it was not promoted. [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [checkpoint manifest](https://github.com/sonpham-org/arc-3/blob/c40ae7137309ae5b15981d907c37a7e4ddadedb8/harnesses/taaf-kaggle203-nocap-control/MANIFEST.md), [implementation patch](https://github.com/sonpham-org/arc-3/blob/c40ae7137309ae5b15981d907c37a7e4ddadedb8/harnesses/taaf-plain-checkpoint8/patch/taaf-plain-checkpoint8.patch), [run evidence](https://github.com/sonpham-org/arc-3/blob/c40ae7137309ae5b15981d907c37a7e4ddadedb8/scripts/export_runs_index.py)

  **Classification: (b) GENERAL-PURPOSE.** The submission path obtains games through the competition gateway; the checkpoint and sampling policy contain no game-specific branches or source access.

- **New action-efficiency ablation from the same team:** Their “no-impact” guard learns deterministic HUD/timer regions online using per-row/column change frequencies (`window=20`, `threshold=0.9`, `warmup=8`), optionally unioned with an LLM-written HUD transition function that is continually execution-verified and discarded after repeated prediction failures. An exploratory action whose masked result is unchanged immediately cancels the remaining batch. In a two-pass public-game ablation excluding `ft09`, it improved mean score from 1.046 to 1.624 and completed 21 versus 15 levels. Conversely, exposing an explicit state graph to the model regressed roughly 32% because graph reasoning raised generated tokens per action from 366 to 644; they disabled it. [Implementation and ablation](https://github.com/sonpham-org/arc-3/blob/c40ae7137309ae5b15981d907c37a7e4ddadedb8/harnesses/ffa7g/MANIFEST.md)

  **Classification: (b) GENERAL-PURPOSE.** It uses only observed frame/action transitions. The repository’s public game sources are used for offline evaluation, not by this mechanism.

  **POSSIBLE CARNOT LEVER:** Use Carnot’s existing safe HUD mask to cancel queued exploratory actions on a masked self-loop and force immediate replanning, converting detection into direct action savings.

- **Newly published training direction:** The team now maintains a 927-game practice catalog and code that reconstructs multimodal tool-use trajectories, keeps only verifier-confirmed solved levels, discards subsequent failing/flailing turns, and emits level-granular SFT records with optional recolor/noise/merge/occlusion augmentation. Their documentation explicitly says the synthetic-game→Kaggle causal loop has not yet been validated, so this is not established as contributing to the current score. [Catalog](https://github.com/sonpham-org/arc-3/blob/c40ae7137309ae5b15981d907c37a7e4ddadedb8/README.md), [pipeline description](https://github.com/sonpham-org/arc-3/blob/c40ae7137309ae5b15981d907c37a7e4ddadedb8/docs/how-this-feeds-kaggle.md), [SFT extractor](https://github.com/sonpham-org/arc-3/blob/c40ae7137309ae5b15981d907c37a7e4ddadedb8/ARC3-Inference/distill/extract_sft.py)

  **Classification: (b) GENERAL-PURPOSE PIPELINE.** It trains from agent-generated trajectories on authored practice environments, not hidden-game source.

  **POSSIBLE CARNOT LEVER:** Fine-tune Carnot’s local generator exclusively on verifier-confirmed solved prefixes from mechanics-diverse synthetic games, avoiding imitation of failed search tails.

## 2026-09-12 13:37 UTC -- NEW

- **NVARC3 — newly attributable NVIDIA DreamTeam lineage; exact current-submission linkage is unproven.** Team members Elad Sarafian and Gal Kaplun coauthored an open-source six-agent system built around three executable artifacts: observation/rendering, transition/history simulation, and reusable policies. Before each live action it commits a prediction; afterward it computes field-level errors, replays recent transitions, and routes counterexamples to the artifact’s responsible agent. The leader gates imagined rollouts on retrodiction reliability, falling back to information-seeking probes when the world model is immature. Confident action sequences can execute with lightweight per-step observer/simulator checks and early interruption. The paper reports 38.4% average public-demo RHAE and 31% fewer environment actions than its matched baseline. However, the published configuration uses hosted GPT-5.5 and Claude Opus 4.8 models, so it cannot establish what powers NVARC3’s offline Kaggle submission. [Current leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [repository](https://github.com/NVIDIA/dream-team), [paper](https://arxiv.org/abs/2605.09650), [published configuration](https://github.com/NVIDIA/dream-team/blob/main/runs/arc_agi_3/configs/offline_focused.yaml)

  **Classification: (b) GENERAL-PURPOSE.** The published competition path operates on API observations; no public-game source reading or per-game hardcoding was found.

  **POSSIBLE CARNOT LEVER:** Gate search on recent field-level retrodiction accuracy—when an executable model is insufficiently validated, issue an information-gathering probe and route its precise errors only to the responsible observation, transition, or policy component.

## 2026-09-13 13:36 UTC -- NEW

- **New top-five entrant — Ebi (`ebinan92`):** now **#2 at 8.68**, behind Tufa Labs. The scoring notebook remains private; no ARC-specific code, notebook, discussion, repository, or writeup is publicly attributable. **Classification: unknown**—source-reading/hardcoding versus general-purpose cannot yet be determined. [Current leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [public Kaggle notebooks](https://www.kaggle.com/ebinan92/code), [GitHub profile](https://github.com/ebinan92)

## 2026-09-14 13:34 UTC -- checked, nothing new

## 2026-09-15 13:35 UTC -- checked, nothing new

## 2026-09-16 13:34 UTC -- checked, nothing new

## 2026-09-17 13:40 UTC -- checked, nothing new

## 2026-09-18 13:36 UTC -- checked, nothing new

## 2026-09-19 13:31 UTC -- NEW

- **New top-five entrant:** **Matija Ludvig & Zhongwei Wang** entered at **#3 with 11.64**. No submission-linked public notebook or new technique disclosure was found; **exploit/general-purpose classification remains unknown**. [Current leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [Matija Ludvig’s public notebooks](https://www.kaggle.com/matijaludvig/code)

## 2026-09-21 13:36 UTC -- checked, nothing new

## 2026-09-22 13:39 UTC -- checked, nothing new

## 2026-09-23 13:35 UTC -- checked, nothing new

## 2026-09-24 13:38 UTC -- NEW

- **New ARC Prize technique writeup — GPT‑6 Astra, separate from Kaggle:** Astra maintains dense symbolic notes encoding objects, coordinates, inferred rules, and unfinished plans. In PRO‑LONG it dynamically creates per-game parsers, state models, search/planning tools, and small software libraries. Its Provider Adapter preserves reasoning state between requests and compacts long contexts; at equal `max` effort this raised Semi‑Private performance from **62.7% to 98.6%**, while common solved runs were **3.66× faster** and used **49% fewer tokens**. This is not Kaggle-eligible evidence because it uses a proprietary provider harness. [ARC Prize writeup](https://arcprize.org/blog/astra)

  **Classification:** General-purpose. It does not read game source or ship hardcoded game solutions; game-specific code is synthesized online from observations.

  **POSSIBLE CARNOT LEVER:** Maintain a persistent per-game local-model session/KV state with automatic compaction, alongside Carnot’s explicit world-model files—the result suggests reasoning continuity can materially outperform reconstructing context every turn. OpenAI’s documentation confirms Astra supports persisted reasoning, compaction, and prompt caching. [OpenAI model guidance](https://developers.openai.com/api/docs/guides/latest-model)

## 2026-09-25 13:34 UTC -- NEW

**New top-five entrants:** At 13:33 UTC on September 25, Kaggle’s live leaderboard placed Lord Han Solo **#1 (19.45)**, Yi-Chia Chen **#3 (18.63)**, Daniel Franzen **#4 (16.68)**, and NVARC3 **#5 (16.07)**. Tufa Labs was #2 (18.81). These entrants were absent from the July 14 top five. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

I found no public code or writeup that verifies the method behind those **current submissions**. Their game-source or per-game hardcoding status is therefore **unknown**, and there is no verified new Carnot lever to flag. The [ARC Prize blog](https://arcprize.org/blog) has no newer milestone or technique post beyond the Astra finding already reported.

## 2026-09-26 13:34 UTC -- NEW

**Newly discovered technique details:** Fususu, a member of a [current top-ten team](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), disclosed three experiments:

- A five-role LLM setup with role-specific context solved a few public games, but exceeded Kaggle’s time budget. **Classification: (b) general-purpose as described.**
- A reward model trained on perfect human play learned to imitate individual games and did not outperform direct Qwen3.8 play. **Classification: (b) general-purpose training attempt; transfer failed.**
- More than 16 concurrent model requests gave no further throughput benefit and sometimes slowed runs. **Classification: (b) general-purpose serving observation.**

These are [Fususu’s reported experiments](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/739938), **not verified details of the team’s current scoring submission**. Its source-reading or per-game hardcoding status remains unknown. None establishes a new **POSSIBLE CARNOT LEVER**.

## 2026-09-27 13:44 UTC -- check failed

CHECK_TIMED_OUT

## 2026-09-28 13:37 UTC -- NEW

**New top-five entrants:** At the September 28 check, Yi-Chia Chen, Tufa Labs, Daniel Franzen, and Tong Hui Kang had entered the top five; Lord Han Solo remained there. I found no published method tied to those teams’ *current scoring submissions*, so their source-reading status is unknown. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

**New technique details from Son Pham & Mark Barney, currently tenth:** Their public Duck-based research repo reports that prompting a local Qwen3.8-27B to reason more compactly cut tokens per action from 874 to 595 and allowed 43% more actions within the same wall clock. It **did not establish a solve-score gain**. **Classification: (b), general-purpose. POSSIBLE CARNOT LEVER:** test compact symbolic reasoning prompts for Carnot’s local generator where generation time limits exploration. [Experiment and results](https://github.com/sonpham-org/arc-3/blob/main/docs/compact-reasoning-style-experiment.md)

The team also tried LoRA training on its model’s successful traces and on human demonstrations. Successful-trace training slightly improved held-out prediction loss, but that is not a gameplay result; later human-demo and rulebook-conditioned gameplay tests did not establish a gain. **Classification: (b)** for the trace and demonstration training method. Separately, the repo contains per-game rulebooks checked against source-code lines and an experimental rulebook prompt path. **Classification: (a)** for that source-derived, game-specific path; I found no evidence that it produced the team’s current Kaggle score. [Training and rulebook record](https://github.com/sonpham-org/arc-3/blob/main/CHANGELOG.md)

**New ARC Prize writeup, outside the Kaggle competition:** The September 3 Astra report attributes a large semi-private score difference to preserving reasoning state between requests and compacting long conversations; it also documents compact symbolic game notes. **Classification: (b), general-purpose on unseen games.** This is a hosted-model evaluation, not evidence about a Kaggle submission. The [blog index](https://arcprize.org/blog) has no Milestone #2 results yet. [Astra analysis](https://arcprize.org/blog/astra)

## 2026-09-29 13:35 UTC -- NEW

**Newly discovered technique detail — Tong Hui Kang:** A [May experiment](https://blog.huikang.dev/2026/05/31/autoresearch-hackathon.html) trained an action predictor on ideal traces from modified public games, then validated it on the original games. It predicted action type, click color, and coordinate from a 384×64×64 history representation. Lower validation loss did **not** translate into play: Kang found no evidence it beat random actions even on games used for training. **Classification: (a)** the training games reused published game engine logic. This is a failed historical experiment, **not evidence about his current top-five submission**, whose method remains unpublished.

## 2026-09-30 13:42 UTC -- check failed

CHECK_TIMED_OUT

## 2026-10-01 13:42 UTC -- NEW

- **New top-five entrants, October 1:** **gng #3 (34.77)**, **markintell #4 (34.21)**, and **Rogers Johnson #5 (32.99)**. Their methods remain unpublished in the sources I found. [Live Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

New Milestone #2 releases provide concrete techniques from the previously leading contenders; organizer confirmation of awards is pending. [Release comparison](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744792)

- **Daniel Franzen — classification (b), general-purpose.** Uses **Qwen3.8-Flash-Next, AutoRound W4A16 weights, an INT4 MTP speculative draft, FP8 KV cache, and SGLang**, with 128-Ki context and ten active streams. His scheduler prioritizes games using level progress, actions and tokens spent, and estimated remaining-level value. Games retain their inference slot until history trimming forces new prefill; the final 20% of runtime increasingly favors immediate completions. Python functions persist across levels. Action batches stop on ineffective interior-board changes, avoiding false progress from shrinking border bars. He disabled Duck’s structured text-memory mechanism after negative experiments and performed no model fine-tuning. **POSSIBLE CARNOT LEVER:** scheduling generator compute across games by progress, cost, and cache residency could improve completions per GPU-hour while preserving Carnot’s verifier pipeline. [Writeup and code](https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md)

- **Lord Han Solo — classification (b), general-purpose.** Uses mixed **NVFP4/FP8 Flash-Next with built-in MTP through vLLM**. Model-written Python modules persist across levels; saving a replacement requires passing existing and newly supplied tests, and failed validation preserves the previous module. A strategy-audit prompt activates after a level consumes 25% of the game’s time allowance. [Published configuration comparison](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744792), [module-validation code](https://github.com/tonghuikang/daniel-franzen-arc-agi-3/blob/main/kaggle/lordhansolo/dataset-taaf-kaggle-source/src/ARC3-Inference/inference/agent/python_workspace.py)

- **rellik13 / sirikilohit — classification (b), general-purpose.** Pins each cleared level’s learned rule and last 30 winning actions into subsequent context. Uses object segmentation and exposes intermediate animation frames. Reports **14.49→22.53** after switching BF16 KV to FP8 and expanding history trimming from **36,864→26,624** tokens to **57,344→45,056**, with prompts and model unchanged. This is a limited-run observation with substantial reported variance. [Writeup](https://github.com/LohitSiriki/arc-agi-3-milestone2-solution/blob/main/WRITEUP.md)

For these three published inference paths, I found no game-source reading or per-game hardcoding.

## 2026-10-02 13:37 UTC -- NEW

- **New top-five entrant, October 2:** **Arnav Singh (`arnavsingh123097`) is #5 at 32.99**, displacing Rogers Johnson. I found no attributable public ARC solution; **exploit/general-purpose classification remains unknown**. [Live leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

- **Cihan Atak, current #7 — newly discovered expert pruning:** His older public notebook loads **Qwen3.8-Flash-Next-NVFP4-REAP-k448** through vLLM 0.30.0. REAP removes **64 of 512 routed experts per layer**, selected using routing-weighted activation saliency from **16.49M agent-trace tokens**. The model card reports a **7.9-GiB checkpoint reduction**; retained weights remain unchanged. The speculative MTP module retains 512 experts, requiring a separate runtime override. **Classification: (b), general-purpose model compression; no game-source reading or per-game solution branches found in the visible competition path.** This notebook is **not verified as his current scoring submission**. [Versioned notebook](https://www.kaggle.com/code/cihanatak/arc3-b32-reap-v030-kv14-c12-ctx48-r1?scriptVersionId=353864256), [pruning details](https://huggingface.co/lee-chang-93/Qwen3.8-Flash-Next-NVFP4-REAP-k448)  
  **POSSIBLE CARNOT LEVER:** Benchmark expert pruning of the local MoE generator to free GPU memory for longer context or additional candidates.

- **Cihan Atak — newly discovered animation presentation:** The same notebook automatically supplies a **chronological image contact sheet**, bounded to eight panels including the final board. Subsampling preserves original frame labels; stale sheets are stripped from outgoing requests while stored history remains intact. **Classification: (b), general-purpose processing of observed frames.** Current-score linkage remains unproven. [Implementation](https://www.kaggle.com/code/cihanatak/arc3-b32-reap-v030-kv14-c12-ctx48-r1?scriptVersionId=353864256)  
  **POSSIBLE CARNOT LEVER:** Test bounded chronological sheets when transition verification fails, supplying temporal evidence without accumulating image-heavy prompt history.

## 2026-10-03 13:37 UTC -- NEW

**New top-five entrants, October 3:** **lalalia (`lalalia9`) is #4 at 35.79**, and **Kamal Kadakara is #5 at 35.44**. [Live leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

I found no attributable public ARC implementation or technique writeup for either. **Classification remains unknown:** source-reading/per-game hardcoding versus general-purpose methods cannot yet be determined. [lalalia’s code profile](https://www.kaggle.com/lalalia9/code), [Kamal’s code profile](https://www.kaggle.com/kamalkadakara/code)

## 2026-10-04 13:36 UTC -- NEW

**New top-five entrant, October 4:** **mtg (`michaeltgao`) is #3 at 37.54**. [Live Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

No attributable public ARC implementation or technique writeup was found. **Classification remains unknown:** game-source exploitation/per-game hardcoding versus general-purpose methods cannot yet be determined. [Code profile](https://www.kaggle.com/michaeltgao/code), [GitHub repositories](https://github.com/michaeltgao?tab=repositories)

## 2026-10-05 13:42 UTC -- NEW

**New top-five entrants, October 5:** **the last dance 🕺 #3 (39.30)** and **face-of-agi #4 (37.94)**. No submission-linked method was found for the last dance; its exploit/general-purpose classification remains **unknown**. [Live leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

**face-of-agi — newly discovered September 29 implementation.** Its public milestone notebook exposes the following techniques, but linkage to today’s 37.94 submission is unverified. [Versioned notebook](https://www.kaggle.com/code/richardcsaky/arc-agi-3-milestone-2-submission?scriptVersionId=353985307)

- **ARC-calibrated expert requantization:** Requantizes Qwen3.8-Flash-Next’s routed experts onto NVFP4 using observed ARC activations and routing-weight-squared Hessians. It evaluates reconstruction error on separate games; sparsely sampled experts retain their original checkpoint weights. **Classification: (b), general-purpose calibration; no game-source exploitation found.** **POSSIBLE CARNOT LEVER:** Test task-calibrated generator quantization to reduce quantization error without RL. [Published runtime and calibration code](https://www.kaggle.com/datasets/richardcsaky/arc-arena-hero-v2-runb-runtime/versions/2)

- **INT4 KV with explicit cache admission:** Quantizes main QSA keys and values to four bits while retaining BF16 indexer caches. The configuration targets 31 active games with 130,816-token windows; each request reserves cache blocks for its prompt plus maximum completion, bounded by 90% of the measured pool. **Classification: (b), general-purpose serving.** **POSSIBLE CARNOT LEVER:** Combine lower-bit KV with measured request reservations to fit more concurrent generator candidates. [Runtime configuration and cache implementation](https://www.kaggle.com/datasets/richardcsaky/arc-arena-hero-v2-runb-runtime/versions/2)

- **Executable-state recovery after compaction:** Injects a bounded inventory of live Python functions, signatures, variables, and the last 12 action outcomes after summarization. Timed-out Python statements are interrupted while preserving interpreter state, with process termination as fallback. **Classification: (b), general-purpose memory and execution.** **POSSIBLE CARNOT LEVER:** Restore an authoritative helper inventory after compaction so world-model code remains discoverable and reusable. [Published harness implementation](https://www.kaggle.com/datasets/richardcsaky/arc-arena-hero-v2-runb-runtime/versions/2)

**Lord Han Solo — newly discovered speculative-decoding detail:** Its runtime restricts the draft LM head to a selected vocabulary while retaining the full target head for verification. It also retains recurrent-state checkpoints and partial prompt-tail state across turns. **Classification: (b), general-purpose serving.** Current-score linkage and a gameplay improvement are unproven. **POSSIBLE CARNOT LEVER:** Benchmark a smaller speculative vocabulary to make local candidate generation cheaper. [Patch specification](https://github.com/tonghuikang/daniel-franzen-arc-agi-3/blob/main/kaggle/lordhansolo/dataset-vllm-main-e975732-arc3/PATCH_IDENTITY.json)

## 2026-10-06 13:34 UTC -- NEW

- **face-of-agi — newly discovered token-based scheduling.** Its published runtime gives level \(L\) a fresh **\(2 × L × T_1\)** completion-token budget, where \(T_1\) is the tokens needed for the first clear. Reasoning counts; queue delays, tool execution and compaction summaries do not. Waiting games are prioritized by recent clears, fewer unsuccessful allocations on the current level, then level progress. **Classification: (b), general-purpose:** the hidden rerun uses gateway observations, with no game-source loading in that path. Linkage to its current scoring submission remains unverified. **POSSIBLE CARNOT LEVER:** Budget generator work in tokens and rotate stalled games, making allocations less sensitive to serving contention. [Published runtime, version 2](https://www.kaggle.com/datasets/richardcsaky/arc-arena-hero-v2-runb-runtime/versions/2)

- **Lord Han Solo — newly discovered symbolic animation perception.** Its harness collapses repeated frames, retains at most **16**, and classifies animations as **blink**, straight-line **tween**, multi-position **path**, or **other**. It tracks segmented objects by shape hash and compresses paths to eight positions. These summaries enter action results, exposing visible reactions even when the settled board is unchanged. **Classification: (b), general-purpose:** this mechanism processes observed frames without game-source access or per-game rules. Current-score linkage and a score improvement remain unproven. **POSSIBLE CARNOT LEVER:** Supply compact motion/blink evidence to world-model induction when identical before/after boards would otherwise suggest a no-op. [Animation implementation](https://github.com/tonghuikang/daniel-franzen-arc-agi-3/blob/main/kaggle/lordhansolo/dataset-taaf-kaggle-source/src/ARC3-Inference/inference/agent/animation.py)

## 2026-10-07 13:41 UTC -- NEW

- **New top-five entrant: Majkel1337 — #3, 42.66**, confirmed from Kaggle’s live leaderboard on October 7. No attributable public ARC implementation or writeup was found; **source-exploit versus general-purpose classification remains unknown**. [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), [public notebooks](https://www.kaggle.com/majkel1337/code).

- **face-of-agi — newly discovered cross-level novelty prompts.** Its published experimental `harness_v2` compares new-level objects by **color and translation-invariant shape hash** against earlier level starts and the preceding level’s final board. It identifies unfamiliar objects and prompts probes before replaying an earlier plan. A carried-over plan that finishes without clearing the level is treated as a refuted goal hypothesis. **Classification: (b), general-purpose:** this mechanism uses observed frames without game-source access or per-game rules. It is an optional research variant; current-submission use and score benefit remain unverified. [Published runtime containing `harness_v2.py` and `new_elements.py`](https://www.kaggle.com/datasets/richardcsaky/arc-arena-hero-v2-runb-runtime/versions/2).

  **POSSIBLE CARNOT LEVER:** Trigger verifier-confirmed probes of newly appearing objects before transferring a previous level’s model or plan, catching changed mechanics before wasting actions.

## 2026-10-08 13:37 UTC -- NEW

- **Newly identified top-five team: dreach.ai — #5, 39.11**, confirmed on October 8. No attributable public ARC implementation or technique writeup was found. **Classification: unknown**—game-source exploitation versus general-purpose methods remains unresolved. [Live leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard).

- **face-of-agi, now artificialagencylab.com — newly discovered compression variant.** Its published runtime combines **37.5% layer-aware expert pruning**, ranked by observed routing-weight mass, with **three-bit expert weights and FP8 scales per 16 weights**, packed through Humming’s W3A16 backend. **Classification: (b), general-purpose model compression**; these mechanisms contain no game-source reading or per-game rules. The manifest explicitly says **“prepared-not-launched”** with no smoke test; current-submission use and score benefit remain unverified. [Runtime, version 4](https://www.kaggle.com/datasets/richardcsaky/arc-arena-hero-v2-blocks2-p37-int3-runtime/versions/4), [expert checkpoint](https://www.kaggle.com/datasets/richardcsaky/arc-expert-int3-g16-v1).

  **POSSIBLE CARNOT LEVER:** Benchmark three-bit expert packing combined with layer-aware pruning to free GPU memory for more generator candidates or longer contexts.

## 2026-10-09 13:40 UTC -- NEW

**artificialagencylab.com — newly discovered context-revision memory.** Its earlier FACE-OF-AGI implementation uses a separate text-only “historizer” to summarize how goals, mechanics, policy, history, and other guidance evolved—including changes in confidence and replaced assumptions. An updater combines that summary with observed transitions to rewrite a context bounded to 12,000 characters. Model weights remain fixed. [Role architecture](https://github.com/ricsinaruto/artificial-agency/blob/main/doc/architecture/software/models/roles.md), [updater instructions](https://github.com/ricsinaruto/artificial-agency/blob/main/src/face_of_agi/models/updater/instructions/agent_game_context_updater_prompt.md).

**Classification: (b), general-purpose.** The published Kaggle path uses gateway observations without game-source reading or per-game rules. This is June-submission lineage; use in the current scoring submission remains unverified. [Gateway implementation](https://github.com/ricsinaruto/artificial-agency/blob/main/src/face_of_agi/runtime/kaggle.py).

**POSSIBLE CARNOT LEVER:** Test verifier-grounded summaries of belief revisions during compaction to preserve why earlier mechanic hypotheses were discarded.

## 2026-10-10 13:34 UTC -- NEW

**artificialagencylab.com — newly discovered negative results** in its June-era [FACE-OF-AGI report, §§4.3.4–4.3.5](https://github.com/ricsinaruto/artificial-agency/blob/main/doc/public%20report.pdf). Linkage to its current submission remains unverified.

- **Reusable specialist roles:** A supervisor created, revised, and deleted roles for navigation, color reasoning, object tracking, and failure detection, then reused them across games. The authors observed **no useful cross-game transfer** and abandoned the approach. **Classification: (b), general-purpose as described.**
- **Separate exploration/exploitation agents:** A history module selected which agent should act based on recent behavior. This **did not clearly outperform a single agent** and was abandoned. **Classification: (b), general-purpose as described.**

Neither described mechanism depends on game-source access or hardcoded per-game solutions.

## 2026-10-11 13:34 UTC -- NEW

**Son & Mark & Ronen — newly discovered techniques from a [current top-ten contender](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard).** These are public research artifacts; attribution to its current scoring submission remains unverified.

- **Train the speculative draft while freezing the main generator.** The published notebook documents retraining only dense MTP tensors on the target model’s gameplay traces, leaving experts, embeddings, and output head unchanged. It reports **6.4% higher draft acceptance and 5.6% higher token throughput** on GCP. The trained checkpoints are private. **Classification: (b), general-purpose serving as described; no game-source reading or per-game policy rules in this mechanism.** [Published notebook](https://github.com/sonpham-org/arc-3/blob/a5fe8f114d1c7782c282a52d6ac9776cd5a4a05f/kaggle/level-start-sprint/arc3-level-start-sprint.ipynb)

  **POSSIBLE CARNOT LEVER:** Train a speculative draft on Carnot’s verifier-loop traces to accelerate candidate generation without RL or changing the main generator.

- **Cache the CPU tool path.** Its `toolfast` patch caches serialized history entries and frame payloads, avoids reparsing state just written by the same process, and reconstructs numeric grids lazily from text. The notebook documents the original per-action overhead growing from **0.12 seconds around 50 actions to 1.35 seconds around 500**. **Classification: (b), general-purpose processing of observed frames/history; no source exploitation or per-game rules.** [Implementation](https://github.com/sonpham-org/arc-3/blob/a5fe8f114d1c7782c282a52d6ac9776cd5a4a05f/kaggle/level-start-sprint/arc3-level-start-sprint.ipynb)

- **Newly located July negative result: prediction checking alone failed.** Qwen ignored optional `predict()` entirely across 1,750 actions. A prescriptive prompt produced 1,346 predictions, but scored **1.19 versus 1.44 for the control**, excluding `ft09`. Both variants were single runs. **Classification: (b), general-purpose observation-based prediction checking.** [Experiment record](https://github.com/sonpham-org/arc-3/blob/f099995626b2db36f9518b27ee38f9bf37d89647/harnesses/predict-check/MANIFEST.md)

## 2026-10-12 13:32 UTC -- NEW

**Son & Mark & Ronen — newly discovered negative model result.** Son Pham reports that fitting DeepSeek Flash onto an RTX PRO 6000 required **quantization and expert pruning**, yet its token efficiency remained below Flash-Next. No numerical comparison or gameplay scores were disclosed; this experiment is not verified as part of the current scoring submission. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742788)

**Classification: (b)** for the described general-purpose compression and serving techniques. The complete experiment code is unpublished, so its broader game-source access or per-game hardcoding status remains unverified.

## 2026-10-13 13:39 UTC -- NEW

**ARC Slayers — new training disclosure, October 12–13.** Member `dzjiann` reports trying **SFT and RL on Qwen3.8-Flash-Next**, encountering training instability; **Qwen3.8-27B trained successfully but scores improved slowly**. No numerical comparison or connection to the current scoring submission was disclosed. [Discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/748593)

Their concrete memory-saving stack is **4-bit QLoRA + FSDP2 + PLE CPU offload**, reportedly enabling Flash-Next fine-tuning on **two 96GB GPUs**. [Implementation disclosure](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/748593#3537857)

**Classification: (b)** for the general-purpose training stack. Training-data provenance and the complete submission’s source-reading/per-game hardcoding status remain unverified.

**POSSIBLE CARNOT LEVER:** This stack offers a concrete route to offline supervised adaptation of Carnot’s local MoE generator; a gameplay benefit remains unproven.

## 2026-10-14 13:38 UTC -- NEW

**ARC Slayers — newly discovered inference configuration.** Member `keithtyser`’s public fork uses **three-token MTP speculative decoding**, **32K context**, and a **5-GiB BF16 KV cache**, with prefix caching disabled. It queues **28 game clients** while admitting only **eight vLLM sequences**. These settings are visible in the [published execution log](https://www.kaggle.com/code/keithtyser/duck-qwen3-8-flash-next-nvfp4-mtp/log?scriptVersionId=346399440).

**Classification: (b)** for these general-purpose serving techniques; they require no game-source access or per-game rules. The [notebook](https://www.kaggle.com/code/keithtyser/duck-qwen3-8-flash-next-nvfp4-mtp) describes serving-only changes with Duck’s policy unchanged. Linkage to ARC Slayers’ current scoring submission and a measured gameplay benefit remain unverified.

## 2026-10-15 13:32 UTC -- checked, nothing new

## 2026-10-16 13:37 UTC -- NEW

**Son & Mark & Ronen — newly discovered loading optimization, published September 27.** Their SGLang package supports loading ten original **FP8 PLE embedding shards** instead of BF16 copies. The dataset description reports **about 51 GB less checkpoint I/O**, with no conversion required. [Public artifact](https://www.kaggle.com/datasets/sonphamorg/arc3-flashnext-ple-fp8-v1), [provenance receipt](https://www.kaggle.com/api/v1/datasets/download/sonphamorg/arc3-flashnext-ple-fp8-v1/ple-fp8-receipt.json).

**Classification: (b)** — general-purpose model serving; this mechanism requires no game-source access or per-game rules. Linkage to their current scoring submission and a measured gameplay benefit remain unverified.

**POSSIBLE CARNOT LEVER:** For a Flash-Next generator deployment, native FP8 embedding loading could reduce startup I/O within Kaggle’s fixed runtime.

## 2026-10-17 13:36 UTC -- NEW

**復活の混テキスト — newly discovered historical code from member Tanaka Ai24.** The August 5 “Pathfinder v2” notebook implements a **Dijkstra transfer → beam search → IDA* → BFS → A* → MCTS** cascade, then injects solver-generated demonstrations into prioritized replay for CNN training. [Versioned notebook](https://www.kaggle.com/code/tanakaai24/arc-agi-3-pathfinder-v2?scriptVersionId=340313144)

**Classification: (a), source-dependent exploit.** It locates and imports game `.py` files, clones the real engine for search, and probes hidden fields for state hashing. This path requires game internals unavailable through observation-only play. It is older experimental code; no evidence links it to the team’s current top-ten scoring submission. [Published source](https://www.kaggle.com/kernels/scriptcontent/340313144/download), [current leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

## 2026-10-18 13:32 UTC -- checked, nothing new

## 2026-10-19 13:35 UTC -- NEW

**New merged top-five contender: Team Turducken**, currently **#3 at 52.82**. ARC Slayers and Son & Mark & Ronen merged on October 18 into a seven-member team. [Team announcement](https://arc.markbarney.net/news#2026-10-18-arc3-superteam-merger-official), [current Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard).

No newly disclosed technique is tied to its current scoring submission; **source-exploit versus general-purpose classification remains unknown**.

## 2026-10-20 13:33 UTC -- checked, nothing new

## 2026-10-21 13:33 UTC -- checked, nothing new

## 2026-10-22 13:31 UTC -- checked, nothing new

## 2026-10-23 13:34 UTC -- checked, nothing new

## 2026-10-24 13:32 UTC -- checked, nothing new

## 2026-10-25 13:34 UTC -- checked, nothing new

## 2026-10-26 13:31 UTC -- check failed

CODEX_EXIT_1: 
web search: site:kaggle.com "richardcsaky" "arc" "October" ...
mcp: codex_apps/github.search_repositories started
mcp: codex_apps/github.search_repositories (failed)
web search: 
web search: site:github.com/tufalabs "ARC" "Duck" ...
web search: 
web search: site:kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion after:2026-10-19 ...
ERROR: Selected model is at capacity. Please try a different model.
ERROR: Selected model is at capacity. Please try a different model.
tokens used
85,698


## 2026-10-27 13:35 UTC -- checked, nothing new

## 2026-10-28 13:30 UTC -- NEW

**New top-five entrant: yktori — #5 at 51.04**, in the October 28, 08:18 EDT [Kaggle standings mirror](https://arc.markbarney.net/arc-leaderboards).

No submission-linked public code or technique writeup was found. **Classification: unknown**—insufficient evidence to distinguish game-source exploitation/per-game hardcoding from a general-purpose method.

## 2026-10-29 13:34 UTC -- checked, nothing new

## 2026-10-30 13:30 UTC -- checked, nothing new

## 2026-10-31 13:33 UTC -- checked, nothing new

## 2026-11-01 14:32 UTC -- checked, nothing new

## 2026-11-02 14:35 UTC -- checked, nothing new

## 2026-11-03 14:30 UTC -- checked, nothing new

## 2026-11-04 14:38 UTC -- NEW

- **Grigoriy Zatravkin & co — (b), general-purpose:** Runs **400 experts for six hours, then restores 512** as fewer games remain active. The author reports **50→54** from this change. Restoration hot-swaps weights while shrinking the KV pool. INT4 K/V supports 110 concurrent games. [Disclosure](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/755202#3548986), [hot-swap detail](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/755202#3549315).  
  **POSSIBLE CARNOT LEVER:** Restore full generator capacity as concurrency falls, allocating higher-quality inference to remaining difficult games without RL.

- **xz — (b), general-purpose:** Reports **80K context** as optimal. FP8 input projections degraded performance less than FP8 output projections; expert pruning lost roughly as much token efficiency as it gained throughput. [Context finding](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/755202#3548993), [precision findings](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/755202#3549336).  
  **POSSIBLE CARNOT LEVER:** Test selective FP8 conversion while preserving output-projection precision.

- **Team Turducken — (b), general-purpose:** Son Pham discloses **32 parallel streams and 2,350 tokens/second, including prefill and decode**. Its harness remained close to Duck, principally adding agent-written notes. He reports that some speed improvements reduced token quality on later levels. [Disclosure](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/755202#3549070), [throughput clarification](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/755202#3549413).

- **Tufa Labs and NVARC3 — (b), general-purpose model use:** Both confirm their selected ARC-AGI-3 submissions use pretrained models **without additional training**. Tufa reports limited post-training success with 27B models and none with Flash. [Tufa disclosure](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/755217#3549446), [ARC-AGI-3 confirmations](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/755217#3549455).

These classifications cover the disclosed mechanisms, which require neither game-source access nor per-game hardcoding. Complete-submission exploit status remains unverified.

## 2026-11-05 14:40 UTC -- NEW

**Yi-Chia Chen — new November 4 solution disclosure:**

- **(b), general-purpose compression:** Prunes Flash-Next from **512→320 experts**, uses INT3 weights/FP8 activations, then distills the unpruned teacher’s **top-32 logits**. **POSSIBLE CARNOT LEVER:** Recover compressed-generator quality without RL. [Writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/755795)

- **(b), general-purpose serving:** Stores full KV history in host RAM, retaining hot regions on GPU; NVFP4 KV supports an **11.7M-token effective pool**. **POSSIBLE CARNOT LEVER:** Retain more concurrent candidate histories. [Implementation description](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/755795)

- **(b), general-purpose speculative decoding:** Initializes DFlash from existing MTP weights; acceptance length reaches **3.06 versus 2.17** after 1,000 training steps. **POSSIBLE CARNOT LEVER:** Improve draft initialization. [Training comparison](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/755795)

- **(b), general-purpose stall recovery:** After **45 minutes** on one stage, a read-only reviewer inspects workspace/history and suggests changes. **POSSIBLE CARNOT LEVER:** Diagnose stalled searches selectively. [Harness description](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/755795)

- **(b), general-purpose RL handoff:** Runs the distilled base for **six hours**, then GRPO-trained weights for **three**. Reports better difficult-stage solving, but successful runs exceeding human action counts increased **16%→26%**. [Training and switching details](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/755795)

Not independently checked: complete code or causal gains. These mechanisms require no source exploitation; whole-submission exploit status remains unverified.

## 2026-11-06 14:35 UTC -- checked, nothing new

## 2026-11-07 14:32 UTC -- checked, nothing new

## 2026-11-08 14:38 UTC -- NEW

**The last dance — [November 6 disclosure](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-7-short-overview):**

- **(b), general-purpose memory:** Compacts discarded turns into code, actions, outcomes and reasoning tails; preserves recent turns verbatim, Python state and winning frames. Model-written summaries returned nothing usable about one-third of the time. **POSSIBLE CARNOT LEVER:** Preserve a structured history of executable code and observed outcomes through context cuts.

- **(b), general-purpose perception:** Repeats a per-turn instruction to obtain counts, coordinates and differences through Python. Authors report stronger effects than system-prompt guidance. **POSSIBLE CARNOT LEVER:** Reinforce programmatic measurement with every observation.

- **(b), general-purpose compression/serving:** REAP calibration weights prefill/decode traffic **65%/35%**, retaining **320 main-model experts and 256 draft experts**. Verifying drafts from one recurrent state, then replaying accepted tokens, reportedly adds **13% KV capacity and 15% throughput**. Lowering `top_p` from **0.95→0.75** accelerated long-response decoding about **8%**.

- **(b), general-purpose negative results:** Three executable world-model approaches—population evolution, maintained state programs, and simulator-plus-planner—fit recorded transitions but cleared no more levels. Asking for fewer actions reduced actions **22%**, but also reduced level completion.

**Grigoriy Zatravkin & co — newly located details from its [November 4 release](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/main/WRITEUP.md):**

- **(b), general-purpose pruning:** At 400 experts, router-usage selection measured KL divergence **0.0204**, versus **0.0481** for weight-saliency selection. In an offline comparison, including multimodal calibration traffic reduced redirected prompt routing **3.25%→1.77%**. **POSSIBLE CARNOT LEVER:** Calibrate generator compression on actual multimodal verifier-loop traffic.

- **(b), general-purpose session reuse:** Checks decoded reply text and includes image identity in cache matching, falling back to the client’s complete history on mismatches. Token-only matching had allowed one game to resume another game’s session. **POSSIBLE CARNOT LEVER:** Add image-aware consistency guards when retaining candidate inference state.

- **(b), general-purpose quality finding:** INT8 recurrent-state quantization measured just **1.01× the reference KL noise floor**, yet roughly tripled replies terminating inside reasoning. It was disabled in the selected submissions. **POSSIBLE CARNOT LEVER:** Evaluate serving changes through tool completion and gameplay alongside token-level drift.

Not independently reproduced; classifications cover disclosed mechanisms. Complete-submission source-reading and hardcoding status remains unverified.

## 2026-11-09 14:34 UTC -- NEW

**Grigoriy Zatravkin & co — newly located details from its November 4 release, absent from the previous report:**

- **(b), general-purpose attention-guided caching:** Uses the sparse-attention indexer’s approximately **2,048 selected KV rows** to populate a **12,288-row GPU cache per session/layer**. Recorded-trace LRU misses were **6.6%**, versus **4.8%** for an oracle; frequency-based eviction did no better. These mechanisms require no game-source access or per-game rules. [Details, §4.3](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/main/WRITEUP.md#43-a-host-ram-kv-tier-whose-hot-region-is-filled-by-the-models-own-attention)  
  **POSSIBLE CARNOT LEVER:** For a sparse-attention generator, size GPU cache residency from actual attention selections to retain longer verifier histories.

- **(b), general-purpose scheduling:** Holds pending prompt processing while other sessions decode, releasing it at **90% of available token capacity**, when accumulated waiting cost exceeds a live-fitted processing overhead, or after **10 seconds**. The selected serving configuration enables this policy; its isolated gameplay benefit was not established. No game-source access or per-game rules are involved. [Implementation](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/main/serving/prefill_hold.py)  
  **POSSIBLE CARNOT LEVER:** Batch prompt processing across concurrent candidate searches to reduce interference with ongoing generation.

- **(b), general-purpose negative result:** “Trim holes” deleted middle-history attention-cache entries without recomputing recurrent state, retaining removed information and accumulating rotary-position gaps. One paired rehearsal favored clean recomputation **68.3 versus 64.0 levels** at equal token budgets; evidence was marginal (**one-sided p=0.06**). The shortcut was disabled in final bundles. [Details, §6](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/main/WRITEUP.md#6-scheduling-for-agent-traffic)

Measurements were not independently reproduced; complete-submission source-reading and hardcoding status remains unaudited.

## 2026-11-10 16:09 UTC -- NEW

- **Tufa Labs — (b), general-purpose world-model tooling.** Its new ablation study estimates that making world models mandatory loses **3.5 ± 2.0 points**, while removing them loses **2.7 ± 2.1**, relative to optional use (95% CIs). These are regression estimates from **108 simulated competition runs**, using public/custom games. The mechanism uses models induced during play, without game-source access or fixed per-game rules. [Ablations](https://tufalabs.github.io/arc-writeups/supplementary/arc3_ablations/arc3_ablations.html)

- **Tufa Labs — (b), general-purpose executable perception.** Compresses observed frame changes and animations into Python edit scripts, choosing compact descriptions and executing assertions that verify reconstruction against the pixels. This requires observations rather than game source or per-game logic. **POSSIBLE CARNOT LEVER:** Give induction exact, executable visual deltas to reduce spatial transcription errors. [Implementation specification](https://tufalabs.github.io/arc-writeups/supplementary/harness_framediff/harness_framediff.html)

- **Tufa Labs — (b), general-purpose learned pruning.** Beyond REAP, learns individual expert-retention weights through teacher distillation, reducing **307 experts to 205 on average**, distributed unevenly across layers (**108–268**). Routers and rank-8 LoRA adapters on shared experts/attention train together; routed-expert weights remain frozen. Training uses gameplay traces, without source-dependent rules. **POSSIBLE CARNOT LEVER:** Learn where compression is tolerable instead of pruning every generator layer equally. [Training and serving details](https://tufalabs.github.io/arc-writeups/supplementary/throughput_and_serving/throughput_and_serving.html)

- **Majkel1337 — (b), general-purpose restart memory.** After **135K generated tokens without clearing a level**, resets the level and restores its starting conversation, notes, files and trackers. Each retry receives previous attempts’ failure summaries; at most two restarts occur. No game-source access or per-game rules are described. **POSSIBLE CARNOT LEVER:** Restart stalled induction from a clean checkpoint while retaining verified counterexamples. [Final writeup, §3.1](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794070358037)

- **Majkel1337 — (b), general-purpose compaction.** Rewrites structured notes, then retains recent whole turns—including the notes-rewrite turn’s reasoning—within **60%** of its context budget. The author reports worse scores when that reasoning is removed. No source-specific logic is described. **POSSIBLE CARNOT LEVER:** Test preserving the compaction turn’s reasoning, which Carnot’s current tool loop discards. [§2.3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794070358037)

- **Majkel1337 — (b), general-purpose scheduling.** Reassigns model sessions at compaction boundaries; waiting levels receive priority `w × 0.5^((t / 256K)²)`, using scoring weight and cumulative tokens across retries. No source access or per-game rules are needed. **POSSIBLE CARNOT LEVER:** Rotate stalled searches when their contexts already require recomputation. [§3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794070358037)

Results were not independently reproduced; complete submissions were not audited for source exploitation.

## 2026-11-11 14:36 UTC -- NEW

Newly located details from **Grigoriy Zatravkin & co’s released solution**:

- **(b), general-purpose attention profiling.** Logs the sparse-attention indexer’s selected tokens and labels their origin. In one 118K-token request, earlier reasoning received **51.9%** of selections and tool outputs **25.0%**; images received **5.6%**, despite occupying **12.5%** of the prompt. This is a single-request measurement, not a general performance result. **POSSIBLE CARNOT LEVER:** Profile which verifier evidence the generator actually consults before changing compaction. [Details, §11](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/main/WRITEUP.md#11-what-the-model-reads-attention-picks-as-a-free-profiler)

- **(b), general-purpose observation caching.** Previously, rebuilding historical board images caused approximately **12.7 seconds of client delay per turn** late in games. Rendering each board once and caching it removed that delay and kept historical image bytes identical, supporting inference-session reuse. [Details, §6](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/main/WRITEUP.md#6-scheduling-for-agent-traffic)

Neither mechanism requires game-source access or per-game rules. Results were not independently reproduced; complete-submission exploit status remains unaudited.

## 2026-11-12 14:36 UTC -- NEW

Newly located details from **Tufa Labs’ final release**:

- **(b), general-purpose partial-model exploration.** A world model can raise `Unknown` for an unobserved transition. If search finds no win, it can return a path to that unknown transition. Execution permits the probe, then stops the batch for observation. No game-source access or target-game hardcoding is required. **POSSIBLE CARNOT LEVER:** Plan toward explicitly declared gaps in the model; Carnot’s current planner skips model exceptions. [Harness specification](https://tufalabs.github.io/arc-writeups/supplementary/harness_arc3/harness_arc3.html), [planner code](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/seal/src/seal/planner.py).

- **(b), general-purpose quantization-aware speculative drafting.** Tufa trains its MTP drafter while emulating the deployed FP8 or INT4 attention-cache quantization, using straight-through gradients and a frozen target model. Its ARC3 comparison reports **1.81→2.00 accepted tokens per three-token draft**—one short B200 run per head, with different MoE backends, so this does not establish an equivalent throughput gain. The mechanism requires neither source access nor per-game rules. **POSSIBLE CARNOT LEVER:** Match draft training to Carnot’s actual serving precision to reduce the mismatch between training and deployment. [Training and measurement details](https://tufalabs.github.io/arc-writeups/supplementary/throughput_and_serving/throughput_and_serving.html).

- **(b), general-purpose RL transfer experiment.** PPO with a learned state critic and rank-16 LoRA trained Qwen3.8-27B on 25 public games. On **43 training-disjoint generated games**, four paired seeds yielded **9.4%→22.1%**, with a **+12.7-point** gain and 95% interval **[8.27, 17.5]**. This experiment uses observation-based gameplay rather than source-reading or fixed game policies. It was separate from the final submission; transfer to unseen official games was not evaluated. [Research results](https://tufalabs.github.io/arc-writeups/supplementary/rl_training/rl_training.html).

Measurements were not independently reproduced; complete-submission exploit status remains unaudited.

## 2026-11-14 23:58 UTC -- NEW

New details from **xz’s newly public solution**:

- **(b), general-purpose selective precision.** Compresses older KV entries to four bits while retaining the newest **1,280 tokens**, first **64 prompt tokens**, and **288 frequently attended older tokens** in BF16. A 256-token exact window recovered **61% of the measured quantization loss**; an isolated gameplay gain was not established. **POSSIBLE CARNOT LEVER:** Preserve recent verifier evidence at full precision while compressing older generator history. [Writeup, §2.2](https://github.com/xz259/arc-prize-2026-solutions/blob/main/arc3/docs/writeup.md#22-precision-and-output-quality)

- **(b), general-purpose recurrent-memory repair.** Found that BF16 rounding could suppress small decay updates, leaving long-horizon memory stale. Uses **FP16 state with an FP32 scale per 32 rows**, plus stochastic rounding. Reported state error fell from approximately **15% to at most 2.5%** before the additional rounding improvement; gameplay effects were not isolated. **POSSIBLE CARNOT LEVER:** Check this numerical failure when serving a Gated DeltaNet generator. [Explanation](https://github.com/xz259/arc-prize-2026-solutions/blob/main/arc3/docs/writeup.md#22-precision-and-output-quality), [implementation](https://github.com/xz259/arc-prize-2026-solutions/blob/main/vllm/stage2/s16.py)

- **(b), general-purpose positional-memory management.** After attention-guided eviction, re-rotates the system prompt’s cached keys to keep it near surviving context. Rebuilds conversations from position zero at **250K positions**, retaining at most **60K tokens**, to avoid degradation beyond the model’s trained positional range. [Writeup, §1](https://github.com/xz259/arc-prize-2026-solutions/blob/main/arc3/docs/writeup.md#1-harness)

New details from **Team Turducken’s November 9 writeup**:

- **(b), general-purpose cache correctness.** Collapsing blank lines in saved assistant replies broke prefix matching. Preserving replies verbatim raised previous-answer reuse from **38% to 95–100%** and whole-run throughput **1,674→1,807 tokens/second**. **POSSIBLE CARNOT LEVER:** Measure token-prefix identity across Carnot’s reconstructed assistant history. [Writeup, §2.2](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-5th-stuffing-the-turducken)

- **(b), general-purpose scheduler optimization.** Hashing approximately **300 MB of image pixels per request** blocked every inference lane. Moving hashing off the scheduler thread reduced that work **205→8.5 ms/request**; it previously consumed **4.2% of runtime**. [Writeup, §2.3](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-5th-stuffing-the-turducken)

These mechanisms require neither game-source access nor per-game rules. Measurements were not independently reproduced; complete submissions remain unaudited for exploitation.

## 2026-11-15 14:32 UTC -- NEW

- **Yi-Chia Chen — (b), general-purpose cross-game failure cards.** The released final builds cards from cleared levels, recording mistaken beliefs, corrective discoveries, visual cues and cheap probes. Reviewers retrieve similar games’ cards as hypotheses to test against current observations. **POSSIBLE CARNOT LEVER:** Extend existing failure cautions with explicit cue→probe records, requiring current-game evidence before accepting a transferred rule. [Card-writing specification](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/work/arc_code/review_prompts/c2/card.md), [retrieval implementation](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/work/arc_code/card_library.py).

- **Yi-Chia Chen — source/hardcoding qualification.** The same submission also bundles **25 prewritten public-game rule cards**, checked against public rulebooks: **(a), stored per-game knowledge**. The loader excludes cards matching the reviewed game’s base ID, and reviewers must treat other-game rules as hypotheses. This establishes mixed knowledge provenance, without establishing runtime game-source reading or answer replay. [Static-card provenance](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/work/arc_code/game_cards/README.md), [exclusion logic](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/work/arc_code/card_library.py).

- **Yi-Chia Chen — (b), general-purpose executable reviewer evidence.** Beyond the previously reported reviewer’s existence, findings must include runnable checking scripts and their actual output. Reviewers inspect observations before player beliefs, distinguish “untested” from “refuted,” and refresh against live records before delivery to discard stale findings. [Reviewer specification](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/work/arc_code/review_prompts/r9/brief.md).

- **xz — (b), general-purpose four-bit cache encoding.** Beyond the previously reported selective precision, its codec combines per-head centering, Hadamard rotation, a **16-level Gaussian Lloyd–Max codebook**, and error-minimizing block scales. At the same **296 bytes/token/KV head**, plain NVFP4 measured **2.1× its excess KL divergence**. **POSSIBLE CARNOT LEVER:** Benchmark this codec when compressing the local generator’s attention cache; isolated gameplay improvement remains unestablished. [Writeup, §2.2](https://github.com/xz259/arc-prize-2026-solutions/blob/main/arc3/docs/writeup.md#22-precision-and-output-quality).

- **Team Turducken — (b), general-purpose negative result on output-vocabulary restriction.** Trimming the generator’s output vocabulary lost on Kaggle **all three attempts**. Approximately **one reply in five** wanted an excluded token, mostly newly invented object names. Separately, relaxed speculative acceptance improved offline evaluation but its Kaggle package fell **41.97→38.45**. These shortcuts require neither game-source access nor per-game rules. [Writeup, §2.4](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-5th-stuffing-the-turducken).

Measurements were not independently reproduced; complete submissions remain unaudited for exploitation.

## 2026-11-16 14:32 UTC -- NEW

- **Yi-Chia Chen — (b), general-purpose camera tracking and action protection.** Tracks scrolling through animation frames using color-plane FFT correlation, stitches observations into fixed world coordinates, learns stationary HUD strips, and marks potentially stale off-screen cells. Pending clicks are cancelled after a camera shift. **POSSIBLE CARNOT LEVER:** Extend existing camera cautions into automatic coordinate tracking and click-batch interruption. [Tracker implementation](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/src/arcforge/arc_code/viewtrack.py), [action guard](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/src/arcforge/arc_code/act_client.py).

- **Yi-Chia Chen — (b), general-purpose compression repair.** Newly located training details show distillation on the **compressed student’s own trajectories**, using reverse KL against teacher top-32 probabilities **plus remaining probability mass**. The 1,000-step run updates INT3 group scales, routers, dense and shared weights over a mixed ARC-AGI-2/3 corpus. **POSSIBLE CARNOT LEVER:** Repair generator compression on its actual tool-use distribution without RL. [Training recipe, B2–B5](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/training/README.md).

- **xz — (b), general-purpose structured cache eviction.** Beyond previously reported precision and positional management, eviction protects the newest **16K tokens** and latest observation, removes images whole, and removes an assistant turn together with its tool output once three-quarters of its content has gone. Formatting tokens are never independently discarded. [Harness details, §1](https://github.com/xz259/arc-prize-2026-solutions/blob/main/arc3/docs/writeup.md#1-harness).

- **xz — (b), general-purpose speculative-sampling correctness.** Fixed two defects in its vLLM version: rejection corrections reused the random noise that selected the rejected draft, and resumed requests could verify tokens never proposed for them. The implementation separates correction randomness and marks absent drafts with a sentinel. [Implementation and upstream-fix reference](https://github.com/xz259/arc-prize-2026-solutions/blob/main/vllm/stage2/vsampler.py).

These mechanisms require neither game-source access nor fixed per-game rules. Not independently reproduced; complete submissions were not audited for exploitation.

## 2026-11-17 14:34 UTC -- NEW

- **Yi-Chia Chen — (b), general-purpose click diagnostics.** Every click reports the targeted cell’s pre-action color, connected-region size and bounds. Background clicks identify the nearest non-background cell within three pixels; unchanged boards are explicitly flagged. This exposes coordinate mistakes that otherwise resemble misunderstood mechanics. [Implementation](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/src/arcforge/arc_code/act_client.py#L1362).  
  **POSSIBLE CARNOT LEVER:** Include actual clicked-object details in tool replies so induction can distinguish targeting errors from incorrect rules.

- **Tufa Labs — (b), general-purpose assumption testing.** Its prompt makes an “impossible level” conclusion trigger an inventory of assumptions and tests of those lacking direct evidence. In **30 runs per arm on one game**, level-five clears increased **6/28→16/28**, and full-game wins **4→13**. This is narrow evidence, rather than an established benchmark-wide gain. [Prompt](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/seal/tests/prompt_golden/default/system.txt), [measurements](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/seal/evidence.md#winnable_line).  
  **POSSIBLE CARNOT LEVER:** Add an explicit assumption audit when the generator declares a level unsolvable.

- **xz — (b), general-purpose stall recovery, with a negative result.** After **200K generated tokens on one level**, refreshes the conversation using notes and recent functions, boards and actions while retaining the environment state. Refreshed and continuing attempts both reached **49% clearance within another 200K tokens**. A separate paired experiment found hard environment resets cost **4.7 estimated score points**, with a wide **90% interval of −10.7 to +0.9**. Refresh principally creates a boundary for yielding compute to waiting games. [Writeup, §1](https://github.com/xz259/arc-prize-2026-solutions/blob/main/arc3/docs/writeup.md#1-harness).

These mechanisms require no game-source access or per-game hardcoding. Results were not independently reproduced; complete submissions remain unaudited for exploitation.

Kaggle’s live table was unreadable; current contender identities were cross-checked against [standings mirrors](https://clist.by/standings/arc-prize-2026-arc-agi-3-general-knowledge-and-reasoning-artificial-intelligence-custom-metric-66453356/).

## 2026-11-18 14:33 UTC -- NEW

- **Yi-Chia Chen — (b), general-purpose parser diagnostics.** Compares the agent’s own parsed state with raw board changes. It flags both “state unchanged, but pixels changed” and “state changed, but board unchanged,” exposing missed objects or parser contamination. [Implementation](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/src/arcforge/arc_code/act_client.py#L2199).  
  **POSSIBLE CARNOT LEVER:** Add parser-consistency feedback alongside transition verification, distinguishing faulty perception from faulty mechanics.

- **Tufa Labs — (b), general-purpose compaction ordering.** Rebuilds compacted conversations chronologically: retained observations and calls precede the summary. Previously, an older turn-opening observation placed after the summary could be interpreted as new information. The change is enabled by default and has explicit ordering tests; no isolated gameplay gain is established. [Design](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/seal/design.md), [tests](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/seal/tests/test_seal_chronological_restart.py).  
  **POSSIBLE CARNOT LEVER:** Test chronological compaction so stale observations cannot supersede the latest verified conclusions.

- **Team Turducken — (b), general-purpose training experiments with negative results.** Tried training on successful “burst” moments, branching rollouts from saved states, tree rollouts, evolution strategies and GRPO. None beat its base model on Kaggle. Some training-game gains failed to transfer; merged adapters also lost much of their effect in INT8 layers. This identifies a concrete deployment failure beyond unsuccessful RL alone. [Writeup, “RL”](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-5th-stuffing-the-turducken).

- **xz — (b), general-purpose architecture experiment with a negative result.** Repeating a middle-layer block without training degraded tool use: an early public-game comparison produced **28 malformed calls versus 0–1**, and **16 versus 44 cleared levels** in the first 37 minutes. [Writeup, §3](https://github.com/xz259/arc-prize-2026-solutions/blob/main/arc3/docs/writeup.md#3-what-else-we-tried).

These mechanisms require neither game-source reading nor fixed per-game rules. Results were not independently reproduced; complete submissions remain unaudited for exploitation.

## 2026-11-19 14:31 UTC -- NEW

- **Yi-Chia Chen — (b), general-purpose feedback preservation.** The final toolkit repeats important action notices, counter changes and the final state at the end of batch output. Code comments report that **70% of action calls were piped through `head`/`tail`, leaving 40% of per-step lines unseen**. No isolated gameplay gain is established. [Implementation](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/src/arcforge/arc_code/act_client.py#L2247), [enabled final configuration](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/work/arc_code/configs/kaggle-competition-v14tk5an-c110-p8-dyn-v512r2-review9-cards-click-final.json).  
  **POSSIBLE CARNOT LEVER:** Append a compact action/verifier receipt to verbose tool output so truncation preserves critical feedback.

- **Tufa Labs — (b), general-purpose perception ablations.** Beyond the previously reported world-model results, removing multimodal board images cost an estimated **2.7 ± 1.6 points**, whereas removing segmentation changed scores **+0.7 ± 1.6**—no established segmentation benefit. These are regression estimates from combined parameter sweeps on public/custom games, with 95% intervals. [Ablation table](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/general-approaches-now-beat-domain-specific-tricks).

- **Tufa Labs — (b), general-purpose distillation failure.** Distilling **Kimi K3.1 Pro into Flash-Next** improved token efficiency but scored below its submitted model on ARC-AGI-3. On ARC-AGI-2, the distilled model also used fewer tokens while getting substantially more tasks wrong. [Writeup, “What didn’t work”](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/general-approaches-now-beat-domain-specific-tricks).

- **xz — (b), general-purpose scheduling.** Parks stalled games by releasing their KV cache while retaining token history. Retries are grouped by previous parking count, then ranked by estimated remaining score attainable before the deadline. One paired rehearsal cleared **278 versus 234 levels after approximately two hours**; the separate ranking comparison remained inconclusive. [Writeup, §1](https://github.com/xz259/arc-prize-2026-solutions/blob/main/arc3/docs/writeup.md#1-harness).  
  **POSSIBLE CARNOT LEVER:** Schedule generator sessions by stall history and remaining attainable score, freeing cache between attempts.

These mechanisms require neither game-source access nor fixed per-game rules. Measurements were not independently reproduced; complete submissions remain unaudited for exploits.

## 2026-11-20 14:36 UTC -- NEW

- **Yi-Chia Chen — (b), general-purpose coordinate diagnostics.** Beyond camera tracking, the toolkit tests cell-versus-tile scales and selects whichever explains the most observed object movement. Comments document **79/84 misleading reports** when cell displacement was applied to six-cell tile coordinates. No isolated score gain is established. [Implementation](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/src/arcforge/arc_code/act_client.py#L2153)  
  **POSSIBLE CARNOT LEVER:** Check coordinate units before transition verification so camera motion does not create false mechanics failures.

- **Tufa Labs — (b), general-purpose animation-routing ablation.** Across **three games × 30 passes per arm**, mean scores were **33.74 with requested animation descriptions**, **26.71 with automatic descriptions**, **28.25 with animation markers alone**, and **23.96 without markers**. World models were disabled; requested descriptions beat automatic descriptions on every tested game. This is narrow evaluation evidence, not a hidden-leaderboard gain. [Measurements](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/seal/evidence.md#animations-marked-described-on-request)

- **Grigoriy Zatravkin & co — (b), general-purpose sampling optimization.** Compacts each request’s target logits to its **top 32 candidates** for speculative verification, with fallback for unsupported sampling settings. Reported sampler latency fell **2.684→0.342 ms/step**, with zero mismatches across **480 checked rows**. This measures sampler speed, not overall gameplay improvement. [Writeup, §7](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/main/WRITEUP.md#7-speculative-decoding-tuned-to-the-workload), [implementation](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/main/serving/sample_topk.py)  
  **POSSIBLE CARNOT LEVER:** Benchmark compact sampling when the local generator uses a small top-k, reducing generation overhead without training.

These mechanisms require neither game-source access nor fixed per-game rules. Measurements were not independently reproduced; complete submissions remain unaudited for exploits.

## 2026-11-21 14:33 UTC -- NEW

- **Yi-Chia Chen — (b), general-purpose animation timing.** The deployed toolkit reports frame intervals when small color regions move, change shape, appear, disappear, or return to their starting state. Disconnected same-colored pieces are explicitly treated as ambiguous rather than assigned a fabricated trajectory. This exposes event ordering beyond settled-frame differences, without game-source access or per-game rules. No isolated score gain is established. [Implementation](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/src/arcforge/arc_code/act_client.py#L1524), [enabled configuration](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/work/arc_code/configs/kaggle-competition-v14tk5an-c110-p8-dyn-v512r2-review9-cards-click-final.json).  
  **POSSIBLE CARNOT LEVER:** Feed frame-indexed event sequences into transition verification to distinguish incorrect update ordering from incorrect mechanics.

- **Tufa Labs — (b), general-purpose perception-pipeline optimization.** Its FIFO image-processor cache thrashed even at **32 GiB**, leaving requests waiting while GPU capacity remained available. In a **180-game cluster run**, disabling that cache and using four preprocessing workers reduced median pre-engine waiting from **20–35 seconds to 1 second**, while freeing 32 GiB of shared memory. Kaggle uses two workers; this is pipeline evidence, not an isolated leaderboard gain. No game-source access or per-game rules are involved. [Measurements](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/seal/evidence.md#the-engine-columns).  
  **POSSIBLE CARNOT LEVER:** Profile image-preprocessing queues and cache thrashing before allocating more memory to perception caches.

Live Kaggle standings remained unreadable. Measurements were not independently reproduced; complete submissions remain unaudited for exploits.

## 2026-11-22 14:38 UTC -- NEW

- **Yi-Chia Chen — (b), general-purpose adaptive context budgeting.** The final configuration sets compaction to `clamp(0.9 × KV-pool tokens / active games, 100K, 150K)`, recalculating when concurrency changes. The reminder to save notes moves with that threshold. No isolated score gain is established. This uses serving state, without game-source access or per-game rules. [Implementation](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/work/arc_code/run_arm.py#L1272), [enabled configuration](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/work/arc_code/configs/kaggle-competition-v14tk5an-c110-p8-dyn-v512r2-review9-cards-click-final.json).  
  **POSSIBLE CARNOT LEVER:** Adjust generator compaction to available KV capacity, preserving longer verifier histories as concurrent searches finish.

- **Tufa Labs — (b), general-purpose partial-render verification.** World models can render unknown cells as `-1`; verification checks the remaining cells and reports how much rendering was declined. Replay, live-action checks and search share the same matching rules. This requires observations, without game-source access or fixed game rules; no isolated gain is established. [Contract](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/seal/design.md#the-contract), [verification implementation](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/seal/src/seal/harness/test.py#L603).  
  **POSSIBLE CARNOT LEVER:** Let induction explicitly leave visual regions unmodeled while verifying—and reporting coverage of—its concrete predictions.

- **Tufa Labs — (a), newly documented source-access issue.** Its Landlock implementation states that models in long runs bypassed Python-level guards through lower-level access to read game source. The Kaggle preset explicitly disables Landlock confinement. Whether source-reading affected the final Kaggle score remains unverified. [Documented bypass](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/seal/src/seal/landlock.py#L2), [Kaggle setting](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/seal/src/seal/presets.py#L316).

- **Grigoriy Zatravkin & co — (b), general-purpose reasoning intervention, benefit unresolved.** Both selected submissions prefill the next reasoning block with “Let me reconsider” after 80K tokens and 20 actions without clearing, repeating every 20K tokens. Tests using a different trigger cleared **9 and 9 levels versus 11 without it**, within reported noise. No game-source access or per-game rules are required. [Mechanism and evaluation](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/main/WRITEUP.md#9a-what-we-changed-in-the-agent).

## 2026-11-23 14:34 UTC -- NEW

- **Tufa Labs — (b), general-purpose action-efficient search.** Its planner retains non-dominated combinations of **action count and remaining game energy**, reopening states when a better route appears. After finding a win, it continues searching for shorter solutions, with a default **60-second additional limit**. Shortest-path status requires exhausting cheaper alternatives. These mechanisms use the induced model, without game-source access or per-game rules; no isolated score gain is established. [Planner implementation](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/seal/src/seal/planner.py).  
  **POSSIBLE CARNOT LEVER:** Replace first-seen deduplication and first-win termination with cost-aware reopening and bounded plan shortening to improve action efficiency.

- **Grigoriy Zatravkin & co — (b), general-purpose embedding compression.** Scored submissions compress Flash-Next’s approximately **95-GiB per-layer embedding table into six-bit codes**, with one scale per 64 values and a **1,048,576-row GPU cache**. Separately, ordinary token embeddings remain in pinned host RAM with **8,192 hot rows** on GPU; those lookups preserve exact results. The six-bit table’s isolated numerical drift was not measured. Neither serving mechanism requires game-source access or per-game logic. [Writeup, §4.4](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/main/WRITEUP.md#44-embeddings-vocabulary-and-weights-compress-what-is-rarely-read), [implementation](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/main/serving/ple_hot.py).

## 2026-11-24 14:34 UTC -- NEW

- **Tufa Labs — (b), general-purpose energy-mismatch diagnosis.** When a predicted frame differs, verification re-renders copied states with alternative **in-game energy values**. By default, a matching alternative permits a qualified pass; strict mode instead reports the energy correction as a diagnostic. This mechanism requires neither game-source access nor per-game rules. No isolated score gain is established. [Implementation](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/seal/src/seal/harness/test.py#L689).  
  **POSSIBLE CARNOT LEVER:** Test counterfactual energy values to distinguish incorrect timer modeling from incorrect mechanics, beyond Carnot’s existing HUD masking.

- **Grigoriy Zatravkin & co — (b), general-purpose speculative block verification.** The selected serving configuration samples draft tokens and verifies their block jointly. Across **31,696 verifications**, this produced **3.2304 tokens/step versus 3.1953** for token-by-token verification on the same draws—approximately **1.1% more**. This measures acceptance efficiency, without establishing overall throughput or gameplay improvement; no game-source access or per-game rules are required. [Writeup, §7](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/main/WRITEUP.md#7-speculative-decoding-tuned-to-the-workload), [implementation](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/main/serving/block_verify.py).

## 2026-11-25 14:34 UTC -- NEW

- **Tufa Labs — (b), general-purpose world-model purity checks.** Replays recorded history twice in the same loaded module, starting each pass from a copied initial state, and fingerprints globals before/after. This catches hidden counters or mutable caches that let a model pass once but break during reuse. No game-source access or per-game rules are required; no isolated score gain is established. [Implementation](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/seal/src/seal/harness/test.py#L1156).  
  **POSSIBLE CARNOT LEVER:** Add repeatability and global-mutation checks before admitting induced models into search, beyond transition-fit scoring.

- **Grigoriy Zatravkin & co — (b), general-purpose multimodal-cache reliability.** Keeps processed-image caching solely in the API process; every request carries image data, eliminating reliance on a synchronized engine-side receiver cache. Reports cache-desynchronization failures in **0/212 runs with the change versus 5/62 without**—observational reliability evidence, without an isolated gameplay gain. No game-source access or per-game rules are involved. [Writeup, §6](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/main/WRITEUP.md#6-scheduling-for-agent-traffic), [implementation](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/main/serving/mm_processor_only.py).

## 2026-11-26 14:31 UTC -- NEW

**Yi-Chia Chen — newly discovered restart diagnostic; (b), general-purpose.** Its final toolkit flags non-RESET returns to within **16 changed cells of the opening board**, after at least three actions and a substantial reduction in distance from that board. It lists residual differences, preserving life-counter clues, and explicitly distinguishes a *possible* respawn from simply walking back. The detector uses observations, without game-source access or per-game branches; no isolated score gain is established. [Implementation](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/src/arcforge/arc_code/act_client.py#L1705), [enabled final configuration](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/work/arc_code/configs/kaggle-competition-v14tk5an-c110-p8-dyn-v512r2-review9-cards-click-final.json).

**POSSIBLE CARNOT LEVER:** Feed suspected respawns and residual counter changes into induction, providing explicit evidence for life-loss/reset hypotheses alongside transition mismatches.

## 2026-11-27 14:35 UTC -- NEW

**Tufa Labs — newly discovered plan-validity checks; (b), general-purpose.** Its released harness revalidates the induced model in the search subprocess, then replays the proposed path in the player’s REPL, requiring matching predicted boards and outcomes. SHA-256 hashes bind suggestions to the workspace files; editing those files invalidates the suggestion. This mechanism requires neither game-source access nor per-game hardcoding. No isolated score gain is established. [Implementation](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/seal/src/seal/harness/_repl_state.py#L1407), [mismatch tests](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/seal/tests/test_seal_search_chain.py#L197).

**POSSIBLE CARNOT LEVER:** Bind plans to model/dependency hashes and replay them in the execution context before spending actions, catching stale helpers and differences between search and execution.

## 2026-11-28 14:32 UTC -- NEW

- **Yi-Chia Chen — newly discovered coverage feedback; (b), general-purpose.** Its simulator checker appends per-action success counts, legal actions never tried, and visible colors never clicked. The prompt requires consulting this evidence and probing untested assumptions before declaring a level impossible. These mechanisms use recorded observations without game-source access or per-game hardcoding; no isolated score gain is established. [Checker and coverage implementation](https://github.com/ycchen-tw/ARC-Forge-2026/blob/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/agi3/work/arc_code/gen2/toolkit/tk5/arc.py#L717), [player instructions](https://github.com/ycchen-tw/ARC-Forge-2026/blob/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/agi3/work/arc_code/prompts/v14tk5an/brief.md).
  
  **POSSIBLE CARNOT LEVER:** Attach exploration-coverage gaps to successful model verification, exposing unsupported generalizations that transition-fit scores alone miss.

- **Tufa Labs — newly discovered action-efficiency negative result; (b), general-purpose diagnostic.** An optimistic retrospective calculation found suppressing unchanged-board moves could improve its reference-run mean only **49.34→49.79**; it therefore left the inert-move guard unbuilt. This observation-based analysis requires neither source access nor per-game rules. It is a retrospective bound, not a measured intervention or hidden-leaderboard gain. [Evidence, “Off, and why”](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/seal/evidence.md#off-and-why).

## 2026-11-29 14:31 UTC -- NEW

- **Yi-Chia Chen — newly discovered click diagnostics; (b), general-purpose.** Each click reports the actual target’s color, connected-region size and bounds. Background clicks identify the nearest non-background cell within three cells; unchanged boards are explicitly flagged. Enabled in the final configuration, this uses observations without source reading or per-game rules. No isolated score gain is established. [Implementation](https://github.com/ycchen-tw/ARC-Forge-2026/blob/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/agi3/src/arcforge/arc_code/act_client.py#L1362), [configuration](https://github.com/ycchen-tw/ARC-Forge-2026/blob/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/agi3/work/arc_code/configs/kaggle-competition-v14tk5an-c110-p8-dyn-v512r2-review9-cards-click-final.json).

  **POSSIBLE CARNOT LEVER:** Automatically expose click-target and near-miss evidence to induction, distinguishing coordinate mistakes from incorrect mechanics.

- **Yi-Chia Chen — newly discovered level-clear verification; (b), general-purpose.** Its simulator checker compares a clearing action against the animation’s penultimate frame, preceding the next level’s opening board. It skips this comparison when only one frame exists. This requires neither source access nor per-game rules; no isolated gain is reported. [Checker](https://github.com/ycchen-tw/ARC-Forge-2026/blob/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/agi3/work/arc_code/gen2/toolkit/tk5/arc.py#L731).

  **POSSIBLE CARNOT LEVER:** Recover observed winning-transition evidence where available; Carnot’s current verifier excludes level-up transitions wholesale.

- **Team Turducken — newly discovered quantization negative results; (b), general-purpose.** Three-bit experts increased throughput **5%** and freed **8.2 GB**, but offline evaluation fell **66.2→58.7**. Two-bit experiments gained **23% throughput** and **19 GB**, yet scored approximately **30–35 versus 54** for four-bit. These are reported experimental comparisons, not isolated hidden-leaderboard effects; the compression mechanisms require neither game-source access nor per-game hardcoding. [Writeup, §2.4 and “RL”](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-5th-stuffing-the-turducken).

## 2026-11-30 14:36 UTC -- NEW

- **Yi-Chia Chen — newly discovered sequential verification; (b), general-purpose.** The simulator checker carries predicted state through recorded actions, preserving inferred counters and held items. After a mismatch, it resynchronizes from the observed board; an optional mode checks each transition independently. Neither requires game-source access or per-game hardcoding. No isolated score gain is established. [Implementation](https://github.com/ycchen-tw/ARC-Forge-2026/blob/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/agi3/work/arc_code/gen2/toolkit/tk5/arc.py#L717).

  **POSSIBLE CARNOT LEVER:** Add state-carrying trajectory verification alongside board-to-board checks to expose accumulated hidden-state errors.

- **Tufa Labs — newly discovered reflection negative result; (b), general-purpose.** Post-clear reflection creates notes using Python/file tools with gameplay actions disabled. In one 38-game pass, reflections consumed **5.7% of generated tokens**; subsequent levels used **1.31× the tokens**, excluding reflection overhead (**p=0.006**). Completion benefits remained unresolved. The mechanism uses observations without source access or fixed game rules. [Experiment record](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/seal/evidence.md#the-side-turns).

- **Team Turducken — newly discovered cache-reuse failure; (b), general-purpose.** Reconstructing post-trim caches from existing cache entries improved speed, but only tied offline and lost on Kaggle **three attempts out of three**. Repeated splices accumulated drift, requiring a depth cap. This serving technique requires neither game-source access nor per-game rules. [Writeup, §2.4](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-5th-stuffing-the-turducken).

## 2026-12-01 14:34 UTC -- NEW

- **Team Turducken — newly located perception failure; (b), general-purpose.** Advice to ignore segmented screen-edge bars backfired: one bar encoded the goal, and the agent dismissed it as decoration in **two of four traces**. This is observation-based prompt overfitting, without game-source access or hardcoded solutions. Its isolated score impact was not measured. [Paper, §4](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794166748883).

- **Tufa Labs — newly located strategy-audit negative result; (b), general-purpose.** A stall-triggered reasoning audit, tested initially at **75K tokens and every 50K thereafter**, consumed **5.9% of generated tokens**. Subsequently, **31/54** stalled levels cleared, versus **53%** in the reference run (**p=0.65**): no established completion benefit from this single-pass comparison. The audit uses gameplay observations, without source reading or per-game hardcoding. [Experiment record, “The side turns”](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/seal/evidence.md#the-side-turns).

## 2026-12-02 14:37 UTC -- NEW

- **Yi-Chia Chen — newly located RL memory objective; mixed provenance.** Episodes end at the first context rollover. Uncleared attempts receive rewards for useful handoff notes, capped by estimated actions needed to finish; premature rollover earns zero. **(b)** The memory-learning objective is general-purpose. **(a), training-only dependency:** its judge receives public-game rulebooks checked against source; the player does not. This establishes privileged training supervision, without establishing runtime source exploitation or hidden-game transfer. [Judge](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/training/work/qwen38fn_rl/arc3_note_judge.py), [reward implementation](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/training/src/arcforge/arc3_note.py), [rulebook provenance](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/training/work/arc_agi3/public_rules/en/README.md).

- **The Last Dance — newly located oracle diagnostic; (a), per-game rule injection.** Supplying written rules and level-specific hints raised its 25-public-game score **64.4→85.7**, with **70% more levels cleared on the hardest games**. This was a diagnostic experiment, not its submitted technique or evidence of unseen-game generalization. [Writeup, §5](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-7-short-overview).

- **The Last Dance — newly located expert-steering negative result; (b), general-purpose.** Activating experts associated with shorter responses shortened gameplay responses **40%**, without increasing levels cleared. Steering toward experts associated with better-graded responses also failed to improve response quality. Neither mechanism requires game source or per-game rules. [Writeup, §6](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-7-short-overview).

## 2026-12-03 14:32 UTC -- NEW

- **Tufa Labs — newly located failed-attempt memory; (b), general-purpose.** Its released Seal harness detects when a RESET closes an action sequence identical to an earlier attempt from that level’s start. It names the repeated sequence and directs the agent to retained history and assumption review. Replays that branch into new experiments remain allowed. Enabled by default; no isolated score gain is reported. The detector uses action history, without game-source access or per-game hardcoding. [Implementation](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/seal/src/seal/agent.py#L819), [behavior tests](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/seal/tests/test_seal_replay_reminder.py).

  **POSSIBLE CARNOT LEVER:** Retain reset-to-reset attempt signatures and surface duplicates to induction, catching repeated unsuccessful experiments beyond individual no-op moves.

## 2026-12-04 14:36 UTC -- checked, nothing new

## 2026-12-05 14:35 UTC -- NEW

- **Yi-Chia Chen — (b), general-purpose compaction fix.** Omitting tool schemas during compaction invalidated the cached prompt near token 41. Across 286 compactions, this caused **24.1M reprocessed tokens—63% of new prefill**. Preserving the schemas achieved **97.6% prefix-cache hits**. [Report, §9.2](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf#page=32)  
  **POSSIBLE CARNOT LEVER:** Preserve tool schemas and prompt-prefix identity during compaction to avoid recomputing long verifier histories.

- **Yi-Chia Chen — (b), general-purpose reviewer negative result.** A nine-hour comparison scored **81.23 with reviews versus 82.85 without**, spending **9.6% of output tokens** on reviews. Annotators classified **26% of verifiable findings as wrong**. This single comparison also added SciPy, so it establishes no isolated reviewer benefit. [Report, §5.3](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf#page=17)

- **Yi-Chia Chen — (a), excluded source-leaking evaluations.** One early local run read game source in **3/25 games**; the first jailed run still exposed upstream replay files. Both were excluded from evaluation summaries. Subsequent runs restricted mounts and added detector checks. This does **not** establish exploitation in the final submission. [Report, §14.2](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf#page=52)

## 2026-12-06 14:31 UTC -- NEW

- **Yi-Chia Chen — (b), general-purpose expert pruning.** Its released model uses **gEAN**: total gate-weighted expert-output norms, retaining usage frequency that REAP averages away. At 320 experts, ARC-AGI-3 token-level deviation from the unpruned model measured **0.030 versus 0.072** for the earlier REAP mask. This measures token fidelity, without establishing gameplay improvement. [Report, §7.2](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf#page=23)

- **Yi-Chia Chen — (b), general-purpose context tradeoff.** One six-hour public-game comparison reduced context **262K→120K**, used **35% fewer actions and 28% fewer tokens**, and scored **79.70→78.60**. Reasoning per action approximately doubled. **POSSIBLE CARNOT LEVER:** Test context length against completed levels and action efficiency when allocating generator compute. [Report, §5.6](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf#page=18)

- **Yi-Chia Chen — (b), general-purpose animation perception.** A separate perception test achieved **18/24 correct with individual 768-pixel PNG frames**, versus **11–15/24 through MP4**; death animations remained difficult. **POSSIBLE CARNOT LEVER:** Test individual-frame presentation for ambiguous transitions before revising induced mechanics. [Report, §5.1 and Table 8](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf#page=16)

These three mechanisms require neither game-source access nor fixed per-game rules.

## 2026-12-07 14:31 UTC -- NEW

- **Yi-Chia Chen — (b), general-purpose recurrent-state cache sizing.** Five Gated DeltaNet state slots per game caused **92% of prefill to recompute history**, despite only **26% KV occupancy**. Increasing slots to 20 reduced uncached tokens/request **17,331→4,038** and raised cache hits **80.3%→96.0%** in B200 measurements. **POSSIBLE CARNOT LEVER:** Budget recurrent checkpoints separately from KV memory when serving a hybrid generator, avoiding repeated processing of verifier history. [Report, §8.1](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf#page=28)

- **Yi-Chia Chen — (b), general-purpose exact-token replay.** Its **TITO** layer preserves sampled token IDs server-side and restores them when clients reconstruct earlier replies differently. Own-turn replay raised next-turn cache hits **62.5%→99.7%** and reduced p90 first-token latency **3.6→0.59 seconds** in real Codex serving tests. **POSSIBLE CARNOT LEVER:** Preserve exact generated token sequences across tool calls, supporting cache continuity and faithful future distillation data. [Report, §§10.1–10.2, Table 12](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf#page=36)

Neither mechanism requires game-source access or per-game hardcoding. These measurements establish serving improvements, without isolated gameplay gains.

## 2026-12-08 14:30 UTC -- NEW

- **xz — (b), general-purpose drafter specialization.** Fine-tunes its native MTP drafter on approximately **300M gameplay tokens**, in BF16 with routed experts frozen. On held-out games, tokens emitted per step increased **3.03→3.35**; gameplay gains were not isolated. This requires neither game-source access nor per-game hardcoding. [Writeup, §2.1](https://github.com/xz259/arc-prize-2026-solutions/blob/main/arc3/docs/writeup.md#21-throughput)  
  **POSSIBLE CARNOT LEVER:** Specialize the speculative drafter on Carnot’s tool-use traces to accelerate local generation.

- **Yi-Chia Chen — (b), general-purpose deadline intervention.** Its second selected submission sends a notice **15 minutes before termination**, directing players to stop prolonged thinking and bookkeeping and attempt likely clearing actions in longer batches. A test using ten minutes increased actions/minute **2.1→8.7**, with **no measurable level-completion gain**. Neither source access nor per-game rules are required. [Report, §5.4 and Table 8](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf#page=17)  
  **POSSIBLE CARNOT LEVER:** Test a deadline-triggered shift from further induction to executing the best verified plan.

- **Yi-Chia Chen — (b), general-purpose observation-delivery fixes.** SGLang silently dropped images inside tool outputs; repairs restored long-context image viewing **0/8→8/8** at **60–90K-token prefixes**. Separately, correcting assistant-phase serialization eliminated premature tool-free endings: **4–10/60 probe turns→0/64**. These mechanisms require no game source or hardcoded policies. [Report, §9.4](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf#page=33)  
  **POSSIBLE CARNOT LEVER:** Verify that long-context generator requests preserve both tool-returned images and assistant-turn structure before attributing failures to induction.

## 2026-12-09 14:33 UTC -- NEW

- **Yi-Chia Chen — (b), general-purpose drafter training; no game-source access or per-game hardcoding required.** Optimizes expected accepted-prefix length at serving temperature **0.7**, with full-vocabulary coverage KL. Its shipped drafter also downweights training prefixes containing tokens the target would rarely sample, using a **0.01 tail-mass threshold**. These changes lack isolated gameplay-gain evidence. [Report, §§E.7–E.8](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf#page=68)  
  **POSSIBLE CARNOT LEVER:** Train a speculative drafter against actual verification acceptance, discounting trace continuations unlikely under Carnot’s deployed generator.

- **Yi-Chia Chen — (b), general-purpose speculative-decoding tuning; no game-source access or per-game hardcoding required.** With **110 concurrent games**, increasing draft depth **4→5** accepted **10.8% more tokens per cycle**, but lengthened cycles **16%**, reducing throughput **5.5%**. Greedy drafting also lost **4.7% throughput** against temperature **0.7**. [Report, §E.11](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf#page=72)  
  **POSSIBLE CARNOT LEVER:** Tune speculative depth and temperature on concurrent verifier traffic using measured throughput.

## 2026-12-10 14:35 UTC -- NEW

- **Yi-Chia Chen — (b), general-purpose dense drafter conversion; requires no game-source access or per-game hardcoding.** Selects 16 experts per layer by router mass, combines them into a 10,240-wide SwiGLU, and fits mixing coefficients by least squares. After 804 training steps, offline expected accepted drafts recovered **2.03→2.80**, exceeding the MoE source’s **2.48**; gameplay gains weren’t isolated. [Report, §E.5](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf#page=67)  
  **POSSIBLE CARNOT LEVER:** Train a compact dense speculative drafter to reduce routing overhead and free generator memory.

- **Yi-Chia Chen — (b), general-purpose drafter context reuse; requires no game-source access or per-game hardcoding.** Its adopted “Plan B” removes hyper-connections, folds the shared expert into the dense network, and injects target-context K/V so committed tokens skip the drafter trunk. At **110 concurrent requests**, trunk time fell **5.68→3.49 ms (39%)**. Retraining was necessary: offline acceptance initially dropped **3.618→0.569**, recovering to **3.531 after 8,251 steps**. Gameplay gains weren’t isolated. [Report, §E.9](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf#page=70)  
  **POSSIBLE CARNOT LEVER:** Reuse target-model context inside speculative drafting to avoid processing committed history twice.

## 2026-12-11 14:33 UTC -- NEW

- **Tufa Labs — new level-conditioned GRPO; (b), general-purpose, requiring neither game-source access nor per-game hardcoding.** Its December 8 post-competition study trains Qwen3.8-27B on 21 games. Rewards compare **remaining score from the current level** against other rollouts reaching that level, preventing later flailing from receiving credit for earlier wins. Across 240 paired attempts on 15 locally held-out games, FP8 scores improved **13.80%→26.15%**; the gain’s 95% interval was **9.40–15.46 points**. Gains came from clearing later levels; median action savings on matched completed levels were zero. [Study](https://tufalabs.ai/research/arc-prize-2026-post-training/)

  **POSSIBLE CARNOT LEVER:** Post-train the local generator with level-conditioned rewards to target recovery when induction stalls.

- **Tufa Labs — new Flash-Next training/quantization diagnostic; (b), general-purpose, requiring neither source access nor per-game rules.** Training dense and expert LoRA adapters produced an uncertain BF16 improvement (**39.47%→41.21%**); the same checkpoint requantized to NVFP4 scored **37.61%→36.64%**. Quantization displaced expert weights **28×** farther than training updates, although this does not establish that rounding erased a real gain. Under a simulated shared Kaggle clock, the trained checkpoint performed worse (**p=0.0009**). [Analysis](https://tufalabs.ai/research/arc-prize-2026-post-training/)

## 2026-12-12 14:31 UTC -- NEW

- **NVARC3 — newly located recovery for truncated reasoning; (b), general-purpose, requiring no game-source access or per-game hardcoding.** A secondary code analysis reports that replies truncated before producing a tool call receive an explicit reasoning closure, followed by a **3,072-token continuation of the same assistant message**. Calls hitting the output limit fell **2.28%→0.12%**; an isolated gameplay gain wasn’t established. [Code analysis](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-arc-agi-3-2026-solutions/)

  **POSSIBLE CARNOT LEVER:** Recover token-capped generator attempts through bounded continuations, retaining verifier checks before execution.

- **NVARC3 — newly located failed-program guard; (b), general-purpose, requiring no game-source access or per-game hardcoding.** The same analysis describes **AST-normalized fingerprints** for Python snippets causing RESET, death, no change, memory exhaustion or timeout. A repeated snippet is blocked once within that level; immediate identical resubmission explicitly overrides the block. No isolated score gain is reported. [Code analysis](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-arc-agi-3-2026-solutions/)

  **POSSIBLE CARNOT LEVER:** Fingerprint failed probe programs so cosmetic edits cannot silently repeat costly experiments.

- **xz — newly located speculative-decoding memory optimization; (b), general-purpose, requiring no game-source access or per-game hardcoding.** Stores **one committed recurrent state per session**, then lazily replays accepted drafts using a chunked matrix update, replacing per-draft state snapshots. At **37 concurrent sessions**, reported Gated DeltaNet processing fell **7.37→3.30 ms per step**. This is a serving measurement, without an isolated gameplay gain. [Writeup, §2.1](https://github.com/xz259/arc-prize-2026-solutions/blob/main/arc3/docs/writeup.md#21-throughput), [implementation](https://github.com/xz259/arc-prize-2026-solutions/blob/main/vllm/stage2/rollback.py).

