# ARC-AGI-3 Competition News Watch

Daily automated check (systemd timer `arc-news-watch.timer`, see `scripts/arc_news_watch.py`) for ARC Prize / ARC-AGI-3 competition announcements, ahead of the November 2026 Kaggle submission deadline. Entries below are appended, never rewritten, per the project's never-prune documentation discipline.

## 2026-07-12 03:19 UTC -- NEW

- ARC-AGI-3 scoring changed: the per-level human baseline moved from the second-best human run to the median human run, and the per-level score cap increased from 100% to 115%. [ARC Prize announcement](https://arcprize.org/blog/arc-agi-3-human-dataset)

- Kaggle switched evaluation hardware from H100s to RTX 6000 Pro after an H100 stockout. Maximum notebook runtime increased from six to nine hours; a separate ARC-AGI-3 runtime setting initially remained at six hours but was fixed May 19. [Accelerator update](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/697720), [runtime update](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/697944), [runtime fix](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/699208)

- Kaggle accidentally allowed five daily submissions from May 27 through June 8. The intended one-submission-per-day cap was restored, and surplus submissions after each team’s first successful daily submission were slated for invalidation. [Official correction](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/705405)

- Milestone eligibility is based on the public leaderboard, and open-source publication is due by 23:59 UTC on the applicable milestone date. [Leaderboard clarification](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/703056), [deadline clarification](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/713634)

- The Kaggle competition does not apply the technical report’s five-times-human-action cutoff; that cutoff applies only to the ARC Prize Verified leaderboard. Kaggle instead relies on its compute limit. [Official host clarification](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/713921)

- The post-Milestone public leaderboard now has a three-way tie at 1.56: Mathurin Ache, anngle, and NoOneAhead. [Current leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

## 2026-07-12 13:12 UTC -- NEW

- Tecnod8 took the public-leaderboard lead with **1.61**, breaking the previous three-way tie at 1.56. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

## 2026-07-13 13:13 UTC -- NEW

- NoOneAhead reached **1.56**, joining Mathurin Ache and anngle in a new three-way tie for second behind Tecnod8.AI (**1.61**). [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

## 2026-07-14 13:09 UTC -- NEW

- YUTO KOJIMA took the lead with **1.86**, ahead of Tecnod8.AI (**1.61**); the **1.56** trio now ties for third. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

## 2026-07-15 13:13 UTC -- checked, nothing new

## 2026-07-16 13:14 UTC -- checked, nothing new

## 2026-07-17 13:15 UTC -- check failed

CHECK_TIMED_OUT

## 2026-07-19 13:13 UTC -- NEW

DhanaLakshmiMalla scored **1.60**, taking sole third place and pushing the **1.56** trio to joint fourth. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

## 2026-07-20 13:13 UTC -- check failed

CHECK_TIMED_OUT

## 2026-07-21 13:14 UTC -- NEW

- YUTO KOJIMA set a new Kaggle high score of **1.86**. Tecnod8.AI is second at **1.61**, and ippeiogawa entered fourth at **1.58**, moving the **1.56** trio to joint fifth. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

- ARC Prize reported **GPT-5.6 Sol Max at 7.8% verified ARC-AGI-3 performance**—13.33% Public and 7.78% Semi-Private—and the first model to win a public environment, scoring 87% on ft09. [Official results](https://arcprize.org/results/openai-gpt-5-6)

- Organizers analyzed 500 failed submissions: about one-third lacked a traceable visible error, while almost 20% required a GPU without enabling one. Kaggle additionally clarified its 10 MB log cap, 20 GB `/kaggle/working` quota, and 30 GB CPU-notebook memory limit. [Error analysis](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/727119), [runtime clarification](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/724841)

## 2026-07-22 13:14 UTC -- checked, nothing new

## 2026-07-23 13:12 UTC -- NEW

- DhanaLakshmiMalla entered third place at **1.60**, displacing ippeiogawa to fourth. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

## 2026-07-25 13:13 UTC -- NEW

- ARC Prize verified Claude Opus 5 (High) at **30.16%**, a new ARC-AGI-3 model high score; it completed five Public Demo environments no previous model had beaten. [Official result](https://arcprize.org/results/anthropic-claude-opus-5)
- The competition host published an analysis of 500 failed Kaggle submissions: roughly one-third had no traceable notebook error, nearly 20% required a GPU that was not enabled, and each remaining failure category accounted for under 5%. [Kaggle announcement](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/727119)

## 2026-07-26 13:13 UTC -- check failed

CHECK_TIMED_OUT

## 2026-07-27 13:11 UTC -- NEW

- The Kaggle Public Leaderboard is now led by **YUTO KOJIMA at 1.86%**, ahead of Tecnod8.AI at 1.61%. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

## 2026-07-28 13:13 UTC -- check failed

CHECK_TIMED_OUT

## 2026-07-29 13:09 UTC -- NEW

- Kaggle’s competition host published an analysis of 500 failed submissions: nearly 20% used GPU-dependent code without enabling a GPU; other recurring issues included missing datasets/dependencies, CUDA OOM, using the wrong API endpoint, and writing to read-only `/kaggle/input`. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/727119)

## 2026-07-30 13:12 UTC -- check failed

CHECK_TIMED_OUT

## 2026-07-31 13:16 UTC -- check failed

CHECK_TIMED_OUT

## 2026-08-01 13:12 UTC -- NEW

- Kaggle’s public competition leaderboard has a new high score: YUTO KOJIMA leads with **1.86%**, from an August 1 submission. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)
- ARC Prize’s separate verified-model leaderboard recorded **Claude Opus 5 (High) at 30.16%** on July 24, a new ARC-AGI-3 high score; it completed five Public Demo environments no previously tested model had beaten. [ARC Prize result](https://arcprize.org/results/anthropic-claude-opus-5)
- ARC Prize published a verified **Grok 4.5** evaluation on July 16: its best ARC-AGI-3 result was **0.32% at Medium reasoning effort**. [ARC Prize result](https://arcprize.org/results/xai-grok-4-5)

## 2026-08-02 13:14 UTC -- NEW

- Kaggle’s competition host published an analysis of 500 failed submissions: roughly one-third had no traceable notebook error, nearly 20% omitted required GPU configuration, and remaining failures included missing datasets/dependencies, CUDA OOM, incorrect API endpoints, and writes to read-only `/kaggle/input`. The host also clarified that organizers cannot access notebooks before participants open-source them. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/727119)

## 2026-08-03 13:17 UTC -- check failed

CHECK_TIMED_OUT

## 2026-08-04 13:14 UTC -- check failed

CHECK_TIMED_OUT

## 2026-08-05 13:17 UTC -- NEW

- The public leaderboard is now led by YUTO KOJIMA (1.86), Andy liu (1.69), and Lord Han Solo (1.65). [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)
- Competition host Greg Kamradt clarified that private scores are calculated during each submission’s original run and final selections are not rerun. Each run processes both hidden halves; only the public half is displayed during competition. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/729985)
- The official agent repository replaced `three.arcprize.org` with `arcprize.org` and corrected the API-key link to `arcprize.org/platform` on August 3. [Merged PR](https://github.com/arcprize/ARC-AGI-3-Agents/pull/74)
- Kaggle clarified execution limits: Docker logs stop being captured after 10 MB; `/kaggle/working` has a 20 GB quota; CPU submissions receive 30 GB physical RAM enforced through cgroups; and Kaggle sets neither `RLIMIT_NPROC` nor `RLIMIT_AS`. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/724841)

## 2026-08-07 13:11 UTC -- checked, nothing new

## 2026-08-08 13:11 UTC -- NEW

- Kaggle analyzed 500 failed submissions: about one-third had no traceable visible error, nearly 20% omitted required GPU configuration, and smaller categories included missing datasets/dependencies, CUDA OOM, obsolete endpoints, and writes to read-only `/kaggle/input`. Host Greg Kamradt added that organizers cannot inspect notebooks until teams open-source them. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/727119)

## 2026-08-09 13:15 UTC -- NEW

- The public leaderboard is now led by **YUTO KOJIMA** with a **1.86** score from an August 9 submission, ahead of Andy liu at 1.69. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

- Greg Kamradt clarified that final-selected notebooks are **not rerun**: private scores are retained from the original submission run. Each run evaluates both leaderboard halves, while only the public half is revealed. ARC-AGI-3’s runtime limit is **9 hours**. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/729985)

- Kaggle execution limits were officially clarified: logs stop being captured after 10 MB without terminating the notebook; `/kaggle/working` has a 20 GB quota and exceeding it terminates the kernel; CPU notebooks have 30 GB RAM enforced through cgroups; native crash details remain hidden although exit code 139 identifies SIGSEGV. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/724841)

- On August 3, ARC Prize merged a correction to the official Agents repository replacing the obsolete `three.arcprize.org` defaults and API-key documentation with `arcprize.org`. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/732419), [merged PR](https://github.com/arcprize/ARC-AGI-3-Agents/pull/74)

## 2026-08-10 13:14 UTC -- check failed

CHECK_TIMED_OUT

## 2026-08-11 13:12 UTC -- NEW

Lord Han Solo moved into third place with a 1.65 score from an August 10 submission, displacing GeniusYY (1.64) to fourth. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

## 2026-08-12 13:13 UTC -- NEW

- Leaderboard shakeup: **cstl** now leads with **2.52**, followed by **YUTO KOJIMA** at **1.86** and **Andy liu** at **1.69**. Lord Han Solo is fourth at 1.65. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)
- Organizers analyzed 500 submission errors: roughly one-third stalled without a traceable visible error, and almost 20% involved GPU-dependent notebooks submitted without GPU enabled. They also clarified that organizers cannot access notebooks until teams open-source them. [Official Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/727119)

## 2026-08-13 13:17 UTC -- check failed

CHECK_TIMED_OUT

## 2026-08-15 13:17 UTC -- check failed

CHECK_TIMED_OUT

## 2026-08-16 13:16 UTC -- check failed

CHECK_TIMED_OUT

## 2026-08-17 13:15 UTC -- NEW

- **Leaderboard shakeup:** Lord Han Solo now leads at **2.76**, followed by **cstl (2.70)**, **Daniel Franzen (2.58)**, and **rellik13 (2.53)**. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)
- Organizers clarified that final-selected notebooks **will not be rerun**: private scores are fixed during the original submission run. Every run evaluates both leaderboard halves, but only the public half is displayed; ARC-AGI-3’s runtime limit is **9 hours**. [Official Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/729985)
- Kaggle is investigating **RTX Pro 6000 capacity constraints** causing queued submissions and says it is working to free additional resources. [Official Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/735147)

## 2026-08-18 13:16 UTC -- check failed

CHECK_TIMED_OUT

## 2026-08-19 13:15 UTC -- check failed

CHECK_TIMED_OUT

## 2026-08-20 13:12 UTC -- NEW

- **Leaderboard shakeup:** **cstl** now leads at **3.57**; **Lord Han Solo** is second at **2.76**, **The AGI Boys** third at **2.66**, **Jonathan Wang2022** fourth at **2.59**, and **Daniel Franzen** fifth at **2.58**. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

## 2026-08-21 13:11 UTC -- NEW

- Leaderboard shakeup: Tufa Labs is now #2 at 2.97; Akhil Tolani entered at #4 with 2.73; AbeLincoln1865 entered at #5 with 2.72. Lord Han Solo fell to #3, while The AGI Boys, Jonathan Wang2022, and Daniel Franzen fell to #6–#8. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

- Kaggle added RTX 6000 (`g4-standard-48`) machines to the competition’s hardware pool. [Competition overview](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/overview/description)

- Scoring clarification: a valid non-RESET action counts toward both efficiency scoring and the action budget even when it leaves the frame unchanged. The host confirmed the scored server matches offline competition mode. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/718638)

- The host published an analysis of 500 failed submissions: roughly one-third had no traceable visible notebook error, while almost 20% required a GPU but had none enabled; all other identified causes were individually below 5%. [Kaggle host post](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/727119)

## 2026-08-22 13:15 UTC -- check failed

CHECK_TIMED_OUT

## 2026-08-23 13:14 UTC -- NEW

- Leaderboard reshuffle: cstl leads at 3.57; Lord Han Solo rose to #2 at 3.36; Tufa Labs slipped to #3 despite improving to 3.04; Daniel Franzen climbed from #8 to #4 at 2.88; wking edewd entered #7 at 2.70. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

- The host clarified that private scores are computed during the original submission run and are not rerun when final submissions are selected. Each run evaluates both public and private datasets, with 50% of tasks contributing to the visible public leaderboard; the ARC-AGI-3 notebook limit is nine hours. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/729985)

- New runtime-limit clarification: Docker logs are capped at 10 MB; `/kaggle/working` has a 20 GB quota; CPU notebooks have 30 GB physical RAM enforced through cgroups; Kaggle sets neither `RLIMIT_AS` nor an explicit process/thread limit. Native crashes expose exit codes and stderr, but not core dumps. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/724841)

- Kaggle confirmed it was investigating capacity constraints affecting the RTX Pro 6000 pool and working to free additional resources. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/735147)

## 2026-08-24 13:13 UTC -- NEW

- Tufa Labs jumped from #3 (3.04) to #1 with 4.58. cstl is now #2 (3.57), Lord Han Solo #3 (3.36), and Tony G entered #4 at 3.17, pushing Daniel Franzen to #5. wking edewd fell from #7 to #10. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

## 2026-08-25 13:16 UTC -- check failed

CHECK_TIMED_OUT

## 2026-08-26 13:11 UTC -- NEW

- The leaderboard changed again: cstl is now #1 (5.99), Lord Han Solo #2 (4.99), and Tufa Labs #3 (4.67). Tong Hui Kang entered #4 (3.39), pushing Tony G to #5 (3.17), Daniel Franzen to #6 (2.88), and wking edewd to #11 (2.70). [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

## 2026-08-27 13:14 UTC -- check failed

CHECK_TIMED_OUT

## 2026-08-28 13:14 UTC -- check failed

CHECK_TIMED_OUT

## 2026-08-29 13:15 UTC -- check failed

CHECK_TIMED_OUT

## 2026-08-30 13:14 UTC -- NEW

- Leaderboard shakeup: Tufa Labs improved to 4.71 (#3); Tong Hui Kang to 4.27 (#4); rfbr entered #5 at 3.37; Youssef Nader @ Aurelic is #6 at 3.19; Tony G fell to #7; Daniel Franzen is #8 at 3.15; Liao Zixu and sawada entered #9–10. wking edewd dropped to #18. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

- On July 17, the host published an analysis of 500 failed submissions: roughly one-third had no traceable visible notebook error, nearly 20% required a GPU that had not been enabled, and remaining causes—each below 5%—included missing datasets/dependencies, logic errors, CUDA OOM, using the public API instead of competition settings, and writing to read-only `/kaggle/input`. [Official Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/727119)

## 2026-08-31 13:13 UTC -- check failed

CHECK_TIMED_OUT

## 2026-09-01 13:15 UTC -- NEW

- Leaderboard shakeup: Tong Hui Kang improved to 4.45 (#4); Son Pham & Mark Barney entered #5 at 4.42; Daniel Franzen rose to #6 at 4.05; Nithin Kumar R C and Ebi entered #7–8 at 3.87/3.85; Youssef Nader improved to 3.67 but moved to #9; Jonathan Wang2022 entered #10 at 3.39. sawada, Tony G, and Liao Zixu are now #12, #15, and #17. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

- On August 14, Kaggle staff acknowledged possible RTX 6000 pool capacity constraints and said they were working to free additional resources. [Official Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/735147)

- On August 3, the official Agents toolkit replaced `three.arcprize.org` references with `arcprize.org` and corrected the API-key URL to `arcprize.org/platform`. [Official repository change](https://github.com/arcprize/ARC-AGI-3-Agents/pull/74)

## 2026-09-02 13:17 UTC -- check failed

CHECK_TIMED_OUT

## 2026-09-03 12:55 UTC -- NEW

- Major leaderboard shakeup as of September 3: mostik.ai leads with 7.51, followed by seele (5.53), jinbo wang1 (5.49), Fususu (5.43), and Lord Han Solo (4.99). Tufa Labs is #6, Shuhan Yang #7, Son Pham & Mark Barney #8 (4.52), Tong Hui Kang #9, and MIKE DAN7 #10. Daniel Franzen fell to #14 and Nithin Kumar R C to #17; Ebi, Youssef Nader, and Jonathan Wang2022 are outside the top 20. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

## 2026-09-03 13:15 UTC -- NEW

- Final scoring clarified: selected final submissions keep the private scores calculated during their original runs; notebooks are not rerun. Each run evaluates both hidden splits, while only the semi-private half appears on the public leaderboard. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/729985)

- The official agent toolkit switched its API host from `three.arcprize.org` to `arcprize.org` on August 3; using the old endpoint is a documented submission-failure cause. [Merged toolkit change](https://github.com/arcprize/ARC-AGI-3-Agents/pull/74), [Kaggle announcement](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/727119)

- Kaggle analyzed 500 failed submissions: roughly one-third stalled without a visible notebook error, and almost 20% required a GPU that was not enabled. All other identified causes were individually below 5%. ARC Prize also confirmed it cannot inspect private notebooks before teams open-source them. [Kaggle announcement](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/727119)

- Kaggle disclosed additional runtime limits: 20 GB for `/kaggle/working`, 30 GB physical RAM for CPU notebooks, and 10 MB of captured container logs; exceeding the log cap truncates output rather than terminating the notebook. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/724841)

## 2026-09-04 13:17 UTC -- NEW

- On September 3, ARC Prize reported GPT-6 Astra scoring 62.7% on the semi-private set with its standard harness and 99.9% with a provider-adapter harness. Future ARC leaderboards will distinguish these harness types. These were separate benchmark evaluations, not Kaggle submissions. [ARC Prize announcement](https://arcprize.org/blog/astra)

- The Kaggle public leaderboard has changed substantially: mostik.ai leads at 7.51%, followed by Third Intelligence at 6.43% and jinbo wang1 at 5.49%; Milestone #1 winner Tufa Labs is eighth at 4.71%. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

- On August 14, Kaggle staff acknowledged potential RTX 6000 pool capacity constraints and said they were working to release additional resources. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/735147)

## 2026-09-05 13:09 UTC -- checked, nothing new

## 2026-09-06 13:10 UTC -- NEW

- Public leaderboard shakeup: Daniel Franzen now leads with 7.63%, ahead of mostik.ai (7.51%) and Third Intelligence (6.43%). Youssef Nader @ Aurelic rose to sixth (5.05%), Kyutai entered eighth (4.90%), and Tufa Labs dropped to eleventh. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)
## 2026-09-08 13:13 UTC -- checked, nothing new

## 2026-09-09 13:14 UTC -- checked, nothing new

## 2026-09-10 13:15 UTC -- checked, nothing new

## 2026-09-11 13:12 UTC -- NEW

- NVARC3 entered third place at 7.69%, pushing Daniel Franzen to fourth and mostik.ai to fifth. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

- Kaggle said recent queue-capacity backups have cleared. A finished/scored submission still displayed as “queued” is a UI-status glitch; its score remains valid. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/739674)

## 2026-09-12 13:19 UTC -- NEW

- ARC Prize reported GPT-6 Astra scoring 62.7% on ARC-AGI-3 Semi-Private with its Standard harness and 99.9% with a Provider Adapter harness. ARC will now label both harness types separately on its benchmark leaderboard. This was a separate benchmark evaluation, not a Kaggle submission. [ARC Prize announcement](https://arcprize.org/blog/astra)

- Kaggle leaderboard update: Tufa Labs now leads with 11.04%; NVARC3 improved from 7.69%/third to 8.40%/second; Third Intelligence is third at 8.21%. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

- The competition host clarified that private scores are calculated during each submission’s original run and selected final submissions will not be rerun. Each run evaluates both hidden datasets; only the public half is displayed during the competition. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/729985)

- Kaggle analyzed 500 failed submissions: roughly one-third had no notebook-visible traceable error, while almost 20% required a GPU that had not been enabled. [Official Kaggle post](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/727119)

## 2026-09-13 13:13 UTC -- NEW

Ebi moved into second place at 8.68%, pushing NVARC3 to third and Third Intelligence to fourth. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

## 2026-09-14 13:14 UTC -- NEW

- Tufa Labs has taken #1 at 18.81%; Lord Han Solo is now #3 at 8.44%, while NVARC3 and Third Intelligence have moved to #4 at 8.40% and #5 at 8.21%. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

- ARC Prize reported GPT-6 Astra scoring 62.7% on Semi-Private with the Standard harness and 99.9% with a Provider Adapter harness. Future verified leaderboard results will label these harness types separately. [ARC Prize announcement](https://arcprize.org/blog/astra)

- The host clarified that final-selected notebooks will not be rerun: private scores are fixed during each submission’s original run. Every run plays both hidden datasets, although only the public half affects the visible leaderboard. [Kaggle clarification](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/729985)

- Kaggle acknowledged RTX 6000 capacity constraints in August; on September 10 it said the queue backups had cleared and confirmed that a submission shown as “queued” after finishing/scoring is experiencing a display glitch—the score remains valid. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/739674)

## 2026-09-15 13:12 UTC -- checked, nothing new

## 2026-09-16 13:12 UTC -- NEW

- Leaderboard shakeup: Lord Han Solo rose to #2 with 8.84%, while Ebi is now #3 with 8.68%. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

## 2026-09-17 13:15 UTC -- NEW

- Leaderboard shakeup as of September 17: Tufa Labs leads with 18.81%, followed by Daniel Franzen at 11.59% and NVARC3 at 11.04%. Lord Han Solo is now #4 at 9.81%; Ebi is #6 at 8.68%. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

- Final-scoring clarification: private scores are calculated during each submission’s original run; selected final submissions will not be rerun. Each run evaluates both leaderboard subsets, while only the public half is shown during competition. The runtime limit is 9 hours. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/729985)

- ARC Prize reported GPT-6 Astra scoring 62.7% on the Semi-Private set with its Standard harness and 99.9% with a Provider Adapter harness. Future ARC-AGI leaderboard reporting will label both harness types separately. [ARC Prize announcement](https://arcprize.org/blog/astra)

- The competition host analyzed 500 failed submissions: roughly one-third had no traceable visible notebook error, while almost 20% required a GPU but had not enabled one. [Kaggle host announcement](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/727119)

## 2026-09-19 13:17 UTC -- NEW

- Leaderboard shakeup: **Matija Ludvig & Zhongwei Wang** moved into #3 at **11.64%**; **Lord Han Solo** is #4 at **11.54%**, and **NVARC3** fell to #5 at **11.04%**. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

- ARC Prize reported GPT-6 Astra scoring **62.7%** on Semi-Private with the Standard harness and **99.9%** with the Provider Adapter harness. ARC Prize will now label and report both harness conditions separately. [Official announcement](https://arcprize.org/blog/astra)

- The host clarified final scoring: selected final notebooks are **not rerun**; their private scores are computed during the original submission run. Each run plays all 110 hidden environments, although only the public half determines the visible leaderboard score. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/729985)

- Kaggle analyzed 500 failed submissions: roughly one-third had no traceable visible error, while nearly 20% involved GPU-dependent code submitted without enabling a GPU. [Host announcement](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/727119)

## 2026-09-21 13:13 UTC -- NEW

- ARC Prize reported GPT-6 Astra scoring 62.7% on the Semi-Private set with its Standard harness and 99.9% with a Provider Adapter harness. ARC will now label both harness categories separately on its leaderboard. [ARC Prize announcement](https://arcprize.org/blog/astra)

- Lord Han Solo improved from 15.60% to 18.42%, moving from third to second place and overtaking NVARC3. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

## 2026-09-22 13:17 UTC -- NEW

- On July 27, organizers clarified that final-selected submissions are **not rerun**; their private scores are fixed during the original scoring run. Each submission evaluates against all 110 environments, while only the public-half score is displayed during the competition. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/729985)

- On July 17, ARC Prize published an analysis of 500 failed submissions: roughly one-third had no traceable notebook error, nearly 20% requested GPU workloads without enabling a GPU, and smaller categories included missing datasets/dependencies, CUDA OOM, incorrect API endpoints, and writes to read-only `/kaggle/input`. Organizers also confirmed that submission logs are intentionally restricted and private notebooks remain inaccessible to them until open-sourced. [Kaggle announcement](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/727119)

## 2026-09-23 13:13 UTC -- NEW

- Sep. 3: ARC Prize reported GPT-6 Astra scoring 62.7% on ARC-AGI-3 Semi-Private with the Standard harness and 99.9% with a Provider Adapter harness. Future ARC benchmark leaderboards will label these harness types separately. This was a Foundation benchmark evaluation, not a Kaggle competition submission. [ARC Prize](https://arcprize.org/blog/astra)

- Sep. 23: The Kaggle public leaderboard changed sharply: Lord Han Solo leads at 19.40, followed by Tufa Labs at 18.81, NVARC3 at 16.07, Yi-Chia Chen at 15.98, and Daniel Franzen at 13.12. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

## 2026-09-24 13:17 UTC -- NEW

- Sep. 23: Tufa Labs announced it will skip Milestone #2 and will not open-source its current solution on Sep. 30. It still plans to release its final solution after the competition ends. [Kaggle discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742801)

## 2026-09-25 13:12 UTC -- NEW

- **Kaggle leaderboard shift:** As of September 25 at 13:12 UTC, Lord Han Solo leads the public leaderboard with 19.45, followed by Tufa Labs at 18.81 and Yi-Chia Chen at 18.63. These are provisional public scores. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)
- **September 3 ARC Prize announcement:** GPT-6 Astra scored 62.7% on the semi-private benchmark with the Standard harness and 99.9% with the Provider Adapter harness. ARC Prize says it will label the two evaluation conditions separately on its leaderboard; these are separate from Kaggle prize submissions. [ARC Prize blog](https://arcprize.org/blog/astra)

## 2026-09-26 13:10 UTC -- NEW

- **Public leaderboard:** As of September 26, Tong Hui Kang leads with 20.53, moving ahead of Lord Han Solo (19.45). These scores are provisional. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)
- **Milestone #2:** Tufa Labs says it will skip the milestone prize and will not open source its solution by September 30. It plans to release its final solution when the competition ends. [Tufa Labs’ Kaggle discussion post](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742801)

## 2026-09-27 13:11 UTC -- NEW

As of September 27, Tufa Labs leads the provisional public leaderboard with **27.29**, ahead of Daniel Franzen (21.01), Lord Han Solo (20.80), and Tong Hui Kang (20.53). [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

## 2026-09-28 13:14 UTC -- NEW

- **Leaderboard change:** Yi-Chia Chen now leads the provisional public leaderboard with **28.34**. Tufa Labs is second at **27.29**. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)
- **Official benchmark result:** ARC Prize reported on September 3 that GPT-6 Astra scored **62.7%** on the Semi-Private set with its Standard harness and **99.9%** with its Provider Adapter harness. These are separate benchmark evaluations, not Kaggle competition submissions. [ARC Prize blog](https://arcprize.org/blog/astra)

## 2026-09-29 13:15 UTC -- NEW

- **Public leaderboard shakeup (September 29):** Tufa Labs leads at **45.33**, ahead of Yi-Chia Chen at **36.73** and Daniel Franzen at **26.55**. These are provisional public scores. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)
- **Milestone #2:** Tufa Labs says it will not open source its solution by the September 30 milestone deadline, so it does not plan to seek that milestone prize. It says it intends to release its final solution after the competition. [Tufa Labs’ Kaggle post](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742801)

## 2026-09-30 13:13 UTC -- NEW

**September 3 — New benchmark results and reporting policy:** ARC Prize reported GPT-6 Astra scoring **62.7%** with its Standard harness and **99.9%** with its Provider Adapter harness on ARC-AGI-3 Semi-Private. It also announced that its benchmark leaderboard will report both harnesses’ results with explicit evaluation-condition labels. [Official announcement](https://arcprize.org/blog/astra)

## 2026-10-01 13:11 UTC -- NEW

**September 29 — New benchmark results:** ARC Prize verified GPT-6.1 Sol scoring **52.7%** on ARC-AGI-3 Semi-Private with the Standard harness (max reasoning) and **96.4%** with the Provider Adapter harness (xhigh reasoning). [Official results](https://arcprize.org/results/openai-gpt-6-1-sol)

## 2026-10-02 13:12 UTC -- NEW

**September 3 — New benchmark results:** ARC Prize announced GPT-6 Astra scored **62.7%** on ARC-AGI-3 Semi-Private with the Standard harness (max reasoning) and **99.9%** with the Provider Adapter harness (high reasoning), establishing new state-of-the-art scores. ARC Prize also announced it would publish both harness configurations on its leaderboard. [Official announcement](https://arcprize.org/blog/astra)

## 2026-10-03 13:17 UTC -- NEW

- **October 3 — Kaggle leaderboard:** Tufa Labs leads with **52.51%**, followed by **Yi-Chia Chen (48.07%)** and **Andrew Reed (36.14%)** on the public competition leaderboard. [Official leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)

- **July 17 — Official submission diagnostics:** Organizers analyzed 500 failed submissions. Roughly one-third had no traceable notebook error; almost 20% required a GPU without enabling it. [Organizer announcement](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/727119)

## 2026-10-04 13:08 UTC -- NEW

- **September 3 — New ARC-AGI-3 results and reporting policy:** GPT-6 Astra scored **62.7%** on Semi-Private with the Standard harness and **99.9%** with the Provider Adapter harness. ARC Prize will publish both harness results with explicit labels on its benchmark leaderboard. [Official announcement](https://arcprize.org/blog/astra)

- **New official event:** ARC Prize announced a **Research Summit on October 23, 2026, in Boston**, hosted with MIT. [Official event page](https://arcprize.org/events/research-summit-2026)

## 2026-10-05 13:15 UTC -- NEW

- **October 1 — Milestone #2 winners announced:** Daniel Franzen: **27.9%, $25,000**; Lord Han Solo: **23.8%, $7,500**; Lohit Siriki: **22.5%, $5,000**. All three released their solutions as open source. [Official announcement](https://x.com/arcprize/status/2105737436450201734)

- **September 29 — Competition leaderboard shakeup:** Tufa Labs reclaimed first place with **45.33%**, improving its previous **27.29%** score. [Official announcement](https://x.com/arcprize/status/2104952919221289003)

Additional official ARC-AGI-3 Semi-Private results absent from your supplied findings:

| Model | Standard harness | Provider Adapter harness |
|---|---:|---:|
| [GPT-6.1 Sol](https://arcprize.org/results/openai-gpt-6-1-sol) | **52.7%** | **96.4%** |
| [Gemini 3.8 Flash](https://arcprize.org/results/google-gemini-3-8-flash) | **10.4%** | **35.0%** |
| [GPT-6 Sol](https://arcprize.org/results/openai-gpt-6-sol) | **4.6%** | **23.0%** |
| [Claude Opus 5 — July 24 announcement](https://arcprize.org/results/anthropic-claude-opus-5) | **30.2%** | — |

## 2026-10-06 13:12 UTC -- NEW

**September 3 — GPT-6 Astra results announced:** ARC-AGI-3 Semi-Private scores reached **62.7%** with the Standard harness (max reasoning) and **99.9%** with the Provider Adapter harness (high reasoning). [Official announcement](https://arcprize.org/blog/astra), [verified results](https://arcprize.org/results/openai-gpt-6-astra).

## 2026-10-07 13:11 UTC -- NEW

- **October 1 — Milestone #2 winners:** Daniel Franzen **27.9% ($25,000)**; Lord Han Solo **23.8% ($7,500)**; Lohit Siriki **22.5% ($5,000)**. [ARC Prize announcement](https://x.com/arcprize/status/2105737436450201734), [announcement mirror](https://site.twstalker.com/arcprize).

- **October 5 — Leaderboard snapshot:** Tufa Labs led with **55.89%**, followed by Yi-Chia Chen at **48.59%**. These are dated reported standings; the directly indexed Kaggle leaderboard was older. [Source](https://www.metirai.com/blog/arc-agi-3-kaggle-scores-surge-harnesses-arc-prize-2026).

- **September 29 — GPT-6.1 Sol verified results:** ARC-AGI-3 Semi-Private scores reached **52.7%** with the Standard harness at max reasoning and **96.4%** with the Provider Adapter harness at xhigh reasoning. [Official results](https://arcprize.org/results/openai-gpt-6-1-sol).

## 2026-10-08 13:10 UTC -- NEW

- **September 3 — GPT-6 Astra verified results:** **62.7%** on ARC-AGI-3 Semi-Private with the Standard harness (max reasoning), and **99.9%** with the Provider Adapter harness (high reasoning). ARC Prize also announced separate, labeled reporting of both harnesses. [Official announcement](https://arcprize.org/blog/astra)

- **October 23 — Research Summit:** ARC Prize announced a Boston research summit hosted with MIT; attendance and presentation applications are available. [Official event page](https://arcprize.org/events/research-summit-2026)

## 2026-10-09 13:12 UTC -- NEW

- **October 1 — Milestone #2 winners:** Daniel Franzen **27.9% ($25K)**; Lord Han Solo **23.8% ($7.5K)**; Lohit Siriki **22.5% ($5K)**. All three open-sourced their solutions. [Official announcement](https://x.com/arcprize/status/2105737436450201734), [archived text](https://postcutoff.com/p/x-arcprize-2105737436450201734/).

- **October leaderboard snapshot:** Tufa Labs leads at **55.89%**, followed by Yi-Chia Chen at **48.59%**. Verified through a reachable [Kaggle standings mirror](https://clist.by/standings/arc-prize-2026-arc-agi-3-general-knowledge-and-reasoning-artificial-intelligence-custom-metric-66453356/).

- **September 29 — GPT-6.1 Sol verified results:** **52.7%** on ARC-AGI-3 Semi-Private with the Standard harness at max reasoning; **96.4%** with the Provider Adapter harness at xhigh reasoning. [Official results](https://arcprize.org/results/openai-gpt-6-1-sol).

## 2026-10-10 13:12 UTC -- NEW

- **Leaderboard shakeup:** Yi-Chia Chen now leads at **59.17%**, ahead of Tufa Labs at **56.52%**, according to the latest [Kaggle standings mirror](https://clist.by/standings/arc-prize-2026-arc-agi-3-general-knowledge-and-reasoning-artificial-intelligence-custom-metric-66453356/).

- **September 3 — GPT-6 Astra results:** ARC Prize reported **62.7%** on ARC-AGI-3 Semi-Private with the Standard harness at max reasoning, and **99.9%** with the Provider Adapter harness at high reasoning. [Official announcement](https://arcprize.org/blog/astra).

## 2026-10-11 13:10 UTC -- NEW

- **October 1 — Milestone #2 winners:** Daniel Franzen **27.9% ($25,000)**; Lord Han Solo **23.8% ($7,500)**; Lohit Siriki **22.5% ($5,000)**. All three open-sourced their solutions. [ARC Prize announcement](https://x.com/arcprize/status/2105737436450201734)

Additional official ARC-AGI-3 Semi-Private results, showing each harness’s best score:

| Model and source | Standard | Provider Adapter |
|---|---:|---:|
| [GPT-6.1 Sol](https://arcprize.org/results/openai-gpt-6-1-sol) | 52.7% | 96.4% |
| [Gemini 3.8 Flash](https://arcprize.org/results/google-gemini-3-8-flash) | 10.4% | 35.0% |
| [GPT-6 Sol](https://arcprize.org/results/openai-gpt-6-sol) | 4.6% | 23.0% |
| [Grok 4.7](https://arcprize.org/results/xai-grok-4-7) | 1.8% | 10.0% |

- **Research Summit announced:** ARC Prize will host its 2026 Research Summit in Boston on **October 23**, in collaboration with MIT. [Official event page](https://arcprize.org/events/research-summit-2026)

## 2026-10-12 13:13 UTC -- NEW

**September 3 — GPT-6 Astra results:** ARC Prize announced new ARC-AGI-3 Semi-Private records: **62.7%** with the Standard harness (max reasoning; $26,098) and **99.9%** with the Provider Adapter harness (high reasoning; $18,817). At max reasoning with the adapter, Astra used fewer actions than the median tested human on **96% of levels**. [Official announcement](https://arcprize.org/blog/astra)

## 2026-10-13 13:13 UTC -- NEW

- **October 1 — Milestone #2 winners:** Daniel Franzen **27.9% ($25,000)**; Lord Han Solo **23.8% ($7,500)**; Lohit Siriki **22.5% ($5,000)**. All three open-sourced their solutions. [Official announcement](https://x.com/arcprize/status/2105737436450201734)

- **October 9 — Kaggle lead changed:** Yi-Chia Chen reached **59.17%**, overtaking Tufa Labs. [Official announcement](https://x.com/arcprize/status/2108577347192676612)

Additional official ARC-AGI-3 Semi-Private results, showing each model’s best score per harness:

| Model | Standard | Provider Adapter |
|---|---:|---:|
| [GPT-6.1 Sol](https://arcprize.org/results/openai-gpt-6-1-sol) | 52.7% | 96.4% |
| [GPT-6 Sol](https://arcprize.org/results/openai-gpt-6-sol) | 4.6% | 23.0% |
| [Gemini 3.8 Flash](https://arcprize.org/results/google-gemini-3-8-flash) | 10.4% | 35.0% |
| [Grok 4.7](https://arcprize.org/results/xai-grok-4-7) | 1.8% | 10.0% |

## 2026-10-14 13:14 UTC -- NEW

- **October 13 — Tufa Labs retook first place** on the ARC-AGI-3 Kaggle leaderboard with **68.91%**, overtaking Yi-Chia Chen. [Official announcement](https://x.com/arcprize/status/2110031207601979715)

- **October 13 — DeepSeek V4.1 Flash results announced:** best Semi-Private scores were **0.85% Standard** and **3.26% Provider Adapter**. ARC Prize called it the first model to exceed 3% for under $1,000 total evaluation cost (**$878**). [Results](https://arcprize.org/results/deepseek-v4-1-flash), [announcement](https://x.com/arcprize/status/2110060578530001231)

- **September 3 — GPT-6 Astra announcement:** **62.7% Standard** and **99.9% Provider Adapter** on ARC-AGI-3 Semi-Private—an official result absent from your previous findings. [Official blog](https://arcprize.org/blog/astra)

## 2026-10-15 13:10 UTC -- NEW

- **October 14 — Haiku 5.5 results announced:** ARC-AGI-3 Semi-Private scores of **0.5% Standard** ($388) and **2.8% Provider Adapter** ($437), both at max reasoning. [Official announcement](https://x.com/arcprize/status/2110417867288039864), [results](https://arcprize.org/results/anthropic-claude-haiku-5-5).

- **October 1 — Milestone #2 winners announced:** Daniel Franzen **27.9% / $25,000**; Lord Han Solo **23.8% / $7,500**; Lohit Siriki **22.5% / $5,000**. All three open-sourced their solutions. [Official announcement](https://x.com/arcprize/status/2105737436450201734).

Additional official ARC-AGI-3 Semi-Private results absent from the supplied history, showing each harness’s best score:

| Model / official results | Standard | Provider Adapter |
|---|---:|---:|
| [GPT-6.1 Sol](https://arcprize.org/results/openai-gpt-6-1-sol) | 52.7% | 96.4% |
| [GPT-6 Sol](https://arcprize.org/results/openai-gpt-6-sol) | 4.6% | 23.0% |
| [Grok 4.7](https://arcprize.org/results/xai-grok-4-7) | 1.8% | 10.0% |
| [Gemini 3.8 Flash](https://arcprize.org/results/google-gemini-3-8-flash) | 10.4% | 35.0% |
| [Claude Opus 5](https://arcprize.org/results/anthropic-claude-opus-5) | 30.2% | — |

## 2026-10-16 13:11 UTC -- NEW

Official ARC-AGI-3 Semi-Private results absent from your supplied history, showing each harness’s best score:

| Date (2026) | Model / official source | Standard | Provider Adapter |
|---|---|---:|---:|
| October 13 | [Gemini 4 Argon](https://arcprize.org/results/google-gemini-4-argon) | 49.8% | 97.5% |
| September 22 | [GPT-6 Luna](https://arcprize.org/results/openai-gpt-6-luna) | 0.2% | 0.6% |
| September 10 | [DeepSeek V4.1 Flash](https://arcprize.org/results/deepseek-v4-1-flash) | 0.9% | 3.3% |
| September 3 | [GPT-6 Astra announcement](https://arcprize.org/blog/astra) | 62.7% | 99.9% |
| August 11 | [Grok 4.6](https://arcprize.org/results/xai-grok-4-6) | 2.1% | — |
| July 16 | [Grok 4.5](https://arcprize.org/results/xai-grok-4-5) | 0.3% | — |

Gemini 4 Argon’s Standard evaluation was incomplete because of API issues: its best-scoring configuration completed 42 of 55 environments; the reported score includes all 55, retaining partial credit from incomplete runs. [Official evaluation note](https://arcprize.org/results/google-gemini-4-argon)

## 2026-10-17 13:10 UTC -- NEW

**Milestone #2 winners, announced October 1:** Daniel Franzen — **27.9%, $25,000**; Lord Han Solo — **23.8%, $7,500**; Lohit Siriki — **22.5%, $5,000**. All three released their solutions. [Official announcement](https://x.com/arcprize/status/2105737436450201734), [archived announcement](https://postcutoff.com/p/x-arcprize-2105737436450201734/).

**Kaggle leaderboard shakeup:** ARC Prize reported that Tufa Labs reclaimed first place with **68.91%**, improving from approximately 56%. [ARC Prize announcement mirror](https://www.techtwitter.com/profiles/arcprize).

Additional official ARC-AGI-3 Semi-Private results absent from your supplied history, showing each harness’s best score:

| Date (2026) | Model / official source | Standard | Provider Adapter |
|---|---|---:|---:|
| October 7 | [Claude Haiku 5.5](https://arcprize.org/results/anthropic-claude-haiku-5-5) | 0.5% | 2.8% |
| September 29 | [GPT-6.1 Sol](https://arcprize.org/results/openai-gpt-6-1-sol) | 52.7% | 96.4% |
| September 22 | [GPT-6 Sol](https://arcprize.org/results/openai-gpt-6-sol) | 4.6% | 23.0% |
| September 21 | [Grok 4.7](https://arcprize.org/results/xai-grok-4-7) | 1.8% | 10.0% |
| September 2 | [Gemini 3.8 Flash](https://arcprize.org/results/google-gemini-3-8-flash) | 10.4% | 35.0% |
| July 24 | [Claude Opus 5](https://arcprize.org/results/anthropic-claude-opus-5) | 30.2% | — |

## 2026-10-18 13:10 UTC -- NEW

Additional official ARC-AGI-3 Semi-Private results absent from your supplied history, showing each harness’s best score:

| Model / official source | Standard | Provider Adapter |
|---|---:|---:|
| [Gemini 4 Argon](https://arcprize.org/results/google-gemini-4-argon) | 49.8% | 97.5% |
| [GPT-6 Astra](https://arcprize.org/blog/astra) | 62.7% | 99.9% |
| [DeepSeek V4.1 Flash](https://arcprize.org/results/deepseek-v4-1-flash) | 0.9% | 3.3% |
| [GPT-6 Luna](https://arcprize.org/results/openai-gpt-6-luna) | 0.2% | 0.6% |
| [Grok 4.6](https://arcprize.org/results/xai-grok-4-6) | 2.11% | — |

Gemini’s Standard evaluation encountered API failures: its best-scoring configuration completed 42 of 55 tasks; the reported score includes all 55, retaining partial credit from incomplete runs. [Official evaluation notes](https://arcprize.org/results/google-gemini-4-argon).

## 2026-10-19 13:13 UTC -- NEW

**Milestone #2 results, announced October 1:** Daniel Franzen won with **27.9% ($25K)**; Lord Han Solo placed second with **23.8% ($7.5K)**; Lohit Siriki placed third with **22.5% ($5K)**. All three open-sourced their solutions. [ARC Prize announcement](https://x.com/arcprize/status/2105737436450201734).

**Leaderboard shakeup:** On October 13, Tufa Labs reclaimed first place on the Kaggle public leaderboard with **68.91%**, up from approximately 56%. [ARC Prize announcement](https://x.com/arcprize/status/2110031207601979715).

Additional official ARC-AGI-3 Semi-Private results absent from your supplied history, showing each harness’s best score:

| Model / official source | Standard | Provider Adapter |
|---|---:|---:|
| [GPT-6.1 Sol](https://arcprize.org/results/openai-gpt-6-1-sol) | 52.7% | 96.4% |
| [Claude Opus 5](https://arcprize.org/results/anthropic-claude-opus-5) | 30.2% | — |
| [GPT-6 Sol](https://arcprize.org/results/openai-gpt-6-sol) | 4.6% | 23.0% |
| [Grok 4.7](https://arcprize.org/results/xai-grok-4-7) | 1.8% | 10.0% |
| [Claude Haiku 5.5](https://arcprize.org/results/anthropic-claude-haiku-5-5) | 0.5% | 2.8% |
| [Grok 4.5](https://arcprize.org/results/xai-grok-4-5) | 0.3% | — |

## 2026-10-20 13:11 UTC -- NEW

Additional official ARC-AGI-3 Semi-Private results absent from your history, showing each harness’s best score:

| Date (2026) | Model / official source | Standard | Provider Adapter |
|---|---|---:|---:|
| Oct 13 | [Gemini 4 Argon](https://arcprize.org/results/google-gemini-4-argon) | 49.8%* | 97.5% |
| Sep 22 | [GPT-6 Luna](https://arcprize.org/results/openai-gpt-6-luna) | 0.2% | 0.6% |
| Sep 10 | [DeepSeek V4.1 Flash](https://arcprize.org/results/deepseek-v4-1-flash) | 0.9% | 3.3% |
| Sep 2 | [GPT-6 Astra](https://arcprize.org/results/openai-gpt-6-astra) | 62.7% | 99.9% |
| Sep 2 | [Gemini 3.8 Flash](https://arcprize.org/results/google-gemini-3-8-flash) | 10.4% | 35.0% |
| Aug 11 | [Grok 4.6](https://arcprize.org/results/xai-grok-4-6) | 2.1% | — |

*Argon’s best Standard run completed 42/55 tasks because of API issues; its reported score includes all 55 tasks and partial credit from incomplete runs. [Official evaluation](https://arcprize.org/results/google-gemini-4-argon).

**September 3:** ARC Prize reported that Astra at maximum reasoning with the Provider Adapter used fewer actions than the median successful human on **96% of levels**, averaging **51.7% fewer actions per level**. [Official blog announcement](https://arcprize.org/blog/astra).

## 2026-10-21 13:12 UTC -- NEW

**October 1 — Milestone #2 winners announced:** Daniel Franzen scored **27.9%**, winning **$25,000**; Lord Han Solo scored **23.8%**, winning **$7,500**; Lohit Siriki scored **22.5%**, winning **$5,000**. All three open-sourced their solutions. [Official announcement](https://x.com/arcprize/status/2105737436450201734).

**October 13 — Tufa Labs reclaimed first place** on the ARC-AGI-3 competition leaderboard with **68.91%**, up from approximately 56%. [Official announcement](https://x.com/arcprize/status/2110031207601979715).

Additional official ARC-AGI-3 results absent from your prior findings, showing each harness’s best score:

| Date (2026) | Model / official source | Standard | Provider Adapter |
|---|---|---:|---:|
| Oct 7 | [Claude Haiku 5.5](https://arcprize.org/results/anthropic-claude-haiku-5-5) | 0.5% | 2.8% |
| Sep 29 | [GPT-6.1 Sol](https://arcprize.org/results/openai-gpt-6-1-sol) | 52.7% | 96.4% |
| Sep 22 | [GPT-6 Sol](https://arcprize.org/results/openai-gpt-6-sol) | 4.6% | 23.0% |
| Sep 21 | [Grok 4.7](https://arcprize.org/results/xai-grok-4-7) | 1.8% | 10.0% |
| Jul 24 | [Claude Opus 5](https://arcprize.org/results/anthropic-claude-opus-5) | 30.2% | — |
| Jul 16 | [Grok 4.5](https://arcprize.org/results/xai-grok-4-5) | 0.3% | — |

## 2026-10-22 13:11 UTC -- NEW

Additional official ARC-AGI-3 results absent from your prior findings, showing each harness’s best score:

| Result-page date (2026) | Model / official source | Standard | Provider Adapter |
|---|---|---:|---:|
| Oct 13 | [Gemini 4 Argon](https://arcprize.org/results/google-gemini-4-argon) | 49.8% | 97.5% |
| Sep 28 | [Claude Sonnet 5.5](https://arcprize.org/results/anthropic-claude-sonnet-5-5) | 24.3% | 72.4% |
| Sep 22 | [GPT-6 Luna](https://arcprize.org/results/openai-gpt-6-luna) | 0.2% | 0.6% |
| Sep 10 | [DeepSeek V4.1 Flash](https://arcprize.org/results/deepseek-v4-1-flash) | 0.9% | 3.3% |
| Sep 2 | [GPT-6 Astra](https://arcprize.org/results/openai-gpt-6-astra) | 62.7% | 99.9% |
| Sep 2 | [Gemini 3.8 Flash](https://arcprize.org/results/google-gemini-3-8-flash) | 10.4% | 35.0% |
| Aug 11 | [Grok 4.6](https://arcprize.org/results/xai-grok-4-6) | 2.1% | — |

Gemini 4 Argon’s standard-harness evaluation encountered API failures: only 42/55 low-reasoning runs completed. Its reported 49.8% includes all 55 environments, retaining partial credit from incomplete runs. [Official evaluation notes](https://arcprize.org/results/google-gemini-4-argon).

## 2026-10-23 13:11 UTC -- NEW

- **Milestone #2 winners, announced October 1:** Daniel Franzen — **27.9%, $25,000**; Lord Han Solo — **23.8%, $7,500**; Lohit Siriki — **22.5%, $5,000**. [Official announcement](https://x.com/arcprize/status/2105737436450201734), [archived text](https://postcutoff.com/p/x-arcprize-2105737436450201734/).
- **October 13 leaderboard change:** Tufa Labs reclaimed first place with **68.91%**, up from approximately 56%. [Official announcement](https://x.com/arcprize/status/2110031207601979715), [mirrored post](https://www.techtwitter.com/tweet/d29c3bd7-419a-4478-abf7-dda52182804a).

Additional official ARC-AGI-3 results absent from your supplied findings, showing each harness’s best score:

| Result-page date (2026) | Model / source | Standard or sole reported harness | Provider Adapter |
|---|---|---:|---:|
| Oct 7 | [Claude Haiku 5.5](https://arcprize.org/results/anthropic-claude-haiku-5-5) | 0.5% | 2.8% |
| Sep 29 | [GPT-6.1 Sol](https://arcprize.org/results/openai-gpt-6-1-sol) | 52.7% | 96.4% |
| Sep 22 | [GPT-6 Sol](https://arcprize.org/results/openai-gpt-6-sol) | 4.6% | 23.0% |
| Sep 21 | [Grok 4.7](https://arcprize.org/results/xai-grok-4-7) | 1.8% | 10.0% |
| Jul 24 | [Claude Opus 5](https://arcprize.org/results/anthropic-claude-opus-5) | 30.2% | — |
| Jul 16 | [Grok 4.5](https://arcprize.org/results/xai-grok-4-5) | 0.3% | — |

## 2026-10-24 13:13 UTC -- NEW

Additional official ARC-AGI-3 **Semi-Private benchmark results** absent from your prior findings, showing each harness’s best score:

| Result-page date (2026) | Model / source | Standard or sole harness | Provider Adapter |
|---|---|---:|---:|
| Oct 13 | [Gemini 4 Argon](https://arcprize.org/results/google-gemini-4-argon) | 49.8%* | 97.5% |
| Sep 28 | [Claude Sonnet 5.5](https://arcprize.org/results/anthropic-claude-sonnet-5-5) | 24.3% | 72.4% |
| Sep 22 | [GPT-6 Luna](https://arcprize.org/results/openai-gpt-6-luna) | 0.2% | 0.6% |
| Sep 10 | [DeepSeek V4.1 Flash](https://arcprize.org/results/deepseek-v4-1-flash) | 0.9% | 3.3% |
| Sep 2 | [GPT-6 Astra](https://arcprize.org/results/openai-gpt-6-astra) | 62.7% | 99.9% |
| Sep 2 | [Gemini 3.8 Flash](https://arcprize.org/results/google-gemini-3-8-flash) | 10.4% | 35.0% |
| Aug 11 | [Grok 4.6](https://arcprize.org/results/xai-grok-4-6) | 2.1% | — |

*Gemini 4 Argon’s standard-harness evaluation encountered API failures: its best run completed 42/55 games; the reported score includes all 55, retaining partial credit from incomplete runs. [Official results](https://arcprize.org/results/google-gemini-4-argon).

The **September 3 official blog** additionally reports that Astra at max reasoning with Provider Adapter used fewer actions than the human baseline on **96% of levels**, averaging **51.7% fewer actions per level**. [Official announcement](https://arcprize.org/blog/astra).

## 2026-10-25 13:13 UTC -- NEW

- **Milestone #2 winners, announced October 1:** Daniel Franzen — **27.9%, $25,000**; Lord Han Solo — **23.8%, $7,500**; Lohit Siriki — **22.5%, $5,000**. All three open-sourced their solutions. [ARC Prize announcement](https://x.com/arcprize/status/2105737436450201734), [announcement mirror](https://site.twstalker.com/arcprize/status/2105737436450201734).

- **Kaggle leaderboard lead changes:** ARC Prize announced Yi-Chia Chen taking first with **59.17% on October 9**, followed by Tufa Labs reclaiming first with **68.91% on October 13**. [Chen announcement](https://x.com/arcprize/status/2108577347192676612), [Tufa announcement](https://x.com/arcprize/status/2110031207601979715).

Additional official **Semi-Private benchmark results** absent from your supplied findings, showing each harness’s best score:

| Result-page date (2026) | Model / source | Standard or sole harness | Provider Adapter |
|---|---|---:|---:|
| Oct 7 | [Claude Haiku 5.5](https://arcprize.org/results/anthropic-claude-haiku-5-5) | 0.5% | 2.8% |
| Sep 29 | [GPT-6.1 Sol](https://arcprize.org/results/openai-gpt-6-1-sol) | 52.7% | 96.4% |
| Sep 22 | [GPT-6 Sol](https://arcprize.org/results/openai-gpt-6-sol) | 4.6% | 23.0% |
| Sep 21 | [Grok 4.7](https://arcprize.org/results/xai-grok-4-7) | 1.8% | 10.0% |
| Jul 24 | [Claude Opus 5](https://arcprize.org/results/anthropic-claude-opus-5) | 30.2% | — |
| Jul 16 | [Grok 4.5](https://arcprize.org/results/xai-grok-4-5) | 0.3% | — |

## 2026-10-26 13:12 UTC -- NEW

Official ARC-AGI-3 **Semi-Private results missing from the supplied findings**, showing each harness’s best score:

| Result-page date (2026) | Model / official source | Standard | Provider Adapter |
|---|---|---:|---:|
| Oct 13 | [Gemini 4 Argon](https://arcprize.org/results/google-gemini-4-argon) | 49.8% | 97.5% |
| Sep 28 | [Claude Sonnet 5.5](https://arcprize.org/results/anthropic-claude-sonnet-5-5) | 24.3% | 72.4% |
| Sep 22 | [GPT-6 Luna](https://arcprize.org/results/openai-gpt-6-luna) | 0.2% | 0.6% |
| Sep 10 | [DeepSeek V4.1 Flash](https://arcprize.org/results/deepseek-v4-1-flash) | 0.9% | 3.3% |
| Sep 2 | [GPT-6 Astra](https://arcprize.org/results/openai-gpt-6-astra) | 62.7% | 99.9% |
| Sep 2 | [Gemini 3.8 Flash](https://arcprize.org/results/google-gemini-3-8-flash) | 10.4% | 35.0% |
| Aug 11 | [Grok 4.6](https://arcprize.org/results/xai-grok-4-6) | 2.1% | — |

**September 3 — action-efficiency milestone:** ARC Prize announced that GPT-6 Astra, at max reasoning with the Provider Adapter, used fewer actions than the human median on **96% of levels**, averaging **51.7% fewer actions per level**. [Official blog](https://arcprize.org/blog/astra)

**Gemini 4 Argon evaluation limitation:** API issues left Standard-harness runs incomplete: low reasoning completed 42/55 games, medium 46/55, and high 19/55. Published scores retain partial credit across all 55 games; no high-reasoning Standard score was published. [Official results](https://arcprize.org/results/google-gemini-4-argon)

## 2026-10-27 13:12 UTC -- NEW

- **October 1 — Milestone #2 winners:** Daniel Franzen won with **27.9% ($25,000)**; Lord Han Solo placed second with **23.8% ($7,500)**; Lohit Siriki placed third with **22.5% ($5,000)**. All three released their solutions. [Official announcement](https://x.com/arcprize/status/2105737436450201734)

- **October 26 — leaderboard lead changes:** ARC Prize announced Yi-Chia Chen @ Fields Model reclaiming first place at **71.48%**. Tufa Labs follows at **68.91%**, then Team Turducken at **56.02%**. [Announcement mirror](https://teapaw.org/arcprize), [standings](https://clist.by/standings/arc-prize-2026-arc-agi-3-general-knowledge-and-reasoning-artificial-intelligence-custom-metric-66453356/)

Additional official ARC-AGI-3 evaluations absent from the supplied findings, using result-page dates:

| Date (2026) | Model / official source | Best published scores |
|---|---|---|
| Oct 7 | [Claude Haiku 5.5](https://arcprize.org/results/anthropic-claude-haiku-5-5) | Standard **0.5%**; Provider Adapter **2.8%** |
| Sep 29 | [GPT-6.1 Sol](https://arcprize.org/results/openai-gpt-6-1-sol) | Standard **52.7%**; Provider Adapter **96.4%** |
| Sep 22 | [GPT-6 Sol](https://arcprize.org/results/openai-gpt-6-sol) | Standard **4.6%**; Provider Adapter **23.0%** |
| Sep 21 | [Grok 4.7](https://arcprize.org/results/xai-grok-4-7) | Standard **1.8%**; Provider Adapter **10.0%** |
| Jul 24 | [Claude Opus 5](https://arcprize.org/results/anthropic-claude-opus-5) | **30.2%**, High reasoning |
| Jul 16 | [Grok 4.5](https://arcprize.org/results/xai-grok-4-5) | **0.3%** |

## 2026-10-28 13:14 UTC -- NEW

- **October 27 — Leader improves:** Yi-Chia Chen @ Fields Model raised its public leaderboard score from 71.48% to **75.56%**. [Dated leaderboard report](https://arc.markbarney.net/news/2026-10-27-evening-arc-3)
- **October 22–26 — Evaluation infrastructure incident:** The ARC Daily Digest reports Kaggle staff acknowledged dataset-cache failures causing slow loading and startup timeouts. Some rescores began October 24; a broader investigation remained open October 26. [Reporting quoting staff updates](https://arc.markbarney.net/news)

Additional official ARC-AGI-3 evaluations absent from your supplied findings, showing the best published score per harness:

| Date (2026) | Model / official source | Standard | Provider Adapter |
|---|---|---:|---:|
| Oct 13 | [Gemini 4 Argon](https://arcprize.org/results/google-gemini-4-argon) | 49.8%* | 97.5% |
| Sep 28 | [Claude Sonnet 5.5](https://arcprize.org/results/anthropic-claude-sonnet-5-5) | 24.3% | 72.4% |
| Sep 22 | [GPT-6 Luna](https://arcprize.org/results/openai-gpt-6-luna) | 0.2% | 0.6% |
| Sep 10 | [DeepSeek V4.1 Flash](https://arcprize.org/results/deepseek-v4-1-flash) | 0.9% | 3.3% |
| Sep 2 | [GPT-6 Astra](https://arcprize.org/results/openai-gpt-6-astra) | 62.7% | 99.9% |
| Sep 2 | [Gemini 3.8 Flash](https://arcprize.org/results/google-gemini-3-8-flash) | 10.4% | 35.0% |
| Aug 11 | [Grok 4.6](https://arcprize.org/results/xai-grok-4-6) | 2.11% | — |

*Gemini 4 Argon’s Standard evaluation was incomplete because of API issues; its reported score includes partial credit across all 55 environments. [Official explanation](https://arcprize.org/results/google-gemini-4-argon)

## 2026-10-29 13:13 UTC -- NEW

- **October 29 — Leaderboard movement:** Tufa Labs improved from **68.91% to 70.02%**, retaining second place. **Xz jumped from 28.41% to 52.95%**, reaching fourth. [Dated leaderboard report](https://arc.markbarney.net/news/2026-10-29-morning-arc-3)
- **October 1 — Milestone #2 winners announced:** Daniel Franzen won **$25,000** with **27.9%**; Lord Han Solo won **$7,500** with **23.8%**; Lohit Siriki won **$5,000** with **22.5%**. All three open-sourced their agents. [ARC Prize announcement](https://x.com/arcprize/status/2105737436450201734), [results report](https://competopia.ai/news/arc-prize-announces-milestone-2-winners-for-arc-agi-3-kaggle-competition/)

Additional official ARC-AGI-3 evaluations absent from your baseline and prior findings, showing the best published score per harness:

| Date (2026) | Model / official source | Standard | Provider Adapter |
|---|---|---:|---:|
| Oct 15 | [Muse Spark Open](https://arcprize.org/results/meta-muse-spark-open) | 0.1% | 0.4% |
| Oct 7 | [Claude Haiku 5.5](https://arcprize.org/results/anthropic-claude-haiku-5-5) | 0.5% | 2.8% |
| Sep 29 | [GPT-6.1 Sol](https://arcprize.org/results/openai-gpt-6-1-sol) | 52.7% | 96.4% |
| Sep 22 | [GPT-6 Sol](https://arcprize.org/results/openai-gpt-6-sol) | 4.6% | 23.0% |
| Sep 21 | [Grok 4.7](https://arcprize.org/results/xai-grok-4-7) | 1.8% | 10.0% |
| Jul 24 | [Claude Opus 5](https://arcprize.org/results/anthropic-claude-opus-5) | 30.2% | — |
| Jul 16 | [Grok 4.5](https://arcprize.org/results/xai-grok-4-5) | 0.3% | — |

## 2026-10-30 13:12 UTC -- NEW

- **October 29, later update — Xz takes third:** Now named “faster machine is all you need,” the entry improved from **52.95% to 58.59%**, overtaking Team Turducken at **56.02%**. [Leaderboard report](https://arc.markbarney.net/news)

- **October 24–26 — Submission failures and rescoring:** Kaggle staff acknowledged dataset-cache/run problems, confirmed some rescores had begun, and continued investigating broader platform issues. [Staff-update reporting](https://arc.markbarney.net/news)

Additional official ARC-AGI-3 evaluations absent from your prior findings, showing the best published Semi-Private score per harness:

| Model / official source | Standard | Provider Adapter |
|---|---:|---:|
| [Gemini 4 Argon](https://arcprize.org/results/google-gemini-4-argon) | 49.8%* | 97.5% |
| [Claude Sonnet 5.5](https://arcprize.org/results/anthropic-claude-sonnet-5-5) | 24.3% | 72.4% |
| [GPT-6 Luna](https://arcprize.org/results/openai-gpt-6-luna) | 0.2% | 0.6% |
| [DeepSeek V4.1 Flash](https://arcprize.org/results/deepseek-v4-1-flash) | 0.9% | 3.3% |
| [GPT-6 Astra](https://arcprize.org/blog/astra) | 62.7% | 99.9% |
| [Gemini 3.8 Flash](https://arcprize.org/results/google-gemini-3-8-flash) | 10.4% | 35.0% |
| [Grok 4.6](https://arcprize.org/results/xai-grok-4-6) | 2.1% | — |

*Argon’s Standard evaluation suffered API failures; the published score includes all 55 tasks and retains partial credit from incomplete runs. [Official explanation](https://arcprize.org/results/google-gemini-4-argon)

## 2026-10-31 13:13 UTC -- NEW

- **October 30 — No deadline extension:** The ARC Daily Digest reports that an ARC Prize Discord moderator confirmed the deadline will hold despite scoring queues and GPU slowdowns, urging competitors to submit final runs early. [Report](https://arc.markbarney.net/news)

- **October 30 — New public gold positions:** pensukesan climbed from 28th to 13th at **42.27%**, paul from 64th to 16th at **40.75%**, and Lord Han Solo from 31st to 17th at **39.94%**. [Leaderboard reporting](https://arc.markbarney.net/news/wire)

- **October 1 — Milestone #2 results:** Daniel Franzen won with **27.9% ($25,000)**; Lord Han Solo placed second with **23.8% ($7,500)**; Lohit Siriki placed third with **22.5% ($5,000)**. These are the qualifying open-source prize placements. [ARC Prize announcement, mirrored](https://site.twstalker.com/arcprize/status/2105737436450201734)

Additional official ARC-AGI-3 Semi-Private evaluations absent from your supplied findings, showing the best score per harness:

| Model / official source | Standard | Provider Adapter |
|---|---:|---:|
| [GPT-6.1 Sol](https://arcprize.org/results/openai-gpt-6-1-sol) | 52.7% | 96.4% |
| [GPT-6 Sol](https://arcprize.org/results/openai-gpt-6-sol) | 4.6% | 23.0% |
| [Grok 4.7](https://arcprize.org/results/xai-grok-4-7) | 1.8% | 10.0% |
| [Claude Haiku 5.5](https://arcprize.org/results/anthropic-claude-haiku-5-5) | 0.5% | 2.8% |
| [Muse Spark Open](https://arcprize.org/results/meta-muse-spark-open) | 0.1% | 0.4% |

## 2026-11-01 14:11 UTC -- NEW

- **October 31 — New public gold entrant:** “All your GPU are belong to us” climbed from **31st to 14th**, reaching **41.81%**, up **4.01 points**. [Leaderboard report](https://arc.markbarney.net/news/wire)
- **October 31 — Further gold-place movement:** rellik13 rose from Thursday’s **29th to 18th**; insuperabilehart advanced from **20th to 15th**. [Report](https://arc.markbarney.net/news)

Additional official ARC-AGI-3 Semi-Private evaluations absent from your prior findings:

| Model / source | Standard | Provider Adapter |
|---|---:|---:|
| [GPT-6 Astra](https://arcprize.org/results/openai-gpt-6-astra) | 62.7% | 99.9% |
| [Gemini 4 Argon](https://arcprize.org/results/google-gemini-4-argon) | 49.8% | 97.5% |
| [Claude Sonnet 5.5](https://arcprize.org/results/anthropic-claude-sonnet-5-5) | 24.3% | 72.4% |
| [Gemini 3.8 Flash](https://arcprize.org/results/google-gemini-3-8-flash) | 10.4% | 35.0% |
| [DeepSeek V4.1 Flash](https://arcprize.org/results/deepseek-v4-1-flash) | 0.9% | 3.3% |
| [GPT-6 Luna](https://arcprize.org/results/openai-gpt-6-luna) | 0.2% | 0.6% |

Gemini 4 Argon’s Standard evaluation suffered API failures: its best-scoring configuration completed **42 of 55 tasks**; the reported score includes all 55, retaining partial credit from incomplete runs. [Official evaluation details](https://arcprize.org/results/google-gemini-4-argon)

## 2026-11-02 14:13 UTC -- NEW

- **November 1 — NVARC3 jumps to fourth:** Rose from **8th to 4th**, improving **49.89% → 56.15%** (+6.26 points), overtaking Team Turducken at **56.02%** on the public leaderboard. [Report](https://arc.markbarney.net/news)

- **October 1 — Milestone #2 winners announced:** **Daniel Franzen:** 27.9%, $25,000; **Lord Han Solo:** 23.8%, $7,500; **Lohit Siriki:** 22.5%, $5,000. All three open-sourced their agents. [Results report](https://competopia.ai/news/arc-prize-announces-milestone-2-winners-for-arc-agi-3-kaggle-competition/)

## 2026-11-03 14:11 UTC -- NEW

- **November 3 — NVARC3 reaches third:** Improved **56.15% → 60.95%**, overtaking **xz (58.59%)**. The public leaderboard now has **Yi-Chia Chen @ Fields Model first (75.56%)** and **Tufa Labs second (70.24%)**. Standings remain provisional. [Leaderboard snapshot](https://arc.markbarney.net/arc-leaderboards)

- **October 24–26 — Kaggle acknowledges evaluation failures:** Staff confirmed dataset/model cache instability and broader platform problems affecting runs; some rescores had started. [Report with links to staff discussions](https://arc.markbarney.net/news/2026-10-27-morning-arc-3)

- **October 13 — Gemini 4 Argon verified results:** ARC Prize reports **97.5% with the Provider Adapter harness** and **49.8% with the Standard harness** on ARC-AGI-3 Semi-Private. API failures left the Standard evaluation incomplete. [Official results](https://arcprize.org/results/google-gemini-4-argon)

- **September 3 — Official harness distinction and Astra results:** ARC Prize announced **62.7% using its Standard harness** and **99.9% using a Provider Adapter harness** on Semi-Private. The adapter preserves reasoning state between requests and supports context compaction; the two evaluation conditions are reported separately. [Official announcement](https://arcprize.org/blog/astra)

## 2026-11-04 14:12 UTC -- NEW

**October 1 — Milestone #2 results:** Daniel Franzen won **$25,000 (27.9%)**, Lord Han Solo **$7,500 (23.8%)**, and Lohit Siriki **$5,000 (22.5%)**. All three winning solutions were open-sourced. [Official announcement](https://x.com/arcprize/status/2105737436450201734) · [Readable mirror](https://site.twstalker.com/arcprize/status/2105737436450201734)

## 2026-11-05 14:12 UTC -- NEW

- **September 3 — GPT-6 Astra:** ARC Prize reported **99.9% on ARC-AGI-3 Semi-Private** using its Provider Adapter harness, versus **62.7% with the Standard harness**. ARC Prize also announced that future leaderboard reporting would show both harness configurations separately. [Official announcement](https://arcprize.org/blog/astra)

- **October 13 — Gemini 4 Argon:** ARC Prize published a **97.5% Semi-Private score** using the Provider Adapter harness at low reasoning. [Official benchmark results](https://arcprize.org/results/google-gemini-4-argon)

Live Kaggle standings and the full discussion index were inaccessible; discussion checks were limited to indexed threads.

## 2026-11-06 14:12 UTC -- NEW

- **October 1 — Milestone #2 winners:** Daniel Franzen placed first (**27.9%, $25,000**), Lord Han Solo second (**23.8%, $7,500**), and Lohit Siriki third (**22.5%, $5,000**). All three open-sourced their solutions. [ARC Prize announcement](https://x.com/arcprize/status/2105737436450201734), [indexed announcement](https://site.twstalker.com/arcprize).

- **September 29 — GPT-6.1 Sol:** Official ARC-AGI-3 Semi-Private results show **96.4% with Provider Adapter** and **52.7% with Standard**, using each harness’s best reasoning configuration. [Official results](https://arcprize.org/results/openai-gpt-6-1-sol).

- **September 28 — Claude Sonnet 5.5:** Official Semi-Private results show **72.4% with Provider Adapter** and **24.3% with Standard**, both at xhigh reasoning. [Official results](https://arcprize.org/results/anthropic-claude-sonnet-5-5).

- **October 15–17 — Additional verified results:** Muse Spark Open scored **0.4%**, and DeepSeek V4.1 Flash 1017 scored **5.8%**, on Semi-Private using Provider Adapter. [Muse results](https://arcprize.org/results/meta-muse-spark-open), [DeepSeek results](https://arcprize.org/results/deepseek-v4-1-flash-1017).

- **Scoring clarification:** Greg Kamradt confirmed that no-op game actions, including clicks that leave the board unchanged, consume action budget and count toward efficiency scoring; the scored server matches offline competition mode. [Host confirmation](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/718638).

Live Kaggle standings and the full discussion index remained inaccessible; discussion coverage used indexed threads.

## 2026-11-07 14:11 UTC -- NEW

- **November 7 — Public leaderboard:** Yi-Chia Chen @ Fields Model leads with **75.56**, followed by **Tufa Labs (70.24)** and **NVARC3 (60.95)**. [Dated leaderboard mirror](https://arc.markbarney.net/arc-leaderboards)

- **November 3 — Participation totals:** Greg Kamradt reported **18,500 entrants and 67,000 submissions** for ARC-AGI-3. [Announcement](https://x.com/GregKamradt/status/2117407059364958226), [indexed copy](https://digg.com/ai/xhwdv721)

Live Kaggle standings and full discussions remained unreadable; the mirrored public standings are provisional.

## 2026-11-08 14:11 UTC -- NEW

- **October 26 — Model eligibility:** ARC Prize cleared **Qwen3.8-Flash-Next** for competition use following licensing concerns. [Reported organizer clarification](https://arc.markbarney.net/news/2026-10-26-flash-next-cleared-for-arc-prize).

- **October 1 — Milestone #2 results:** **Daniel Franzen: 27.9%, $25,000; Lord Han Solo: 23.8%, $7,500; Lohit Siriki: 22.5%, $5,000.** All three open-sourced their agents. [ARC Prize announcement](https://x.com/arcprize/status/2105737436450201734), [indexed copy](https://teapawt.net/mikeknoop).

- **September 3 — Benchmark announcement:** ARC Prize reported GPT-6 Astra scoring **62.7% with its Standard harness** and **99.9% with a Provider Adapter** on Semi-Private environments. It will publish both harness conditions separately. These are benchmark evaluations, separate from Kaggle standings. [Official blog](https://arcprize.org/blog/astra).

- **Kaggle deadline-policy change:** Notebook submissions must **finish scoring before the deadline**; previously, notebook execution had to finish before it. [Kaggle staff announcement](https://www.kaggle.com/discussions/product-announcements/744617).

Live Kaggle/Discord threads remained inaccessible; discussion coverage relied on indexed or quoted copies.

## 2026-11-09 14:09 UTC -- NEW

- **October 31 — No deadline extension:** An ARC Prize moderator reportedly rejected an extension despite Kaggle scoring queues and GPU slowdowns. [Reported organizer clarification](https://arc.markbarney.net/news/2026-10-30-special-arc-deadline-no-extension).

- **November 3 — Closing tally:** Greg Kamradt reported approximately **18,500 entrants and 67,000 submissions** for ARC-AGI-3. [Organizer post](https://x.com/GregKamradt/status/2117407059364958226), [indexed copy](https://teapawt.net/GregKamradt?filter=posts).

- **November 9 — Public leaderboard:** **Yi-Chia Chen @ Fields Model leads with 75.56**, followed by **Tufa Labs, 70.24**, and **NVARC3, 60.95**. [Public-board mirror](https://arc.markbarney.net/arc-leaderboards).

Direct Kaggle/Discord discussion access remained unavailable; public standings are provisional.

## 2026-11-10 16:06 UTC -- NEW

- **October 1 — Milestone #2 winners:** Daniel Franzen **27.9% ($25,000)**; Lord Han Solo **23.8% ($7,500)**; Lohit Siriki **22.5% ($5,000)**. All three open-sourced their agents. [Organizer announcement](https://x.com/arcprize/status/2105737436450201734), [indexed copy](https://site.twstalker.com/arcprize).

- **September 3 — Evaluation policy update:** ARC Prize announced separate reporting for Standard and Provider Adapter harnesses. GPT-6 Astra scored **62.7% Standard** and **99.9% Provider Adapter** on the semi-private set. [Official blog](https://arcprize.org/blog/astra).

- **November 9 — New Standard-harness record:** Claude Fable 5.2 reached **81.2%** at XHigh reasoning; its best Provider Adapter score was **97.7%** at High reasoning. [Official results](https://arcprize.org/results/anthropic-claude-fable-5-2).

Undated changes excluded. Benchmark scores above are separate from Kaggle competition standings.

## 2026-11-11 14:09 UTC -- NEW

**November 10 — Gemini 4 Carbon:** ARC Prize published semi-private ARC-AGI-3 scores of **65.1% Standard (Low reasoning)** and **99.1% Provider Adapter (Medium reasoning)**. Its High-reasoning Standard result was omitted after session expirations limited completion to **30/55 games**. [Official results](https://arcprize.org/results/google-gemini-4-carbon).

Live Kaggle pages were unreadable; indexed discussions were checked and may omit recent posts.

## 2026-11-12 14:15 UTC -- NEW

- **Milestone #2 winners:** Daniel Franzen **27.9% ($25K)**; Lord Han Solo **23.8% ($7.5K)**; Lohit Siriki **22.5% ($5K)**. All three released their solutions. [ARC Prize announcement](https://x.com/arcprize/status/2105737436450201734), [announcement mirror](https://site.twstalker.com/arcprize).

- **Public competition leaderboard:** Yi-Chia Chen @ Fields Model leads with **75.56**, followed by Tufa Labs **70.24** and NVARC3 **60.95**, in the November 12 snapshot. [Standings mirror](https://arc.markbarney.net/kaggle-leaderboard).

- **Claude Fable 5.2:** Official semi-private scores are **81.2% Standard (XHigh)**—the highest Standard score currently listed—and **97.7% Provider Adapter (High)**. The evaluated XHigh checkpoint differs from released tuning. [Official results](https://arcprize.org/results/anthropic-claude-fable-5-2).

- **September 3 — GPT-6 Astra:** ARC Prize announced **62.7% Standard (Max)** and **99.9% Provider Adapter (High)** on the semi-private set. [Official blog](https://arcprize.org/blog/astra).

Live Kaggle verification remained unavailable; indexed discussions and mirrors may miss recent updates.

## 2026-11-14 23:54 UTC -- NEW

**November 10 — Gemini 4 Carbon:** Official ARC-AGI-3 semi-private scores are **65.1% Standard (Low)** and **99.1% Provider Adapter (Medium)**. The highest-reasoning Standard result was withheld after session expirations limited completion to 30 of 55 games. [Official results](https://arcprize.org/results/google-gemini-4-carbon)

Live Kaggle discussion updates remain unverified.

## 2026-11-15 14:12 UTC -- NEW

- **October 1 — Milestone #2 results:** Daniel Franzen won **$25K (27.9%)**, Lord Han Solo **$7.5K (23.8%)**, and Lohit Siriki **$5K (22.5%)**. All three open-sourced their solutions. [ARC Prize announcement](https://x.com/arcprize/status/2105737436450201734)

- **November 9 — Kaggle public leaderboard:** Tufa Labs published its second-place solution, reporting **70.2%** using Qwen3.8-Flash-Next and its “seal” harness. [Team writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/general-approaches-now-beat-domain-specific-tricks)

- **September 3 — GPT-6 Astra:** Official semi-private results reached **62.7% Standard (Max)** and **99.9% Provider Adapter (High)**. [Official blog](https://arcprize.org/blog/astra)

- **November 9 — Claude Fable 5.2:** Official semi-private results reached **81.2% Standard (XHigh)** and **97.7% Provider Adapter (High)**. The evaluated checkpoint’s medium/xhigh tuning differs from the released model. [Official results](https://arcprize.org/results/anthropic-claude-fable-5-2)

Live Kaggle standings could not be checked; the public placement above comes from the team’s published writeup.

## 2026-11-16 14:08 UTC -- NEW

- **November 10 — Gemini 4 Carbon:** Official ARC-AGI-3 semi-private scores reached **65.1% Standard (Low)** and **99.1% Provider Adapter (Medium)**. The Standard High evaluation was omitted after session expirations limited completion to 30 of 55 games. [Official results](https://arcprize.org/results/google-gemini-4-carbon)

- **November 9 — Team Turducken:** Published its solution writeup, reporting **fifth place on the public leaderboard with 56.02**. [Team writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-5th-stuffing-the-turducken)

Live Kaggle standings and the complete discussion feed could not be verified; Turducken’s placement is team-reported.

## 2026-11-17 14:13 UTC -- NEW

- **October 1 — Milestone #2 winners:** Daniel Franzen **27.9%, $25,000**; Lord Han Solo **23.8%, $7,500**; Lohit Siriki **22.5%, $5,000**. All three open-sourced their qualifying solutions. [Official announcement](https://x.com/arcprize/status/2105737436450201734)

- **November 9 — Tufa Labs:** Published its final “Seal” solution, reporting **second place publicly at 70.2%**, using Qwen3.8-Flash-Next. Released source includes training code and its vLLM fork. [Team writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/general-approaches-now-beat-domain-specific-tricks)

- **November 9 — Claude Fable 5.2:** Official semi-private results reached **81.2% Standard (XHigh)** and **97.7% Provider Adapter (High)**. The evaluated checkpoint’s XHigh tuning differs from the released model. [Official results](https://arcprize.org/results/anthropic-claude-fable-5-2)

- **September 3 — GPT-6 Astra:** Official semi-private results reached **62.7% Standard (Max)** and **99.9% Provider Adapter (High)**. ARC Prize announced separate reporting for both harnesses. [Official blog](https://arcprize.org/blog/astra)

- **Inkling 2 Small:** Official semi-private scores are **0.30% Standard** and **2.55% Provider Adapter**; the latter completed 51/55 games, with scores calculated across all 55. Weights were released November 12. [Official results](https://arcprize.org/results/thinky-inkling-2-small)

Live Kaggle standings and the full discussion feed remained inaccessible; Tufa’s placement is team-reported.

## 2026-11-18 14:11 UTC -- NEW

- **November 17 — GPT-6.2 Astra:** Official ARC-AGI-3 semi-private scores reached **100.0% Provider Adapter (XHigh)** and **70.3% Standard (Max)**. [Official results](https://arcprize.org/results/openai-gpt-6-2-astra)

- **November 17 — GPT-6.2 Sol:** Official semi-private scores reached **98.2% Provider Adapter (Max)** and **54.9% Standard (Max)**. Published evaluations have partial coverage; scores use full dataset denominators. [Official results](https://arcprize.org/results/openai-gpt-6-2-sol)

- **November 9 — Team Turducken:** Published its final solution writeup, reporting **fifth place publicly at 56.02%**. [Team writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-5th-stuffing-the-turducken)

Live Kaggle standings and the full discussion feed remained inaccessible; Turducken’s placement is team-reported.

## 2026-11-19 14:10 UTC -- NEW

- **October 1 — Milestone #2 winners:** Daniel Franzen **27.9%, $25,000**; Lord Han Solo **23.8%, $7,500**; Lohit Siriki **22.5%, $5,000**. All three open-sourced their solutions. [ARC Prize announcement, mirrored](https://nitter.cf/arcprize/status/2105737436450201734)

- **October 13 — Competition leaderboard:** Tufa Labs reclaimed first place with **68.91%**, up from approximately 56%. [ARC Prize announcement, mirrored](https://nitter.cf/arcprize/status/2110031207601979715)

- **November 9 — Claude Fable 5.2:** Official semi-private scores reached **81.2% Standard (XHigh)** and **97.7% Provider Adapter (High)**. The evaluated checkpoint differs from released medium/XHigh tuning. [Official results](https://arcprize.org/results/anthropic-claude-fable-5-2)

- **November 10 — Gemini 4 Carbon:** Official semi-private scores reached **99.1% Provider Adapter (Medium)** and **65.1% Standard (Low)**. [Official results](https://arcprize.org/results/google-gemini-4-carbon)

Live Kaggle standings and the full discussion feed remained unreadable, limiting coverage.

## 2026-11-20 14:08 UTC -- NEW

**November 17 — GPT-6.2 verified results:** Astra reached **100.0% Provider Adapter (XHigh)** and **70.3% Standard (Max)** on ARC-AGI-3. Sol reached **98.2% Provider Adapter** and **54.9% Standard**, both at Max. [Official results](https://arcprize.org/results/openai-gpt-6-2)

Live Kaggle standings and the full discussion feed remained inaccessible, limiting coverage.

## 2026-11-21 14:10 UTC -- NEW

- **Compute rules changed:** Kaggle replaced H100s with RTX 6000 accelerators and extended notebook runtime from **6 to 9 hours**. [Staff announcement](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/697944).
- **November 9 writeups reveal public leaderboard progress:** Tufa Labs reported **70.2%, second place**, using Qwen3.8-Flash-Next with its “seal” harness. [Tufa writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/general-approaches-now-beat-domain-specific-tricks). Turducken reported **56.02%, fifth place**. [Turducken writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-5th-stuffing-the-turducken).

Private standings remain unverified; the public ranks above are team-reported.

## 2026-11-22 14:12 UTC -- NEW

- **Milestone #2 winners, announced October 1:** Daniel Franzen — **27.9%, $25,000**; Lord Han Solo — **23.8%, $7,500**; Lohit Siriki — **22.5%, $5,000**. All three open-sourced their solutions. [ARC Prize announcement](https://x.com/arcprize/status/2105737436450201734)

- **September 3: benchmark reporting changed.** ARC Prize now separates Standard and Provider Adapter harness results. GPT-6 Astra scored **62.7%** and **99.9%**, respectively, on ARC-AGI-3 Semi-Private. [Official blog](https://arcprize.org/blog/astra)

- **November 17: GPT-6.2 Astra reached 100.0%** with the Provider Adapter harness at xhigh reasoning; its best Standard harness score was **70.3%** at max reasoning. These are verified benchmark results, separate from Kaggle competition standings. [Official results](https://arcprize.org/results/openai-gpt-6-2-astra)

## 2026-11-23 14:13 UTC -- NEW

- **Final public leaderboard:** Yi-Chia Chen announced first place with **75.56%** on November 4. [Announcement](https://x.com/YiChiaChentw/status/2118030083214688454)

- **November 9:** Tufa Labs reported **second place publicly, 70.2%**, and released its final “seal” harness using Qwen3.8-Flash-Next. [Kaggle writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/general-approaches-now-beat-domain-specific-tricks)

- **November 9:** Official verified results show Claude Fable 5.2 reaching **81.2% Standard** and **97.7% Provider Adapter** on ARC-AGI-3 Semi-Private, separate from Kaggle standings. [Official results](https://arcprize.org/results/anthropic-claude-fable-5-2)

## 2026-11-24 14:12 UTC -- NEW

- **November 17:** Official ARC-AGI-3 Semi-Private results: GPT-6.2 Astra reached **100.0% Provider Adapter** (xhigh) and **70.3% Standard** (max); Sol reached **98.2% Provider Adapter** and **54.9% Standard** (max). These are separate from Kaggle standings. [Official results](https://arcprize.org/results/openai-gpt-6-2)

- **November 10:** Gemini 4 Carbon’s verified Semi-Private results reached **99.1% Provider Adapter** (medium) and **65.1% Standard** (low). [Official results](https://arcprize.org/results/google-gemini-4-carbon)

- **October 1 — Milestone #2 results, absent from your supplied findings:** Daniel Franzen won **$25K** at **27.9%**; Lord Han Solo **$7.5K** at **23.8%**; Lohit Siriki **$5K** at **22.5%**. [Official announcement](https://x.com/arcprize/status/2105737436450201734)

## 2026-11-25 14:13 UTC -- NEW

- **November 9 — previously unreported official results:** Claude Fable 5.2 reached **81.2% Standard** (xhigh) and **97.7% Provider Adapter** (high) on ARC-AGI-3 Semi-Private. ARC notes that the evaluated xhigh checkpoint differs from the released model’s tuning. [Official results](https://arcprize.org/results/anthropic-claude-fable-5-2)

- **Closing Kaggle public standings:** Yi-Chia Chen @ Fields Model led with **75.56**, followed by **Tufa Labs (70.24)** and **NVARC3 (60.95)**. These are provisional public scores, separate from final private results. [Dated leaderboard snapshot](https://arc.markbarney.net/news/2026-11-03-closing-bell)

## 2026-11-26 14:12 UTC -- NEW

- **November 17:** GPT-6.2 Astra reached **100.0% Provider Adapter** (xhigh) and **70.3% Standard** (max) on ARC-AGI-3 Semi-Private. [Official results](https://arcprize.org/results/openai-gpt-6-2-astra)

- **November 10:** Gemini 4 Carbon reached **99.1% Provider Adapter** (medium) and **65.1% Standard** (low) on ARC-AGI-3 Semi-Private. [Official results](https://arcprize.org/results/google-gemini-4-carbon)

- **October 1 — Milestone #2 winners:** Daniel Franzen placed first (**27.9%, $25K**), Lord Han Solo second (**23.8%, $7.5K**), and Lohit Siriki third (**22.5%, $5K**). All three open-sourced their solutions. [Official announcement](https://x.com/arcprize/status/2105737436450201734)

- **September 3:** ARC announced GPT-6 Astra’s **62.7% Standard** and **99.9% Provider Adapter** Semi-Private scores, costing approximately **$26K** and **$19K**, respectively. [Official blog](https://arcprize.org/blog/astra)

## 2026-11-27 14:12 UTC -- NEW

**November 9 — Claude Fable 5.2:** Its evaluated checkpoint scored **81.2% Standard (xhigh)** and **97.7% Provider Adapter (high)** on ARC-AGI-3 Semi-Private, leading the current [Standard leaderboard](https://arcprize.org/leaderboard). ARC notes that the released model’s xhigh tuning differs from the tested checkpoint. [Official results](https://arcprize.org/results/anthropic-claude-fable-5-2)

## 2026-11-28 14:10 UTC -- NEW

- **November 17 — GPT-6.2 Astra:** Reached **100.0% Provider Adapter (xhigh)** on ARC-AGI-3 Semi-Private; its best Standard score is **70.3% (max)**. [Official results](https://arcprize.org/results/openai-gpt-6-2-astra)
- **November 17 — GPT-6.2 Sol:** Scored **98.2% Provider Adapter** and **54.9% Standard**, both at max reasoning on Semi-Private. [Official results](https://arcprize.org/results/openai-gpt-6-2-sol)
- **November 10 — Gemini 4 Carbon:** Scored **99.1% Provider Adapter (medium)** and **65.1% Standard (low)** on Semi-Private. [Official results](https://arcprize.org/results/google-gemini-4-carbon)
- **Milestone #2 results:** Daniel Franzen won with **27.9% ($25K)**; Lord Han Solo placed second with **23.8% ($7.5K)**; Lohit Siriki placed third with **22.5% ($5K)**. All three open-sourced their solutions. [ARC Prize announcement, mirrored](https://site.twstalker.com/arcprize/status/2105737436450201734)

## 2026-11-29 14:13 UTC -- NEW

**November 9 — Claude Fable 5.2:** Previously unreported **81.2% Standard (xhigh)** on ARC-AGI-3 Semi-Private—the highest Standard score currently [listed](https://arcprize.org/leaderboard)—and **97.7% Provider Adapter (high)**. ARC Prize notes that the evaluated checkpoint’s xhigh tuning differs from the released model. [Official results](https://arcprize.org/results/anthropic-claude-fable-5-2)

## 2026-11-30 14:10 UTC -- NEW

- **November 17 — GPT-6.2 Astra:** Reached **100.0% Provider Adapter (xhigh)** on ARC-AGI-3 Semi-Private; its best Standard score is **70.3% (max)**. [Official results](https://arcprize.org/results/openai-gpt-6-2-astra)

- **November 10 — Gemini 4 Carbon:** Recorded **99.1% Provider Adapter (medium)** and **65.1% Standard (low)** on Semi-Private. The Standard high-effort evaluation was excluded after session expirations left it incomplete. [Official results](https://arcprize.org/results/google-gemini-4-carbon)

- **September 3 — GPT-6 Astra analysis:** ARC Prize reported fewer actions than the median human baseline on **96% of completed levels**, averaging **51.7% fewer actions**, using the Provider Adapter harness at max effort. [Official blog](https://arcprize.org/blog/astra)

## 2026-12-01 14:10 UTC -- NEW

- **October 1 — Milestone #2 winners:** Daniel Franzen placed first (27.9%, $25K), Lord Han Solo second (23.8%, $7.5K), and Lohit Siriki third (22.5%, $5K). All three open-sourced their solutions. [Official announcement](https://x.com/arcprize/status/2105737436450201734)

- **November 9 — Claude Fable 5.2:** Recorded the highest listed Semi-Private **Standard score, 81.2% (xhigh)**, plus **97.7% Provider Adapter (high)**. ARC notes that the evaluated checkpoint differs from the released model’s medium/xhigh tuning. [Official results](https://arcprize.org/results/anthropic-claude-fable-5-2)

- **November 17 — GPT-6.2 Sol:** Recorded **98.2% Provider Adapter** and **54.9% Standard** on Semi-Private, both at max effort. [Official results](https://arcprize.org/results/openai-gpt-6-2-sol)

## 2026-12-02 14:10 UTC -- NEW

- **November 17 — GPT-6.2 Astra:** Reached **100.0% Provider Adapter** on Semi-Private at xhigh effort, plus **70.3% Standard** at max effort. [Official results](https://arcprize.org/results/openai-gpt-6-2-astra)
- **November 10 — Gemini 4 Carbon:** Scored **99.1% Provider Adapter** (medium) and **65.1% Standard** (low) on Semi-Private. Its highest-effort Standard evaluation was omitted after session expirations left it incomplete. [Official results](https://arcprize.org/results/google-gemini-4-carbon)
- **September 3 — GPT-6 Astra:** ARC announced **99.9% Provider Adapter** (high) and **62.7% Standard** (max) on Semi-Private. At max effort with Provider Adapter, it used fewer actions than the human baseline on **96% of levels**. [Official announcement](https://arcprize.org/blog/astra)

## 2026-12-03 14:12 UTC -- NEW

- **October 1 — Milestone #2 winners:** Daniel Franzen **27.9%, $25K**; Lord Han Solo **23.8%, $7.5K**; Lohit Siriki **22.5%, $5K**. [Official announcement, mirrored](https://teapawt.org/arcprize/status/2105737436450201734)
- **November 9 — Claude Fable 5.2:** Scored **81.2% Standard** (xhigh) and **97.7% Provider Adapter** (high) on Semi-Private. The evaluated checkpoint’s xhigh tuning differs from the released model. [Official results](https://arcprize.org/results/anthropic-claude-fable-5-2)
- **November 17 — GPT-6.2 Sol:** Scored **54.9% Standard** and **98.2% Provider Adapter**, both at max effort on Semi-Private. ARC flags incomplete coverage across the published evaluations. [Official results](https://arcprize.org/results/openai-gpt-6-2-sol)

## 2026-12-04 14:11 UTC -- NEW

- **November 17 — GPT‑6.2 Astra:** Reached **100.0% Provider Adapter** at xhigh effort and **70.3% Standard** at max effort on ARC‑AGI‑3 Semi‑Private. [Official results](https://arcprize.org/results/openai-gpt-6-2-astra)
- **November 10 — Gemini 4 Carbon:** Scored **99.1% Provider Adapter** at medium effort and **65.1% Standard** at low effort on Semi‑Private. [Official results](https://arcprize.org/results/google-gemini-4-carbon)
- **September 3 — GPT‑6 Astra:** ARC announced **99.9% Provider Adapter** and **62.7% Standard** on Semi‑Private. Its max-effort Provider Adapter run used fewer actions than the human baseline on **96% of levels**. [Official announcement](https://arcprize.org/blog/astra)

## 2026-12-05 14:09 UTC -- NEW

**December 4 — Final ARC-AGI-3 results announced.** [Official results](https://arcprize.org/blog/arc-prize-2026-results-analysis)

| Place | Team | Private score | Prize |
|---|---|---:|---:|
| 1 | Tufa Labs | 72.56% | $40,000 |
| 2 | Yi-Chia Chen @ Fields Model | 71.16% | $15,000 |
| 3 | NVARC3 | 59.30% | $10,000 |
| 4 | xz | 56.68% | $5,000 |
| 5 | Grigoriy Zatravkin & co | 55.67% | $5,000 |

The **$700,000 grand prize remains unclaimed**. All winning solutions are open source; organizers confirmed the full $75,000 milestone pool was awarded. [Official announcement](https://arcprize.org/blog/arc-prize-2026-results-analysis)

- **Paper awards:** PRO-LONG won first ($50,000), Looped mdlARC second ($20,000), and ARC-AGI-3 world-modeling approach OPINE-World third ($5,000). [Results](https://arcprize.org/blog/arc-prize-2026-results-analysis)
- **November 9 — Claude Fable 5.2:** Recorded **81.2% Standard** at xhigh and **97.7% Provider Adapter** at high on Semi-Private. The evaluated checkpoint differs from released medium/xhigh tuning. [Official results](https://arcprize.org/results/anthropic-claude-fable-5-2)
- **November 17 — GPT-6.2 Sol:** Recorded **54.9% Standard** and **98.2% Provider Adapter**, both at max on Semi-Private. Coverage remains partial, with eight ARC-AGI-3 games incomplete across published evaluations. [Official results](https://arcprize.org/results/openai-gpt-6-2-sol)
- **ARC-AGI-4:** Organizers announced a **Q1 2027 launch target**, exploring open-ended invention and tasks where human–AI collaboration outperforms AI alone. [Announcement](https://arcprize.org/blog/arc-prize-2026-results-analysis)

## 2026-12-06 14:11 UTC -- NEW

- **November 17 — GPT-6.2 Astra:** Published Semi-Private scores reach **100.0% Provider Adapter** at xhigh and **70.3% Standard** at max. [Official results](https://arcprize.org/results/openai-gpt-6-2-astra)
- **November 10 — Gemini 4 Carbon:** Published Semi-Private scores reach **99.1% Provider Adapter** at medium and **65.1% Standard** at low. [Official results](https://arcprize.org/results/google-gemini-4-carbon)

## 2026-12-07 14:10 UTC -- NEW

**December 4 — Final ARC-AGI-3 results published:** ([Official results](https://arcprize.org/blog/arc-prize-2026-results-analysis))

| Place | Team | Private score | Prize |
|---|---|---:|---:|
| 1 | Tufa Labs | 72.56% | $40,000 |
| 2 | Yi-Chia Chen @ Fields Model | 71.16% | $15,000 |
| 3 | NVARC3 | 59.30% | $10,000 |
| 4 | xz | 56.68% | $5,000 |
| 5 | Grigoriy Zatravkin & co | 55.67% | $5,000 |

The **$700,000 ARC-AGI-3 grand prize remains unclaimed**. All winning solutions are open source. [Announcement](https://arcprize.org/blog/arc-prize-2026-results-analysis)

- **October 1 — Milestone #2 winners:** Daniel Franzen **27.9%, $25,000**; Lord Han Solo **23.8%, $7,500**; Lohit Siriki **22.5%, $5,000**. All three open-sourced their agents. [ARC Prize announcement](https://x.com/arcprize/status/2105737436450201734)
- **November 9 — Claude Fable 5.2:** Published Semi-Private scores reach **81.2% Standard at xhigh** and **97.7% Provider Adapter at high**. The xhigh evaluation used an earlier checkpoint with different tuning from the released model. [Official results](https://arcprize.org/results/anthropic-claude-fable-5-2)
- **December 4 — Paper awards:** **PRO-LONG** won first place ($50,000), **Looped mdlARC** second ($20,000), and **OPINE-World**, an ARC-AGI-3 world-modeling approach, third ($5,000). [Official awards](https://arcprize.org/competitions/2026)
- **December 4 — ARC-AGI-4 announced:** Target launch **Q1 2027**, exploring open-ended invention and tasks where human–AI collaboration outperforms AI alone. [Official announcement](https://arcprize.org/blog/arc-prize-2026-results-analysis)

## 2026-12-08 14:10 UTC -- NEW

- **November 17 — GPT-6.2 Astra:** Official ARC-AGI-3 Semi-Private scores reached **100.0% with Provider Adapter at xhigh** and **70.3% with Standard at max**. [Official results](https://arcprize.org/results/openai-gpt-6-2-astra)
- **November 10 — Gemini 4 Carbon:** Official Semi-Private scores reached **99.1% with Provider Adapter at medium** and **65.1% with Standard at low**. The Standard high-reasoning result was omitted because session expirations left only 30 of 55 games completed. [Official results](https://arcprize.org/results/google-gemini-4-carbon)

## 2026-12-09 14:12 UTC -- NEW

**December 4 — Final ARC-AGI-3 results:** The private leaderboard winners are below. The $700K Grand Prize remains unclaimed; all winning solutions are open source. [Official results](https://arcprize.org/blog/arc-prize-2026-results-analysis)

| Place | Team | Score | Award |
|---|---|---:|---:|
| 1 | Tufa Labs | 72.56% | $40K |
| 2 | Yi-Chia Chen @ Fields Model | 71.16% | $15K |
| 3 | NVARC3 | 59.30% | $10K |
| 4 | xz | 56.68% | $5K |
| 5 | Grigoriy Zatravkin & co | 55.67% | $5K |

- **December 4 — Paper awards:** PRO-LONG won first ($50K), Looped mdlARC second ($20K), and OPINE-World third ($5K). [Official awards](https://arcprize.org/blog/arc-prize-2026-results-analysis)
- **December 4 — ARC-AGI-4 announced:** Target launch is Q1 2027, exploring open-ended invention and tasks where humans plus AI outperform AI alone. [Official announcement](https://arcprize.org/blog/arc-prize-2026-results-analysis)
- **December 2 — Evaluation-cost correction:** A calculation bug understated ARC-AGI-3 costs. At **max reasoning**, Astra’s Standard/Provider Adapter totals changed from $24,169/$4,107 to **$29,506/$12,978**; Sol’s changed from $5,466/$1,494 to **$6,598/$4,565**. [Official correction](https://x.com/arcprize/status/2128212064355406009)
- **November 9 — Claude Fable 5.2:** Official Semi-Private Standard score is **79.3% at high**. Its **81.2% at xhigh** used an earlier checkpoint; the released model’s xhigh tuning differs. Provider Adapter reached **97.7% at high**. [Official results](https://arcprize.org/results/anthropic-claude-fable-5-2)
- **October 1 — Milestone #2 winners:** Daniel Franzen **27.9%, $25K**; Lord Han Solo **23.8%, $7.5K**; Lohit Siriki **22.5%, $5K**. These awards recognize qualifying open-source submissions. [Official announcement](https://x.com/arcprize/status/2105737436450201734)

## 2026-12-10 14:12 UTC -- checked, nothing new

## 2026-12-11 14:11 UTC -- checked, nothing new

## 2026-12-12 14:10 UTC -- checked, nothing new

