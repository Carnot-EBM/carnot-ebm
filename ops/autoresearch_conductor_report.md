# Autoresearch conductor round

- started: 2026-12-10T17:12:05.156827+00:00
- model: gpt-6-astra
- max_iterations: 5

- iterations: 5
- accepted: 0
- rejected: 5
- pending_review: 0
- circuit_breaker_tripped: False
- breaker_invocation_start_position: 8937
- breaker_historical_tail_at_start: 13
- breaker_invocation_local_tail_at_start: 0
- breaker_invocation_local_tail_at_end: 5
- generator_exhausted: False
- fallback_iterations: [0, 1, 2, 3, 4]


## Generator failure reasons
- agy_call_failed: ...8-flash-high is not recognized as a known model or custom model in settings
Available models:
  Gemini 4 Neon (High)
  Gemini 4 Neon (XHigh)
  Gemini 4 Neon (Medium)
  Gemini 4 Neon (Low)
  Gemini 4 Carbon (Medium)
  Gemini 4 Carbon (High)
  Gemini 4 Carbon (Low)
  Gemini 4 Hydrogen (High)
  Gemini 4 Hydrogen (XHigh)
  Gemini 4 Hydrogen (Medium)
  Gemini 4 Hydrogen (Low)
  Orchestrator (Neon)
  Orchestrator (Carbon)
  Orchestrator (Argon)
  Claude Opus 5.5 (Low)
  Claude Opus 5.5 (Medium)
  Claude Opus 5.5 (High)
  Claude Sonnet 5.5 (Low)
  Claude Sonnet 5.5 (Medium)
  Claude Sonnet 5.5 (High)
- Hypothesis: unequal weights will separate the classes better than `(0.5, 0.5)`. This targets `verifier_auroc`: search 80 signed weight pairs, refine the best region, and maximize tie-aware training AUROC with `"incorrect"` as the positive class.: Time budget exceeded
- agy_call_failed: ...8-flash-high is not recognized as a known model or custom model in settings
Available models:
  Gemini 4 Neon (High)
  Gemini 4 Neon (XHigh)
  Gemini 4 Neon (Medium)
  Gemini 4 Neon (Low)
  Gemini 4 Carbon (Medium)
  Gemini 4 Carbon (High)
  Gemini 4 Carbon (Low)
  Gemini 4 Hydrogen (High)
  Gemini 4 Hydrogen (XHigh)
  Gemini 4 Hydrogen (Medium)
  Gemini 4 Hydrogen (Low)
  Orchestrator (Neon)
  Orchestrator (Carbon)
  Orchestrator (Argon)
  Claude Opus 5.5 (Low)
  Claude Opus 5.5 (Medium)
  Claude Opus 5.5 (High)
  Claude Sonnet 5.5 (Low)
  Claude Sonnet 5.5 (Medium)
  Claude Sonnet 5.5 (High)
- Hypothesis: tuning the relative weights improves `verifier_auroc`. Search 257 nonnegative mixtures using cached endpoint scores, then verify the winner with the actual probe. This requires at most four corpus passes when interpolation matches; otherwise, use a small direct grid.: Energy regression on: verifier_auroc
- agy_call_failed: ...8-flash-high is not recognized as a known model or custom model in settings
Available models:
  Gemini 4 Neon (High)
  Gemini 4 Neon (XHigh)
  Gemini 4 Neon (Medium)
  Gemini 4 Neon (Low)
  Gemini 4 Carbon (Medium)
  Gemini 4 Carbon (High)
  Gemini 4 Carbon (Low)
  Gemini 4 Hydrogen (High)
  Gemini 4 Hydrogen (XHigh)
  Gemini 4 Hydrogen (Medium)
  Gemini 4 Hydrogen (Low)
  Orchestrator (Neon)
  Orchestrator (Carbon)
  Orchestrator (Argon)
  Claude Opus 5.5 (Low)
  Claude Opus 5.5 (Medium)
  Claude Opus 5.5 (High)
  Claude Sonnet 5.5 (Low)
  Claude Sonnet 5.5 (Medium)
  Claude Sonnet 5.5 (High)
- Hypothesis: standardized inputs and regularized NCE training will improve `calibrated_decision`. Select regularization and training duration on a stratified validation split, then refit using all supplied training rows.: Energy regression on: calibrated_decision
- agy_call_failed: ...8-flash-high is not recognized as a known model or custom model in settings
Available models:
  Gemini 4 Neon (High)
  Gemini 4 Neon (XHigh)
  Gemini 4 Neon (Medium)
  Gemini 4 Neon (Low)
  Gemini 4 Carbon (Medium)
  Gemini 4 Carbon (High)
  Gemini 4 Carbon (Low)
  Gemini 4 Hydrogen (High)
  Gemini 4 Hydrogen (XHigh)
  Gemini 4 Hydrogen (Medium)
  Gemini 4 Hydrogen (Low)
  Orchestrator (Neon)
  Orchestrator (Carbon)
  Orchestrator (Argon)
  Claude Opus 5.5 (Low)
  Claude Opus 5.5 (Medium)
  Claude Opus 5.5 (High)
  Claude Sonnet 5.5 (Low)
  Claude Sonnet 5.5 (Medium)
  Claude Sonnet 5.5 (High)
- Hypothesis: a **signed contrast** between the two signals may outperform nonnegative mixtures. Directly search both signs, then refine around the best training AUROC. Every candidate uses the actual probe; ties receive half credit, and constant scores are rejected.: Time budget exceeded
- agy_call_failed: ...8-flash-high is not recognized as a known model or custom model in settings
Available models:
  Gemini 4 Neon (High)
  Gemini 4 Neon (XHigh)
  Gemini 4 Neon (Medium)
  Gemini 4 Neon (Low)
  Gemini 4 Carbon (Medium)
  Gemini 4 Carbon (High)
  Gemini 4 Carbon (Low)
  Gemini 4 Hydrogen (High)
  Gemini 4 Hydrogen (XHigh)
  Gemini 4 Hydrogen (Medium)
  Gemini 4 Hydrogen (Low)
  Orchestrator (Neon)
  Orchestrator (Carbon)
  Orchestrator (Argon)
  Claude Opus 5.5 (Low)
  Claude Opus 5.5 (Medium)
  Claude Opus 5.5 (High)
  Claude Sonnet 5.5 (Low)
  Claude Sonnet 5.5 (Medium)
  Claude Sonnet 5.5 (High)
- Hypothesis: tuning the nonnegative probe-weight mixture may improve `verifier_auroc`. This searches nine coarse settings, including `(0.5, 0.5)`, then refines locally—at most 15 corpus passes. It measures actual probe scores, handles AUROC ties, and rejects constant outputs.: Energy regression on: verifier_auroc
No hypothesis both won this round and committed cleanly.
