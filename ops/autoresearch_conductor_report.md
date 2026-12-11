# Autoresearch conductor round

- started: 2026-12-11T01:40:01.519438+00:00
- model: gpt-6-astra
- max_iterations: 5

- iterations: 5
- accepted: 0
- rejected: 5
- pending_review: 0
- circuit_breaker_tripped: False
- breaker_invocation_start_position: 8947
- breaker_historical_tail_at_start: 23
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
- Hypothesis: equal weighting dilutes the more useful PCIB signal. Target `verifier_auroc` with a grid search over signed weight ratios, measuring actual probe outputs. Reject constant scores and break AUROC ties by proximity to the default weights.: Time budget exceeded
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
- Hypothesis: Lightly regularized NCE training can improve separation and calibration over the untrained baseline. Use a stratified validation split to select training duration, then refit on all supplied training rows.: Energy regression on: calibrated_decision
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
- Hypothesis: a normalized, nonnegative weight search can improve AUROC while avoiding expensive repeated text scoring. Cache endpoint scores, check that mixtures reproduce actual probe scores, and verify the winner. If that check fails, use nine directly measured candidates.: Energy regression on: verifier_auroc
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
- Hypothesis: a PCIB signal may need a negative weight to improve discrimination. Search signed, unnormalized weights directly, then refine the best pair. Treat `"incorrect"` as the positive class, handle AUROC ties correctly, and reject constant scores.: Time budget exceeded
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
- Hypothesis: For `calibrated_decision`, lightly regularized Adam training with validation-selected learning rate and stopping epoch should improve discrimination without excessive confidence. Search two initializations and two learning rates, then refit the fixed architecture on all training rows.: Energy regression on: calibrated_decision
No hypothesis both won this round and committed cleanly.
