# Autoresearch conductor round

- started: 2026-12-11T09:56:46.036968+00:00
- model: gpt-6-astra
- max_iterations: 5

- iterations: 5
- accepted: 0
- rejected: 5
- pending_review: 0
- circuit_breaker_tripped: False
- breaker_invocation_start_position: 8952
- breaker_historical_tail_at_start: 28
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
- Hypothesis: Unequal weighting of the PCIB signals improves discrimination. Search 101 nonnegative mixtures, maximize training AUROC with `"incorrect"` as positive, and reject constant predictions. Among tied optima, select the middle candidate.: Energy regression on: verifier_auroc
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
- Hypothesis: Regularized NCE training will improve `calibrated_decision`. Select the learning rate and stopping epoch using a stratified validation split, then retrain the fixed architecture on all supplied training rows.: Sandbox failed: AttributeError: '_LeafWrapper' object has no attribute 'layers'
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
- Hypothesis: Standardizing the two PCIB signals will improve fixed-schedule NCE training. Differentiate parameter arrays to avoid the `_LeafWrapper` failure, then fold normalization into the returned first-layer weights.: Energy regression on: calibrated_decision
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
- Hypothesis: Unequal PCIB weights may improve `verifier_auroc`. Search a coarse grid, refine the best region, and break AUROC ties by selecting the middle of the widest run of optimal candidates. Treat “incorrect” as the positive class and reject constant scores.: Energy regression on: verifier_auroc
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
- Hypothesis: For `calibrated_decision`, modest weight decay and validation-selected training duration will improve generalization without standardizing the signals. Search three regularization strengths using the supplied NCE loss, then retrain on all training rows for the selected duration. Differentiate parameter arrays directly to avoid model-pytree reconstruction issues.: Energy regression on: calibrated_decision
No hypothesis both won this round and committed cleanly.
