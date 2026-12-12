# Autoresearch conductor round

- started: 2026-12-12T21:23:51.367899+00:00
- model: gpt-6-astra
- max_iterations: 5

- iterations: 5
- accepted: 0
- rejected: 5
- pending_review: 0
- circuit_breaker_tripped: False
- breaker_invocation_start_position: 9007
- breaker_historical_tail_at_start: 1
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
- Hypothesis: unequal weighting improves `verifier_auroc` over the default mixture. Search 201 nonnegative weight ratios using training AUROC, treating “incorrect” as positive. Include the default, handle ties exactly, and reject constant scorers.: Energy regression on: verifier_auroc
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
- Hypothesis: Training the fixed 2→4→1 model with NCE, while selecting L2 regularization and training duration by stratified cross-validation, should improve energy separation and calibration. Refit the selected configuration on all training rows.: Energy regression on: calibrated_decision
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
- Hypothesis: Multiple initializations, decaying-rate Adam, and averaging late updates will improve NCE training stability and calibration. Train the fixed architecture directly and select the averaged candidate with the lowest training NCE.: Energy regression on: calibrated_decision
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
- Hypothesis: Unequal PCIB weights may improve `verifier_auroc`. Search both weights over `[0, 1]`, then refine the best pair using training AUROC with “incorrect” as positive. Break AUROC ties using larger normalized separation between opposite-class scores.: Energy regression on: verifier_auroc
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
- Hypothesis: **L2 regularization with cross-validated early stopping** will improve `calibrated_decision` generalization and calibration. Search four regularization strengths and eight stopping points using only the supplied training rows, then refit the fixed architecture on all training data.: Energy regression on: calibrated_decision
No hypothesis both won this round and committed cleanly.
