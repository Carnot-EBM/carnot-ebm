# Autoresearch conductor round

- started: 2026-12-04T13:55:12.527433+00:00
- model: gpt-6-astra
- max_iterations: 5

- iterations: 4
- accepted: 0
- rejected: 4
- pending_review: 0
- circuit_breaker_tripped: False
- breaker_invocation_start_position: 8738
- breaker_historical_tail_at_start: 12
- breaker_invocation_local_tail_at_start: 0
- breaker_invocation_local_tail_at_end: 4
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
- Hypothesis: Unequal PCIB weights may improve `verifier_auroc`. Search 440 nonzero weight pairs, maximize tie-aware training AUROC with “incorrect” as positive, and reject constant predictions. Equal-performing candidates favor weights closest to the measured default.: Time budget exceeded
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
- Hypothesis: Unequal PCIB weights improve discrimination. A coarse-to-fine search evaluates at most 13 pairs, including the measured default, using tie-aware AUROC with “incorrect” as positive. This sharply reduces probe calls compared with the timed-out 440-pair search.: Energy regression on: verifier_auroc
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
- Hypothesis: NCE training with modest L2 regularization and early stopping will improve `calibrated_decision` without producing overconfident energies. Compare two seeds and three penalties using an internal validation split, then refit the selected configuration on all supplied training rows.: Energy regression on: calibrated_decision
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
- codex_call_failed: Command '['/home/ianblenke/.local/bin/codex', 'exec', '--dangerously-bypass-approvals-and-sandbox', '--color', 'never', '--model', 'gpt-6-astra', '--cd', '/tmp/autoresearch-codex-1l748t2n', '--ephemeral', '-']' timed out after 300 seconds
- generator_empty: Generator returned no hypotheses on iteration 3.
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
- Hypothesis: A coarse-to-fine search over signed probe weights will improve `verifier_auroc` by finding a better balance between the two signals. Select by training AUROC, handle ties explicitly, and reject constant scores.: Time budget exceeded
No hypothesis both won this round and committed cleanly.
