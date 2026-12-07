# V837 tool cohort authority (Exp9914)

## Requirements

- **REQ-TOOL-9914-1**: Authenticate the pinned local train parquet and Qwen3.8-27B GGUF SHA256 before parsing. Read only lettucedetect-tool-output rows. Use vocab_only=True, n_gpu_layers=0, no inference, no inference weights. Both literal conditional and unconditional prompts must contain nonempty answer tokens and fit at most 512 tokens.
- **REQ-TOOL-9914-2**: Reject malformed text, source booleans, Unicode, character spans, taxonomy or tool metadata. Preserve item and span category/subcategory, binary label, tool_type and half-open Unicode character offsets only in the evaluator vault. Faithful rows retain empty spans and null source taxonomy.
- **REQ-TOOL-9914-3**: Admit at most one item per SWE instance_id and normalized context across the whole cohort. Deterministic ascending SHA256(9914:rank:<context_sha256>:<source_row_id>) resolves alternatives. Assign answer-length tertiles without labels. Select 150 per class/tertile, with 60/40/50 assigned to TRAIN360/CAL240/TEST300. Preserve stream block balance. Private source annotations may support sampling; no model receives labels.
- **REQ-TOOL-9914-4**: Scan candidate context/question/answer 12-word shingles against all evaluated V823–V836 public roster prose from Exp9738 through Exp9901. Bound the index by candidate shingles. Missing historical cohorts fail closed. Exclude exposed instances and require zero selected overlap. Unknown pretraining exposure is outside this check.
- **REQ-TOOL-9914-5**: Seal an allowlisted public roster, protocol manifest and roles before evaluator label materialization. Public rows contain no labels, spans, taxonomy, tool_type or evaluator vault contents. Write the evaluator vault exclusively, chmod 0400, and authenticate its bytes with a read-only hashed sidecar. Cold replay rebuilds expected vault bytes without opening retained evaluator data.
- **REQ-TOOL-9914-6**: Preregister 17 item arms, symmetric six-feature temporal-windowed localization (arXiv:2608.18115), Pure-CAL240 Primary-First FST-CP (q_start=.15, n_min=29, alpha=.10, delta_primary=.05), DS-CP (2510.05566), CFC-PAC, CiteGuard pooled-window and within-document BH/e-BH, and e-Closure. No efficacy or executable-oracle claim is made.
- **REQ-TOOL-9914-7**: Assert experiment_id is integer 9914, task_id is exp9914-tool-cohort-authority and milestone is 2026.12.837 before publication. Gate only owned code and importer tests. Require 100 percent statement coverage with zero exclusions, ruff, formatting, strict mypy, spec references, AST importer discovery, outside-checkout replay, adversarial severity zero and strict row consistency. Run bounded repository health afterwards without changing gates.
- **REQ-TOOL-9914-8**: Retain UTC start/end and disjoint monotonic phase spans. Emit flushed phase and loop progress. Publish the required schema with current_milestone_only_v1 and health receipts. Stop measurement before 3300 seconds; process limits reserve verification and publication time within 4800 seconds.

## Scenarios

- **SCENARIO-TOOL-9914-PRIVATE**: Non-ASCII text round-trips and spans map to valid UTF-8 boundaries; malformed offsets and inconsistent span taxonomy cannot vote.
- **SCENARIO-TOOL-9914-INDEPENDENCE**: Alternative faithful/hallucinated rows from one SWE instance never enter different roles.
- **SCENARIO-TOOL-9914-REPLAY**: A fresh isolated process outside the checkout reproduces the public roster, protocol, exposure inventory and evaluator digest. Tampering fails closed.
- **SCENARIO-TOOL-9914-GATES**: Missing/failed owned gates disqualify; historical failures/timeouts are recorded only as health.

## Frozen upstream analysis definitions

The 17 arms are eight TRAIN360 heads (localized_contrastive_energy, probability_length_rich, combined_rich, legacy_raw_energy, energy_donor, length_only, kan_tsl_energy, svgp_kan_energy) plus nine zero-shot heads from eight authorities (README localized and combined, Summ, GSM-Plus, PRMBench, FEVER, QA, dialogue, general).
The symmetric temporal heads each use six features. Energy uses delta_E_tok_ctx_t, delta_M_ctx_t, delta_D_ctx_t, local_w5_mean_delta_E_tok_ctx_t, local_w5_max_delta_E_tok_ctx_t, within_item_z_delta_E_tok_ctx_t. Probability uses nll_cond_t, entropy_cond_t, local_w5_mean_nll_cond_t, local_w5_max_nll_cond_t, within_item_z_nll_cond_t, local_w5_mean_entropy_cond_t. Combined uses all twelve; legacy uses the two original energy features. Windows are centered five-token windows clipped at answer boundaries. Z-scores use population standard deviation with zero output for constant answers. No extra model forward pass is allowed.

Historical exposure includes every public_roster.json under every Exp9738–Exp9901 directory, including retained contract copies. The 12 required cohort authorities must each be present. The current cache has 34 historical files; no fixed file-count gate is used for synthetic fixtures.
