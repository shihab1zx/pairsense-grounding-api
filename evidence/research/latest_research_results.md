# Latest research comparison (2026-12-19)

The strongest reproducible candidate in the supplied runs is `ens_nli_dir_llm` from the multi-seed hierarchical-gate notebook, scored with `symmetric_neg` on the official 660-row development set. The archive's pre-registered primary is this system; its best-by-dev score is the same, so no post-hoc model swap is needed. The ensemble combines directional NLI and Qwen2.5-1.5B LoRA predictions. Component runs use seeds 42, 43 and 44; the ensemble score is one ensemble over those members (not three independent ensemble scores).

| Candidate | Decoder | Weighted F1 | SoftCons | HardCons | NEG F1 | Evidence scope |
|---|---|---:|---:|---:|---:|---|
| **`ens_nli_dir_llm`** | `symmetric_neg` | **0.8837** | **0.9314** | **0.9061** | **0.7143** | Full run; component seeds 42, 43, 44 |
| `ens_plus_rl` | `reversible_only` | 0.8777 | 0.9314 | 0.9061 | 0.6977 | QUICK run; seed 42 only |
| `ens_nli_llm` (lex run) | `reversible_only` | 0.8730 | 0.9097 | 0.8881 | 0.6810 | QUICK run; seed 42 only |
| `ens_hier_joint` | `symmetric_neg` | 0.8724 | 0.9206 | 0.8953 | 0.6842 | Cross-experiment ensemble |
| `ens_hier_gate` | `symmetric_neg` | 0.8697 | 0.9170 | 0.8917 | 0.6783 | Cross-experiment ensemble |

## Interpretation

The hierarchical-gate run is the strongest result with repeated component seeds and the pre-registered primary label. Its score is 0.0060 above the lex archive's best single-seed result, but those figures use different decoding rules and different run breadth; treat this as a directional comparison, not a controlled head-to-head. The lex archive is marked `QUICK=true`, uses seed 42 only for these comparisons, and does not provide multi-seed uncertainty.

`symmetric_neg` treats `NEGATIVE_OTHER` as self-reversing for decoding, which is an experimental assumption rather than an official reverse mapping. Keep that assumption explicit when reporting its metrics. Do not compare its consistency metrics with `reversible_only` as if decoding were identical.

## Serving and deployment status

The 2026-12-19 hierarchical results archive is 848 KB and contains predictions, scores and run metadata, but no model weights. The lex archive contains a very large number of experimental checkpoints, but its one-seed QUICK metrics do not supersede the multi-seed hierarchical selection. Neither supplied archive provides a ready-to-load production ensemble package for PairSense. The live API therefore remains the packaged TF-IDF primary with heuristic fallback. Its capacity, live predictions and costs must not be attributed to `ens_nli_dir_llm`. Export the selected component weights, add a matching inference profile, and rerun live load/failure and unit-cost measurements before promoting it to the demo.

Source artifacts: [`dico_nli_results_20261219_011051.zip`](dico_nli_results_20261219_011051.zip); lex comparison: [`dico_nli_results_20261219_174005.zip`](dico_nli_results_20261219_174005.zip).
