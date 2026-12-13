# Latest research result snapshot

Source archive: [`dico_nli_results_20261213_154034.zip`](dico_nli_results_20261213_154034.zip) (completed 2026-12-13). Official organizer metrics on the 660-row Track 1 development set, with `reversible_only` decoding. The archive contains predictions, metrics, bootstrap tables and run metadata, but **no model weights**.

| System | Composition | Weighted F1 | SoftCons | HardCons | NEG F1 | Seeds |
|---|---|---:|---:|---:|---:|---:|
| `ens_nli_llm` (selected primary) | NLI DeBERTa 4-way + directional heads, plus Qwen2.5-1.5B LoRA | 0.8740 | 0.9170 | 0.8917 | 0.6900 | 3 LoRA member seeds |
| `ens_nli_llm7b` | Same NLI heads plus Qwen2.5-7B LoRA | 0.8720 | 0.9170 | 0.8953 | 0.6726 | 1 |
| `ens_nli_base` | NLI DeBERTa 4-way + directional heads | 0.8573 | 0.9242 | 0.8773 | 0.6906 | 5 per-head seeds |

## Pre-registered decisions

- `ens_nli_llm` vs `ens_nli_base`: weighted-F1 gain **+0.0170**, paired 95% bootstrap CI **[+0.0020, +0.0339]**, `P_better=0.989`. It meets the pre-registered thresholds of at least +0.010 gain and `P_better` at least 0.90.
- `ens_nli_llm7b` vs `ens_nli_llm`: weighted-F1 gain **-0.0019**, paired 95% bootstrap CI **[-0.0134, +0.0099]**, `P_better=0.357`. It does not meet the follow-up threshold of at least +0.005 gain and `P_better` at least 0.90.

These are development-set research results, not test/official-evaluation results. `ens_nli_llm` is **not included in the PairSense serving image**: the supplied archive has no weights, and the API has no Qwen ensemble inference profile. The live demo and its load/failure evidence use the packaged TF-IDF -> heuristic ladder. Do not label its throughput, cost or live predictions as results for `ens_nli_llm` until weights are exported, an inference profile is added, and the updated service is measured.
