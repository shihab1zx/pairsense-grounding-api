# PairSense — Business Plan

**One-liner:** Directional claim verification for RAG and AI observability: a fast API that checks whether one phrase supports another and stays consistent when the pair is reversed.

**Stage:** pre-seed · **Team:** 3 (2 ML, 1 backend). **Traction:** a measured Track 1 research pipeline and public Codespaces demo, with load and model-failure evidence.

## 1. Customer and problem

RAG, agent and observability teams need to check whether generated claims are supported by source phrases. LLM judges can be costly, slow and inconsistent when inputs are reversed. Generic NLI models often hide direction. Building a reliable serving stack with fallbacks, monitoring and batching is work most product teams do not want to own.

## 2. Product and model role

PairSense exposes `/v1/nli` for one ordered pair, `/v1/nli:batch` for batches, and `/v1/pairs` for reversal-aware results with four labels and probabilities. Responses identify the serving tier and whether it degraded. The live demo uses the packaged TF-IDF -> heuristic ladder; on the official dev split, `/v1/pairs` scores 0.629 weighted F1, 0.910 SoftCons and 0.686 HardCons. The Codespaces host sustained 300 concurrent users at 406.7 req/s, p95 470 ms and 0.07% errors; the fallback drill served 106,971 pairs with no errors.

The selected research result is the pre-registered hierarchical-run primary `ens_nli_dir_llm`: 0.8837 weighted F1, 0.9314 SoftCons and 0.9061 HardCons on dev with `symmetric_neg` decoding. Its NLI and Qwen2.5-1.5B LoRA components use seeds 42/43/44. A separate lex QUICK run scored 0.8777 for `ens_plus_rl` with one seed and a different decoder, so it is not a controlled comparison. The hierarchical archive contains no serving weights; the research model is not deployed and has no measured serving cost or capacity. The active Codespaces demo at https://pairsense-ui-demo-4jvjjj6549pq3j5v4-8000.app.github.dev was checked on 2026-12-19; UI, health, readiness, docs and pair inference returned HTTP 200. The Codespace auto-stops after one idle hour and is deleted after 24 hours stopped. The research ensemble weights remain absent from the deployed service.

## 3. Market, alternatives and pricing

**Beachhead:** developer tools, enterprise search and AI-observability vendors running high-volume RAG or agent products. A working bottom-up estimate assumes 50,000 teams and $200/month average verification spend, or about $120M/year; this is a planning hypothesis, not a measured market study.

| Alternative | Gap PairSense targets |
|---|---|
| LLM judges | Cost, latency and reversal consistency |
| Self-hosted NLI | Serving, monitoring and fallback burden |
| Evaluation platforms | Need a standalone verification primitive |
| General cloud NLP | Phrase-level direction and consistency |

| Plan | Price | Included volume | Overage |
|---|---:|---:|---:|
| Free | $0 | 10k/month | — |
| Starter | $49/month | 250k/month | $0.20/1k |
| Growth | $299/month | 2M/month | $0.10/1k |
| Enterprise | from $1,500/month | 20M + SLA + VPC | Custom |

The AWS estimate for the **legacy single-DeBERTa GPU path** is $0.008–$0.012 per 1,000 requests at planning load, versus $0.10–$0.20 list pricing. It uses estimated GPU throughput and AWS list prices; it is not a measured unit cost for `ens_nli_dir_llm`. The selected hierarchical ensemble must be deployed and load-tested before quoting its cost or margin.

## 4. Go-to-market and viability

Start with open API documentation, a public benchmark and a 10k-request free tier. Add LangChain, LlamaIndex and Langfuse integrations; recruit five design partners for weekly feedback. Target API GA and five partners in Q1, integrations and self-serve billing in Q2, enterprise pilot in Q3, and three enterprise contracts by Q4. The legacy AWS cost model estimates ~$620/month at launch and ~$1,230/month at growth; roughly 13 Starter or 4 Growth customers cover those modeled costs.

## 5. Risks and next steps

The research ensemble is not in the serving image; export weights, add an inference profile, then repeat load and fallback tests and recalculate unit economics. Configure and verify any paid-cloud budget alerts before provisioning; current AWS alert thresholds are proposed, not confirmed. The measured demo uses free Codespaces quota and should be stopped/deleted when the demo is complete. Do not treat the ephemeral public URL, model estimates or dev scores as a production SLA or official-evaluation result.
