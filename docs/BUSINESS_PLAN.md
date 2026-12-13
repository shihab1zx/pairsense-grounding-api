# PairSense — Business Plan

**One-liner:** Directional claim verification for RAG and AI observability — a
fast, cheap API that tells you whether one phrase actually supports another, and
stays consistent when you reverse the order.

**Stage:** pre-seed · **Team:** 3 (2 ML, 1 backend) · **Traction:** SemEval-2027
Track 1 system (`cons_l1.0`, research dev weighted F1 **0.822**; default CPU
model **0.629** on `/v1/pairs`), plus a serving stack, a measured free public
cloud demo, a failure drill and a cost model.

## 1. Problem

Every RAG pipeline, agent and observability product asks the same question:
*does this sentence support that claim?* Teams answer it badly today:

1. **LLM judge.** Flexible but slow and costly; one judgement can cost more than
   the answer it checks, and verdicts flip when the pair is swapped.
2. **Generic NLI model.** Cheap but sentence-level and direction-blind: it
   returns "contradiction" for both orders and gives no calibrated confidence.
3. **Home-grown classifier.** Works until someone has to own serving, fallbacks,
   monitoring and drift.

So grounding is skipped, sampled, or run on a fraction of traffic — and
hallucination risk stays in production.

## 2. Product

**PairSense Grounding API** exposes the Track 1 model as a small, predictable
service: `POST /v1/nli` (ordered pair → 4 labels + probabilities),
`POST /v1/nli:batch` (up to 64 pairs), and `POST /v1/pairs` (both directions,
enforcing the reversal algebra: `FORWARD` ↔ `BACKWARD`, `EQUIVALENCE` fixed,
`NEGATIVE_OTHER` symmetric). Responses carry `model_tier`, `degraded`, `cached`,
`latency_ms` and a request id, so callers can route on quality and cost.

The service degrades instead of failing: the GPU configuration runs DeBERTa ->
TF-IDF -> lexical heuristic; the default configuration runs TF-IDF -> heuristic.
Every claim check returns an answer, and the caller sees which rung produced it.
A free public cloud demo runs the default ladder on a 2-core GitHub Codespace
behind a Cloudflare Quick Tunnel; an external Locust runner measured **300
concurrent users at 406.7 req/s, p95 470 ms and 0.07 % errors**.

## 3. Market and model

**Beachhead:** teams running 10M–1B monthly model calls — developer tools,
support, enterprise search, and AI-observability vendors that need a
verification primitive inside their product. **Why now:** RAG/agent stacks
standardized in 2024–2026, and evaluation plus guardrails moved from demos to
procurement requirements (EU AI Act transparency, enterprise AI governance).
Teams need a cheap, auditable check on *all* traffic, not a sample.

**Bottom-up:** ~50,000 product teams run a production RAG/agent feature. At $200
average monthly verification spend, the serviceable market is ~**$120M ARR**;
adjacent LLM-evaluation spend is larger, but PairSense wins the narrow,
high-frequency "does A support B" slice.

| Plan | Price | Included | Overage |
|---|---:|---:|---:|
| Free | $0 | 10k requests / month | — |
| Starter | $49 / mo | 250k requests | $0.20 / 1k |
| Growth | $299 / mo | 2M requests | $0.10 / 1k |
| Enterprise | from $1,500 / mo | 20M + SLA + VPC | custom |

Gross margin is structurally high: modelled serving cost is **$0.008–$0.012 per
1k requests** at planning load (AWS list prices × measured throughput, including
idle capacity), against a $0.10–$0.20 list price. The GPU instance dominates the
bill and falls per request as utilization rises.

## 4. Go-to-market

1. **Developer-first launch:** open docs, a public benchmark on the official
   DiCo-NLI dev split, and a free tier with no sales call.
2. **Integrations:** drop-in callbacks for LangChain, LlamaIndex and Langfuse —
   a "grounding check" node is the natural insertion point.
3. **Design partners:** five RAG/observability teams get free usage and a shared
   Slack channel in exchange for weekly feedback and a logo.
4. **Content:** publish directional-consistency comparisons against LLM judges;
   consistency is the demo that makes the problem obvious.
5. **Land and expand:** one check per generated answer, then offline eval,
   regression suites and every agent step.

## 5. Competition and moat

| Alternative | Weakness PairSense exploits |
|---|---|
| LLM-as-judge (OpenAI, Anthropic, Gemini) | 10–100× cost per check, direction-inconsistent, slow |
| Raw self-hosted NLI | serving, batching, fallbacks and monitoring are the hard part |
| Eval platforms (LangSmith, Langfuse, Braintrust) | strong dashboards, but they call out for the verification primitive |
| Cloud NLP APIs | generic, not phrase-level, not reversal-consistent |

**Moat:** (1) a model trained and decoded for *directional* consistency with
published Track 1 metrics; (2) a serving stack that makes a GPU model cost less
than a cent per thousand calls; (3) evaluation data and customer feedback that
sharpen calibration on real claim distributions.

## 6. Milestones and financials

| Quarter | Milestone | Paying customers | MRR |
|---|---|---:|---:|
| Q1 | API GA, 5 design partners, public benchmark | 0 | $0 |
| Q2 | LangChain/Langfuse integrations, self-serve billing | 15 | ~$1.8k |
| Q3 | Enterprise pilot, SOC 2 readiness, multi-region | 30 | ~$4.0k |
| Q4 | 3 enterprise contracts, usage-based expansion | 45 | ~$8–10k |

**Cost base:** infrastructure ~$620/month at launch and ~$1,230/month at growth
(`docs/COSTS.md`); two ML engineers and one backend engineer. Break-even is ~13
Starter customers at launch and ~4 Growth customers at scale (~9 at a $150
blended ARPU).

**Ask:** **$300k pre-seed** for 18 months of runway (3 people, GPU credits,
security review), plus AWS Activate and NVIDIA Inception credits. Use of funds:
55% engineering, 20% GTM, 15% infrastructure/security, 10% legal and ops.

## 7. Risks and team

| Risk | Mitigation |
|---|---|
| LLM judges get dramatically cheaper | compete on latency, consistency and per-check price; stay 10× cheaper |
| Model quality plateaus | fallback ladder + human-in-the-loop calibration; per-domain adapters |
| Platform bundles the feature | be the neutral primitive inside every observability vendor; integrations first |
| GPU supply/price | TF-IDF fallback already meets the SLO at lower quality; spot + multi-AZ |
| Data sensitivity | no request logging by default, per-tenant retention, DPA before enterprise |

**Why this team:** we built and evaluated the Track 1 system, own its
consistency decoding, and shipped the serving stack and cost model. Model
quality, batching, fallback and unit economics are de-risked; next is distribution.
