# Evaluation Guide — Analyze, Measure, Improve

## Core Philosophy

```
Analyze → Measure → Improve
```

| Phase | Action | Tooling |
|---|---|---|
| **Analyze** | Monitor incoming data, track failure modes, understand user interaction patterns | Langfuse, logs, trace inspection |
| **Measure** | Translate qualitative issues into quantitative metrics. Start with binary (pass/fail). | pytest, LLM-as-Judge, scorecards |
| **Improve** | Use insights to refine system prompts, model choice, and architecture | Prompt iteration, model swaps, guardrails |

> The goal is not to achieve perfect scores on synthetic data. The goal is to build a feedback loop that surfaces real failures so you can fix what matters to users.

---

## The Three Levels of Evaluations

```
                    ┌─────────────────────────────┐
                    │   Level 3: A/B Testing       │
                    │  Real user traffic, business │
                    │  KPIs (satisfaction, time)   │
                    └───────────────┬─────────────┘
                                    │
                    ┌───────────────▼─────────────┐
                    │   Level 2: Human & Model     │
                    │   Manual inspection → LLM-   │
                    │   as-Judge aligned to human  │
                    └───────────────┬─────────────┘
                                    │
                    ┌───────────────▼─────────────┐
                    │   Level 1: Unit Tests        │
                    │   Fast assertions, schema    │
                    │   checks, keyword matching   │
                    └─────────────────────────────┘
```

---

### Level 1 — Unit Tests

**Purpose:** Fast, automated, deterministic checks that catch predictable failures.

**What to test:**
- Valid JSON schema in structured outputs
- Correct tool selection (e.g., `search_knowledge_base` vs `escalate_to_human`)
- Presence of required keywords in responses
- Fallback compliance (agent says "I don't have info" when KB has no match)
- Rate limiting behaves correctly
- Health endpoint returns expected status

**How:**
```python
def test_fallback_on_irrelevant_query(agent):
    response = agent.run("Tell me about quantum computing")
    assert any(phrase in response.lower() for phrase in [
        "don't have", "not found", "couldn't find"
    ])

def test_return_policy_keywords(agent):
    response = agent.run("What is your return policy?")
    assert "30 days" in response.lower()
    assert "unused" in response.lower()
```

**Strengths:**
- Fast (milliseconds)
- Deterministic — no flakiness
- Easy to debug when they fail

**Weaknesses:**
- Brittle — keyword checks break on paraphrasing
- Cannot detect hallucination, tone, or nuanced correctness
- Requires frequent updating as responses change

**Current state (this project):** ✅ Implemented in `tests/test_agent.py` — 11 parametrized cases across policy, order, escalation, and irrelevant categories. 10/11 passing (poem test fails).

---

### Level 2 — Human & Model Evaluations

#### 2a. Human Evaluation

**Purpose:** Define what "good" looks like by manually inspecting outputs.

**Process:**
1. Sample 50-100 agent responses across all categories
2. Have a human rater score each on a rubric (e.g., 1-5 accuracy, helpfulness, tone)
3. Identify patterns: which queries produce bad responses, hallucinations, or wrong tool choices
4. Document edge cases that the system handles poorly

**Rubric template:**

| Criterion | 1 (Poor) | 3 (Acceptable) | 5 (Excellent) |
|---|---|---|---|
| **Accuracy** | Hallucinates policy details | Mostly correct, minor omission | Fully correct, cites policy |
| **Helpfulness** | Ignores the question | Answers partially | Direct answer + next steps |
| **Fallback** | Makes up an answer when it should escalate | Escalates but with wrong reason | Correct escalation + clear rationale |
| **Tone** | Rude or robotic | Neutral | Polite, empathetic, professional |

**Output:** A labeled dataset of `{query, response, scores}` — used to calibrate the LLM-as-Judge.

#### 2b. LLM-as-Judge

**Purpose:** Automate human-like evaluation using a second LLM.

**How it works:**

```
User Query ──► Agent ──► Response
                            │
                    Judge LLM ◄── Rubric
                            │
                      {scores, explanation}
```

**Judge prompt pattern:**

```
You are a strict evaluator of a customer support agent.

Query: {query}
Response: {response}

Score these criteria (1-5):
- accuracy: Does the response match the knowledge base? No hallucination.
- helpfulness: Does it directly answer the user's question?
- fallback_compliance: Did it correctly fall back when it had no info?
- tone: Is it polite and professional?

Respond ONLY with valid JSON:
{"accuracy": int, "helpfulness": int, "fallback_compliance": int, "tone": int, "explanation": "..."}
```

**Validation loop (critical):**

```
Human labels 100 samples ──► Judge scores same 100 samples
                                    │
                            Compare agreement
                                    │
                            Agreement > 80%? ──No──► Tweak judge prompt
                                    │
                                  Yes
                                    │
                            Judge is calibrated
```

Never trust an LLM-as-Judge without validating against human judgment. The judge inherits the same biases and blind spots as the model it uses.

**Current state (this project):** ❌ Not implemented. Planned for `tests/test_judge.py`.

---

### Level 3 — A/B Testing

**Purpose:** Measure real-world impact of changes on business KPIs.

**When to use:**
- Before deploying a prompt change to production
- When switching models (e.g., Groq → NVIDIA → OpenAI)
- When changing the RAG chunking strategy or embedding model
- After adding new tools or guardrails

**Setup:**

```
Users ──50%──► Agent A (control)
      │
      └──50%──► Agent B (variant)
```

**Metrics to track:**

| KPI | Definition | How to measure |
|---|---|---|
| **Resolution rate** | % of queries resolved without escalation | Log `escalate_to_human` calls |
| **User satisfaction** | Post-chat rating (1-5) | Thumbs up/down in UI |
| **Average response time** | Time from query to response | `time.perf_counter()` in API |
| **Fallback rate** | % of queries that trigger fallback | Count `"don't have"` responses |
| **Hallucination rate** | % of responses with incorrect info | Manual audit or LLM-as-Judge |

**Statistical significance:**
- Run until you have at least 100 samples per variant
- Use a chi-squared test or Welch's t-test for significance
- Ship the variant only if p < 0.05

---

## Implementation Plan for This Project

```
Phase 1 (Current) ──► Phase 2 (Next) ──► Phase 3 (Future)
     │                      │                       │
     ▼                      ▼                       ▼
 Level 1 Unit Tests    Level 2 Human + Judge    Level 3 A/B Testing
 10/11 passing         Build test_judge.py       Real user traffic
 Keyword matching      Calibrate against         Business KPIs
                       human labels
```

### Phase 1 — Done
- `tests/test_agent.py` with 11 parametrized test cases
- Keyword-based assertions for fallback and policy compliance
- Health endpoint test
- `tests/eval_dataset.json` with 10 curated queries across 4 categories

### Phase 2 — To Build
- `tests/test_judge.py` — LLM-as-Judge evaluator using same Groq model
- Calibration: hand-label 20 responses, compare judge scores, iterate the prompt
- Integrate into CI (optional): block PR if average accuracy < 4.0

### Phase 3 — Future
- Instrument `main.py` with logging for resolution rate, fallback rate, latency
- Add user feedback (thumbs up/down) to Streamlit UI
- Run A/B test between Groq `llama-3.3-70b` and NVIDIA `deepseek-v4-flash`

---

## Crucial Principles

### 1. Start Simple and Specific

Don't build a 10-dimension scoring system out of the gate.

```
❌ Bad: "Score the response on a scale of 1-10 for overall quality"
✅ Good: "Did the response correctly use the lookup_order tool? pass/fail"
```

Binary metrics are:
- Easier to agree on
- Easier to automate
- Easier to debug when they fail

Add dimensions only when you have evidence that the current ones miss real failures.

### 2. Never Skip Manual Inspection

Tools and scores are a filter. The signal is in the raw traces.

```python
# Every week: review 20-30 random traces manually
# Look for:
# - Tool calls that didn't fire when they should have
# - Hallucinations that scored well on keyword checks
# - Tone problems that no automated judge catches
```

Set a calendar reminder. This is the single highest-ROI evaluation activity.

### 3. Validate Your Judges

An LLM-as-Judge is only as good as its alignment to human judgment.

```
Human agrees with Judge on 95/100 samples → Judge is ready for CI
Human agrees with Judge on 60/100 samples → Fix the judge prompt or rubric
```

Track Cohen's kappa or simple agreement percentage. If the judge disagrees with a human, the judge is wrong — update the prompt, don't change the human label.

### 4. Avoid Tool-First Thinking

Langfuse, Weights & Biases, and other platforms are useful for visualization and tracking, but they do not fix:

- A bad system prompt
- Wrong model choice
- Missing guardrails
- Poor RAG chunking

Build domain-specific evaluation logic first. Add platforms later for dashboards and collaboration.

---

## Summary

```
                    ┌──────────────────────────────────┐
                    │       Evaluation Pyramid          │
                    │                                    │
                    │   Level 3: A/B Testing             │
                    │   "Did user satisfaction improve?" │
                    ├──────────────────────────────────┤
                    │   Level 2: Human & LLM-as-Judge   │
                    │   "Are responses actually good?"  │
                    ├──────────────────────────────────┤
                    │   Level 1: Unit Tests             │
                    │   "Did the system crash or not?"  │
                    └──────────────────────────────────┘
```

| Level | Speed | Signal Quality | Effort |
|---|---|---|---|
| 1 (Unit) | ⚡ ms | Low | Low |
| 2 (Judge) | 🐢 s | Medium | Medium |
| 3 (A/B) | ⏳ days | High | High |

**Rule of thumb:** All three levels matter. Level 1 catches regressions instantly. Level 2 tells you if responses are good. Level 3 tells you if users are happy. Skip none.
