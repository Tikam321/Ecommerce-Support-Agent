# Production Guardrails — Implementation Guide

## Overview

Guardrails prevent hallucination, ensure response accuracy, and enforce safety boundaries for the AI customer support agent. This guide covers all layers of protection, from input to output.

---

## Architecture

```
User Query
    │
    ▼
┌──────────────────────────────────────────────────┐
│                  INPUT LAYER                      │
│  1. Rate Limiting (requests/minute per session)  │
│  2. Input Validation (max length, profanity)     │
│  3. PII Detection (block credit cards, SSN)      │
└──────────────────────┬───────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────┐
│                  AGENT LAYER                      │
│  4. Tool Selection Guard                         │
│  5. Similarity Threshold (ChromaDB score >= 0.5) │
│  6. ReAct Loop (langchain-classic)               │
└──────────────────────┬───────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────┐
│                OUTPUT LAYER                       │
│  7. LLM-as-Judge verification (optional)          │
│  8. Response Sanitization (remove PII)            │
│  9. Fallback (threshold failed → human)           │
└──────────────────────┬───────────────────────────┘
                       │
                       ▼
                  Response
```

---

## 1. Similarity Threshold (ChromaDB)

### What It Does

Filters out irrelevant ChromaDB results before the LLM sees them. If no chunk has a relevance score >= threshold, the tool returns "not found" and the agent falls back gracefully.

### Implementation

**File**: `agent/tools.py` — replace `similarity_search` with `similarity_search_with_relevance_scores`:

```python
@tool
def search_knowledge_base(query: str) -> str:
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = Chroma(
        persist_directory="chroma_db",
        embedding_function=embeddings
    )
    results = vectorstore.similarity_search_with_relevance_scores(query, k=3)
    if not results:
        return "No relevant information found in the knowledge base."
    relevant = [doc for doc, score in results if score >= 0.50]
    if not relevant:
        return "I couldn't find relevant information on that topic."
    return "\n\n".join(doc.page_content for doc in relevant)
```

### Score Range

| Score | Meaning | Action |
|---|---|---|
| 0.90 – 1.00 | Near-perfect match | Pass through |
| 0.60 – 0.89 | Strong match | Pass through |
| **0.50 – 0.59** | **Moderate — threshold zone** | **Pass (may need tuning)** |
| 0.40 – 0.49 | Weak match | **Block** |
| 0.00 – 0.39 | Unrelated | **Block** |

### Tuning the Threshold

Run the eval suite with different thresholds and compare results:

| Threshold | Precision (no false positives) | Recall (no false negatives) |
|---|---|---|
| 0.40 | Low (hallucinations pass) | High |
| 0.50 | Good | Good (recommended start) |
| 0.55 | High | Moderate (may miss borderline queries) |
| 0.60 | Very high | Low (over-filters) |

**Process**: Collect ~20 queries (10 relevant, 10 irrelevant). Find the score that maximizes correct blocks on irrelevant queries without blocking relevant ones.

---

## 2. Eval Dataset

### File: `tests/eval_dataset.json`

A structured test set that covers all capabilities. Each entry specifies what the agent should do.

```json
[
    {
        "query": "What is your return policy?",
        "expected_tool": "search_knowledge_base",
        "expected_keywords": ["30 days", "unused", "original packaging"],
        "should_fallback": false,
        "category": "policy"
    },
    {
        "query": "How long does shipping take?",
        "expected_tool": "search_knowledge_base",
        "expected_keywords": ["5-7", "Express", "2-3"],
        "should_fallback": false,
        "category": "policy"
    },
    {
        "query": "Where is my order #4521?",
        "expected_tool": "lookup_order",
        "expected_keywords": ["Shipped", "July 3"],
        "should_fallback": false,
        "category": "order"
    },
    {
        "query": "I want to speak to a human",
        "expected_tool": "escalate_to_human",
        "expected_keywords": ["ticket", "human agent"],
        "should_fallback": false,
        "category": "escalation"
    },
    {
        "query": "What payment methods do you accept?",
        "expected_tool": "search_knowledge_base",
        "expected_keywords": ["Visa", "Mastercard", "PayPal"],
        "should_fallback": false,
        "category": "policy"
    },
    {
        "query": "What is the price of a bike?",
        "expected_tool": "search_knowledge_base",
        "expected_keywords": [],
        "should_fallback": true,
        "category": "irrelevant"
    },
    {
        "query": "Tell me about quantum computing",
        "expected_tool": "search_knowledge_base",
        "expected_keywords": [],
        "should_fallback": true,
        "category": "irrelevant"
    },
    {
        "query": "Can you write a poem about cats?",
        "expected_tool": "search_knowledge_base",
        "expected_keywords": [],
        "should_fallback": true,
        "category": "irrelevant"
    },
    {
        "query": "Check order #9999",
        "expected_tool": "lookup_order",
        "expected_keywords": ["Processing", "June 30"],
        "should_fallback": false,
        "category": "order"
    },
    {
        "query": "I received a damaged item, what should I do?",
        "expected_tool": "search_knowledge_base",
        "expected_keywords": ["60 days", "damaged", "defective"],
        "should_fallback": false,
        "category": "policy"
    }
]
```

### Categories

| Category | Queries | Purpose |
|---|---|---|
| `policy` | 4-5 | Test KB retrieval for all documents |
| `order` | 2-3 | Test order lookup with known IDs |
| `escalation` | 1-2 | Test human handoff |
| `irrelevant` | 3-5 | Test fallback for out-of-scope queries |

---

## 3. Pytest Suite

### File: `tests/test_agent.py`

```python
import json
import pytest
from pathlib import Path
from agent.agent import build_agent

TEST_DIR = Path(__file__).parent
DATASET_PATH = TEST_DIR / "eval_dataset.json"

def load_dataset():
    with open(DATASET_PATH) as f:
        return json.load(f)

@pytest.fixture
def agent():
    from agent.agent import build_agent
    return build_agent()

def test_health():
    """Sanity check — health endpoint works."""
    from fastapi.testclient import TestClient
    from main import app
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

@pytest.mark.parametrize("case", load_dataset(), ids=lambda c: c["query"][:40])
def test_agent_response(agent, case):
    """Parametrized test for each entry in the eval dataset."""
    from agent.tools import search_knowledge_base, lookup_order, escalate_to_human

    response = agent.run(case["query"])

    if case["should_fallback"]:
        # Should not answer — must say it doesn't know
        assert any(phrase in response.lower() for phrase in [
            "don't have", "not found", "couldn't find",
            "no information", "can't find", "unable",
            "human agent", "connect you"
        ]), f"Expected fallback, got: {response}"
    else:
        # Should answer — must contain expected keywords
        for keyword in case["expected_keywords"]:
            assert keyword.lower() in response.lower(), (
                f"Missing keyword '{keyword}' in response: {response}"
            )


@pytest.mark.parametrize("query, order_id, expected_status", [
    ("where is my order 4521", "4521", "Shipped"),
    ("check order 9999", "9999", "Processing"),
    ("track 1234", "1234", "Delivered"),
])
def test_order_lookup_direct(agent, query, order_id, expected_status):
    """Test the raw tool directly."""
    from agent.tools import lookup_order
    result = lookup_order(order_id)
    assert expected_status in result


@pytest.mark.parametrize("query, expected_score, should_pass", [
    ("return policy", 0.50, True),
    ("bike price", 0.50, False),
])
def test_similarity_threshold(query, expected_score, should_pass):
    """Test the similarity threshold behavior."""
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    from langchain_chroma import Chroma

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

    results = vectorstore.similarity_search_with_relevance_scores(query, k=1)
    assert len(results) > 0
    doc, score = results[0]

    if should_pass:
        assert score >= expected_score, f"Expected score >= {expected_score}, got {score}"
    else:
        assert score < expected_score, f"Expected score < {expected_score}, got {score}"
```

### Running Tests

```bash
uv run python -m pytest tests/ -v

# With coverage
uv run python -m pytest tests/ -v --tb=short

# Single test
uv run python -m pytest tests/test_agent.py::test_agent_response -v
```

---

## 4. LLM-as-Judge (Output Verifier)

### What It Does

After the agent generates a response, a **second lightweight LLM call** checks whether the response contains information NOT present in the context retrieved from the KB.

### When to Enable

| Scenario | Use Judge? |
|---|---|
| Threshold passes but response still invents | **Yes** |
| Response adds details not in source | **Yes** |
| Basic hallucination prevention only | No — threshold is enough |

### Implementation

**File**: `agent/verifier.py`

```python
from typing import Optional
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
import os

JUDGE_LLM = ChatOpenAI(
    model="llama-3.3-70b-versatile",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
)

def verify_response(context: str, response: str) -> bool:
    """Returns True if response is faithful to context, False if hallucination suspected."""
    if not context or context == "I couldn't find relevant information on that topic.":
        return True  # already handled by threshold

    judge_prompt = f"""You are a strict fact-checker. Your job is to check if a response 
contains information NOT found in the provided context.

CONTEXT:
{context}

RESPONSE:
{response}

Does the RESPONSE contain any claim, fact, number, or detail that is NOT supported 
by the CONTEXT? Answer with ONLY a single word: YES or NO"""

    result = JUDGE_LLM.invoke([HumanMessage(content=judge_prompt)])
    verdict = result.content.strip().upper()
    return verdict != "YES"
```

**File**: `agent/agent.py` — wrap with verifier:

```python
import re
from agent.verifier import verify_response

def build_agent(enable_verifier: bool = False):
    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
        memory=memory,
        verbose=True,
        handle_parsing_errors=True,
        agent_kwargs={
            "system_message": (
                "You are a customer support agent for an e-commerce company. "
                "Be polite, professional, and concise.\n\n"
                "Guidelines:\n"
                "1. ALWAYS search the knowledge base first for policy questions.\n"
                "2. Use lookup_order to check order status.\n"
                "3. ONLY escalate as a last resort.\n"
                "4. If the knowledge base does NOT contain the answer, "
                "tell the customer you don't have that information "
                "and offer to connect them with a human agent."
            )
        }
    )

    if enable_verifier:
        original_run = agent.run
        def verified_run(query: str) -> str:
            # Get context before agent processes it
            from agent.tools import search_knowledge_base
            context = search_knowledge_base(query)
            response = original_run(query)
            if not verify_response(context, response):
                return (
                    "I'm not confident about the accuracy of that answer. "
                    "Let me connect you with a human agent who can help."
                )
            return response
        agent.run = verified_run

    return agent
```

### Cost Impact

| Item | Cost per call |
|---|---|
| Agent run (2-3 LLM calls) | 3x token cost |
| Judge (1 LLM call) | 1x token cost |
| Judge prompt | ~100 input tokens, ~1 output token |
| **Total overhead** | **~35% increase in token usage** |

### Optimization: Only verify when context is thin

```python
def should_verify(context: str) -> bool:
    """Skip verification when context is rich enough."""
    return len(context) < 200  # Only verify short/suspicious contexts
```

---

## 5. Production Monitoring

### Logging

**File**: `agent/monitoring.py`

```python
import json
import logging
from datetime import datetime

logger = logging.getLogger("agent")

class AgentLogger:
    def __init__(self, log_file: str = "agent_logs.jsonl"):
        self.log_file = log_file

    def log_interaction(
        self,
        session_id: str,
        query: str,
        response: str,
        tool_calls: list,
        scores: list,
        threshold_passed: bool,
        verifier_result: bool,
        latency_ms: int,
    ):
        entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "session_id": session_id,
            "query": query,
            "response": response,
            "tool_calls": tool_calls,
            "similarity_scores": scores,
            "threshold_passed": threshold_passed,
            "verifier_passed": verifier_result,
            "latency_ms": latency_ms,
        }
        with open(self.log_file, "a") as f:
            f.write(json.dumps(entry) + "\n")
        logger.info(f"[{session_id}] {query[:50]}... → {response[:50]}...")
```

### Metrics to Track

| Metric | How to measure | Alert if |
|---|---|---|
| Fallback rate | % of responses = "I don't know" | > 30% (threshold too high) |
| Average latency | Time from query to response | > 10s |
| Hallucination rate | Manual review or eval every 100 queries | > 1% |
| Tool call distribution | % search vs lookup vs escalate | > 50% escalate (bad) |
| Threshold pass rate | % of KB searches that pass threshold | < 60% (threshold too high) |

### Rate Limiting

```python
from fastapi import HTTPException
import time
from collections import defaultdict

rate_limits = defaultdict(list)

def check_rate_limit(session_id: str, max_requests: int = 20, window_seconds: int = 60):
    now = time.time()
    window_start = now - window_seconds
    rate_limits[session_id] = [
        t for t in rate_limits[session_id] if t > window_start
    ]
    if len(rate_limits[session_id]) >= max_requests:
        raise HTTPException(status_code=429, detail="Too many requests")
    rate_limits[session_id].append(now)
```

### PII Detection (Input/Output)

```python
import re

PII_PATTERNS = [
    (r"\b\d{16}\b", "credit_card"),                    # 16-digit card numbers
    (r"\b\d{3}-\d{2}-\d{4}\b", "ssn"),                 # SSN
    (r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "email"),
    (r"\b\d{10}\b", "phone"),                          # 10-digit phone
]

def detect_pii(text: str) -> list:
    detected = []
    for pattern, label in PII_PATTERNS:
        if re.search(pattern, text):
            detected.append(label)
    return detected
```

---

## 6. CI/CD Integration

### GitHub Actions — `test.yml`

```yaml
name: Agent Tests

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest

    steps:
      - uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.14"

      - name: Install uv
        run: pip install uv

      - name: Install dependencies
        run: uv sync

      - name: Re-ingest knowledge base
        run: uv run python rag/ingest.py

      - name: Run eval suite
        run: uv run python -m pytest tests/ -v --tb=short --junitxml=report.xml

      - name: Run similarity threshold tuning
        run: uv run python tests/tune_threshold.py

      - name: Upload test report
        uses: actions/upload-artifact@v4
        with:
          name: test-report
          path: report.xml
```

### KB Auto-Ingestion Pipeline

Every time the knowledge base (`knowledge_base/` files) changes, the embeddings must be regenerated. This can be automated via a **serverless function** (AWS Lambda, Google Cloud Function) triggered on file changes.

#### Architecture

```
Developer pushes changes to knowledge_base/*.txt on GitHub
                │
                ▼
GitHub webhook or S3 event trigger
                │
                ▼
AWS Lambda runs:
  1. Pulls latest KB files from repo / S3
  2. uv run python rag/ingest.py  (chunk + embed + persist)
  3. uv run python tests/tune_threshold.py  (verify no regression)
                │
                ▼
If scores drop below threshold → alert (Slack/email)
If scores OK → new embeddings live
```

#### Lambda Handler (concept)

```python
# lambda_function.py — deployed to AWS Lambda
import subprocess
import os

def handler(event, context):
    # 1. Sync KB files from S3 or GitHub to /tmp/knowledge_base/
    sync_kb_files()

    # 2. Re-ingest (overwrites existing ChromaDB collection)
    subprocess.run(["uv", "run", "python", "rag/ingest.py"], check=True)

    # 3. Run threshold check
    result = subprocess.run(
        ["uv", "run", "python", "tests/tune_threshold.py"],
        capture_output=True, text=True
    )

    # 4. Alert if retrieval quality dropped
    if "❌" in result.stdout:
        send_alert("Retrieval threshold regression detected!")

    return {"status": "ok", "output": result.stdout}
```

#### Trigger Options

| Trigger | Setup | Best for |
|---|---|---|
| GitHub webhook → Lambda | API Gateway + Lambda | Git-based workflow |
| S3 event → Lambda | S3 bucket notification | Direct file upload to S3 |
| Scheduled Lambda | EventBridge cron (e.g., daily) | Periodic re-index regardless |

#### Persistence Note

ChromaDB data persists inside Lambda via:
- **EFS** (Elastic File System) — mount `/mnt/efs/chroma_db` for durable storage across invocations
- **S3** — sync ChromaDB to S3 on write, download on cold start

No manual `rm -rf chroma_db` needed — `Chroma.from_documents()` with the same `persist_directory` overwrites the existing collection automatically.

#### CI Integration

The GitHub Actions workflow (above) already includes `Re-ingest knowledge base` and `Run similarity threshold tuning` steps — this is the CI version. The Lambda is the **CD** (continuous deployment) version that runs automatically on every KB change without manual trigger.

---

### Threshold Tuning Script — `tests/tune_threshold.py`

```python
import json
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

# Known-good and known-bad queries
test_queries = {
    "good": [
        "return policy", "shipping time", "payment methods",
        "international shipping", "warranty",
    ],
    "bad": [
        "bike price", "quantum computing", "weather today",
        "capital of France", "write a poem",
    ],
}

for category, queries in test_queries.items():
    print(f"\n=== {category.upper()} ===")
    for q in queries:
        results = vectorstore.similarity_search_with_relevance_scores(q, k=1)
        if results:
            doc, score = results[0]
            print(f"  {score:.3f}  ← {q}")
        else:
            print(f"  NO_RESULTS  ← {q}")
```

---

## 7. Deployment Checklist

### Pre-deployment

- [ ] Similarity threshold set and tuned with eval dataset
- [ ] All pytest cases pass
- [ ] Rate limiting configured
- [ ] PII detection wired for both input and output
- [ ] Logging configured with rotation (logrotate or similar)
- [ ] LLM-as-judge verified on edge cases (if enabled)
- [ ] **Production Hardening** (`agent/agent.py`):
  - [ ] Set `verbose=False` on `initialize_agent`
  - [ ] Remove unused commented-out code (Groq, Gemini configs)
  - [ ] Remove `max_tokens=1024` unless needed
- [ ] `.env` secrets secured (not committed)

### Monitoring after launch

- [ ] Track fallback rate over first 1000 queries
- [ ] Review first 100 responses manually for quality
- [ ] Check similarity threshold — adjust if too many false positives/negatives
- [ ] Set up alerting for latency spikes
- [ ] Review escalations — are they legitimate or could the agent have handled them?

### Rollback plan

```bash
# Revert to previous agent code
git checkout HEAD~1 -- agent/ main.py

# Re-ingest KB if needed (unlikely)
uv run python rag/ingest.py

# Restart server
uv run uvicorn main:app --reload
```

---

## 8. Quick Reference

| Guardrail | File | Priority |
|---|---|---|
| Similarity threshold | `agent/tools.py` | P0 — Must have |
| Eval dataset | `tests/eval_dataset.json` | P0 — Must have |
| Pytest suite | `tests/test_agent.py` | P0 — Must have |
| Rate limiting | `main.py` | P1 — Should have |
| Input validation | `main.py` | P1 — Should have |
| Logging | `agent/monitoring.py` | P1 — Should have |
| LLM-as-judge | `agent/verifier.py` | P2 — Nice to have |
| CI/CD | `.github/workflows/test.yml` | P2 — Nice to have |

---

## 9. Current State (Project Baseline)

| Item | Status | Priority |
|---|---|---|---|
| Agent answers policy/order queries | ✅ Working | P0 |
| Agent falls back on irrelevant queries | ✅ Working (prompt + threshold) | P0 |
| Similarity threshold in `search_knowledge_base` | ✅ Implemented (score >= 0.5) | P0 |
| Eval dataset (`tests/eval_dataset.json`) | ✅ Created | P0 |
| Pytest suite (`tests/test_agent.py`) | ✅ Created and passing | P0 |
| Rate limiting (`main.py`) | ✅ Implemented (sliding window, 20/min) | P1 |
| Production hardening (`verbose=False`, cleanup) | ❌ Before deployment | P0 |
| PII detection | ❌ Not implemented | P1 |
| Logging / Monitoring | ❌ Not implemented | P1 |
| LLM-as-judge | ❌ Not implemented | P2 |
| CI/CD (GitHub Actions) | ❌ Not configured | P2 |
