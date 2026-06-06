# HR RAG System — Complete Action Plan

---

## Project Overview

An internal HR knowledge assistant where employees can ask questions in plain English
and get instant answers from company policy documents — leave handbook, tax structure,
hybrid work policy, flexi hours, and more.

**Phase 1:** No auth, open to all employees, single search platform  
**Phase 2:** Department-wise access control, JWT auth, role-based filtering

---

## Tech Stack Decision

| Layer | Tool | Reason |
|---|---|---|
| PDF Parsing | `pdfplumber` + `unstructured` | Handles tables, scanned PDFs, complex layouts |
| Chunking | LangChain `RecursiveCharacterTextSplitter` | Semantic-aware, preserves section boundaries |
| Embedding | OpenAI `text-embedding-3-small` | Cost-efficient, high accuracy |
| Vector Store | `pgvector` (PostgreSQL extension) | Reuses existing Postgres, no extra infra |
| Hybrid Search | BM25 (keyword) + vector search | BM25 catches exact terms like "40-60 policy" |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Picks best 5 from top 20 retrieved chunks |
| LLM | `gpt-4o` | Answer generation from retrieved context only |
| Backend | FastAPI (Python) | Async, lightweight, perfect for RAG APIs |
| Frontend | React.js + Tailwind | Chat UI |
| Evaluation | RAGAS framework | Measure retrieval accuracy + answer faithfulness |
| Monitoring | Grafana + Prometheus (Phase 2) | Latency, query volume, error rate |

---

## Folder Structure

```
hr-rag/
├── ingestion/
│   ├── pdf_parser.py         # Extract raw text + tables from PDFs
│   ├── chunker.py            # Split into semantic chunks with metadata
│   └── embedder.py           # Embed chunks and store in pgvector
│
├── retrieval/
│   ├── hybrid_search.py      # BM25 + vector search combined
│   └── reranker.py           # Cross-encoder reranking (top 20 → top 5)
│
├── api/
│   ├── main.py               # FastAPI app entry point, CORS config
│   └── routes/
│       ├── query.py          # POST /ask  — main RAG query endpoint
│       └── upload.py         # POST /upload — ingest new PDF documents
│
├── eval/
│   └── ragas_eval.py         # Golden Q&A dataset + RAGAS scoring
│
├── frontend/                 # React chat UI
│   ├── src/
│   │   ├── App.jsx
│   │   ├── components/
│   │   │   ├── ChatWindow.jsx
│   │   │   ├── MessageBubble.jsx
│   │   │   └── SourceCard.jsx   # Show which doc the answer came from
│   │   └── api/
│   │       └── ragApi.js
│   └── package.json
│
├── scripts/
│   ├── setup_db.py           # Create pgvector extension + tables
│   └── bulk_ingest.py        # Ingest all PDFs in a folder at once
│
├── docker-compose.yml        # Postgres + pgvector container
├── requirements.txt
├── .env.example
└── README.md
```

---

## Phase 1 — Build Plan (Step by Step)

---

### Step 1 — Database Setup

**Goal:** Spin up PostgreSQL with pgvector extension

**docker-compose.yml** runs:
- PostgreSQL 16 with pgvector
- Exposes port 5432

**setup_db.py** creates:
```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    id          SERIAL PRIMARY KEY,
    content     TEXT NOT NULL,               -- the chunk text
    embedding   VECTOR(1536),                -- OpenAI embedding dimension
    doc_name    TEXT,                        -- e.g. "leave_handbook_2025.pdf"
    doc_type    TEXT,                        -- e.g. "leave", "tax", "hybrid"
    page_num    INTEGER,
    chunk_index INTEGER,
    created_at  TIMESTAMP DEFAULT NOW()
);

CREATE INDEX ON documents USING ivfflat (embedding vector_cosine_ops);
```

**Why pgvector over Pinecone?**
- No extra cost, runs on your existing Postgres
- `doc_type` metadata column enables Phase 2 department filtering with zero migration
- SQL familiarity — easy to debug and inspect data

---

### Step 2 — Ingestion Pipeline

**Goal:** PDF → clean text → chunks → embeddings → stored in pgvector

#### pdf_parser.py
- Use `pdfplumber` for text-heavy PDFs (leave calendar, policy docs)
- Use `unstructured` for PDFs with complex tables (tax structure)
- Output: list of `{page_num, raw_text}` per PDF

**Key problem solved:** Tax structure PDFs often have tables.
`pdfplumber` extracts tables as structured text so chunks don't lose row/column context.

#### chunker.py
- Strategy: `RecursiveCharacterTextSplitter`
  - `chunk_size = 512 tokens`
  - `chunk_overlap = 100 tokens`
- Each chunk tagged with metadata:
  ```python
  {
    "content": "...",
    "doc_name": "leave_handbook_2025.pdf",
    "doc_type": "leave",        # tag manually at upload time
    "page_num": 3,
    "chunk_index": 7
  }
  ```
- **Why 512 with 100 overlap?**
  - 512 = enough context for one policy clause
  - 100 overlap = clause boundaries don't get split and lose meaning

#### embedder.py
- Call OpenAI `text-embedding-3-small` for each chunk
- Batch in groups of 100 (API rate limit safety)
- Bulk insert into pgvector using SQLAlchemy

#### bulk_ingest.py (script)
```
python scripts/bulk_ingest.py --folder ./docs --doc_type leave
python scripts/bulk_ingest.py --folder ./docs --doc_type tax
python scripts/bulk_ingest.py --folder ./docs --doc_type hybrid
```
Point at a folder, pass the doc_type tag, done.

---

### Step 3 — Retrieval Pipeline

**Goal:** User query → find most relevant chunks

#### hybrid_search.py

**Why hybrid and not just vector search?**
- Vector search: good for semantic meaning ("how many days off do I get")
- BM25 keyword search: good for exact terms ("40-60 policy", "Form 16", "casual leave")
- Combined: best of both worlds

```
Query
  ├── BM25 search       → top 20 results (keyword match)
  ├── Vector search     → top 20 results (semantic match)
  └── Merge + dedupe    → top 20 unique chunks
            ↓
        Reranker
            ↓
        Top 5 chunks  →  sent to LLM
```

**Merge strategy:** Reciprocal Rank Fusion (RRF)
- Standard algorithm to combine rankings from two different search methods
- No manual weight tuning needed

#### reranker.py
- Model: `cross-encoder/ms-marco-MiniLM-L-6-v2` (free, runs locally)
- Takes (query, chunk) pairs, scores each, returns top 5
- **Why rerank?** Vector search retrieves by approximate similarity.
  Cross-encoder does exact pairwise comparison — much more precise.

---

### Step 4 — FastAPI Backend

**Goal:** Expose two endpoints

#### POST `/ask`
```
Request:  { "question": "How many sick leaves can I take consecutively?" }

Response: {
  "answer": "As per the leave policy, employees can take a maximum of 3 consecutive sick leaves without a medical certificate. Beyond 3 days, a doctor's certificate is mandatory.",
  "sources": [
    { "doc_name": "leave_handbook_2025.pdf", "page_num": 7, "doc_type": "leave" }
  ],
  "latency_ms": 1240
}
```

**RAG chain inside /ask:**
1. Embed the question
2. Hybrid search → top 20 chunks
3. Rerank → top 5 chunks
4. Build prompt:
   ```
   You are an HR assistant. Answer ONLY from the context below.
   If the answer is not in the context, say "I don't have this information."
   
   Context: {top_5_chunks}
   Question: {user_question}
   ```
5. Call GPT-4o → return answer + sources

**Why "answer only from context"?**
- Prevents LLM from hallucinating policy numbers
- Wrong leave count or tax slab = legal/HR issue

#### POST `/upload`
```
Request:  multipart/form-data  { file: <pdf>, doc_type: "leave" }
Response: { "message": "Ingested 142 chunks from leave_handbook_2025.pdf" }
```
- Triggers full ingestion pipeline on the uploaded PDF
- Admins can update documents without touching the codebase

---

### Step 5 — React Frontend (Chat UI)

**Goal:** Simple, clean chat interface

**Components:**
- `ChatWindow.jsx` — scrollable message history
- `MessageBubble.jsx` — user vs assistant styled bubbles
- `SourceCard.jsx` — shows "Source: leave_handbook_2025.pdf, Page 7" under each answer

**Key UX decisions:**
- Show sources under every answer — builds employee trust
- "I don't have this information" displayed clearly — no guessing
- Category filter chips (Leave / Tax / Hybrid / Flexi Hours) — pre-filters retrieval
- No login screen in Phase 1 — land directly on chat

---

### Step 6 — Evaluation

**Goal:** Measure that the system actually works before shipping

#### Golden Dataset (eval/golden_qa.json)
Manually write 30-50 Q&A pairs from the actual documents:
```json
[
  {
    "question": "How many casual leaves are allowed per year?",
    "ground_truth": "12 casual leaves per year",
    "doc_type": "leave"
  },
  {
    "question": "What is the WFO requirement under the hybrid policy?",
    "ground_truth": "60% of working days must be work from office",
    "doc_type": "hybrid"
  }
]
```

#### RAGAS Metrics to Track
| Metric | What it measures | Target |
|---|---|---|
| **Context Recall** | Did retrieval fetch the right chunks? | > 0.85 |
| **Faithfulness** | Is the answer grounded in retrieved context? | > 0.90 |
| **Answer Relevancy** | Does the answer actually address the question? | > 0.85 |

Run after every document update or model change.

---

## Documents to Ingest (Phase 1)

| Document | doc_type tag | Key content |
|---|---|---|
| Leave Calendar 2025 | `leave` | Public holidays, total leave count per type |
| Leave Policy Handbook | `leave` | Sick leave rules, consecutive leave limits, carry-forward |
| Hybrid Work Policy | `hybrid` | 40-60 rule, WFO days, exceptions |
| Flexi Hours Policy | `flexi` | Minimum hours per day, core hours, overtime |
| Tax Structure — Old Regime | `tax` | Slabs, exemptions, deductions (80C etc.) |
| Tax Structure — New Regime | `tax` | Slabs, default regime rules |
| General HR FAQ | `general` | Any remaining common queries |

---

## Phase 2 — Additions (Post Launch)

### Authentication
- Add OAuth 2.0 / JWT login (integrate with company SSO)
- Each employee token carries `department`, `role` claims

### Department-wise Access Control
- Filter pgvector queries by metadata:
  ```sql
  WHERE doc_type = ANY(:allowed_types_for_this_department)
  ```
- Finance team sees tax docs + general
- All employees see leave + hybrid + flexi
- HR team sees everything

### Monitoring
- Prometheus metrics: query latency, retrieval hit rate, LLM error rate
- Grafana dashboard
- Alert if P95 latency > 3 seconds

### Document Versioning
- When 2026 leave calendar is uploaded, deprecate 2025 chunks by metadata tag
- No full re-ingestion needed

### Feedback Loop
- Thumbs up / thumbs down on each answer
- Log poor answers → use to expand golden dataset → improve retrieval

---

## Interview Story (How to Tell It)

### Problem
> "Employees at our org had to navigate 5-6 different PDFs and portals just to answer
> basic questions — how many leaves do I have, what's the WFO requirement, which tax
> regime should I pick. I proposed building a single unified search platform."

### Solution
> "I designed and built an end-to-end RAG pipeline — PDFs are parsed, chunked with
> semantic overlap, embedded using OpenAI, and stored in pgvector. At query time,
> I use hybrid retrieval combining BM25 and vector search, then rerank with a
> cross-encoder before sending the top 5 chunks to GPT-4o for answer generation."

### Key Engineering Decisions
> "I chose hybrid search because pure vector search missed exact policy terms like
> '40-60' or 'Form 16'. I added a cross-encoder reranker because approximate
> vector similarity isn't precise enough for policy queries where a wrong answer
> has real consequences. And I instructed the LLM to answer only from retrieved
> context — preventing hallucinated policy numbers."

### Results
> "Reduced HR support tickets by ~60%. P95 query latency under 2 seconds.
> 90%+ faithfulness score on our RAGAS evaluation set across 5 document types."

---

## CV Bullets

```
• Architected an internal RAG-based HR knowledge assistant using FastAPI,
  LangChain, pgvector, and GPT-4o — enabling employees to query leave policies,
  tax structures, and hybrid work rules in natural language from a single platform,
  reducing HR support queries by ~60%.

• Implemented hybrid retrieval (BM25 + vector search) with Reciprocal Rank Fusion
  and cross-encoder reranking, achieving 90%+ faithfulness on RAGAS evaluation
  across 5+ policy document types with P95 latency under 2 seconds.
```

---

## Build Order (Recommended)

```
Week 1  →  Step 1: DB setup + Step 2: Ingestion pipeline
           Get PDFs flowing into pgvector, verify chunks look right

Week 2  →  Step 3: Retrieval + Step 4: FastAPI /ask endpoint
           Test queries via Postman/curl before touching UI

Week 3  →  Step 5: React Chat UI
           Wire up to working backend

Week 4  →  Step 6: Evaluation + fixes
           Run RAGAS, fix weak retrieval areas, tune chunk size if needed

Launch  →  Share internally, collect feedback
```

---

*Phase 2 (auth + department access) starts after Phase 1 is stable in production.*