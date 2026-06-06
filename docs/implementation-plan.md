# Phase 1 — Implementation Plan

## Package manager
`uv` (not pip). Dependencies declared in `pyproject.toml`, installed via `uv sync`.

---

## Step 1 — Project setup
**Files:** `pyproject.toml`, `.env`, `.gitignore`

- Dependencies: `langchain`, `langchain-openai`, `langchain-community`, `chromadb`, `fastapi`, `uvicorn`, `python-dotenv`, `openai`, `tiktoken`
- `.env` placeholder: `OPENAI_API_KEY=your_key_here`
- `.gitignore`: `venv/`, `.env`, `chroma_db/`, `__pycache__/`, `*.pyc`, `.uv/`

**Commands:**
```bash
uv venv && source .venv/bin/activate && uv sync
```

---

## Step 2 — Document files
**Files:** `knowledge_base/return_policy.txt`, `knowledge_base/shipping_policy.txt`, `knowledge_base/faq.txt`

Three `.txt` files with realistic FAQ/policy content for the RAG pipeline.

---

## Step 3 — RAG ingestion pipeline
**File:** `rag/ingest.py`

- `TextLoader` + `DirectoryLoader` over `docs/`
- `RecursiveCharacterTextSplitter` (chunk 500, overlap 50)
- `OpenAIEmbeddings` → `Chroma` persist to `chroma_db/`
- Runnable: `uv run python rag/ingest.py`

---

## Step 4 — Agent tools
**File:** `agent/tools.py`

- `search_knowledge_base(query)` — opens ChromaDB, `similarity_search(k=3)`, returns joined docs
- `lookup_order(order_id)` — mock dict with 3 orders (4521, 1234, 9999)
- `escalate_to_human(reason)` — logs to stdout, returns ticket ID `#SUP-XXXX`
- Wrapped as LangChain `Tool` objects with proper `description` fields

---

## Step 5 — ReAct agent
**File:** `agent/agent.py`

- `create_agent()` → `ChatOpenAI(model="gpt-4o", temperature=0)`
- `ConversationBufferMemory(memory_key="chat_history", return_messages=True)`
- `CHAT_CONVERSATIONAL_REACT_DESCRIPTION` agent type
- `handle_parsing_errors=True`

---

## Step 6 — FastAPI backend
**File:** `main.py`

- `POST /chat` — accepts `{session_id, message}`, returns `{response}`
- `GET /health` — returns `{status: "ok"}`
- In-memory `sessions = {}` dict keyed by session_id
- CORS middleware (allow all origins for dev)
- Run: `uv run uvicorn main:app --reload`

---

## Step 7 — Test the full flow
Test 4 curl requests covering all use cases:
1. `"What is your return policy?"` → RAG
2. `"Where is my order #4521?"` → Order lookup
3. `"I want to speak to a manager"` → Escalation
4. `"Can I return order #1234?"` → Multi-tool (RAG + order lookup)

---

## Dependencies
```
pyproject.toml → uv sync → .venv ready
```

## Execution order
Steps 1 → 2 → 3 → 4 → 5 → 6 → 7 are sequential.
After step 3, `uv run python rag/ingest.py` must complete before step 6 works.
