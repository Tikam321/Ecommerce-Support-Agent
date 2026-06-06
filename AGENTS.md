# AGENTS.md — Customer Support Agent

## Project state
Greenfield — only README.md exists. Implement Phase 1 per README plan before adding features.

## Architecture
LangChain ReAct agent (`CHAT_CONVERSATIONAL_REACT_DESCRIPTION`) with 3 tools:
- `search_knowledge_base` — ChromaDB vector search over docs/
- `lookup_order` — mock dict (Phase 1); replace with real API/db in Phase 2
- `escalate_to_human` — logs reason, returns ticket ID

FastAPI server (`POST /chat`, `GET /health`). Session memory in in-memory dict (lost on restart). ChromaDB persists to `chroma_db/`.

## Setup order (required)
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
echo "OPENAI_API_KEY=your_key_here" > .env
python rag/ingest.py          # must run before first chat — populates ChromaDB
uvicorn main:app --reload     # start backend
```

## Skills
Local skills registered via `opencode.json`:
- `planning-phase` — use before complex multi-step work; produces a plan, no file mutations
- `build-phase` — use when implementing; one feature at a time, await confirmation between steps

## File layout
- `knowledge_base/` — source .txt files for RAG (return_policy.txt, shipping_policy.txt, faq.txt)
- `docs/` — project documentation (implementation plan, etc.)
- `rag/ingest.py` — loads, chunks, embeds, persists to ChromaDB
- `agent/tools.py` — tool definitions
- `agent/agent.py` — ReAct agent init and memory setup
- `main.py` — FastAPI app entry point
- `chroma_db/` — auto-generated vector store (gitignore it)
- `frontend/` — React chat UI

## Key constraints
- `OPENAI_API_KEY` env var required at runtime
- `python rag/ingest.py` must be rerun after changing any file in docs/
- Phase 1 = mock data (in-memory dict); Phase 2 = real db + FastAPI CRUD endpoints
- No tests, linters, or typecheckers configured yet
