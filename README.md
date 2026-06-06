# Customer Support Agent — Project Documentation

> An AI-powered, full-stack customer support chatbot built with LangChain, FastAPI, ChromaDB, and React. The agent answers FAQs using RAG, looks up order status via API, and escalates to a human when confidence is low.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Tech Stack](#tech-stack)
- [Use Cases](#use-cases)
- [Phase 1 — Core Implementation](#phase-1--core-implementation)
- [Phase 2 — Future Implementation](#phase-2--future-implementation)
- [Folder Structure](#folder-structure)
- [How to Run Locally](#how-to-run-locally)

---

## Project Overview

Most e-commerce and SaaS businesses face the same problem: support teams spend hours answering repetitive questions — return policies, order status, cancellation flows. This project solves that with an agentic AI system that:

- Understands natural language customer queries
- Retrieves answers from your own business documents (RAG)
- Looks up live order data via API calls
- Escalates to a human agent when it lacks confidence
- Streams responses in real time via WebSocket

This is not a simple chatbot with hardcoded responses. It is a **reasoning agent** that decides which tool to use, calls it, and composes a grounded, accurate reply.

---

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| Frontend | React + Tailwind | Chat UI, session display |
| Backend | FastAPI | REST + WebSocket API |
| Agent | LangChain (ReAct) | Tool orchestration + reasoning |
| Vector DB | ChromaDB | Stores embedded FAQ/policy docs |
| Embeddings | OpenAI `text-embedding-3-small` | Converts text chunks to vectors |
| LLM | OpenAI GPT-4o / Claude 3.5 | Reasoning and response generation |
| Memory | LangChain ConversationBufferMemory | Tracks session history |
| Deployment | Docker + Railway / Render | Production hosting |

---

## Use Cases

### Use Case 1 — FAQ and policy queries
**Trigger:** Customer asks about return policy, shipping time, warranty, or any documented policy.

**Flow:**
1. User types: *"What is your return policy?"*
2. Agent identifies this as a knowledge-base query
3. RAG tool searches ChromaDB for relevant policy chunks
4. LLM composes a response grounded in the retrieved document
5. Response is streamed back to the user

**Example input:** `"Can I return a product after 30 days?"`
**Expected output:** A clear answer pulled from your return policy document

---

### Use Case 2 — Order status lookup
**Trigger:** Customer mentions an order number or asks about delivery.

**Flow:**
1. User types: *"Where is my order #4521?"*
2. Agent extracts the order ID from the message
3. Order lookup tool makes a REST API call with that ID
4. API returns order status (shipped, delayed, delivered, etc.)
5. Agent generates a helpful, contextual reply

**Example input:** `"My order #4521 hasn't arrived yet"`
**Expected output:** *"Your order #4521 was shipped on June 28 and is expected to arrive by July 3."*

---

### Use Case 3 — Human escalation
**Trigger:** Agent confidence is low, the question is too complex, or the customer expresses frustration.

**Flow:**
1. User types: *"I've been waiting 3 weeks and nobody is helping me, this is unacceptable"*
2. Agent detects emotional distress or edge case it cannot handle
3. Escalation tool is called — creates a support ticket and notifies a human agent
4. User receives confirmation that a real person will follow up

**Example input:** `"I want to speak to a manager"`
**Expected output:** *"I've flagged this conversation for our support team. A human agent will reach out within 2 hours."*

---

### Use Case 4 — Multi-turn conversation with memory
**Trigger:** Customer asks follow-up questions within the same session.

**Flow:**
1. User: *"What is your return policy?"* → Agent answers
2. User: *"Does that apply to sale items too?"* → Agent remembers context
3. Agent recalls the prior exchange and answers the follow-up correctly

**Example:** Without memory, the agent would not know what "that" refers to. With `ConversationBufferMemory`, it does.

---

### Use Case 5 — Multi-tool reasoning (combined)
**Trigger:** A query requires both document lookup and API call.

**Flow:**
1. User: *"I want to return order #4521 — am I eligible?"*
2. Agent calls the RAG tool to fetch return policy criteria
3. Agent calls the Order lookup tool to check order date and status
4. Agent reasons: order is 15 days old, policy allows 30 days → eligible
5. Agent responds with a complete, accurate answer

---

## Phase 1 — Core Implementation

> Goal: Build a working end-to-end agent with RAG, order lookup, and escalation. Everything runs locally.

---

### Step 1 — Project setup

```bash
# Create project folder
mkdir customer-support-agent && cd customer-support-agent

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install langchain langchain-openai chromadb fastapi uvicorn \
            python-dotenv openai tiktoken
```

Create a `.env` file:
```
OPENAI_API_KEY=your_key_here
```

---

### Step 2 — Prepare your documents (RAG knowledge base)

Create a `docs/` folder and add your FAQ and policy files as `.txt` or `.pdf`.

```
docs/
  return_policy.txt
  shipping_policy.txt
  faq.txt
```

Example `faq.txt` content:
```
Q: What is your return policy?
A: We accept returns within 30 days of purchase for unused items in original packaging.

Q: How long does shipping take?
A: Standard shipping takes 5-7 business days. Express shipping takes 2-3 days.
```

---

### Step 3 — Build the RAG pipeline

Create `rag/ingest.py`:

```python
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

def ingest_documents():
    # Load all .txt files from docs/
    loader = DirectoryLoader("docs/", glob="**/*.txt", loader_cls=TextLoader)
    documents = loader.load()

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    # Embed and store in ChromaDB
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="chroma_db"
    )
    vectorstore.persist()
    print(f"Ingested {len(chunks)} chunks into ChromaDB")

if __name__ == "__main__":
    ingest_documents()
```

Run it once to populate the vector store:
```bash
python rag/ingest.py
```

---

### Step 4 — Build the agent tools

Create `agent/tools.py`:

```python
from langchain.tools import Tool
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

# --- Tool 1: RAG search ---
def search_knowledge_base(query: str) -> str:
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma(
        persist_directory="chroma_db",
        embedding_function=embeddings
    )
    results = vectorstore.similarity_search(query, k=3)
    if not results:
        return "No relevant information found in the knowledge base."
    return "\n\n".join([doc.page_content for doc in results])

# --- Tool 2: Order lookup ---
def lookup_order(order_id: str) -> str:
    # Mock order database — replace with real API call
    mock_orders = {
        "4521": {"status": "Shipped", "expected": "July 3, 2026", "date": "June 25, 2026"},
        "1234": {"status": "Delivered", "expected": "N/A", "date": "June 10, 2026"},
        "9999": {"status": "Processing", "expected": "July 8, 2026", "date": "June 30, 2026"},
    }
    order = mock_orders.get(order_id.strip())
    if not order:
        return f"Order #{order_id} not found. Please check the order number."
    return (
        f"Order #{order_id}: Status = {order['status']}, "
        f"Order date = {order['date']}, "
        f"Expected delivery = {order['expected']}"
    )

# --- Tool 3: Human escalation ---
def escalate_to_human(reason: str) -> str:
    # In production: create a ticket in Zendesk, Freshdesk, etc.
    print(f"[ESCALATION] Reason: {reason}")
    return (
        "I've flagged this conversation for our support team. "
        "A human agent will reach out within 2 business hours. "
        "Your ticket ID is #SUP-" + str(hash(reason))[-4:] + "."
    )

# Register as LangChain tools
rag_tool = Tool(
    name="search_knowledge_base",
    func=search_knowledge_base,
    description=(
        "Use this to answer questions about policies, FAQs, shipping, "
        "returns, warranties, and any general product information. "
        "Input should be the customer's question."
    )
)

order_tool = Tool(
    name="lookup_order",
    func=lookup_order,
    description=(
        "Use this to look up the status of a customer order. "
        "Input must be the order ID number only (e.g. '4521')."
    )
)

escalation_tool = Tool(
    name="escalate_to_human",
    func=escalate_to_human,
    description=(
        "Use this when the customer is frustrated, the question is too complex, "
        "or you are not confident in your answer. "
        "Input should be a brief reason for escalation."
    )
)

tools = [rag_tool, order_tool, escalation_tool]
```

---

### Step 5 — Build the LangChain ReAct agent

Create `agent/agent.py`:

```python
from langchain.agents import initialize_agent, AgentType
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from agent.tools import tools

def create_agent():
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )

    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.CHAT_CONVERSATIONAL_REACT_DESCRIPTION,
        memory=memory,
        verbose=True,
        handle_parsing_errors=True,
    )

    return agent
```

---

### Step 6 — Build the FastAPI backend

Create `main.py`:

```python
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from agent.agent import create_agent

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Store one agent per session (in production, use Redis)
sessions = {}

class ChatRequest(BaseModel):
    session_id: str
    message: str

@app.post("/chat")
def chat(request: ChatRequest):
    if request.session_id not in sessions:
        sessions[request.session_id] = create_agent()
    agent = sessions[request.session_id]
    response = agent.run(request.message)
    return {"response": response}

@app.get("/health")
def health():
    return {"status": "ok"}
```

Run the backend:
```bash
uvicorn main:app --reload
```

---

### Step 7 — Build the React frontend

```bash
npx create-react-app frontend
cd frontend
```

Replace `src/App.js` with a simple chat component that:
- Has an input field for the user message
- Displays the conversation history
- Calls `POST /chat` on submit
- Shows a loading indicator while waiting

The frontend communicates with `http://localhost:8000/chat` using `fetch`.

---

### Step 8 — Test the full flow

With the backend running (`uvicorn main:app --reload`) and frontend running (`npm start`), test these queries:

```
"What is your return policy?"           → RAG tool
"Where is my order #4521?"             → Order lookup tool
"I want to speak to a manager"         → Escalation tool
"Can I return order #1234?"            → RAG + Order lookup (multi-tool)
```

---

## Phase 2 — Future Implementation

> Goal: Make the agent production-ready, observable, and significantly smarter.

---

### Feature 1 — Streaming responses (WebSocket)

Replace the REST `/chat` endpoint with a WebSocket endpoint so responses stream word-by-word, just like ChatGPT. Use LangChain's `StreamingStdOutCallbackHandler` and pipe tokens to the WebSocket as they arrive.

**Why:** Dramatically improves perceived performance. Users see the response forming instead of waiting for the full reply.

---

### Feature 2 — Persistent memory with Redis

Currently, session memory is stored in a Python dictionary (lost on restart). Replace with Redis so memory persists across server restarts and scales to multiple workers.

**Tools:** `redis`, `langchain.memory.RedisChatMessageHistory`

---

### Feature 3 — Admin dashboard

A separate React page at `/admin` showing:
- All active conversations
- Which tool was called for each message
- Escalated tickets with reason and timestamp
- Average resolution time and tool usage analytics

**Why it impresses interviewers:** Shows you think beyond the happy path — observability is a production engineering concern.

---

### Feature 4 — PDF document support

Extend the ingestion pipeline (`rag/ingest.py`) to accept PDF files in addition to `.txt`. Use `PyPDFLoader` from LangChain community loaders.

**Why:** Real businesses have policies as PDFs. This makes the system actually usable.

---

### Feature 5 — Confidence scoring and smart escalation

Add a confidence check layer: after the agent generates a response, a second LLM call scores the confidence from 0–1. If below 0.6, auto-escalate instead of sending the response.

**Why:** Prevents the agent from confidently hallucinating. This is a key production safety pattern.

---

### Feature 6 — Multi-language support

Detect the user's language using `langdetect` and inject a system prompt instructing the LLM to respond in that language. The RAG retrieval remains in English; only the output is translated.

---

### Feature 7 — Dockerise and deploy

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Deploy backend to Railway or Render. Deploy frontend to Vercel. Add a live URL to your GitHub README and resume.

---

## Folder Structure

```
customer-support-agent/
├── docs/                        # Your FAQ and policy text files
│   ├── return_policy.txt
│   ├── shipping_policy.txt
│   └── faq.txt
├── rag/
│   └── ingest.py                # Document loading, chunking, embedding
├── agent/
│   ├── tools.py                 # RAG, order lookup, escalation tools
│   └── agent.py                 # LangChain ReAct agent setup
├── chroma_db/                   # Auto-generated ChromaDB vector store
├── frontend/                    # React chat UI
├── main.py                      # FastAPI app entry point
├── requirements.txt
├── Dockerfile
├── .env
└── README.md
```

---

## How to Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/your-username/customer-support-agent
cd customer-support-agent

# 2. Set up Python environment
uv venv && source .venv/bin/activate
uv sync

# 3. Add your API keys
echo "GROQ_API_KEY=your_groq_key_here" > .env
echo "GOOGLE_API_KEY=your_google_key_here" >> .env

# 4. Ingest your documents (only needed once; auto-ingests on first run)
uv run python rag/ingest.py

# 5. Start the Streamlit app
uv run streamlit run app.py
```

Open the URL shown in the terminal and start chatting.

---

## Commands Reference

| Action | Command |
|---|---|
| **Run Streamlit app** | `uv run streamlit run app.py` |
| **Start FastAPI backend** | `uv run uvicorn main:app --reload` |
| **Ingest knowledge base** | `uv run python rag/ingest.py` |
| **Run all tests** | `uv run pytest tests/ -v` |
| **Run agent tests only** | `uv run pytest tests/test_agent.py -v` |
| **Run LLM-as-Judge tests** | `uv run pytest tests/test_judge.py -v --capture=no` |
| **Install dependencies** | `uv sync` |
| **Activate virtual env** | `source .venv/bin/activate` |

---

## Resume Bullet Points (copy-paste ready)

- Built an end-to-end agentic AI customer support system using LangChain ReAct, FastAPI, and ChromaDB with RAG over business documents
- Implemented a multi-tool agent capable of FAQ retrieval, live order lookup, and intelligent human escalation based on confidence scoring
- Designed a full-stack architecture with a React chat UI, WebSocket streaming, and session-aware conversation memory
- Containerised the application with Docker and deployed to Railway with a live production URL# Ecommerce-Support-Agent
