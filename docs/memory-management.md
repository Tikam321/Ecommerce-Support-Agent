# Memory Management — Token Efficiency & Context Window

## Problem

LangChain's `ConversationBufferMemory` stores every message verbatim. Over time, the prompt grows without bound and eventually exceeds the LLM's context window. This wastes tokens and breaks the agent.

## Strategies (ordered by sophistication)

### 1. ConversationBufferWindowMemory — message-count window

**Currently in use.** Keeps last `k` messages at read time via `buffer`.

```python
memory = ConversationBufferWindowMemory(
    memory_key="chat_history",
    return_messages=True,
    k=10
)
```

| Pros | Cons |
|---|---|
| Drop-in replacement | Fixed count — one 4000-token turn eats same space as a 5-token turn |
| Zero overhead | Old info disappears abruptly when it scrolls out |

### 2. ConversationSummaryMemory — rolling summary

Replaces the raw history with an LLM-generated summary that's updated every turn.

```python
memory = ConversationSummaryMemory(
    memory_key="chat_history",
    return_messages=True,
    llm=llm  # same LLM used to summarize
)
```

| Pros | Cons |
|---|---|
| Very low and stable token usage | Loses exact wording (dates, order IDs, amounts) |
| No context growth over time | Extra LLM call per turn to re-summarize |
| | Summary quality degrades over very long sessions |

### 3. ConversationSummaryBufferMemory — hybrid (recommended)

Keeps recent messages verbatim, auto-summarizes older ones when a token limit is hit.

```python
memory = ConversationSummaryBufferMemory(
    memory_key="chat_history",
    return_messages=True,
    llm=llm,
    max_token_limit=2000  # trigger summarization at 2000 tokens
)
```

| Pros | Cons |
|---|---|
| Token-aware, not message-count-aware | Extra LLM call when summarization triggers |
| Recent detail preserved, old context summarized | Slightly more tokens than pure summary |
| **Best balance for production** | |

**How it works:**
- Messages accumulate in `chat_memory.messages`
- On each `save_context`, it token-counts `chat_memory.messages`
- If count exceeds `max_token_limit`, the **oldest messages** are summarized into a single synthetic message
- Newest messages stay verbatim — the LLM sees: `[summary] [recent_1] [recent_2] ...`

### 4. VectorStoreRetrieverMemory — semantic retrieval

Stores every message in a vector DB. On each call, retrieves the most relevant past exchanges.

```python
memory = VectorStoreRetrieverMemory(
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    memory_key="chat_history",
    return_messages=True,
)
```

| Pros | Cons |
|---|---|
| Keeps **everything** indefinitely | Requires ChromaDB / Pinecone integration |
| Retrieves only relevant context, not the whole history | Irrelevant info lost forever (no summary fallback) |
| Best for very long-running sessions (100+ turns) | Slower — vector search per turn |

### 5. Custom token-window trim

Manually prune `chat_memory.messages` by actual token count instead of message count.

```python
from langchain_classic.memory import ConversationBufferWindowMemory

class TokenWindowMemory(ConversationBufferWindowMemory):
    max_tokens: int = 2000

    @property
    def buffer(self) -> list:
        messages = self.chat_memory.messages
        count = 0
        for i in range(len(messages) - 1, -1, -1):
            count += len(messages[i].content.split())  # rough token estimate
            if count > self.max_tokens:
                return messages[i + 1:]
        return messages
```

| Pros | Cons |
|---|---|
| Precise token control | You maintain it |
| No extra LLM calls | Rough tokenizer (or add `tiktoken`) |

## Recommendation

```mermaid
flowchart LR
    A[Start] --> B{Session length?}
    B -->|Short < 10 turns| C[BufferWindowMemory k=10]
    B -->|Medium 10-50 turns| D[SummaryBufferMemory max=2000]
    B -->|Long 50+ turns| E[VectorStoreRetrieverMemory k=3]
    C --> F[Done]
    D --> F
    E --> F
```

**For MVP:** `ConversationBufferWindowMemory(k=10)` — already in place, no extra LLM calls.

**For production:** `ConversationSummaryBufferMemory(max_token_limit=2000)` — token-aware, lossy compression without losing recent detail.

## Token cost comparison (30-turn conversation, ~50 tokens/turn)

| Strategy | Tokens per prompt | Extra LLM calls | Notes |
|---|---|---|---|
| BufferMemory | ~3000 | 0 | Grows linearly, hits limit |
| BufferWindowMemory k=10 | ~1000 | 0 | Fixed size, old info lost |
| SummaryMemory | ~300 | 30 (summaries) | Stable but loses detail |
| SummaryBufferMemory (2000) | ~2000 | ~5 (summaries) | Trims only when needed |
| VectorStoreRetrieverMemory | ~500 | 0 | Retrieval cost instead |
