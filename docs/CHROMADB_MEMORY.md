# ChromaDB & Long-Term Semantic Memory in AgentOS

## 1. What Are Embeddings?

An **embedding** is a list of numbers (a vector) that represents the meaning of a piece of text. Texts with similar meanings produce vectors that sit close together in vector space, allowing AgentOS to find relevant memories by **semantic similarity** rather than exact keyword matching.

---

## 2. How ChromaDB Works in AgentOS

AgentOS separates storage cleanly:
* **PostgreSQL** (`backend/database/`, `backend/services/conversation_service.py`) is the system of record for full conversations, chronological messages, and agent tasks.
* **ChromaDB** (`backend/memory/memory_service.py`) stores distilled long-term memories using `chromadb.PersistentClient` in `CHROMA_PERSIST_DIRECTORY` (`./data/chroma_db`), along with lightweight metadata (`conversation_id`, `source_type`, `created_at`, `content_hash`).

Duplicate memories with the same normalized content (and `conversation_id`, if provided) are automatically detected so duplicate vectors are not stored.

---

## 3. Local vs. Paid API Embeddings

* **Local Embeddings (Default — Free):**
  `LocalSentenceTransformerProvider` uses `sentence-transformers` with `all-MiniLM-L6-v2`. It runs locally on your machine with **zero paid API calls** and is **lazy-loaded** only when an embedding is actually requested (so app startup stays fast).
* **Paid API Embeddings (Optional Future Provider):**
  Cloud embedding APIs (like OpenAI `text-embedding-3-small`) run remotely and incur per-token costs. Because `backend/memory/embeddings.py` uses a modular `EmbeddingProvider` protocol, you can swap providers later without changing `MemoryService` or API routes.

---

## 4. Configuration

In `.env` (copied from `.env.example`):

```env
CHROMA_PERSIST_DIRECTORY=./data/chroma_db
```

Optional overrides:
* `CHROMA_COLLECTION_NAME=agentos_memories`
* `LOCAL_EMBEDDING_MODEL=all-MiniLM-L6-v2`

---

## 5. API Examples

Start the backend:
```powershell
.\.venv\Scripts\Activate.ps1
uvicorn backend.main:app --reload
```

* **Store a memory (`POST /api/memory`):**
  ```json
  {
    "content": "User prefers concise bullet-point research summaries.",
    "conversation_id": "11111111-2222-3333-4444-555555555555",
    "source_type": "conversation"
  }
  ```
* **Search memories (`POST /api/memory/search`):**
  ```json
  {
    "query": "How should research summaries be formatted?",
    "top_k": 5
  }
  ```
* **Get a memory (`GET /api/memory/{memory_id}`)**
* **Delete a memory (`DELETE /api/memory/{memory_id}`)**

---

## 6. Offline Testing

Automated tests in `tests/test_memory.py` use `chromadb.EphemeralClient()` and `DeterministicFakeEmbeddingProvider`, so they never download HuggingFace models, touch `./data/chroma_db`, or make paid API calls:

```powershell
.\.venv\Scripts\Activate.ps1
python -m unittest discover -s tests -v
```
