# Semantic Memory Integration with Multi-Agent Workflows

## 1. Integration Architecture

Phase 6C connects the ChromaDB `MemoryService` (Phase 6B) to the Supervisor multi-agent workflow (Phase 5) through a small, secret-safe helper module (`backend/memory/context.py`), while keeping PostgreSQL as the source of truth for full conversations and messages.

```text
User Request (optional conversation_id)
  │
  ▼
retrieve_memory_context()  ──(explicit conversation_id filter, min_score)──┐
  │                                                                        │
  ▼                                                                        │
Supervisor LangGraph Workflow                                              │
  ├─ research  (receives memory_context in instructions when present) ◀───┘
  ├─ analysis
  ├─ writer    (receives memory_context alongside research findings)
  └─ reviewer
  │
  ▼
save_workflow_memory()     ──(only if completed + approved + non-sensitive)
```

---

## 2. Retrieval Flow & Conversation Isolation

* Memory retrieval is **explicitly scoped** to `conversation_id`.
* If `conversation_id` is omitted or blank, AgentOS skips retrieval and storage so memories from unrelated conversations are **never** exposed.
* ChromaDB cosine distances are normalized to similarity scores in `[0.0, 1.0]`, and only matches with `score >= 0.35` (configurable) are injected into prompts.

---

## 3. Memory-Saving Rules

A workflow output is saved to ChromaDB **only** when all of these hold:
1. `conversation_id` is explicitly provided.
2. Workflow `status == "completed"`.
3. Reviewer explicitly returned `approved=True`.
4. Content length is at least 25 characters.
5. `contains_sensitive_data()` finds no API keys, bearer tokens, passwords, database URLs, or private keys.
6. `MemoryService` confirms the content hash is not already stored for that conversation.

Raw conversation messages, failed outputs, and rejected drafts are never stored.

---

## 4. API Usage (`POST /api/agents/supervisor`)

**Backward-compatible request (no memory):**
```json
{
  "query": "Research AI in healthcare and prepare a report"
}
```

**Memory-enabled request:**
```json
{
  "query": "Research AI in healthcare and prepare a report",
  "conversation_id": "11111111-2222-3333-4444-555555555555"
}
```

Response adds three optional metadata fields:
* `retrieved_memories`: Filtered memories used as context.
* `memory_saved`: `true` if a new curated memory was stored.
* `memory_warning`: Safe non-fatal message if memory retrieval/storage failed.

---

## 5. Graceful Error Handling

Both retrieval and storage failures are caught inside `backend/memory/context.py`. The multi-agent workflow still completes normally (`status="completed"`), and internal exception details or credentials are never exposed in API responses.
