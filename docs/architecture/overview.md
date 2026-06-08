# System Architecture Overview

This document describes the high-level architecture of the Redis Agent Memory with LangGraph Demo.

## Component Diagram

The system consists of a frontend web UI, a FastAPI backend, and external services for LLM (OpenAI) and persistent memory (Redis Agent Memory).

```mermaid
graph TD
    User([User])
    WebUI[Web UI - Nginx/JS]
    Backend[Backend - FastAPI]
    OpenAI[OpenAI API]
    RedisMemory[Redis Agent Memory]

    User <--> WebUI
    WebUI <--> Backend
    Backend <--> OpenAI
    Backend <--> RedisMemory
```

## Data Flow: Agent Turn

When a user sends a message, the backend executes a LangGraph workflow to process the request, manage memory, and generate a response.

```mermaid
sequenceDiagram
    participant U as User
    participant B as Backend
    participant R as Redis Agent Memory
    participant O as OpenAI

    U->>B: POST /api/chat (message)
    Note over B: Start LangGraph Workflow

    rect rgb(240, 240, 240)
    Note right of B: retrieve_session_context
    B->>R: get_session_memory(session_id)
    R-->>B: Session Events (Short-term memory)
    end

    rect rgb(240, 240, 240)
    Note right of B: retrieve_long_term_memories
    B->>R: search_long_term_memory(query)
    R-->>B: Relevant Memories (Long-term memory)
    end

    rect rgb(240, 240, 240)
    Note right of B: call_model
    B->>O: chat.completions.create(system_prompt + memories + message)
    O-->>B: Assistant Response
    end

    rect rgb(240, 240, 240)
    Note right of B: write_memory
    B->>R: add_session_event(user message)
    B->>R: add_session_event(assistant message)
    B->>O: extract durable memories (structured output)
    O-->>B: Candidate Memories
    B->>R: bulk_create_long_term_memories(deduplicated)
    end

    B->>U: ChatResponse (response + memory snapshots)
```

## Memory Model

The system differentiates between two types of memory:

1.  **Short-term Memory (STM)**:
    *   **Scope**: Current session only.
    *   **Persistence**: Stored as session events in Redis Agent Memory.
    *   **Usage**: Provides conversation context and continuity.
    *   **Management**: Can be cleared for a specific session without affecting long-term facts.

2.  **Long-term Memory (LTM)**:
    *   **Scope**: Cross-session for a specific user (owner).
    *   **Persistence**: Stored as long-term memory records in Redis Agent Memory.
    *   **Usage**: Stores durable facts (e.g., "User name is Ricardo"), preferences (e.g., "Prefers Delta Airlines"), and stable constraints.
    *   **Management**: Extracted automatically using LLM structured output and deduplicated against existing memories.

## Technologies

*   **Frontend**: Plain HTML/CSS/JS served via Nginx.
*   **Backend**: Python with FastAPI.
*   **Agent Logic**: LangGraph for orchestration.
*   **Memory Service**: `redis-agent-memory` client connecting to a Redis Agent Memory data-plane.
*   **LLM**: OpenAI GPT models.
