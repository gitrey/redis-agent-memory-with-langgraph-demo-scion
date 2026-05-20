# Google ADK 2.0 Agent with Vertex AI Agent Engine & Memory Bank

## Overview

This demo showcases how the **Google Agent Development Kit (ADK) 2.0** can power a sophisticated travel agent using Vertex AI Agent Engine and Memory Bank services. The application demonstrates a hybrid memory system:
- **Short-Term Session Memory**: Retains multi-turn conversation flow, itinerary details, and active turn context in a session-scoped memory store.
- **Long-Term Memory Bank**: Persists durable user facts, stable travel preferences, and constraints across sessions using Vertex AI Memory Bank.

The backend dynamically shifts between an offline-first **InMemory** simulation (ideal for local development and testing) and production **Vertex AI Cloud** services (`VertexAiSessionService` and `VertexAiMemoryBankService`) depending on your environment configurations.

---

## Table of Contents

- [Core Architecture](#core-architecture)
- [Setup & Environment Configuration](#setup--environment-configuration)
- [Running Locally](#running-locally)
- [Deploying to Vertex AI Agent Engine](#deploying-to-vertex-ai-agent-engine)
- [Running Unit Tests](#running-unit-tests)
- [Suggested Demo Flow](#suggested-demo-flow)
- [Technical Features](#technical-features)
- [License](#license)

---

## Core Architecture

The ADK 2.0 travel agent follows a clean and structured workflow to deliver personalized, context-aware responses:

```mermaid
graph TD
    User([User Message]) --> Preload[Retrieve Long-Term Memories]
    Preload --> ADKRunner[ADK 2.0 Runner]
    ADKRunner --> RunTurn[Run Agent Turn with Preloaded Memories]
    RunTurn --> SaveSession[Save Current Session Context]
    SaveSession --> Extract[LLM Custom Memory Extraction]
    Extract --> Filter{Deduplicate with Known Memories?}
    Filter -- Yes: New --> SaveLTM[Save New Facts to Memory Bank]
    Filter -- No: Duplicate --> Return[Return Response & Contexts]
    SaveLTM --> Return
```

### Hybrid Memory Separation

| Memory Scope | Backed By | Lifecycle / Scope | Focus / Contents |
| :--- | :--- | :--- | :--- |
| **Short-Term Memory (STM)** | `InMemorySessionService` or `VertexAiSessionService` | Session-scoped (deleted when session is destroyed) | Conversation history, active dates, transient routes, and immediate follow-up details. |
| **Long-Term Memory (LTM)** | `InMemoryMemoryService` or `VertexAiMemoryBankService` | Durable & persistent across different sessions | Explicit user preferences (e.g. dietary constraints, frequent flyer programs, hotel chains). |

---

## Setup & Environment Configuration

### Prerequisites
- Python 3.10 or 3.11
- A Google Cloud Platform (GCP) project with the **Vertex AI API** enabled (for production cloud deployment).
- A valid `GEMINI_API_KEY` for local LLM invocation.

### Configuration
Create a `.env` file in the root directory (using `.env.example` as a template) and configure the following:

```ini
# Core AI Model Config
OPENAI_MODEL=gemini-2.5-flash
GEMINI_API_KEY=AIzaSy...

# Dynamic Service Selection (Set these to target Vertex AI on Google Cloud)
GCP_PROJECT=your-gcp-project-id
GCP_LOCATION=us-central1
AGENT_ENGINE_ID=your-agent-engine-instance-id

# Demo Metadata / Defaults
DEMO_OWNER_ID=testuser
DEMO_NAMESPACE=travel-demo
DEMO_AGENT_ID=travel_agent
```

> [!NOTE]
> If `GCP_PROJECT` or `AGENT_ENGINE_ID` are left unset, the backend will automatically fallback to high-fidelity **InMemory** memory services. This allows you to run, explore, and test the entire application completely offline without any cloud resources.

---

## Running Locally

To run the travel agent backend and the web user interface locally:

1. **Install Dependencies & Virtual Environment**:
   Using `uv` (recommended):
   ```sh
   uv sync
   ```
   Or standard `pip`:
   ```sh
   python -m venv .venv
   source .venv/bin/activate
   pip install -e .
   ```

2. **Start the FastAPI Backend & Frontend UI**:
   Using Docker Compose (packaged with an Nginx reverse proxy):
   ```sh
   docker compose up --build
   ```
   Or run the FastAPI app directly for debugging:
   ```sh
   uvicorn backend.app:app --host 0.0.0.0 --port 8000
   ```

3. **Access the Web Interface**:
   Open [http://localhost:8080](http://localhost:8080) (or `http://localhost:8000/docs` to inspect the raw OpenAPI documentation).

---

## Deploying to Vertex AI Agent Engine

Vertex AI Agent Engine is a fully managed runtime environment designed to run and scale AI agents built using ADK 2.0.

### 1. Authenticate with Google Cloud
Ensure you are logged in using the Google Cloud SDK:
```sh
gcloud auth login
gcloud auth application-default login
gcloud config set project your-gcp-project-id
```

### 2. Register & Deploy your ADK Agent
You can package your ADK `Agent` and deploy it directly using the Google GenAI SDK or the Vertex AI Agent Engine API:

```python
from google.genai import Client
from backend.memory import load_config, ADKAgentMemoryService

config = load_config()
svc = ADKAgentMemoryService(config)

# Initialize the GenAI Client
client = Client()

# Create or Update the Agent Engine instance
deployed_agent = client.agents.create(
    engine_id=config.agent_id,
    display_name="ADK Travel Concierge",
    agent=svc.agent
)

print(f"Successfully deployed Travel Agent with Engine ID: {deployed_agent.name}")
```

### 3. Deploy Backend via Cloud Run
Deploy the FastAPI backend application to Cloud Run to expose the REST APIs to your frontend:
```sh
gcloud run deploy travel-agent-backend \
  --source . \
  --env-vars-file .env \
  --allow-unauthenticated \
  --region us-central1
```

---

## Running Unit Tests

The test suite is designed to validate all logic completely offline with zero active GCP connections. All LLM calls and network operations are mocked using high-fidelity test configurations.

Run the test suite using `pytest`:
```sh
pytest
```

Our tests are modularized for clarity:
- [test_utils.py](file:///workspace/tests/test_utils.py): Tests for pure utility and conversion functions.
- [test_service.py](file:///workspace/tests/test_service.py): Tests the asynchronous ADK memory services, including LLM-based memory extractions and deduplications.
- [test_api.py](file:///workspace/tests/test_api.py): Tests the FastAPI endpoints and ensures exact backwards compatibility with the existing web frontend.

---

## Suggested Demo Flow

1. **Start the application** and navigate to [http://localhost:8080](http://localhost:8080).
2. **Start a conversation**:
   - *User:* "My name is Ricardo and I prefer flying Delta airlines."
   - *Observe*: The assistant greets you, and the **New Extracted LTM** panel highlights that the agent extracted `The user's name is Ricardo.` and `The user prefers Delta Airlines.`.
3. **Continue the travel request**:
   - *User:* "Can you find a good vegetarian hotel in Lisbon for June 15th?"
   - *Observe*: The agent responds with Lisbon suggestions, and the **Short-Term Memory** panel shows your conversation history.
4. **Trigger a Fresh Session**:
   - Click the **+** icon in the session chip. This clears your Short-Term Session memory, simulating a brand-new conversation.
5. **Verify Durable Memory Persistence**:
   - *User:* "Can you recommend a hotel and dinner option based on what you know about me?"
   - *Observe*: The agent immediately recalls that your name is Ricardo, you prefer Delta, and you seek vegetarian options — even though the previous session was deleted!

---

## Technical Features

- **Backwards Compatibility**: The `/api/*` endpoints keep the exact same contracts, enabling smooth operation with the existing web UI out of the box.
- **Agent Name Constraint Safety**: ADK 2.0 requires agent names to be valid Python identifiers. The service dynamically normalizes agent IDs (e.g., transforming `travel-agent` to `travel_agent`).
- **Structured Extraction**: Custom facts are extracted using a Pydantic `MemoryExtraction` schema directly passed to Gemini 2.5 Flash's structured JSON output mode, guaranteeing precise parser validation.
