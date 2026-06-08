from __future__ import annotations

import hashlib
import os
import re
import uuid
import logging
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import Annotated, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Google ADK & GenAI Imports
from google.adk import Agent, Runner, Event
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.vertex_ai_session_service import VertexAiSessionService
from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.memory.vertex_ai_memory_bank_service import VertexAiMemoryBankService
from google.adk.tools.preload_memory_tool import preload_memory_tool

from google.genai import types
from google.genai import Client as GenAIClient


logger = logging.getLogger("uvicorn.error")

DEMO_SOURCE = "langgraph-demo"
SESSION_CONTEXT_LIMIT = 12


class MemoryCandidate(BaseModel):
    text: str = Field(description="A durable memory written as one concise sentence.")
    topics: list[str] = Field(default_factory=list)
    memory_type: Literal["semantic", "episodic"] = "semantic"


class MemoryExtraction(BaseModel):
    memories: list[MemoryCandidate] = Field(default_factory=list)


@dataclass(frozen=True)
class DemoConfig:
    openai_model: str
    agent_memory_server_url: str
    agent_memory_store_id: str
    agent_memory_api_key: str
    owner_id: str
    namespace: str
    agent_id: str


@dataclass(frozen=True)
class TurnResult:
    session_id: str
    user_text: str
    assistant_text: str
    session_context: list[str]
    long_term_memories: list[str]
    extracted_memories: list[str]


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def load_config() -> DemoConfig:
    load_dotenv()
    return DemoConfig(
        openai_model=os.getenv("OPENAI_MODEL", "gemini-2.5-flash"),
        agent_memory_server_url=os.getenv("AGENT_MEMORY_SERVER_URL", "https://memory.example.com"),
        agent_memory_store_id=os.getenv("AGENT_MEMORY_STORE_ID", "store-test"),
        agent_memory_api_key=os.getenv("AGENT_MEMORY_API_KEY", "key-test"),
        owner_id=os.getenv("DEMO_OWNER_ID", "riferrei"),
        namespace=os.getenv("DEMO_NAMESPACE", "travel-demo"),
        agent_id=os.getenv("DEMO_AGENT_ID", "travel_agent"),
    )


def now() -> datetime:
    return datetime.now(timezone.utc)


def message_text(message: object) -> str:
    # Retained for test suite compatibility
    if not message:
        return ""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def memory_id(owner_id: str, namespace: str, text: str) -> str:
    digest = hashlib.sha256(f"{owner_id}:{namespace}:{text}".encode("utf-8")).hexdigest()
    return f"demo-{digest[:32]}"


def normalize_memory_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.lower())).strip()


def new_session_id() -> str:
    return f"session-{uuid.uuid4().hex[:8]}"


def coerce_memories(response: object) -> list[object]:
    if isinstance(response, dict):
        return list(response.get("items", response.get("memories", [])) or [])
    items = getattr(response, "items", None)
    if items is not None:
        return list(items)
    return []


def get_memory_text(memory: object) -> str:
    if isinstance(memory, dict):
        return str(memory.get("text", ""))
    return str(getattr(memory, "text", ""))


def coerce_events(response: object) -> list[object]:
    events = getattr(response, "events", None)
    if events is None and isinstance(response, dict):
        events = response.get("events")
    return list(events or [])


def get_event_role(event: object) -> str:
    role = event.get("role") if isinstance(event, dict) else getattr(event, "role", "")
    return str(getattr(role, "value", role)).lower()


def get_event_text(event: object) -> str:
    content = event.get("content", []) if isinstance(event, dict) else getattr(event, "content", [])
    parts = []
    for item in content or []:
        if isinstance(item, dict):
            parts.append(str(item.get("text", "")))
        else:
            parts.append(str(getattr(item, "text", "")))
    return "\n".join(part for part in parts if part)


def is_not_found_error(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) == 404


def explain_agent_memory_error(operation: str, exc: Exception) -> RuntimeError:
    hint = (
        f"ADK Agent Memory {operation} failed. Check GCP_PROJECT, GCP_LOCATION, "
        "and credentials setting."
    )
    return RuntimeError(f"{hint}\n\nOriginal error: {exc}")


class ADKAgentMemoryService:
    def __init__(self, config: DemoConfig) -> None:
        self.config = config
        
        self.model_name = config.openai_model
        if "gpt" in self.model_name:
            self.model_name = "gemini-2.5-flash"
            
        self.client = GenAIClient()
        self.agent_name = re.sub(r"[^a-zA-Z0-9_]", "_", config.agent_id)
        
        self.agent = Agent(
            name=self.agent_name,
            instruction="""You are a polished travel concierge.

Use short-term memory for continuity within the current session.
Use long-term memory for durable user facts, preferences, and constraints.
Do not mention implementation details.
Keep answers concise, specific, and naturally personalized.
""",
            model=self.model_name,
            tools=[preload_memory_tool]
        )
        
        gcp_project = os.getenv("GCP_PROJECT") or os.getenv("PROJECT_ID")
        gcp_location = os.getenv("GCP_LOCATION") or os.getenv("LOCATION", "us-central1")
        agent_engine_id = os.getenv("AGENT_ENGINE_ID")
        
        if gcp_project or agent_engine_id:
            logger.info("Initializing VertexAi Session & Memory Services")
            self.session_service = VertexAiSessionService(
                project=gcp_project,
                location=gcp_location,
                agent_engine_id=agent_engine_id
            )
            self.memory_service = VertexAiMemoryBankService(
                project=gcp_project,
                location=gcp_location,
                agent_engine_id=agent_engine_id
            )
        else:
            logger.info("Initializing InMemory Session & Memory Services")
            self.session_service = InMemorySessionService()
            self.memory_service = InMemoryMemoryService()
            
        self.runner = Runner(
            agent=self.agent,
            app_name=self.agent_name,
            session_service=self.session_service,
            memory_service=self.memory_service,
            auto_create_session=True
        )

    async def run_turn(self, session_id: str, user_text: str) -> TurnResult:
        user_id = self.config.owner_id
        app_name = self.agent_name
        
        recalled_memories = []
        if self.memory_service:
            try:
                search_resp = await self.memory_service.search_memory(
                    app_name=app_name,
                    user_id=user_id,
                    query=user_text
                )
                for mem in search_resp.memories:
                    text = "".join(part.text for part in mem.content.parts if part.text).strip()
                    if text:
                        recalled_memories.append(text)
            except Exception as e:
                logger.warning("Failed to search memory prior to turn: %s", e)
                
        new_message = types.Content(parts=[types.Part(text=user_text)])
        assistant_text = ""
        try:
            async for event in self.runner.run_async(
                user_id=user_id,
                session_id=session_id,
                new_message=new_message
            ):
                if event.content and event.content.parts:
                    for part in event.content.parts:
                        if part.text:
                            assistant_text += part.text
        except Exception as exc:
            logger.exception("ADK Runner execution failed")
            raise RuntimeError(f"ADK runner execution failed: {exc}") from exc
            
        try:
            session = await self.runner.session_service.get_session(
                app_name=app_name,
                user_id=user_id,
                session_id=session_id
            )
            if session and self.memory_service:
                await self.runner.memory_service.add_session_to_memory(session)
        except Exception as e:
            logger.warning("Failed to save session to memory: %s", e)
            
        extracted_memories = []
        try:
            system_prompt = (
                "Extract only durable user facts, persistent preferences, and stable constraints "
                "that the user explicitly states in the current message and that should help in future "
                "unrelated sessions. Do not extract active task details, current itinerary details, "
                "dates, destinations, booking requests, or other context that only matters for this "
                "conversation unless the user explicitly asks to remember it for later. Do not extract "
                "anything that is only mentioned by the assistant or already present in existing "
                "long-term memories. "
                "If the message is a short reply, a confirmation, a single word, a number, or only "
                "makes sense in the context of the current conversation, return an empty list.\n\n"
                "Examples of messages that should produce NO memories:\n"
                "- '1st' (a date fragment answering a question)\n"
                "- 'yes' (a confirmation)\n"
                "- 'no', 'ok', 'sure', 'sounds good' (short replies)\n"
                "- 'June 15th' (a date answering a question)\n"
                "- 'New York' (a destination answering a question)\n"
                "- 'I am planning a trip to Lisbon next month' (transient travel plan)\n\n"
                "Examples of messages that SHOULD produce memories:\n"
                "- 'My name is Ricardo' → 'The user's name is Ricardo.'\n"
                "- 'I always fly Delta' → 'The user prefers to fly Delta Airlines.'\n"
                "- 'I am vegetarian' → 'The user is vegetarian.'\n"
                "- 'I have two kids, a 3-year-old and a newborn' → 'The user has two kids: a newborn and a 3-year-old.'\n"
                "- 'yes, remember that I prefer window seats for next time' → 'The user prefers window seats.' (extract the confirmed fact, not the confirmation itself)\n"
                "- 'I always stay at Marriott hotels and I need a room in Paris next week' → 'The user prefers Marriott hotels.' (extract the preference, ignore the transient request)\n"
            )
            
            existing_context_str = "\n".join(f"- {mem}" for mem in recalled_memories)
            prompt = f"Current user message:\n{user_text}\n\nExisting long-term memories:\n{existing_context_str}"
            
            resp = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    response_schema=MemoryExtraction,
                    temperature=0.1
                )
            )
            
            extraction = MemoryExtraction.model_validate_json(resp.text)
            
            records = []
            known_memory_texts = {normalize_memory_text(m) for m in recalled_memories}
            accepted_memory_texts = set(known_memory_texts)
            
            for candidate in extraction.memories:
                text = candidate.text.strip()
                if not text:
                    continue
                normalized_text = normalize_memory_text(text)
                if not normalized_text or normalized_text in accepted_memory_texts:
                    continue
                accepted_memory_texts.add(normalized_text)
                extracted_memories.append(text)
                
                records.append(
                    Event(
                        author="system",
                        message=types.Content(parts=[types.Part(text=text)])
                    )
                )
                
            if records and self.memory_service:
                await self.memory_service.add_events_to_memory(
                    app_name=app_name,
                    user_id=user_id,
                    events=records,
                    session_id=session_id
                )
        except Exception as e:
            logger.warning("Failed to extract or save custom memories: %s", e)
            
        session_context = await self.read_session_context(session_id)
        
        return TurnResult(
            session_id=session_id,
            user_text=user_text,
            assistant_text=assistant_text,
            session_context=session_context,
            long_term_memories=recalled_memories,
            extracted_memories=extracted_memories
        )

    async def read_session_context(self, session_id: str) -> list[str]:
        user_id = self.config.owner_id
        app_name = self.agent_name
        
        try:
            session = await self.session_service.get_session(
                app_name=app_name,
                user_id=user_id,
                session_id=session_id
            )
        except Exception as exc:
            if is_not_found_error(exc):
                return []
            raise explain_agent_memory_error("session memory read", exc)
            
        if not session:
            return []
            
        session_context = []
        for event in session.events[-SESSION_CONTEXT_LIMIT:]:
            if event.content and event.content.parts:
                text = "".join(part.text for part in event.content.parts if part.text).strip()
                if text:
                    role = "user" if event.author == "user" else "assistant"
                    session_context.append(f"{role}: {text}")
        return session_context

    async def delete_session_memory(self, session_id: str) -> None:
        user_id = self.config.owner_id
        app_name = self.agent_name
        try:
            await self.session_service.delete_session(
                app_name=app_name,
                user_id=user_id,
                session_id=session_id
            )
        except Exception as exc:
            if is_not_found_error(exc):
                return
            raise explain_agent_memory_error("session memory delete", exc)


# Legacy class name alias for backwards compatibility with tests and app code
RedisAgentMemoryService = ADKAgentMemoryService
