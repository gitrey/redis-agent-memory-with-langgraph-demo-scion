"""Tests for ADKAgentMemoryService methods.

The LLM and Agent SDK client are always mocked — no real GCP calls are made.
"""
from __future__ import annotations

from unittest.mock import MagicMock, AsyncMock, patch

import pytest
from google.adk.events.event import Event
from google.genai.types import Content, Part

from backend.memory import (
    DemoConfig,
    MemoryCandidate,
    MemoryExtraction,
    ADKAgentMemoryService,
)
from tests.conftest import make_not_found_error


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DEMO_CONFIG = DemoConfig(
    openai_model="gemini-2.5-flash",
    agent_memory_server_url="https://memory.example.com",
    agent_memory_store_id="store-test",
    agent_memory_api_key="key-test",
    owner_id="testuser",
    namespace="test-ns",
    agent_id="test-agent",
)


@pytest.fixture
def service():
    """Service with LLM and Agent Client replaced by mocks — no active connection."""
    with patch("backend.memory.GenAIClient"), patch("backend.memory.Agent"), patch("backend.memory.Runner"):
        svc = ADKAgentMemoryService(DEMO_CONFIG)
    svc.client = MagicMock()
    return svc


# ---------------------------------------------------------------------------
# read_session_context
# ---------------------------------------------------------------------------

class TestReadSessionContext:
    @pytest.mark.asyncio
    async def test_returns_empty_list_on_not_found_error(self, service):
        service.session_service.get_session = AsyncMock(side_effect=make_not_found_error())
        assert await service.read_session_context("session-123") == []

    @pytest.mark.asyncio
    async def test_returns_empty_list_on_404_status_code(self, service):
        exc = RuntimeError("not found")
        exc.status_code = 404  # type: ignore[attr-defined]
        service.session_service.get_session = AsyncMock(side_effect=exc)
        assert await service.read_session_context("session-123") == []

    @pytest.mark.asyncio
    async def test_raises_wrapped_error_on_other_exceptions(self, service):
        service.session_service.get_session = AsyncMock(side_effect=RuntimeError("connection refused"))
        with pytest.raises(RuntimeError, match="ADK Agent Memory"):
            await service.read_session_context("session-123")

    @pytest.mark.asyncio
    async def test_returns_formatted_context_lines(self, service):
        session = MagicMock()
        session.events = [
            Event(author="user", content=Content(parts=[Part(text="Hello")])),
            Event(author="test_agent", content=Content(parts=[Part(text="Hi!")])),
        ]
        service.session_service.get_session = AsyncMock(return_value=session)
        result = await service.read_session_context("session-123")
        assert result == ["user: Hello", "assistant: Hi!"]

    @pytest.mark.asyncio
    async def test_skips_events_with_empty_text(self, service):
        session = MagicMock()
        session.events = [
            Event(author="user", content=Content(parts=[Part(text="")])),
        ]
        service.session_service.get_session = AsyncMock(return_value=session)
        assert await service.read_session_context("session-123") == []


# ---------------------------------------------------------------------------
# delete_session_memory
# ---------------------------------------------------------------------------

class TestDeleteSessionMemory:
    @pytest.mark.asyncio
    async def test_silently_ignores_not_found_error(self, service):
        service.session_service.delete_session = AsyncMock(side_effect=make_not_found_error())
        await service.delete_session_memory("session-123")

    @pytest.mark.asyncio
    async def test_silently_ignores_404_status_code(self, service):
        exc = RuntimeError("not found")
        exc.status_code = 404  # type: ignore[attr-defined]
        service.session_service.delete_session = AsyncMock(side_effect=exc)
        await service.delete_session_memory("session-123")

    @pytest.mark.asyncio
    async def test_raises_wrapped_error_on_other_exceptions(self, service):
        service.session_service.delete_session = AsyncMock(side_effect=RuntimeError("Vertex down"))
        with pytest.raises(RuntimeError, match="ADK Agent Memory"):
            await service.delete_session_memory("session-123")


# ---------------------------------------------------------------------------
# run_turn — deduplication logic
# ---------------------------------------------------------------------------

class TestRunTurnDeduplication:
    """
    Verify that memories already present in retrieved long-term memory are
    NOT re-written, while genuinely new ones ARE written and returned.
    """

    def _setup_memory_service(self, service, existing_ltm_texts: list[str]):
        """Configure the mock memory service."""
        search_resp = MagicMock()
        search_resp.memories = [
            MagicMock(content=Content(parts=[Part(text=t)]))
            for t in existing_ltm_texts
        ]
        service.memory_service.search_memory = AsyncMock(return_value=search_resp)
        service.memory_service.add_events_to_memory = AsyncMock()
        service.memory_service.add_session_to_memory = AsyncMock()
        
        async def mock_run_async(*args, **kwargs):
            yield Event(
                author="test_agent",
                content=Content(parts=[Part(text="Sure!")])
            )
        service.runner.run_async = mock_run_async

    @pytest.mark.asyncio
    async def test_new_memory_is_written(self, service):
        self._setup_memory_service(service, existing_ltm_texts=[])
        
        mock_resp = MagicMock()
        mock_resp.text = '{"memories": [{"text": "User is vegetarian."}]}'
        service.client.models.generate_content = MagicMock(return_value=mock_resp)

        result = await service.run_turn("session-123", "I am vegetarian.")

        service.memory_service.add_events_to_memory.assert_called_once()
        records = service.memory_service.add_events_to_memory.call_args.kwargs["events"]
        assert len(records) == 1
        assert "User is vegetarian." in result.extracted_memories

    @pytest.mark.asyncio
    async def test_duplicate_memory_is_not_rewritten(self, service):
        existing = "User prefers Delta Airlines."
        self._setup_memory_service(service, existing_ltm_texts=[existing])
        
        mock_resp = MagicMock()
        mock_resp.text = '{"memories": [{"text": "User prefers Delta Airlines."}]}'
        service.client.models.generate_content = MagicMock(return_value=mock_resp)

        result = await service.run_turn("session-123", "I prefer Delta Airlines.")

        service.memory_service.add_events_to_memory.assert_not_called()
        assert result.extracted_memories == []

    @pytest.mark.asyncio
    async def test_only_new_memories_written_when_mixed(self, service):
        existing = "User prefers Delta Airlines."
        self._setup_memory_service(service, existing_ltm_texts=[existing])
        
        mock_resp = MagicMock()
        mock_resp.text = '{"memories": [{"text": "User prefers Delta Airlines."}, {"text": "User is vegetarian."}]}'
        service.client.models.generate_content = MagicMock(return_value=mock_resp)

        result = await service.run_turn("session-123", "I prefer Delta and I'm vegetarian.")

        service.memory_service.add_events_to_memory.assert_called_once()
        records = service.memory_service.add_events_to_memory.call_args.kwargs["events"]
        assert len(records) == 1
        written_text = "".join(p.text for p in records[0].content.parts)
        assert "vegetarian" in written_text
        assert result.extracted_memories == ["User is vegetarian."]

    @pytest.mark.asyncio
    async def test_blank_memory_candidates_are_ignored(self, service):
        self._setup_memory_service(service, existing_ltm_texts=[])
        
        mock_resp = MagicMock()
        mock_resp.text = '{"memories": [{"text": "   "}]}'
        service.client.models.generate_content = MagicMock(return_value=mock_resp)

        result = await service.run_turn("session-123", "Hello.")

        service.memory_service.add_events_to_memory.assert_not_called()
        assert result.extracted_memories == []

    @pytest.mark.asyncio
    async def test_bare_confirmation_produces_no_memory(self, service):
        self._setup_memory_service(service, existing_ltm_texts=[])
        
        mock_resp = MagicMock()
        mock_resp.text = '{"memories": []}'
        service.client.models.generate_content = MagicMock(return_value=mock_resp)

        result = await service.run_turn("session-123", "yes")

        service.memory_service.add_events_to_memory.assert_not_called()
        assert result.extracted_memories == []

    @pytest.mark.asyncio
    async def test_date_fragment_produces_no_memory(self, service):
        self._setup_memory_service(service, existing_ltm_texts=[])
        
        mock_resp = MagicMock()
        mock_resp.text = '{"memories": []}'
        service.client.models.generate_content = MagicMock(return_value=mock_resp)

        result = await service.run_turn("session-123", "1st")

        service.memory_service.add_events_to_memory.assert_not_called()
        assert result.extracted_memories == []


# ---------------------------------------------------------------------------
# Agent Configuration & Initialization
# ---------------------------------------------------------------------------

class TestAgentInitialization:
    def test_agent_name_normalization(self):
        config = DemoConfig(
            openai_model="gemini-2.5-flash",
            agent_memory_server_url="https://memory.example.com",
            agent_memory_store_id="store-test",
            agent_memory_api_key="key-test",
            owner_id="testuser",
            namespace="test-ns",
            agent_id="travel-agent-123-demo",
        )
        with patch("backend.memory.GenAIClient"), patch("backend.memory.Runner"):
            service = ADKAgentMemoryService(config)
            
        assert service.agent_name == "travel_agent_123_demo"
        assert service.agent.name == "travel_agent_123_demo"

    def test_agent_model_mapping(self):
        config = DemoConfig(
            openai_model="gpt-4o",
            agent_memory_server_url="https://memory.example.com",
            agent_memory_store_id="store-test",
            agent_memory_api_key="key-test",
            owner_id="testuser",
            namespace="test-ns",
            agent_id="test-agent",
        )
        with patch("backend.memory.GenAIClient"), patch("backend.memory.Runner"):
            service = ADKAgentMemoryService(config)
            
        assert service.model_name == "gemini-2.5-flash"
        assert service.agent.model == "gemini-2.5-flash"

    def test_agent_instructions_and_tools(self):
        with patch("backend.memory.GenAIClient"), patch("backend.memory.Runner"):
            service = ADKAgentMemoryService(DEMO_CONFIG)
            
        assert "polished travel concierge" in service.agent.instruction
        assert any(getattr(t, "name", "") == "preload_memory" for t in service.agent.tools)

    def test_dynamic_service_selection_local(self):
        with patch("backend.memory.GenAIClient"), patch("backend.memory.Runner"), \
             patch.dict("os.environ", {}, clear=True):
            service = ADKAgentMemoryService(DEMO_CONFIG)
            
        from google.adk.sessions.in_memory_session_service import InMemorySessionService
        from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
        assert isinstance(service.session_service, InMemorySessionService)
        assert isinstance(service.memory_service, InMemoryMemoryService)

    def test_dynamic_service_selection_cloud(self):
        with patch("backend.memory.GenAIClient"), patch("backend.memory.Runner"), \
             patch("backend.memory.VertexAiSessionService") as mock_session_svc, \
             patch("backend.memory.VertexAiMemoryBankService") as mock_memory_svc, \
             patch.dict("os.environ", {"GCP_PROJECT": "my-project-123", "AGENT_ENGINE_ID": "engine-456"}):
            service = ADKAgentMemoryService(DEMO_CONFIG)
            
        mock_session_svc.assert_called_once_with(
            project="my-project-123",
            location="us-central1",
            agent_engine_id="engine-456"
        )
        mock_memory_svc.assert_called_once_with(
            project="my-project-123",
            location="us-central1",
            agent_engine_id="engine-456"
        )
        assert service.session_service == mock_session_svc.return_value
        assert service.memory_service == mock_memory_svc.return_value
