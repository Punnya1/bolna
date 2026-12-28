"""Regression coverage for local browser-call setup without OpenAI credentials."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from bolna.agent_types.contextual_conversational_agent import StreamingContextualAgent
from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers.mark_event_meta_data import MarkEventMetaData
from bolna.output_handlers.default import DefaultOutputHandler
from bolna.transcriber.deepgram_transcriber import DeepgramTranscriber
from urllib.parse import parse_qs, urlparse


def test_simple_agent_skips_openai_completion_client_when_hangup_check_is_disabled(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with (
        patch("bolna.agent_types.contextual_conversational_agent.OpenAiLLM") as completion_llm,
        patch("bolna.agent_types.contextual_conversational_agent.AzureLLM"),
    ):
        agent = StreamingContextualAgent(SimpleNamespace(model="groq/llama-3.3-70b-versatile"))

    completion_llm.assert_not_called()
    assert agent.conversation_completion_llm is None


def test_simple_agent_builds_completion_client_when_hangup_check_is_enabled():
    with (
        patch("bolna.agent_types.contextual_conversational_agent.OpenAiLLM") as completion_llm,
        patch("bolna.agent_types.contextual_conversational_agent.AzureLLM"),
    ):
        StreamingContextualAgent(SimpleNamespace(model="groq/llama-3.3-70b-versatile"), completion_check_enabled=True)

    completion_llm.assert_called_once_with(model="groq/llama-3.3-70b-versatile")


@pytest.mark.parametrize("hangup_check_enabled", [False, True])
def test_task_manager_only_enables_completion_client_for_opted_in_hangup_checks(hangup_check_enabled):
    task_manager = TaskManager.__new__(TaskManager)
    task_manager.use_llm_to_determine_hangup = hangup_check_enabled
    llm = SimpleNamespace(model="groq/llama-3.3-70b-versatile")

    with patch("bolna.agent_manager.task_manager.StreamingContextualAgent") as agent:
        TaskManager._TaskManager__get_agent_object(task_manager, llm, "simple_llm_agent")

    agent.assert_called_once_with(llm, completion_check_enabled=hangup_check_enabled, voicemail_enabled=False)


def test_task_manager_enables_voicemail_when_handler_requires_it():
    task_manager = TaskManager.__new__(TaskManager)
    task_manager.voicemail_handler = SimpleNamespace(enabled=True)
    llm = SimpleNamespace(model="groq/llama")
    with patch("bolna.agent_manager.task_manager.StreamingContextualAgent") as agent:
        TaskManager._TaskManager__get_agent_object(task_manager, llm, "simple_llm_agent")
    agent.assert_called_once_with(llm, completion_check_enabled=False, voicemail_enabled=True)


@pytest.mark.asyncio
async def test_default_output_handler_accepts_the_live_call_stream_id():
    handler = DefaultOutputHandler(mark_event_meta_data=MarkEventMetaData())

    await handler.set_stream_sid("local-stream")

    assert handler.stream_sid == "local-stream"


@pytest.mark.parametrize("model", ["nova-2", "flux-general-en"])
def test_local_raw_microphone_audio_is_declared_to_deepgram(model):
    transcriber = DeepgramTranscriber("default", model=model, local_raw_audio=True)
    params = parse_qs(urlparse(transcriber.get_deepgram_ws_url()).query)
    assert params["encoding"] == ["linear16"]
    assert params["sample_rate"] == ["16000"]
