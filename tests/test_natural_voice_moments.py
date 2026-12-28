"""Narrow natural-voice moments exercised through the streaming TTS path, without a provider connection."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from bolna.agent_manager.task_manager import TaskManager
from bolna.agent_manager.models import ComponentLatencies
from bolna.helpers.conversation_history import ConversationHistory
from bolna.helpers.expression_tags import prompt_guide
from bolna.helpers.mark_event_meta_data import MarkEventMetaData
from bolna.synthesizer.cartesia_synthesizer import CartesiaSynthesizer
from bolna.llms.types import LLMStreamChunk


def _voice():
    manager = MagicMock()
    manager.is_sequence_id_in_current_ids.return_value = True
    synth = CartesiaSynthesizer(
        voice_id="voice",
        voice="voice",
        language="en",
        model="sonic-3.6",
        synthesizer_key="not-used-in-test",
        stream=True,
        task_manager_instance=manager,
        expressive_tags=True,
    )
    synth.sender = AsyncMock()
    return synth


async def _push(synth, pieces, sequence_id=11, prefix_spaces=None):
    for index, piece in enumerate(pieces):
        prefix_space_dropped = bool(prefix_spaces and prefix_spaces[index])
        await synth.push(
            {
                "data": piece,
                "meta_info": {
                    "sequence_id": sequence_id,
                    "turn_id": sequence_id,
                    "end_of_llm_stream": index == len(pieces) - 1,
                    "_llm_prefix_space_dropped": prefix_space_dropped,
                },
            }
        )
        if synth.sender_task:
            await synth.sender_task
    return [call.args[0] for call in synth.sender.await_args_list]


@pytest.mark.asyncio
async def test_recovery_tone_and_pause_survive_a_split_tag_without_delaying_words():
    synth = _voice()

    # The first complete words are sent before the next LLM chunk completes [[pause 400]].
    await synth.push(
        {
            "data": "<<apologetic>> Sorry for the delay. [[pa",
            "meta_info": {"sequence_id": 11, "turn_id": 11, "end_of_llm_stream": False},
        }
    )
    await synth.sender_task
    first_send = synth.sender.await_args.args[0]
    assert "Sorry for the delay." in first_send
    assert '<emotion value="apologetic"/>' in first_send

    sent = [first_send] + await _push(synth, ["use 400]] I found your payment."], sequence_id=11)
    voice_text = "".join(sent)
    assert '<break time="400ms"/>' in voice_text
    assert "[[pause" not in voice_text and "<<apologetic>>" not in voice_text


@pytest.mark.asyncio
async def test_recorded_detail_pace_survives_tags_split_anywhere_and_plain_reply_stays_plain():
    synth = _voice()
    sent = await _push(
        synth,
        ["Your refund amount is [[pause", " 400]] <<slow: 12", "50>> dollars."],
    )
    voice_text = "".join(sent)

    assert "Your refund amount is" in sent[0]  # first words were not held for the unfinished pause tag
    assert '<break time="400ms"/>' in voice_text
    assert '<speed ratio="0.8"/> 1250 <speed ratio="1.0"/>' in voice_text
    assert "[[pause" not in voice_text and "<<slow:" not in voice_text

    ordinary = _voice()
    ordinary_sent = await _push(ordinary, ["Your balance is forty two dollars."], sequence_id=12)
    assert ordinary_sent == ["Your balance is forty two dollars. "]


@pytest.mark.asyncio
async def test_held_span_uses_boundary_metadata_for_word_cuts_but_not_mid_word_cuts():
    # This is the actual LLM-wrapper contract: rsplit(" ", 1) emits the left piece and
    # keeps the right piece, dropping the literal space between "twelve" and "fifty".
    dropped_separator = await _push(
        _voice(),
        ["<<slow: twelve", "fifty>>"],
        prefix_spaces=[False, True],
    )
    assert '<speed ratio="0.8"/> twelve fifty <speed ratio="1.0"/>' in "".join(dropped_separator)

    # A provider may instead split inside one word. Its boundary bit is false, so no false
    # space is invented and the caller hears the intended single word.
    mid_word = await _push(_voice(), ["<<slow: twel", "ve>>"], prefix_spaces=[False, False])
    assert '<speed ratio="0.8"/> twelve <speed ratio="1.0"/>' in "".join(mid_word)


@pytest.mark.asyncio
async def test_task_manager_carries_the_llm_word_boundary_to_the_next_tts_packet():
    async def generate(messages, synthesize, meta_info):
        # The first pair models the actual rsplit(" ", 1) wrapper contract. The second
        # models an arbitrary provider delta that cut a word, so its boundary stays false.
        yield LLMStreamChunk(data="<<slow: twelve", space_after_dropped=True)
        yield LLMStreamChunk(data="fifty>>", space_after_dropped=False)
        yield LLMStreamChunk(data="<<slow: twel", space_after_dropped=False)
        yield LLMStreamChunk(data="ve>>", end_of_stream=True)

    task_manager = TaskManager.__new__(TaskManager)
    task_manager.hangup_triggered = task_manager.conversation_ended = False
    task_manager.stream = True
    task_manager.turn_based_conversation = False
    task_manager.language = "en"
    task_manager.llm_config = {"model": "test"}
    task_manager.llm_latencies = ComponentLatencies()
    task_manager.tools = {
        "input": MagicMock(reset_response_heard_by_user=MagicMock()),
        "llm_agent": MagicMock(generate=generate),
        "transcriber": MagicMock(turn_counter=1),
    }
    task_manager._inject_language_instruction = lambda messages: messages
    task_manager.prompt_transcript_due = lambda speculative=False: False
    task_manager.language_lock_reminder_due = lambda: False
    task_manager._TaskManager__process_stop_words = lambda data, meta_info: data
    task_manager._TaskManager__store_into_history = MagicMock()
    seen = []

    async def capture_handoff(next_step, text, should_bypass_synth, meta_info):
        seen.append((text, meta_info.get("_llm_prefix_space_dropped")))

    task_manager._handle_llm_output = capture_handoff
    meta_info = {"sequence_id": 1, "turn_id": 1, "llm_start_time": 0, "_non_fatal_errors": []}

    await task_manager._TaskManager__do_llm_generation_impl([], meta_info, "synthesizer")

    assert seen == [
        ("<<slow: twelve", False),
        ("fifty>>", True),
        ("<<slow: twel", False),
        ("ve>>", False),
    ]


def test_interruption_keeps_only_heard_words_and_never_exposes_voice_controls():
    synth = _voice()
    task_manager = TaskManager.__new__(TaskManager)
    task_manager.expressive_tags = True
    task_manager.tools = {"synthesizer": synth}
    task_manager.conversation_history = ConversationHistory()

    llm_wrote = "<<apologetic>> Sorry for the delay. [[pause 400]] I found your payment."
    task_manager.conversation_history.append_assistant(llm_wrote, turn_id=11)

    # A telephony mark/ack says the caller heard only the first spoken sentence before barging in.
    task_manager.conversation_history.sync_turn_after_interruption(
        11,
        "Sorry for the delay.",
        task_manager.update_transcript_for_interruption,
    )
    kept = task_manager.conversation_history.messages[-1]["content"]
    transcript = task_manager._TaskManager__output_messages(task_manager.conversation_history.messages)[-1]["content"]

    assert kept == "Sorry for the delay."
    assert transcript == "Sorry for the delay."
    assert "payment" not in kept
    assert "<<" not in kept and "[[" not in kept


@pytest.mark.asyncio
async def test_interruption_estimate_ignores_silent_expression_tags():
    # Streaming voice returned audio marks without text alignment: one 5s chunk has
    # played and one 5s chunk remains. Both replies have exactly the same words.
    async def sync(text, expressive):
        manager = TaskManager.__new__(TaskManager)
        manager.expressive_tags = expressive
        manager.conversation_history = ConversationHistory()
        manager.conversation_history.append_assistant(text, turn_id=8, response_uid="reply-8")
        manager._turn_msg_map = {8: manager.conversation_history.messages[-1]}
        manager._pending_assistant_history = {}
        manager._last_spoken_assistant = None
        input_handler = MagicMock(last_heard_turn_id=None, last_heard_response_uid=None, response_heard_by_user="")
        input_handler.response_heard_by_response = {}
        input_handler.response_heard_by_turn = {}
        manager.tools = {"input": input_handler, "synthesizer": _voice()}
        manager._set_interruption_hint = MagicMock()
        marks = manager.mark_event_meta_data = MarkEventMetaData()
        for mark_id in ("played", "pending"):
            marks.update_data(mark_id, {"type": "", "sequence_id": 8, "turn_id": 8,
                                        "response_uid": "reply-8", "duration": 5.0})
        marks.fetch_data("played")
        await manager.sync_history(marks.mark_event_meta_data.items(), interruption_processed_at=1000.0)
        history = manager.conversation_history.messages[-1]["content"]
        transcript = manager._TaskManager__output_messages(manager.conversation_history.messages)[-1]["content"]
        return history, transcript

    plain = await sync("Sorry. I can help now.", False)
    tagged = await sync("<<apologetic>> Sorry. [[pause 400]] I can help now.", True)
    assert plain == ("Sorry. I", "Sorry. I")
    assert tagged == plain


def test_prompt_targets_only_the_two_chosen_moments():
    guide = prompt_guide(_voice().expression_capabilities())
    assert "Prioritize two moments" in guide
    assert "recovery after a delay/mistake" in guide
    assert "detail the caller must write down" in guide
    assert "Most replies need none" in guide
