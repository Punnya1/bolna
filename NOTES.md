# Natural voice on a refund call

After three calls about a missing refund, a caller deserves a pause before another question. When they reach for a pen, they need the amount read slowly. I asked the model to prioritize those moments and leave most replies alone.

**[Listen to the clips](evidence/audio/README.md).** Scripted pairs keep the words identical. On the live calls, the pause was clearer than the tone change. Reading ₹1,24,500 took 1.85 seconds with `--plain` and about 2.1 seconds with expressive controls, even though the second reply omitted “rupees”.

## What broke and what I changed

- **Streaming.** Adding a space at every split broke `twel` + `ve`. Joining directly fused “twelve fifty”. LLM wrappers now flag dropped spaces. `StreamSynthesizer` holds unfinished tags, sends preceding words immediately and converts controls to voice markup.
- **Setup.** Disabled hangup and voicemail checks still required OpenAI and Azure credentials. I gated both clients, added the missing stream ID setter and used the pinned WebSocket version’s `additional_headers` argument. I switched the local agent to an available Groq model and declared the mic’s 16 kHz PCM format to Deepgram.
- **Echo.** The agent answered itself. Its words appeared on the mic track about 50 ms after playback. I separated playback from the mic and checked the next recording against the transcript.
- **History.** Silent tags skewed interruption estimates. I excluded them from text matching and duration estimates. The split-tag and duration regressions failed on the original code.

## Interrupted turn

The simulation supplies the heard prefix. Voice chunks are shown together.

| Stage | Text |
| --- | --- |
| LLM wrote | `<<apologetic>> Sorry for the delay. [[pause 400]] I found your payment.` |
| Sent to Cartesia | `<emotion value="apologetic"/> Sorry for the delay. <break time="400ms"/> I found your payment.` |
| History kept | Sorry for the delay. |
| Transcript showed | Sorry for the delay. |

**Still open.** [Live playback](evidence/audio/live/interruption.wav) stopped during “bank transfer”, but history kept the unheard ending. I’d have the quickstart client acknowledge playback marks, then compare history against the recording. First-word latency needs a matched benchmark, especially with a split opening tag.

**How I used AI.** I gave Codex the failing commands and traces, pointed to the quickstart and streaming paths and asked for small fixes with regression tests. I used Skydive to review pauses and pace in the scripted clips. I ran the live calls, flagged the subtle difference and worked with Codex to check the logs and cut the recordings at their original speed.

```sh
PYTHON_DOTENV_DISABLED=1 .venv/bin/python -m pytest -q \
  tests/test_natural_voice_*.py tests/test_local_live_call_setup.py \
  tests/test_local_setup_access.py \
  tests/test_quickstart_client_lifecycle.py tests/test_voicemail_azure.py
```
