# Audio evidence

## Live refund calls

| Moment | Before | After | What to listen for |
| --- | --- | --- | --- |
| Frustration after three support contacts | [Plain](live/empathy_before.wav) | [Expressive](live/empathy_after.wav) | Both replies open with “I completely understand your frustration.” The tone change is subtle. Listen for the pause before the agent asks for the order number. |
| Reading back ₹1,24,500 | [Plain](live/amount_before.wav) | [Expressive](live/amount_after.wav) | The second reading spaces out the amount. It also omits “rupees”. |

These are separate quickstart calls with a human caller and a Groq, Deepgram and Cartesia agent. The first used `--plain`. In the second, the model chose `<<sympathetic>>`, `[[pause 400]]` and `<<slow: …>>`. The responses differ in wording. Each excerpt keeps the original timing, including the wait for the reply. The same microphone and playback gains were used for all five cuts. Only the edges were faded.

[Interruption during the plain call](live/interruption.wav) captures the caller talking over the agent. Playback cuts off during “bank transfer”. The next model request still included the rest of the answer, ending with “your bank or card issuer”. This is a reproduction of the local history issue.

## Same words, simulated turns

These pairs use scripted chunks and Cartesia streaming synthesis. They isolate delivery by keeping the spoken words identical.

- [Recovery before](recovery_plain.wav) and [after](recovery_tagged.wav) highlight the pause after “Sorry for the delay.”
- [Amount before](detail_plain.wav) and [after](detail_tagged.wav) highlight the slower reading of “twelve dollars and fifty cents.”

All clips are mono, 16-bit, 16 kHz PCM WAVs.
