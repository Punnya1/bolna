"""Opt-in Cartesia capture of scripted LLM output. This is not a live call."""

import argparse
import asyncio
import json
import logging
import os
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Importing bolna.synthesizer loads other providers and shared utilities, some of which call
# load_dotenv at import time. Disable those calls before importing any Bolna modules.
import dotenv

_load_dotenv = dotenv.load_dotenv
dotenv.load_dotenv = lambda *args, **kwargs: False
try:
    from bolna.synthesizer.cartesia_synthesizer import CartesiaSynthesizer
finally:
    dotenv.load_dotenv = _load_dotenv

RATE = 16000
EXAMPLES = {
    "recovery_plain.wav": ["Sorry for the delay. ", "I found your payment."],
    "recovery_tagged.wav": ["<<apolo", "getic>> Sorry for the delay. [[pa", "use 400]] I found your payment."],
    "detail_plain.wav": ["Your refund amount is ", "twelve dollars and fifty cents."],
    "detail_tagged.wav": ["Your refund amount is [[pa", "use 400]] <<slow: twelve dollars ", "and fifty cents>>."],
}


class _Manager:
    conversation_start_init_ts = 0

    def is_sequence_id_in_current_ids(self, sequence_id):
        return True


class _CheckedSocket:
    """Turn Cartesia error frames into a generate() failure, without logging their contents."""

    def __init__(self, socket, synth):
        self.socket, self.synth = socket, synth

    def __getattr__(self, name):
        return getattr(self.socket, name)

    async def recv(self):
        raw = await self.socket.recv()
        frame = json.loads(raw)
        if frame.get("type") == "error" or frame.get("error"):
            self.synth.connection_error = "Cartesia returned an error frame"
            return json.dumps({"done": True})
        return raw


async def capture_one(voice_id, key, chunks, synth_class=CartesiaSynthesizer):
    synth = synth_class(
        voice_id=voice_id, voice=voice_id, model="sonic-3.6", language="en", sampling_rate=RATE,
        synthesizer_key=key, stream=True, use_mulaw=False, expressive_tags=True,
        task_manager_instance=_Manager(),
    )
    try:
        socket = await synth.establish_connection()
        if socket is None:
            raise RuntimeError("Cartesia connection failed")
        synth.websocket = _CheckedSocket(socket, synth)
        synth.websocket_ready.set()

        async def collect():
            audio = bytearray()
            completed = False
            async for packet in synth.generate():
                if packet["meta_info"].get("end_of_synthesizer_stream"):
                    completed = True
                    break
                audio.extend(packet["data"])
            if synth.connection_error:
                raise RuntimeError("Cartesia streaming failed")
            if not completed:
                raise RuntimeError("Cartesia stream closed before completion")
            if not audio or len(audio) % 2:
                raise RuntimeError("Cartesia returned empty or invalid PCM audio")
            return bytes(audio)

        async def run():
            collector = asyncio.create_task(collect())
            try:
                for i, chunk in enumerate(chunks):
                    await synth.push({"data": chunk, "meta_info": {
                        "sequence_id": 1, "turn_id": 1, "end_of_llm_stream": i == len(chunks) - 1,
                    }})
                    if synth.sender_task:
                        await synth.sender_task
                    if synth.connection_error:
                        raise RuntimeError("Cartesia streaming failed")
                return await collector
            finally:
                if not collector.done():
                    collector.cancel()
                await asyncio.gather(collector, return_exceptions=True)

        return await asyncio.wait_for(run(), timeout=60)
    finally:
        await synth.cleanup()


async def capture_all(voice_id, output_dir, key, synth_class=CartesiaSynthesizer):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [output_dir / name for name in EXAMPLES]
    if any(path.exists() for path in paths):
        raise FileExistsError("A capture WAV already exists in the output directory")
    for path, chunks in zip(paths, EXAMPLES.values()):
        pcm = await capture_one(voice_id, key, chunks, synth_class=synth_class)
        # Exclusive creation protects an existing capture even if another process creates it
        # between the initial check and this write.
        with path.open("xb") as output:
            with wave.open(output, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(RATE)
                wav.writeframes(pcm)
    return paths


def main():
    logging.disable(logging.CRITICAL)  # provider exceptions can contain the authenticated WebSocket URL
    parser = argparse.ArgumentParser(description="Capture simulated LLM examples; not a live call.")
    parser.add_argument("--voice-id", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    key = os.environ.get("CARTESIA_API_KEY")
    if not key:
        parser.error("CARTESIA_API_KEY must be set in the environment")
    try:
        paths = asyncio.run(capture_all(args.voice_id, args.output_dir, key))
    except Exception as exc:
        # Never print provider exceptions: they can include the authenticated URL.
        print(f"Capture failed ({type(exc).__name__}); check connection, provider response, and output directory.", file=sys.stderr)
        return 1
    print("Simulated LLM output; not a live call or proof of LLM compliance.")
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
