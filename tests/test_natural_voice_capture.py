import asyncio
import base64
import importlib.util
import json
import wave
from pathlib import Path

import pytest
from websockets.protocol import State
from websockets.exceptions import ConnectionClosed

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "capture_natural_voice.py"
spec = importlib.util.spec_from_file_location("capture_natural_voice", SCRIPT)
capture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capture)


class FakeSocket:
    state = State.OPEN

    def __init__(self, error=False, empty=False, premature=False):
        self.frames = asyncio.Queue()
        self.sent = []
        self.error, self.empty, self.premature = error, empty, premature

    async def send(self, payload):
        payload = json.loads(payload)
        self.sent.append(payload)
        if not payload["transcript"]:
            if self.error:
                await self.frames.put(json.dumps({"type": "error", "error": "provider failure"}))
            else:
                if not self.empty:
                    await self.frames.put(json.dumps({"data": base64.b64encode(b"\x01\x00\x02\x00").decode()}))
                await self.frames.put(None if self.premature else json.dumps({"done": True}))

    async def recv(self):
        frame = await self.frames.get()
        if frame is None:
            raise ConnectionClosed(None, None)
        return frame

    async def close(self):
        self.state = State.CLOSED


@pytest.mark.asyncio
async def test_capture_real_push_generate_writes_pcm_wavs_and_native_controls(tmp_path, monkeypatch):
    sockets = []

    async def connect(self):
        socket = FakeSocket()
        sockets.append(socket)
        return socket

    monkeypatch.setattr(capture.CartesiaSynthesizer, "establish_connection", connect)
    paths = await capture.capture_all("voice", tmp_path, "fake-key")
    assert len(paths) == 4
    for path in paths:
        with wave.open(str(path), "rb") as wav:
            assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16000)
            assert wav.readframes(2) == b"\x01\x00\x02\x00"
    sent = ["".join(frame["transcript"] for frame in socket.sent) for socket in sockets]
    assert "<emotion" not in sent[0] and '<emotion value="apologetic"/>' in sent[1]
    assert '<break time="400ms"/>' in sent[1]
    amount = "twelve dollars and fifty cents"
    assert amount in sent[2] and amount in sent[3]
    assert '<speed ratio="0.8"/>' in sent[3]
    from bolna.helpers.expression_tags import remove_tags
    for plain, tagged in ((0, 1), (2, 3)):
        assert " ".join(remove_tags(sent[plain]).split()) == " ".join(remove_tags(sent[tagged]).split())
    assert all(frame["output_format"]["encoding"] == "pcm_s16le" for socket in sockets for frame in socket.sent)
    with pytest.raises(FileExistsError):
        await capture.capture_all("voice", tmp_path, "fake-key")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error,empty,premature,expected",
    [(True, False, False, "error frame|streaming failed"), (False, True, False, "empty or invalid"),
     (False, False, True, "before completion")],
)
async def test_capture_rejects_provider_error_empty_audio_and_truncation(monkeypatch, error, empty, premature, expected):
    async def connect(self):
        return FakeSocket(error=error, empty=empty, premature=premature)

    monkeypatch.setattr(capture.CartesiaSynthesizer, "establish_connection", connect)
    with pytest.raises(Exception, match=expected):
        await capture.capture_one("voice", "fake-key", ["hello"])
