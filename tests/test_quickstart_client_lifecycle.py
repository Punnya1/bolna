import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import websockets
import numpy as np


@pytest.fixture
def client(monkeypatch):
    audio = MagicMock()
    monkeypatch.setitem(sys.modules, "pyaudio", SimpleNamespace(paInt16=8, paContinue=0, PyAudio=lambda: audio))
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(OutputStream=MagicMock()))
    path = Path(__file__).resolve().parents[1] / "local_setup" / "quickstart_client.py"
    spec = importlib.util.spec_from_file_location("quickstart_client_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_audio_callback_drains_chunks_without_gaps_or_truncation(client):
    client.audio_queue.put(np.array([1, 2, 3], dtype=np.int16))
    client.audio_queue.put(np.array([4, 5, 6, 7], dtype=np.int16))
    output = np.empty((5, 1), dtype=np.int16)
    client.audio_callback(output, 5, None, None)
    assert output[:, 0].tolist() == [1, 2, 3, 4, 5]
    client.audio_callback(output, 5, None, None)
    assert output[:, 0].tolist() == [6, 7, 0, 0, 0]


@pytest.mark.parametrize("plain", [False, True])
async def test_client_stops_on_normal_server_close(client, monkeypatch, plain):
    output = MagicMock()
    monkeypatch.setattr(client, "start_audio_stream", lambda: output)

    async def idle():
        await asyncio.Event().wait()

    monkeypatch.setattr(client, "microphone", idle)
    paths = []

    async def server(ws):
        paths.append(ws.request.path)
        await ws.send(json.dumps({"type": "mark", "name": "mark-1"}))
        await ws.close()

    async with websockets.serve(server, "127.0.0.1", 0) as listener:
        port = listener.sockets[0].getsockname()[1]
        monkeypatch.setattr(client, "uri", f"ws://127.0.0.1:{port}/chat?api_key=test")
        await asyncio.wait_for(client.main(plain=plain), timeout=2)

    assert paths == ["/chat?api_key=test&plain=1" if plain else "/chat?api_key=test"]
    output.stop.assert_called_once()
    output.close.assert_called_once()
    client.audio.terminate.assert_called_once()
