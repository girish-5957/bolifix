"""Exercise the running API using only the bundled synthetic speech."""

import asyncio
import io
import json
import wave
from pathlib import Path

import requests
from websockets.asyncio.client import connect


async def main():
    clips = Path(__file__).resolve().parents[1] / "studio/web"
    async with connect("ws://127.0.0.1:8101/v2/session") as ws:
        for name, message in [
            ("order", {"provider": "rehearsal", "language": "en", "process": True}),
            ("reply", {"op": "audio_reply"}),
        ]:
            await ws.send(json.dumps(message))
            assert json.loads(await ws.recv())["state"] == "ready"
            with wave.open(io.BytesIO((clips / (name + ".wav")).read_bytes())) as f:
                while frame := f.readframes(512):
                    await ws.send(frame)
            await ws.send("end")
            result = json.loads(await ws.recv())
            assert not result["action_allowed"]
            if name == "order":
                assert result["state"] == "clarify" and result["scope"] == "quantity"
            else:
                assert result["state"] == "verify" and result["candidate"] == "15"
        await ws.send(json.dumps({"op": "confirm", "value": "15", "verified": True}))
        final = json.loads(await ws.recv())
        assert final["state"] == "confirmed" and not final["training_authorized"]
        print(
            "Synthetic order → question → spoken reply → speaker confirmation:",
            final["candidate"],
        )


if __name__ == "__main__":
    assert (
        requests.get("http://127.0.0.1:8101/v2/health", timeout=5).json()["status"]
        == "ok"
    )
    asyncio.run(asyncio.wait_for(main(), timeout=30))
