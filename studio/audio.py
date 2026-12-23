"""Bounded, permissioned audio ingress for a browser or voice gateway."""

import asyncio
import io
import os
import wave
from functools import lru_cache

from fastapi import WebSocketDisconnect
from gnani.stt import GnaniSTTStreamClient

from studio.policy import samples


def wav(pcm):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        f.writeframes(pcm)
    data = stream.getvalue()
    samples(data)
    return data


@lru_cache(maxsize=1)
def local_asr():
    from faster_whisper import WhisperModel

    return WhisperModel(
        os.environ["BOLIFIX_WHISPER_DIR"],
        device="cpu",
        compute_type="int8",
        local_files_only=True,
    )


def transcribe(data, language):
    segments, _ = local_asr().transcribe(samples(data), language=language, beam_size=3)
    return " ".join(s.text.strip() for s in segments).strip()


async def ingest(ws, start):
    buf = bytearray()

    async def frames():
        while True:
            event = await ws.receive()
            if event["type"] == "websocket.disconnect":
                raise WebSocketDisconnect()
            if event.get("text") == "end":
                break
            part = event.get("bytes")
            if (
                not part
                or len(part) % 2
                or len(part) > 32768
                or len(part) + len(buf) > 960000
            ):
                raise ValueError("Invalid PCM frame or clip exceeds 30 seconds")
            buf.extend(part)
            yield part

    if not start.process:
        raise ValueError("Audio processing permission required")
    async with asyncio.timeout(60):
        if start.provider == "prisma":
            if not os.getenv("GNANI_API_KEY"):
                raise ValueError("Prisma is not configured")
            async with GnaniSTTStreamClient(
                api_key=os.environ["GNANI_API_KEY"],
                language_code=start.language + "-IN",
                model="prisma-v3.0",
                sample_rate=16000,
            ) as client:

                async def receive():
                    async for event in client.events():
                        if hasattr(event, "text"):
                            await ws.send_json({"state": "partial", "text": event.text})
                        elif hasattr(event, "message"):
                            raise ValueError("Provider stream error")

                task = asyncio.create_task(receive())
                try:
                    async for chunk in frames():
                        await client.send_audio(chunk)
                    await asyncio.sleep(
                        1
                    )  # Final segment grace period used by the SDK.
                    result = await client.close()
                finally:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                text = " ".join(e.text for e in result)
        else:
            async for _ in frames():
                pass
            text = start.text
    data = wav(buf)
    if start.provider == "rehearsal":
        text = await asyncio.to_thread(offline_demo, data)
    if start.provider == "whisper":
        if not os.getenv("BOLIFIX_WHISPER_DIR"):
            raise ValueError("Local Whisper is not configured")
        text = await asyncio.to_thread(transcribe, data, start.language)
    if not text.strip() or len(text) > 1000:
        raise ValueError("Missing or overlong transcript")
    return data, text.strip()


def offline_demo(data):
    """Constrained English recognition for a key-free rehearsal. Never eligible for the vault."""
    from pocketsphinx import Decoder

    decoder = Decoder(lm=None, loglevel="ERROR")
    decoder.add_jsgf_string(
        "orders",
        """#JSGF V1.0;
        grammar orders;
        public <order> = [i need] [not (five | fifteen)] (five | fifteen) [packets | boxes];
    """,
    )
    decoder.activate_search("orders")
    decoder.start_utt()
    decoder.process_raw((samples(data) * 32768).astype("<i2").tobytes(), False, True)
    decoder.end_utt()
    return decoder.hyp().hypstr.strip() if decoder.hyp() else ""
