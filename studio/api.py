"""BOLIFIX Studio. Standalone ASGI app, separate from the legacy research API."""

import asyncio
import base64
import hashlib
import os
from collections import Counter, defaultdict, deque
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from urllib.parse import urlparse

import numpy as np
from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from backend.tts import synthesize_timbre
from studio.audio import ingest
from studio.coach import CARDS, coach
from studio.config import private
from studio.detector import demo
from studio.policy import Conversation, decide
from studio.schema import Approval, Input, Reference, Review, Start, Turn


@lru_cache(maxsize=1)
def demo_report():
    return demo()


def build(path=None):
    users, vault = private(path)
    app = FastAPI(title="BOLIFIX Studio", version="2.0")
    counts = defaultdict(Counter)
    samples = defaultdict(lambda: deque(maxlen=200))
    latency = defaultdict(lambda: deque(maxlen=500))

    def authorize(header, roles):
        token = header.removeprefix("Bearer ")
        user = users.get(hashlib.sha256(token.encode()).hexdigest())
        if not user or user.role not in roles:
            raise HTTPException(403, "Access denied")
        return user

    @app.middleware("http")
    async def headers(request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; media-src 'self' blob:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
        )
        return response

    @app.exception_handler(LookupError)
    async def unavailable(request, exc):
        return JSONResponse({"detail": "Unavailable"}, 404)

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        return JSONResponse({"detail": str(exc)}, 422)

    @app.get("/v2/health")
    def health():
        return {
            "status": "ok",
            "private": bool(vault),
            "whisper": bool(os.getenv("BOLIFIX_WHISPER_DIR")),
            "gnani": bool(os.getenv("GNANI_API_KEY")),
            "topics": list(CARDS),
        }

    @app.get("/v2/example")
    def example():
        return demo_report()

    @app.get("/v2/coach/{topic}")
    def explain(topic: str):
        return coach(topic)

    def assess(user, payload, audio=b""):
        key = user.app if user else "_public"
        start = perf_counter()
        vid, model = vault.current(key) if user else ("rules", None)
        result = decide(
            payload.text,
            payload.other,
            audio,
            payload.confidence,
            payload.language,
            model,
        )
        elapsed = (perf_counter() - start) * 1000
        counts[key][result["state"]] += 1
        latency[key].append(elapsed)
        samples[key].append((vid, int(result["state"] != "observe")))
        return {**result, "version": vid, "ms": round(elapsed, 3)}

    @app.post("/v2/assess")
    def assess_text(payload: Input, authorization: str = Header("")):
        return assess(
            authorize(authorization, {"app"}) if authorization else None, payload
        )

    @app.get("/v2/monitor")
    def monitor(authorization: str = Header("")):
        user = authorize(authorization, {"admin", "app"}) if authorization else None
        key = user.app if user else "_public"
        version = vault.current(key)[0] if user else "rules"
        recent = [flag for vid, flag in list(samples[key]) if vid == version]
        shift = None
        if len(recent) == 200:
            shift = round((sum(recent[100:]) - sum(recent[:100])) / 100, 3)
        return {
            "version": version,
            "intervention_rate_delta": shift,
            "drift_warning": shift is not None and abs(shift) >= 0.15,
            "counts": dict(counts[key]),
            "p95_ms": round(float(np.percentile(list(latency[key]) or [0], 95)), 3),
        }

    @app.get("/v2/records")
    def queue(authorization: str = Header("")):
        u = authorize(authorization, {"review", "admin"})
        return vault.queue(u.app, u.actor, u.role)

    @app.get("/v2/records/{rid}/audio")
    def listen(rid: str, authorization: str = Header("")):
        u = authorize(authorization, {"review"})
        return Response(vault.listen(u.app, u.actor, rid), media_type="audio/wav")

    @app.post("/v2/records/{rid}/reference")
    def reference(rid: str, body: Reference, authorization: str = Header("")):
        u = authorize(authorization, {"review"})
        return {"hypothesis": vault.lock_reference(u.app, u.actor, rid, body)}

    @app.post("/v2/records/{rid}/review")
    def review(rid: str, body: Review, authorization: str = Header("")):
        u = authorize(authorization, {"review"})
        return {"status": vault.review(u.app, u.actor, rid, body)}

    @app.post("/v2/records/{rid}/approve")
    def approve(rid: str, body: Approval, authorization: str = Header("")):
        u = authorize(authorization, {"admin"})
        vault.approve(u.app, u.actor, rid, body)
        return {"status": "approved"}

    @app.delete("/v2/records/{rid}")
    def revoke(rid: str, authorization: str = Header("")):
        u = authorize(authorization, {"admin", "app"})
        vault.erase(u.app, u.actor, rid)
        return {"status": "erased"}

    @app.post("/v2/train")
    def fit(authorization: str = Header("")):
        u = authorize(authorization, {"admin"})
        return vault.fit([u.app], u.actor)

    @app.get("/v2/versions")
    def versions(authorization: str = Header("")):
        return vault.versions(authorize(authorization, {"admin"}).app)

    @app.post("/v2/activate/{vid}")
    def activate(vid: str, authorization: str = Header("")):
        u = authorize(authorization, {"admin"})
        vault.activate(u.app, u.actor, vid)
        return {"version": vid}

    @app.websocket("/v2/session")
    async def chat(ws: WebSocket):
        origin = ws.headers.get("origin")
        if origin and urlparse(origin).netloc != ws.headers.get("host"):
            return await ws.close(code=1008)
        await ws.accept()
        try:
            start = Start.model_validate_json(
                await asyncio.wait_for(ws.receive_text(), 15)
            )
            u = (
                authorize(start.token, {"app"})
                if start.token or start.provider not in {"text", "rehearsal"}
                else None
            )
            audio = b""
            if start.provider != "text":
                if not start.process:
                    raise ValueError("Audio permission required")
                await ws.send_json({"state": "ready"})
                audio, start.text = await ingest(ws, start)
            decision = await asyncio.to_thread(assess, u, start, audio)
            session = Conversation(decision)
            await ws.send_json(
                {
                    **decision,
                    **session.view(),
                    "transcript": start.text if session.route != "block" else "",
                }
            )
            history = []
            retained = False
            spoken = set()
            for _ in range(12):
                turn = Turn.model_validate_json(
                    await asyncio.wait_for(ws.receive_text(), 120)
                )
                if turn.op == "stop":
                    break
                if turn.op == "retain":
                    if (
                        start.provider == "rehearsal"
                        or not u
                        or not audio
                        or not turn.permissions
                        or retained
                        or session.route in {"block", "identifier"}
                    ):
                        raise ValueError("Retention unavailable")
                    rid = await asyncio.to_thread(
                        vault.collect,
                        u.app,
                        u.actor,
                        audio,
                        start.text,
                        start.language,
                        start.provider,
                        history,
                        turn.permissions,
                        start.confidence,
                        start.other,
                    )
                    retained = True
                    await ws.send_json({"state": "retained", "id": rid})
                    continue
                if turn.op == "speak":
                    if (
                        not u
                        or not start.process
                        or session.state != "clarify"
                        or session.questions in spoken
                        or not os.getenv("GNANI_API_KEY")
                    ):
                        raise ValueError("Speech unavailable")
                    spoken.add(session.questions)
                    data = await asyncio.to_thread(
                        synthesize_timbre,
                        decision["question"],
                        "hi-IN" if start.language == "hi" else "en-IN",
                    )
                    await ws.send_json(
                        {"state": "speech", "wav": base64.b64encode(data).decode()}
                    )
                    continue
                if turn.op == "audio_reply":
                    if (
                        start.provider not in {"prisma", "whisper", "rehearsal"}
                        or session.state != "clarify"
                    ):
                        raise ValueError("No audio reply expected")
                    await ws.send_json({"state": "ready"})
                    _, turn.value = await ingest(ws, start)
                    if len(turn.value) > 250:
                        raise ValueError("Reply too long")
                if turn.op == "confirm":
                    result = session.confirm(turn.value, turn.verified)
                    counts[u.app if u else "_public"]["confirmed"] += 1
                else:
                    result = session.reply(turn.value)
                history.append(result)
                await ws.send_json(
                    {
                        **result,
                        "question": decision["question"]
                        if result["state"] == "clarify"
                        else None,
                    }
                )
        except WebSocketDisconnect:
            return
        except (ValidationError, HTTPException, ValueError, TimeoutError):
            await ws.send_json(
                {
                    "state": "hold",
                    "error": "Invalid input, credentials, permissions or session state.",
                    "action_allowed": False,
                }
            )
        except Exception:  # noqa: BLE001 - fail closed without echoing provider credentials
            await ws.send_json(
                {
                    "state": "hold",
                    "error": "Service unavailable. Use manual review.",
                    "action_allowed": False,
                }
            )
        finally:
            try:
                await ws.close()
            except (RuntimeError, WebSocketDisconnect):
                pass

    app.mount("/", StaticFiles(directory=Path(__file__).parent / "web", html=True))
    return app


app = build()
