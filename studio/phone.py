"""Optional, isolated inbound Twilio Voice demo. No access to the research vault.

Use one ASGI worker. Only expose the signed webhook routes through an HTTPS proxy.
The Twilio SDK verifies the original URL and every submitted field before use.
"""

from __future__ import annotations

import os
import re
import secrets
from dataclasses import dataclass
from time import monotonic
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, Response
from twilio.request_validator import RequestValidator
from twilio.twiml.voice_response import VoiceResponse

from studio.policy import Conversation, decide

NUMBER = re.compile(r"\+[1-9][0-9]{7,14}")
TTL = 300
MAX_CALLS = 128


@dataclass(frozen=True)
class Settings:
    base: str
    account: str
    auth_token: str
    destination: str
    caller: str
    language: str = "en-IN"

    def __post_init__(self):
        url = urlsplit(self.base)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username
            or url.password
            or url.path
            or url.query
            or url.fragment
            or not self.auth_token
            or not re.fullmatch("AC[0-9a-fA-F]{32}", self.account)
            or not NUMBER.fullmatch(self.destination)
            or not NUMBER.fullmatch(self.caller)
            or self.language not in {"en-IN", "hi-IN"}
        ):
            raise ValueError(
                "Invalid phone settings. Check the HTTPS origin, account, credentials, numbers and language."
            )

    @classmethod
    def load(cls):
        return cls(
            os.getenv("BOLIFIX_VOICE_ORIGIN", "").rstrip("/"),
            os.getenv("TWILIO_ACCOUNT_SID", ""),
            os.getenv("TWILIO_AUTH_TOKEN", ""),
            os.getenv("TWILIO_NUMBER", ""),
            os.getenv("BOLIFIX_TEST_CALLER", ""),
            os.getenv("BOLIFIX_CALL_LANGUAGE", "en-IN"),
        )


@dataclass
class Call:
    expires: float
    next_id: str = ""
    stage: str = "consent"
    dialogue: Conversation | None = None
    question: str = ""

    def close(self):
        # Keep only a short-lived tombstone to prevent a callback replay.
        self.dialogue = None
        self.question = ""
        self.next_id = ""
        self.stage = "closed"


def create_app(settings: Settings | None = None):
    config = settings or Settings.load()
    signed = RequestValidator(config.auth_token)
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    calls: dict[str, Call] = {}
    hi = config.language == "hi-IN"
    voice = "Polly.Aditi"

    def prompt(call, text, *, speech=False):
        call.next_id = secrets.token_urlsafe(18)
        response = VoiceResponse()
        params = (
            {"speech_timeout": "auto", "language": config.language}
            if speech
            else {"num_digits": 1}
        )
        gather = response.gather(
            input="speech" if speech else "dtmf",
            timeout=8,
            action=f"{config.base}/voice/{call.next_id}",
            method="POST",
            **params,
        )
        gather.say(text, language=config.language, voice=voice)
        response.hangup()
        return response

    def finish(call, text):
        call.close()
        response = VoiceResponse()
        response.say(text, language=config.language, voice=voice)
        response.hangup()
        return response

    def advance(call, fields):
        hold = (
            "कोई कार्रवाई नहीं की गई।"
            if hi
            else "No action was taken. Please verify with a person."
        )
        digits = fields.get("Digits", "")
        if call.stage == "consent":
            if digits != "1":
                return finish(call, hold)
            call.stage = "instruction"
            return prompt(
                call,
                "अपना अनुरोध बोलिए।" if hi else "Please say your sample instruction.",
                speech=True,
            )
        if call.stage == "verify":
            if digits != "1":
                return finish(call, hold)
            call.dialogue.confirm(call.dialogue.candidate, True)
            return finish(
                call,
                "पुष्टि हो गई। यह सिर्फ़ एक डेमो है।"
                if hi
                else "Value confirmed for this demo. No order was placed.",
            )
        text = fields.get("SpeechResult", "").strip()
        if not text or len(text) > 1000:
            return finish(call, hold)
        if call.stage == "instruction":
            # A telephony confidence score must never suppress a quantity check.
            try:
                decision = decide(text, language="hi" if hi else "en")
            except ValueError:
                return finish(call, hold)
            if decision["state"] == "observe":
                return finish(
                    call,
                    "कोई सवाल नहीं है। कोई कार्रवाई नहीं की गई।"
                    if hi
                    else "No clarification triggered. No order was placed.",
                )
            if decision["state"] != "clarify":
                return finish(call, hold)
            call.dialogue = Conversation(decision)
            call.stage = "reply"
            call.question = decision["question"]
            return prompt(call, call.question, speech=True)
        if len(text) > 120:
            return finish(call, hold)

        result = call.dialogue.reply(text)
        if result["state"] == "clarify":
            return prompt(call, call.question, speech=True)
        if result["state"] != "verify":
            return finish(call, hold)
        call.stage = "verify"
        value = result["candidate"]
        question = (
            f"आपने कहा {value}। सही है तो एक दबाएँ, नहीं तो दो।"
            if hi
            else f"I heard {value}. Press one to confirm this value, or two to reject it."
        )
        return prompt(call, question)

    async def handle(request, step):
        if (
            request.url.query
            or request.headers.get("content-type", "").split(";")[0]
            != "application/x-www-form-urlencoded"
        ):
            raise HTTPException(400, "Expected a form POST")
        # Also set a request-size limit on the reverse proxy.
        if len(await request.body()) > 32768:
            raise HTTPException(413, "Form too large")
        fields = await request.form()
        signature = request.headers.get("X-Twilio-Signature", "")
        url = config.base + "/voice" + ("/" + step if step else "")
        if (
            not signature
            or not signature.isascii()
            or len(fields) != len(fields.multi_items())
            or not signed.validate(url, fields, signature)
            or fields.get("AccountSid") != config.account
            or fields.get("To") != config.destination
            or fields.get("From") != config.caller
            or fields.get("Direction") != "inbound"
        ):
            raise HTTPException(403, "Call unavailable")
        sid = fields.get("CallSid", "")
        if not re.fullmatch("CA[0-9a-fA-F]{32}", sid):
            raise HTTPException(400, "Invalid call")
        # No await points while examining or advancing state in this worker.
        now = monotonic()
        for key in [key for key, c in calls.items() if c.expires <= now]:
            del calls[key]
        if not step:
            if sid in calls:
                raise HTTPException(409, "Call already started")
            if len(calls) >= MAX_CALLS:
                raise HTTPException(429, "Call limit")
            call = calls[sid] = Call(now + TTL)
            message = (
                "यह बोलिफ़िक्स डेमो है। ट्विलियो आपकी आवाज़ को टेक्स्ट में बदलेगा। कोई निजी जानकारी न बोलें। सहमत हैं तो एक दबाएँ।"
                if hi
                else "This is a BOLIFIX demo. Twilio will transcribe your speech. Do not share personal information. Press one to agree, or hang up."
            )
            result = prompt(call, message)
        else:
            call = calls.get(sid)
            if not call or call.stage == "closed" or step != call.next_id:
                raise HTTPException(409, "Call expired or out of sequence")
            result = advance(call, fields)
        return Response(
            str(result),
            media_type="application/xml",
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/voice")
    async def incoming(request: Request):
        return await handle(request, "")

    @app.post("/voice/{step}")
    async def callback(step: str, request: Request):
        return await handle(request, step)

    return app
