"""Only synthesized signed HTTP callbacks. No phone service or paid API."""

from urllib.parse import urlsplit
from xml.etree import ElementTree

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("twilio")
from twilio.request_validator import RequestValidator

from studio.phone import Settings, create_app


class Caller:
    def __init__(self, lang="en-IN"):
        self.config = Settings(
            "https://example.invalid",
            "AC" + "1" * 32,
            "local-test-only",
            "+12025550101",
            "+12025550102",
            lang,
        )
        self.client = TestClient(create_app(self.config))
        self.url = self.config.base + "/voice"
        self.data = {
            "AccountSid": self.config.account,
            "CallSid": "CA" + "2" * 32,
            "From": self.config.caller,
            "To": self.config.destination,
            "Direction": "inbound",
        }

    def post(self, **extra):
        fields = self.data | extra
        signature = RequestValidator(self.config.auth_token).compute_signature(
            self.url, fields
        )
        return self.client.post(
            urlsplit(self.url).path,
            data=fields,
            headers={"X-Twilio-Signature": signature},
        )

    def step(self, **extra):
        response = self.post(**extra)
        assert response.status_code == 200
        doc = ElementTree.fromstring(response.text)
        assert doc.find("Hangup") is not None
        gather = doc.find("Gather")
        if gather is not None:
            self.url = gather.attrib["action"]
            assert self.url.startswith(self.config.base + "/voice/")
        return doc


def test_call_confirmation_and_replay():
    caller = Caller()
    assert caller.step().find("Gather").attrib["input"] == "dtmf"
    old = caller.url
    assert caller.step(Digits="1").find("Gather").attrib["input"] == "speech"
    current = caller.url
    caller.url = old
    assert caller.post(Digits="1").status_code == 409
    caller.url = current
    assert (
        "quantity"
        in caller.step(SpeechResult="not five, fifteen packets").find("Gather/Say").text
    )
    assert "15" in caller.step(SpeechResult="Fifteen.").find("Gather/Say").text
    assert "confirmed" in caller.step(Digits="1").find("Say").text
    assert caller.post(Digits="1").status_code == 409


def test_two_attempts_and_hindi():
    caller = Caller("hi-IN")
    caller.step()
    caller.step(Digits="1")
    assert "संख्या" in caller.step(SpeechResult="पाँच नहीं पंद्रह").find("Gather/Say").text
    assert caller.step(SpeechResult="पाँच पंद्रह").find("Gather") is not None
    assert caller.step(SpeechResult="पाँच पंद्रह").find("Gather") is None


def test_reject_unapproved_callers_and_invalid_signatures():
    caller = Caller()
    assert caller.client.post("/voice", data=caller.data).status_code == 403
    assert caller.post(From="+12025550103").status_code == 403
    assert caller.post(Direction="outbound-api").status_code == 403
    assert caller.client.get("/v2/records").status_code == 404
    assert caller.client.get("/docs").status_code == 404


def test_refusal_stops_before_speech():
    caller = Caller()
    caller.step()
    assert caller.step(Digits="2").find("Gather") is None


def test_expired_and_cross_call_callback(monkeypatch):
    from studio import phone

    caller = Caller()
    caller.step()
    assert caller.post(CallSid="CA" + "4" * 32, Digits="1").status_code == 409
    monkeypatch.setattr(phone, "monotonic", lambda: float("inf"))
    assert caller.post(Digits="1").status_code == 409


def test_dtmf_rejection():
    caller = Caller()
    caller.step()
    caller.step(Digits="1")
    caller.step(SpeechResult="five packets")
    caller.step(SpeechResult="five")
    assert "No action" in caller.step(Digits="2").find("Say").text
