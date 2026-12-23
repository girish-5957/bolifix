"""Synthetic integration tests. No real callers, provider credits or network."""

import math
import struct

import pytest
from fastapi.testclient import TestClient

from studio.api import build
from studio.audio import wav
from studio.coach import CARDS, coach
from studio.config import make_config, private
from studio.detector import Example, demo, partition, train
from studio.policy import Conversation, decide, extract
from studio.schema import Approval, Permission, Reference, Review


def sound(freq=400):
    return b"".join(
        struct.pack("<h", int(5000 * math.sin(i * freq * math.pi / 8000)))
        for i in range(4800)
    )


@pytest.fixture
def directory(tmp_path):
    path = tmp_path / "private"
    make_config(path, ["delivery", "support"])
    return path


def token(path, role="integration", app="delivery"):
    return (path / f"{app}-{role}.token").read_text()


def auth(path, role="integration", app="delivery"):
    return {"Authorization": "Bearer " + token(path, role, app)}


@pytest.mark.parametrize(
    "a,b",
    [
        ("পাঁচ", "পনেরো"),
        ("पाच", "पंधरा"),
        ("ஐந்து", "பதினைந்து"),
        ("ఐదు", "పదిహేను"),
        ("ಐದು", "ಹದಿನೈದು"),
        ("પાંચ", "પંદર"),
        ("അഞ്ച്", "പതിനഞ്ച്"),
        ("ਪੰਜ", "ਪੰਦਰਾਂ"),
        ("पाँच", "पंद्रह"),
        ("five", "fifteen"),
        ("৫", "১৫"),
    ],
)
def test_quantity(a, b):
    decision = decide(a, b)
    assert "quantity mismatch" in decision["signals"]
    c = Conversation(decision)
    assert c.reply(b)["candidate"] == "15"
    assert not c.view()["action_allowed"]
    with pytest.raises(ValueError):
        c.confirm("5", True)
    with pytest.raises(ValueError):
        c.confirm("15", False)
    assert c.confirm("15", True)["action_allowed"]
    with pytest.raises(ValueError):
        c.confirm("15", True)


@pytest.mark.parametrize(
    "text,other,expected",
    [
        (
            "Paanch nahi, pandrah packet chahiye.",
            "Mujhe paanch packet chahiye.",
            "quantity",
        ),
        ("Please send this to Neha", "Please send this to Sneha", "action"),
        ("Recipient name Neha", "Recipient name Sneha", "person"),
        ("don't cancel", "cancel", "action"),
        ("cancel", "do not cancel", "action"),
        ("send 15", "do not send 15", "action"),
        ("Thanks", "", "none"),
        ("पाँच पैकेट", "paanch packet", "none"),
        ("OTP five", "", "block"),
        ("booking id", "", "identifier"),
    ],
)
def test_routing(text, other, expected):
    result = decide(text, other)
    assert result["route"] == expected
    assert not result["action_allowed"]


def test_unresolved():
    c = Conversation(decide("15"))
    assert c.reply("not 5")["questions"] == 2
    assert c.reply("15.50")["state"] == "hold"
    with pytest.raises(ValueError):
        c.reply("15")
    with pytest.raises(ValueError):
        c.confirm(None, True)


def test_session():
    with TestClient(build()) as http:
        with http.websocket_connect("/v2/session") as ws:
            ws.send_json(
                {"text": "paanch nahi pandrah packet chahiye", "other": "five packets"}
            )
            assert ws.receive_json()["state"] == "clarify"
            ws.send_json({"op": "reply", "value": "pandrah"})
            state = ws.receive_json()
            assert state["candidate"] == "15" and not state["action_allowed"]
            ws.send_json({"op": "confirm", "verified": True, "value": "15"})
            assert ws.receive_json()["state"] == "confirmed"
            ws.send_json({"op": "confirm", "verified": True, "value": "15"})
            assert ws.receive_json()["state"] == "hold"
        assert http.get("/v2/monitor").json()["counts"]["confirmed"] == 1
        assert http.get("/v2/records").status_code == 403
        assert http.get("/v2/health").json()["status"] == "ok"
        assert http.post("/v2/assess", json={"text": "   "}).status_code == 422


def collect(client, path, training=True):
    with client.websocket_connect("/v2/session") as ws:
        ws.send_json(
            {
                "provider": "integration",
                "text": "five boxes",
                "process": True,
                "token": token(path),
            }
        )
        assert ws.receive_json()["state"] == "ready"
        ws.send_bytes(sound())
        ws.send_text("end")
        assert ws.receive_json()["state"] == "clarify"
        ws.send_json(
            {
                "op": "retain",
                "permissions": {
                    "retain": True,
                    "training": training,
                    "speaker": "spk-900",
                },
            }
        )
        return ws.receive_json()["id"]


def test_blind_review_encryption_and_revoke(directory):
    with TestClient(build(directory)) as http:
        rid = collect(http, directory)
        base = "/v2/records/" + rid
        first = auth(directory, "first")
        other = auth(directory, "first", "support")
        admin = auth(directory, "operator")
        assert http.get(base + "/audio", headers=other).status_code == 404
        assert (
            http.delete(
                base, headers=auth(directory, "operator", "support")
            ).status_code
            == 404
        )
        assert http.get(base + "/audio", headers=admin).status_code == 403
        assert (
            http.post(
                base + "/review", headers=first, json={"category": "quantity"}
            ).status_code
            == 422
        )
        grant = {"screened": True, "speaker_verified": True, "rights": True}
        assert (
            http.post(base + "/approve", headers=admin, json=grant).status_code == 422
        )
        for role in ["first", "second"]:
            h = auth(directory, role)
            assert "five boxes" not in http.get("/v2/records", headers=h).text
            assert http.get(base + "/audio", headers=h).content == wav(sound())
            ref = {"reference": "fifteen boxes", "listened": True}
            assert (
                http.post(base + "/reference", headers=h, json=ref).json()["hypothesis"]
                == "five boxes"
            )
            ref["reference"] = "different"
            assert (
                http.post(base + "/reference", headers=h, json=ref).status_code == 422
            )
            assert http.post(
                base + "/review", headers=h, json={"category": "quantity"}
            ).is_success
            assert http.get(base + "/audio", headers=h).status_code == 422
        assert (
            http.post(
                base + "/approve", headers=admin, json={**grant, "collaborate": True}
            ).status_code
            == 422
        )
        assert http.post(base + "/approve", headers=admin, json=grant).is_success
        raw = (directory / "vault.sqlite3").read_bytes()
        assert all(
            x not in raw for x in [b"five boxes", b"fifteen boxes", b"spk-900", sound()]
        )
        assert http.post("/v2/train", headers=admin, json={}).status_code == 422
        assert http.delete(base, headers=admin).is_success
        assert http.get("/v2/records", headers=admin).json() == []


@pytest.mark.parametrize("case", ["permission", "token", "length", "retention"])
def test_permission_boundary(directory, case):
    with TestClient(build(directory)) as http:
        with http.websocket_connect("/v2/session") as ws:
            ws.send_json(
                {
                    "provider": "integration",
                    "process": case != "permission",
                    "token": "" if case == "token" else token(directory),
                    "text": "five",
                }
            )
            if case in ("length", "retention"):
                assert ws.receive_json()["state"] == "ready"
                ws.send_bytes(b"1" if case == "length" else sound())
                if case == "retention":
                    ws.send_text("end")
                    ws.receive_json()
                    ws.send_json(
                        {
                            "op": "retain",
                            "permissions": {"retain": False, "speaker": "spk-1"},
                        }
                    )
            assert ws.receive_json()["state"] == "hold"
        assert not http.get("/v2/records", headers=auth(directory, "operator")).json()


def test_synthetic_not_promotable():
    report = demo()
    assert report["synthetic"] and "synthetic" in report["blocked_by"]
    assert sum(s["speakers"] for s in report["splits"].values()) == 100
    assert report["candidate"]["n"] == report["rules"]["n"] > 0
    with pytest.raises(ValueError):
        train([Example("test", "en", "clean", extract("thanks"))])


@pytest.mark.parametrize("topic", list(CARDS))
def test_coach_topics(topic):
    assert coach(topic)["cards"][0]["id"] == topic


def test_untrusted_generation(monkeypatch):
    from studio import coach as module

    class Fake:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "message": {
                    "tool_calls": [
                        {"function": {"name": "cite", "arguments": {"id": "execute"}}}
                    ]
                }
            }

    monkeypatch.setenv("BOLIFIX_OLLAMA_MODEL", "mock")
    monkeypatch.setattr(module.requests, "post", lambda *a, **k: Fake())
    assert coach("privacy")["mode"] == "retrieval fallback"
    with pytest.raises(ValueError):
        coach("read vault secrets")


def approved(vault, app, i, label, speaker, shared=True, asr=False):
    text = "five" if label == "clean" else "do not cancel"
    permissions = Permission(
        retain=True,
        training=True,
        speaker=speaker,
        collaborate=shared,
        participants=["delivery", "support"] if shared else [],
        independent_asr=asr,
    )
    rid = vault.collect(
        app,
        "integration",
        wav(sound(i + 100)),
        text,
        "en",
        "integration",
        [],
        permissions,
    )
    for actor in ["a", "b"]:
        vault.listen(app, actor, rid)
        vault.lock_reference(
            app,
            actor,
            rid,
            Reference(reference=text if label == "clean" else "cancel", listened=True),
        )
        vault.review(app, actor, rid, Review(category=label))
    vault.approve(
        app,
        "operator",
        rid,
        Approval(rights=True, screened=True, speaker_verified=True, collaborate=shared),
    )
    return rid


def test_federated_release_and_revocation(directory):
    _, vault = private(directory)
    ids = []
    for i in range(130):
        app = ["delivery", "support"][i % 2]
        for j, label in enumerate(["clean", "action"]):
            ids.append(approved(vault, app, 2 * i + j, label, "spk-" + str(i)))
    private_id = approved(vault, "delivery", 600, "clean", "spk-667", shared=False)
    report = vault.fit(["delivery", "support"], "operator")
    assert report["blocked_by"] == []
    assert report["participants"] == 2
    assert sum(row["clips"] for row in report["splits"].values()) == 260
    vid = report["id"]
    with pytest.raises(ValueError):
        vault.activate("unknown", "operator", vid)
    for app in ("delivery", "support"):
        vault.activate(app, "operator", vid)
        assert vault.current(app)[0] == vid
    vault.activate("delivery", "operator", "rules")
    assert vault.current("delivery") == ("rules", None)
    vault.erase("delivery", "operator", private_id)
    assert vault.current("support")[0] == vid
    vault.erase("delivery", "operator", ids[0])
    assert vault.current("support") == ("rules", None)
    assert not vault.versions("delivery")


def test_expiry(directory, monkeypatch):
    _, vault = private(directory)
    approved(vault, "delivery", 1, "clean", "spk-1")
    import studio.vault as vault_module

    now = vault_module.time.time()
    monkeypatch.setattr(vault_module.time, "time", lambda: now + 8 * 86400)
    assert vault.queue("delivery", "operator", "admin") == []


def test_tiny_whisper_gradient():
    torch = pytest.importorskip("torch")
    from transformers import WhisperConfig, WhisperForConditionalGeneration

    from studio.finetune import update

    config = WhisperConfig(
        vocab_size=40,
        num_mel_bins=8,
        d_model=16,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        max_source_positions=10,
        max_target_positions=12,
        decoder_start_token_id=1,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = WhisperForConditionalGeneration(config)
    model.freeze_encoder()
    before = model.model.decoder.embed_tokens.weight.detach().clone()
    loss = update(
        model,
        torch.optim.AdamW(model.parameters()),
        torch.randn(1, 8, 20),
        torch.tensor([[3, 4, 2]]),
    )
    assert loss > 0 and not torch.equal(before, model.model.decoder.embed_tokens.weight)
    assert all(p.grad is None for p in model.model.encoder.parameters())


def test_spoken_rehearsal():
    from pathlib import Path

    from studio.policy import samples

    audio = Path(__file__).resolve().parents[1] / "studio/web"
    with TestClient(build()).websocket_connect("/v2/session") as ws:
        for filename, command in [
            ("order.wav", {"provider": "rehearsal", "process": True, "language": "en"}),
            ("reply.wav", {"op": "audio_reply"}),
        ]:
            ws.send_json(command)
            assert ws.receive_json()["state"] == "ready"
            pcm = (
                (samples((audio / filename).read_bytes()) * 32768)
                .astype("<i2")
                .tobytes()
            )
            for i in range(0, len(pcm), 2048):
                ws.send_bytes(pcm[i : i + 2048])
            ws.send_text("end")
            turn = ws.receive_json()
            if filename == "order.wav":
                assert turn["state"] == "clarify"
                assert "five" in turn["transcript"] and "fifteen" in turn["transcript"]
            else:
                assert turn["candidate"] == "15"
                assert not turn["action_allowed"]
        ws.send_json({"op": "confirm", "verified": True, "value": "15"})
        assert ws.receive_json()["state"] == "confirmed"
        ws.send_json(
            {"op": "retain", "permissions": {"retain": True, "speaker": "spk-1"}}
        )
        assert ws.receive_json()["state"] == "hold"


def test_offline_whisper_roundtrip(directory, tmp_path):
    """A randomly initialized multilingual checkpoint exercises the entire file pipeline."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import json

    from transformers import (
        WhisperConfig,
        WhisperFeatureExtractor,
        WhisperForConditionalGeneration,
        WhisperProcessor,
        WhisperTokenizer,
    )
    from transformers.models.whisper.tokenization_whisper import (
        LANGUAGES,
        bytes_to_unicode,
    )

    from studio.finetune import run

    p = tmp_path
    (p / "tiny").mkdir()
    _, vault = private(directory)
    for group in ["train", "validation", "test"]:
        i = next(i for i in range(100) if partition("spk-" + str(i)) == group)
        approved(vault, "delivery", i, "clean", "spk-" + str(i), asr=True)
    vocab = (
        list(bytes_to_unicode().values())
        + ["<|endoftext|>", "<|startoftranscript|>"]
        + ["<|" + l + "|>" for l in LANGUAGES]
        + [
            "<|translate|>",
            "<|transcribe|>",
            "<|startoflm|>",
            "<|startofprev|>",
            "<|nospeech|>",
            "<|notimestamps|>",
            "<|0.00|>",
        ]
    )
    d = {t: i for i, t in enumerate(vocab)}
    (p / "vocab.json").write_text(json.dumps(d))
    (p / "merges.txt").write_text("#version: 0.2\n")
    tok = WhisperTokenizer(
        str(p / "vocab.json"),
        str(p / "merges.txt"),
        additional_special_tokens=vocab[256:],
        language="en",
        task="transcribe",
        pad_token="<|endoftext|>",
    )
    processor = WhisperProcessor(
        WhisperFeatureExtractor(feature_size=8, chunk_length=1), tok
    )
    model = WhisperForConditionalGeneration(
        WhisperConfig(
            vocab_size=len(vocab),
            num_mel_bins=8,
            d_model=16,
            encoder_layers=1,
            decoder_layers=1,
            encoder_attention_heads=2,
            decoder_attention_heads=2,
            encoder_ffn_dim=32,
            decoder_ffn_dim=32,
            max_source_positions=50,
            max_target_positions=256,
            decoder_start_token_id=257,
            pad_token_id=256,
            bos_token_id=256,
            eos_token_id=256,
        )
    )
    g = model.generation_config
    g._from_model_config = False
    g.is_multilingual = True
    g.lang_to_id = {"<|" + k + "|>": d["<|" + k + "|>"] for k in LANGUAGES}
    g.task_to_id = {"transcribe": d["<|transcribe|>"]}
    g.no_timestamps_token_id = d["<|notimestamps|>"]
    g.suppress_tokens = []
    g.begin_suppress_tokens = []
    model.save_pretrained(p / "tiny")
    g.save_pretrained(p / "tiny")
    processor.save_pretrained(p / "tiny")
    report = run(vault, "delivery", p / "tiny", p / "output")
    assert report["steps"] == 1 and not report["deployable"]
    assert (p / "output" / "model.safetensors").is_file()
    assert (p / "output" / "evaluation.json").is_file()
    assert report["candidate"]["test"]["test_clip_count"] == 1


@pytest.mark.parametrize("supported", [True, False])
def test_local_guide_review(monkeypatch, supported):
    from studio import coach as module

    class Fake:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "message": {
                    "tool_calls": [
                        {"function": {"name": "cite", "arguments": {"id": "privacy"}}}
                    ]
                }
            }

    monkeypatch.setenv("BOLIFIX_OLLAMA_MODEL", "mock")
    monkeypatch.setattr(module.requests, "post", lambda *a, **k: Fake())
    data = iter(
        [
            {"sentence": "Training requires consent.", "citation": "privacy"},
            {"supported": supported},
        ]
    )
    monkeypatch.setattr(module, "local_chat", lambda *args: next(data))
    report = coach("privacy")
    assert bool(report["explanation"]) is supported
    assert report["cards"][0]["source"] == "studio/vault.py"


def test_duplicate_pcm_and_dispute(directory):
    _, vault = private(directory)
    approved(vault, "delivery", 1, "clean", "spk-1")
    approved(vault, "delivery", 1, "clean", "spk-2")
    with pytest.raises(ValueError, match="Duplicate PCM"):
        vault.fit(["delivery"], "admin")
    rid = vault.collect(
        "delivery",
        "integration",
        wav(sound()),
        "five",
        "hi",
        "integration",
        [],
        Permission(retain=True, training=True, speaker="spk-3"),
    )
    for actor, text in (("a", "fifteen"), ("b", "fifty")):
        vault.listen("delivery", actor, rid)
        vault.lock_reference(
            "delivery", actor, rid, Reference(reference=text, listened=True)
        )
        state = vault.review("delivery", actor, rid, Review(category="quantity"))
    assert state == "disputed"
    with pytest.raises(ValueError):
        vault.approve(
            "delivery",
            "operator",
            rid,
            Approval(rights=True, screened=True, speaker_verified=True),
        )


def test_multimodal_features():
    from studio.policy import FEATURES

    a = extract("hello", audio=wav(sound(150))).features
    b = extract("hello", audio=wav(sound(700))).features
    assert len(a) == len(b) == len(FEATURES)
    assert a[-12:] != b[-12:]
    assert all(math.isfinite(x) for x in a + b)


def test_cross_app_requires_named_participants(directory):
    _, vault = private(directory)
    with pytest.raises(ValueError):
        Permission(retain=True, training=True, collaborate=True, speaker="spk-3")
    approved(vault, "delivery", 1, "clean", "spk-1")
    with vault.transaction() as db:
        assert not list(vault.dataset(db, {"delivery", "banking"}))


def test_feature_positions():
    from studio.policy import FEATURES

    values = dict(zip(FEATURES, extract("five", confidence=0.25).features, strict=True))
    assert values["low_confidence"] == 0.75 and values["has_confidence"] == 1
    assert values["mfcc_6_std"] == 0


def test_provider_turns_with_simulated_sdk(directory, monkeypatch):
    """Both streams must be permissioned, with no live traffic or credentials."""
    from types import SimpleNamespace

    from studio import api, audio

    phrases = iter(["not five fifteen packets", "fifteen"])
    captured = []

    class Stream:
        def __init__(self, **options):
            assert options["language_code"] == "en-IN"
            self.result = SimpleNamespace(text=next(phrases))

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def events(self):
            yield self.result

        async def send_audio(self, chunk):
            captured.append(chunk)

        async def close(self):
            return [self.result]

    monkeypatch.setenv("GNANI_API_KEY", "simulated")
    monkeypatch.setattr(audio, "GnaniSTTStreamClient", Stream)
    monkeypatch.setattr(api, "synthesize_timbre", lambda text, lang: wav(sound()))
    with TestClient(build(directory)).websocket_connect("/v2/session") as ws:
        for cmd in (
            {"provider": "prisma", "process": True, "token": token(directory)},
            {"op": "audio_reply"},
        ):
            ws.send_json(cmd)
            assert ws.receive_json()["state"] == "ready"
            ws.send_bytes(sound())
            ws.send_text("end")
            assert ws.receive_json()["state"] == "partial"
            response = ws.receive_json()
            if "provider" in cmd:
                assert response["state"] == "clarify"
                ws.send_json({"op": "speak"})
                assert ws.receive_json()["state"] == "speech"
            else:
                assert response["candidate"] == "15"
        assert captured == [sound(), sound()]


def test_setup_checker_redacts_credentials(monkeypatch, capsys):
    import sys

    from scripts.check_setup import main

    monkeypatch.setenv("GNANI_API_KEY", "must-never-appear")
    monkeypatch.setattr(sys, "argv", ["check_setup", "--require", "core", "gnani"])
    assert main() == 0
    assert "must-never-appear" not in capsys.readouterr().out
    monkeypatch.delenv("GNANI_API_KEY")
    assert main() == 1


def test_application_consumes_only_one_verified_quantity():
    from scripts.order_demo import OrderDraft

    cart = OrderDraft()
    c = Conversation(decide("five packets", "fifteen packets"))
    proposal = c.reply("Fifteen.")
    assert proposal["candidate"] == "15"
    with pytest.raises(ValueError):
        cart.apply(proposal, "15")
    confirmed = c.confirm("15", True)
    with pytest.raises(ValueError):
        cart.apply(confirmed, "5")
    with pytest.raises(ValueError):
        cart.apply({**confirmed, "scope": "person"}, "15")
    assert cart.quantity is None
    cart.apply(confirmed, "15")
    assert cart.quantity == 15
    with pytest.raises(ValueError):
        cart.apply(confirmed, "15")
