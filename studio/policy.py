"""Inference-time signals only. Never use a human reference or final intent as input."""

import io
import re
import unicodedata
import wave
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

import numpy as np
from scipy.fft import dct, rfft

from backend.asr_review import normalize_tokens
from backend.dual_asr import CROSS_SCRIPT_WORDS, NEGATION_WORDS, NUMBER_WORDS
from backend.recovery import NUMBER_WORDS as REPLIES

NUMBERS = {
    **{k: str(v) for k, v in REPLIES.items()},
    **NUMBER_WORDS,
    "পাঁচ": "5",
    "পনেরো": "15",
    "পনের": "15",
    "পাঁচটি": "5",
    "পনেরোটি": "15",
    "पंधरा": "15",
    "ஐந்து": "5",
    "பதினைந்து": "15",
    "ఐదు": "5",
    "పదిహేను": "15",
    "ಐದು": "5",
    "ಹದಿನೈದು": "15",
    "પાંચ": "5",
    "પંદર": "15",
    "അഞ്ച്": "5",
    "പതിനഞ്ച്": "15",
    "ਪੰਜ": "5",
    "ਪੰਦਰਾਂ": "15",
    "एक": "1",
    "दो": "2",
    "तीन": "3",
    "चार": "4",
    "सात": "7",
    "नौ": "9",
}
NEG = NEGATION_WORDS | {
    "नको",
    "नाही",
    "না",
    "নয়",
    "வேண்டாம்",
    "వద్దు",
    "ಬೇಡ",
    "નહીં",
    "വേണ്ട",
    "ਨਹੀਂ",
    "dont",
    "don't",
    "never",
    "instead",
    "rather",
    "cancelled",
}
ACTIONS = {
    "pay",
    "send",
    "transfer",
    "book",
    "cancel",
    "delete",
    "approve",
    "stop",
    "refund",
    "deliver",
    "ship",
    "withdraw",
    "change",
    "dispatch",
    "भेजो",
    "रद्द",
    "भेज",
    "करो",
    "भेजना",
    "bhejo",
    "karo",
    "বাতিল",
    "রাখুন",
    "ரத்து",
    "రద్దు",
}
NAME = {
    "name",
    "called",
    "naam",
    "नाम",
    "নাম",
    "பெயர்",
    "పేరు",
    "recipient",
    "beneficiary",
}
IDENTIFIERS = {"id", "identifier", "reference", "आईडी", "आइडी", "account"}
SECRETS = {"otp", "pin", "password", "cvv", "passcode", "ओटीपी", "पिन", "पासवर्ड"}
QUESTIONS = {
    "quantity": ("Please say just the final quantity.", "कृपया केवल अंतिम संख्या बताइए।"),
    "person": (
        "Please repeat or spell the intended name.",
        "कृपया सही नाम दोहराएँ या उसके अक्षर बताइए।",
    ),
    "action": (
        "What should happen and what must not happen?",
        "क्या करना है और क्या नहीं करना है?",
    ),
    "identifier": (
        "Please verify the reference in the secure app.",
        "कृपया ऐप में संदर्भ संख्या जाँचें।",
    ),
    "repeat": (
        "Please repeat the important phrase slowly.",
        "कृपया ज़रूरी बात धीरे से दोहराएँ।",
    ),
}
FEATURES = (
    "has_number",
    "multiple_numbers",
    "negative",
    "name",
    "instruction",
    "identifier",
    "disagreement",
    "number_changed",
    "polarity_changed",
    "mixed_script",
    "length",
    "audio_present",
    "quiet",
    "clipped",
    "duration",
    "zero_crossings",
    *(f"mfcc_{i}_{stat}" for stat in ("mean", "std") for i in range(1, 7)),
    "low_confidence",
    "has_confidence",
)


def words(text):
    return normalize_tokens(
        unicodedata.normalize("NFKC", text).replace("’", "'").replace("n't", "nt")
    )


def number(token):
    if token.isdecimal():
        return "".join(str(unicodedata.decimal(ch)) for ch in token)
    return NUMBERS.get(token)


def canonical(tokens):
    return [number(t) or CROSS_SCRIPT_WORDS.get(t, t) for t in tokens]


def samples(data):
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            frames = wav.getnframes()
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (
                1,
                2,
                16000,
            ) or not 1600 <= frames <= 480000:
                raise ValueError("Use 0.1–30 s mono 16 kHz, 16-bit PCM WAV")
            raw = wav.readframes(frames)
            if len(raw) != frames * 2:
                raise ValueError("Truncated audio")
            return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    except (EOFError, wave.Error) as exc:
        raise ValueError("Invalid WAV") from exc


@lru_cache(maxsize=1)
def mel_filters():
    # 26 triangles spaced in mel units, evaluated on the positive 512-point FFT bins.
    hz = np.linspace(0, 8000, 257)
    edges = 700 * (
        10 ** (np.linspace(0, 2595 * np.log10(1 + 8000 / 700), 28) / 2595) - 1
    )
    return np.array(
        [
            np.maximum(
                0, np.minimum((hz - left) / (mid - left), (right - hz) / (right - mid))
            )
            for left, mid, right in zip(edges, edges[1:], edges[2:])
        ],
        dtype=np.float32,
    )


def cepstral_stats(x):
    # 25 ms windows with a 10 ms hop. Exclude coefficient zero (overall energy).
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160]
    powers = abs(rfft(frames * np.hanning(400).astype(np.float32), n=512, axis=1)) ** 2
    log_mel = np.log(np.maximum(powers @ mel_filters().T, 1e-8))
    mfcc = dct(log_mel, norm="ortho", axis=1)[:, 1:7]
    return np.tanh(np.concatenate((mfcc.mean(0), mfcc.std(0))) / 20).tolist()


def acoustic(data):
    if not data:
        return [0.0] * 17
    x = samples(data)
    return [
        1.0,
        float(np.mean(x * x) < 0.0001),
        float(np.mean(abs(x) > 0.99) > 0.01),
        len(x) / 480000,
        float(np.mean(np.diff(np.signbit(x)))),
        *cepstral_stats(x),
    ]


class Scorer(Protocol):
    def predict(self, features: list[float]) -> float: ...

    threshold: float


@dataclass(frozen=True)
class Signals:
    features: list[float]
    reasons: list[str]
    route: str
    hard: bool
    baseline: bool


def extract(text, other="", audio=b"", confidence=None):
    a, b = words(text), words(other)
    if not a or (other and not b):
        raise ValueError("A readable transcript is required")
    lex = set(a + b)
    am = [number(t) for t in a if number(t)]
    bm = [number(t) for t in b if number(t)]
    neg = bool(lex & NEG)
    change = bool(b and canonical(a) != canonical(b))
    count_change = bool(b and am != bm)
    polarity = bool(b and bool(set(a) & NEG) != bool(set(b) & NEG))
    name = bool(lex & NAME)
    action = bool(lex & ACTIONS)
    identifier = bool(lex & IDENTIFIERS)
    sensitive = bool(
        lex & SECRETS
        or re.search(r"\bo[. ]?t[. ]?p\b", text + " " + other, re.IGNORECASE)
    )
    many = max(len(am), len(bm)) > 1
    has_num = bool(am or bm)
    mixed = bool(re.search("[a-zA-Z]", text) and re.search("[\u0900-\u0dff]", text))
    sound = acoustic(audio)
    low = confidence is not None and confidence < 0.7
    reasons = [
        label
        for flag, label in [
            (sensitive, "sensitive input"),
            (count_change, "quantity mismatch"),
            (polarity, "polarity mismatch"),
            (neg, "negation or correction"),
            (many, "multiple numbers"),
            (name, "name"),
            (identifier, "identifier"),
            (action, "important instruction"),
            (change, "recognizers disagree"),
            (has_num, "number"),
            (low, "low recognizer confidence"),
            (sound[1], "quiet audio"),
            (sound[2], "clipped audio"),
        ]
        if flag
    ]
    hard = (
        sensitive
        or identifier
        or many
        or neg
        or action
        or name
        or count_change
        or polarity
        or change
    )
    baseline = bool(
        hard
        or low
        or sound[1]
        or sound[2]
        or (has_num and not b and confidence is None)
    )
    route = (
        "block"
        if sensitive
        else "identifier"
        if identifier
        else "action"
        if neg and action
        else "person"
        if name
        else "quantity"
        if has_num
        else "action"
        if neg or action
        else "repeat"
    )
    features = [
        has_num,
        many,
        neg,
        name,
        action,
        identifier,
        change,
        count_change,
        polarity,
        mixed,
        min(1, len(a) / 30),
        *sound,
        1 - confidence if confidence is not None else 0.0,
        confidence is not None,
    ]
    return Signals(list(map(float, features)), reasons, route, hard, baseline)


def decide(
    text,
    other="",
    audio=b"",
    confidence=None,
    language="en",
    model: Scorer | None = None,
):
    sig = extract(text, other, audio, confidence)
    score = model.predict(sig.features) if model else None
    ask = sig.hard or (score >= model.threshold if model else sig.baseline)
    status = (
        "hold"
        if sig.route in ("block", "identifier")
        else "clarify"
        if ask
        else "observe"
    )
    return {
        "state": status,
        "route": sig.route if ask else "none",
        "signals": sig.reasons,
        "question": QUESTIONS[sig.route][int(language == "hi")]
        if status == "clarify"
        else None,
        "risk": round(score, 4) if score is not None else None,
        "action_allowed": False,
    }


class Conversation:
    """One connection owns one short conversation. Terminal states cannot be replayed."""

    def __init__(self, decision):
        self.state = decision["state"]
        self.route = decision["route"]
        self.questions = int(self.state == "clarify")
        self.candidate = None

    def reply(self, text):
        if self.state != "clarify":
            raise ValueError("No open question")
        tokens = words(text)
        if set(tokens) & SECRETS or re.search(
            r"\bo[. ]?t[. ]?p\b", text, re.IGNORECASE
        ):
            self.state = "hold"
        elif self.route == "quantity":
            # Only an isolated value. Reject signs, decimals, ambiguous phrases and units.
            self.candidate = number(text.strip().rstrip(".।?!").casefold())
        elif (
            tokens
            and " ".join(tokens)
            not in {
                "yes",
                "no",
                "ok",
                "हाँ",
                "नहीं",
                "not sure",
                "i don t know",
                "i dont know",
            }
            and not set(tokens) & {"maybe", "unsure", "uncertain", "perhaps", "शायद"}
            and (
                self.route != "action"
                or set(tokens)
                & (ACTIONS | {"keep", "retain", "proceed", "leave", "रखो", "करना"})
            )
        ):
            self.candidate = text.strip()
        if self.candidate:
            self.state = "verify"
        elif self.questions >= 2 or self.state == "hold":
            self.state = "hold"
        else:
            self.questions += 1
        return self.view()

    def confirm(self, value, speaker_verified):
        if self.state != "verify" or not speaker_verified or value != self.candidate:
            raise ValueError("Explicit confirmation must match the proposed value")
        self.state = "confirmed"
        return self.view()

    def view(self):
        return {
            "state": self.state,
            "questions": self.questions,
            "candidate": self.candidate,
            "action_allowed": self.state == "confirmed",
            "scope": self.route,
            "training_authorized": False,
        }
