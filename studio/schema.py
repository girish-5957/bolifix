from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator


class Payload(BaseModel):
    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, allow_inf_nan=False
    )


class Input(Payload):
    text: str = Field(default="", max_length=1000)
    other: str = Field(default="", max_length=1000)
    language: Literal["hi", "en", "bn", "mr", "gu", "pa", "ta", "te", "kn", "ml"] = "en"
    confidence: float | None = Field(default=None, ge=0, le=1)


class Start(Input):
    provider: Literal["text", "rehearsal", "integration", "prisma", "whisper"] = "text"
    process: StrictBool = False
    token: str = Field(default="", max_length=256)


class Turn(Payload):
    op: Literal["reply", "confirm", "speak", "retain", "audio_reply", "stop"]
    value: str = Field(default="", max_length=250)
    verified: StrictBool = False
    permissions: "Permission | None" = None


class Permission(Payload):
    retain: StrictBool
    training: StrictBool = False
    collaborate: StrictBool = False
    participants: list[str] = Field(default_factory=list, max_length=20)
    independent_asr: StrictBool = False
    partner_research: StrictBool = False
    speaker: str = Field(pattern=r"^spk-[A-Za-z0-9_-]{1,24}$")
    variety: str = Field(default="unspecified", pattern=r"^[a-zA-Z0-9_-]{1,20}$")
    days: int = Field(default=7, ge=1, le=90)

    @model_validator(mode="after")
    def scopes(self):
        if not self.retain or (
            not self.training and (self.collaborate or self.independent_asr)
        ):
            raise ValueError("Missing retention or training permission")
        if self.collaborate and (
            len(set(self.participants)) < 2
            or not all(
                a.isascii() and a.isalnum() and len(a) < 25 for a in self.participants
            )
        ):
            raise ValueError("Name each authorized app including the current one")
        if self.participants and not self.collaborate:
            raise ValueError("Separate collaboration permission required")
        return self


class Reference(Payload):
    listened: StrictBool
    reference: str = Field(min_length=1, max_length=1000)


class Review(Payload):
    category: Literal["clean", "quantity", "person", "action", "other", "uncertain"]


class Approval(Payload):
    screened: StrictBool
    rights: StrictBool
    speaker_verified: StrictBool
    collaborate: StrictBool = False
