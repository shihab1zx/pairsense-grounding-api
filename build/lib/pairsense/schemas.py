"""Request / response contracts (Pydantic v2)."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .labels import LABELS

LabelName = Literal["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class PairRequest(StrictModel):
    text1: Annotated[str, Field(min_length=1, max_length=512, description="Premise phrase.")]
    text2: Annotated[str, Field(min_length=1, max_length=512, description="Hypothesis phrase.")]
    text1_lang: Annotated[str | None, Field(default=None, max_length=8)] = None
    text2_lang: Annotated[str | None, Field(default=None, max_length=8)] = None

    @field_validator("text1", "text2")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


class BatchRequest(StrictModel):
    pairs: Annotated[list[PairRequest], Field(min_length=1, max_length=64)]


class Probabilities(StrictModel):
    EQUIVALENCE: float
    FORWARD_ENTAILMENT: float
    BACKWARD_ENTAILMENT: float
    NEGATIVE_OTHER: float


class Prediction(StrictModel):
    label: LabelName
    confidence: float
    probs: Probabilities
    model: str
    model_version: str
    model_tier: Literal["primary", "fallback", "heuristic"]
    cached: bool = False
    degraded: bool = False
    latency_ms: float
    request_id: str


class BatchResponse(StrictModel):
    results: list[Prediction]
    count: int
    request_id: str
    latency_ms: float


class PairSide(StrictModel):
    label: LabelName
    confidence: float
    probs: Probabilities


class PairResponse(StrictModel):
    forward: PairSide
    reverse: PairSide
    consistent: bool
    decoding: Literal["none", "reversible_only", "symmetric_neg"]
    model: str
    model_version: str
    model_tier: Literal["primary", "fallback", "heuristic"]
    cached: bool
    degraded: bool
    latency_ms: float
    request_id: str


class ModelState(StrictModel):
    primary_enabled: bool
    primary_loaded: bool
    primary_model: str | None
    fallback_loaded: bool
    fallback_model: str | None
    breakers: dict[str, dict]
    cache_backend: str


class ModelToggle(StrictModel):
    primary_enabled: bool


class Health(StrictModel):
    status: Literal["ok", "degraded"]
    service_version: str
    model_version: str
    primary_loaded: bool
    primary_enabled: bool
    redis: bool
    labels: list[str]


def probs_dict(vector) -> Probabilities:
    values = [float(x) for x in vector]
    return Probabilities(**{label: values[i] for i, label in enumerate(LABELS)})
