from typing import Annotated, Literal

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    PositiveInt,
    StringConstraints,
    field_validator,
    model_validator,
)

NonEmptyText = Annotated[str, Field(min_length=1)]
Probability = Annotated[FiniteFloat, Field(ge=0, le=1)]
ChannelSamples = Annotated[list[FiniteFloat], Field(min_length=1)]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    samples: Annotated[list[ChannelSamples], Field(
        min_length=1, description="Samples by channels. See GET /v1/model for the expected dimensions."
    )]

    def as_model_input(self, window: int, channels: int) -> np.ndarray:
        if len(self.samples) != window or any(len(row) != channels for row in self.samples):
            raise ValueError(f"Expected samples[{window}][{channels}]")
        with np.errstate(over="ignore"):
            samples = np.asarray(self.samples, dtype=np.float32)
        if not np.isfinite(samples).all():
            raise ValueError("Samples must be finite in float32")
        return samples[None]


class PredictionResponse(BaseModel):
    model_version: NonEmptyText
    class_id: int
    probability: Probability
    probabilities: Annotated[list[Probability], Field(min_length=1)]


class HealthResponse(BaseModel):
    status: Literal["ready"]
    model_version: NonEmptyText


class ModelInfoResponse(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    schema_version: Annotated[int, Field(alias="schema", ge=1, le=1)]
    version: NonEmptyText
    sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    window: PositiveInt
    channels: PositiveInt
    class_ids: Annotated[list[int], Field(min_length=1)]
    decision: Literal["argmax", "rest_limit"] = "argmax"
    rest_margin: FiniteFloat | None = None
    architecture: NonEmptyText | None = None
    variant: NonEmptyText | None = None
    precision: NonEmptyText | None = None
    clip_ratio: FiniteFloat | None = None
    database: NonEmptyText | None = None
    target_subject: PositiveInt | None = None
    sample_rate_hz: PositiveInt | None = None
    filter: NonEmptyText | None = None
    rest_class_id: int | None = None
    channel_indices: list[int] | None = None
    normalization: NonEmptyText | None = None

    @field_validator("class_ids")
    @classmethod
    def validate_class_ids(cls, class_ids: list[int]) -> list[int]:
        if len(set(class_ids)) != len(class_ids):
            raise ValueError("Class IDs must be unique")
        return class_ids

    @model_validator(mode="after")
    def validate_rest_limit(self):
        if self.decision == "rest_limit":
            if self.class_ids[0] != 0 or len(self.class_ids) < 2:
                raise ValueError("rest_limit requires rest class 0 and at least one gesture class")
            if self.rest_margin is None:
                raise ValueError("rest_limit requires a finite rest_margin")
        return self


class ValidationIssue(BaseModel):
    loc: list[str | int]
    msg: str


class ErrorResponse(BaseModel):
    detail: str | list[ValidationIssue]
