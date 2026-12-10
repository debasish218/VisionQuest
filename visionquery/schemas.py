from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

from pydantic import Field, model_validator

from .config import ProcessOptions, SettingsModel


class Mode(StrEnum):
    cv = "cv"
    vlm = "vlm"
    hybrid = "hybrid"


class Status(StrEnum):
    detected = "detected"
    not_detected = "not_detected"
    uncertain = "uncertain"
    unsupported = "unsupported_query"
    error = "processing_error"


class Activity(StrEnum):
    handshake = "handshake"
    high_five = "high_five"
    hug = "hug"
    exchange = "object_exchange"
    walking = "walking"
    running = "running"
    sitting = "sitting"
    standing = "standing"
    falling = "falling"
    entering = "entering"
    leaving = "leaving"
    approaching = "approaching"
    carrying = "carrying"


class Region(SettingsModel):
    x1: float = Field(ge=0, le=1)
    y1: float = Field(ge=0, le=1)
    x2: float = Field(ge=0, le=1)
    y2: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def positive_area(self):
        if self.x1 >= self.x2 or self.y1 >= self.y2:
            raise ValueError("region corners must define a positive area")
        return self


class QueryRequest(SettingsModel):
    video_id: str
    query: str = Field(min_length=1, max_length=1000, pattern=r"\S")
    mode: Mode = Mode.cv
    provider: Literal["none", "ollama", "gemini"] = "none"
    processing: ProcessOptions | None = None
    region: Region | None = None
    start_time: float = Field(0, ge=0)
    end_time: float | None = Field(None, gt=0)
    top_k: int = Field(5, ge=1, le=20)

    @model_validator(mode="after")
    def time_range(self):
        if self.end_time is not None and self.end_time <= self.start_time:
            raise ValueError("end_time must exceed start_time")
        return self


QueryType = Literal[
    "object_presence",
    "object_count",
    "unique_tracks",
    "activity_detection",
    "object_interaction",
    "person_interaction",
    "semantic_search",
    "timestamp_localization",
    "attribute_search",
    "region_query",
    "unsupported",
]


class QueryPlan(SettingsModel):
    query_type: QueryType
    activity: Activity | None = None
    required_objects: list[str] = Field(default_factory=list, max_length=5)
    minimum_people: int = Field(0, ge=0, le=10)
    required_features: list[
        Literal[
            "object_detection",
            "person_tracking",
            "pose_keypoints",
            "temporal_motion",
            "visual_embeddings",
        ]
    ] = Field(default_factory=list)
    execution_strategy: Literal["cv", "vlm", "hybrid"] = "cv"
    requires_vlm_verification: bool = False
    return_timestamps: bool = True
    return_visual_evidence: bool = True
    count_events: bool = False


class VisualDetection(SettingsModel):
    box: tuple[float, float, float, float]
    class_id: int
    label: str
    confidence: float
    track_id: int | None = None
    pose: list[tuple[float, float, float]] = Field(default_factory=list)


class VisualObservation(SettingsModel):
    frame_id: int
    timestamp: float
    detections: list[VisualDetection]


class Event(SettingsModel):
    activity: str
    start_time: float
    end_time: float
    track_ids: list[int] = Field(default_factory=list)
    supporting_features: dict = Field(default_factory=dict)
    evidence_timestamps: list[float] = Field(default_factory=list)
    evidence_frames: list[str] = Field(default_factory=list)
    visual_observations: list[VisualObservation] = Field(default_factory=list)
    evidence_clip: str | None = None
    heuristic_score: float | None = None
    explanation: str
    uncertain: bool = False


class Answer(SettingsModel):
    query_id: str
    query: str
    answer: str
    status: Status
    execution_mode: Mode
    events: list[Event] = Field(default_factory=list)
    count: int | None = None
    processing_time_seconds: float
    execution_trace: list[dict] = Field(default_factory=list)
    usage: dict = Field(default_factory=dict)
    plan: QueryPlan | None = None


Box = tuple[float, float, float, float]
Keypoint = tuple[float, float, float]


@dataclass
class Detection:
    box: Box
    class_id: int
    label: str
    confidence: float
    track_id: int | None = None
    pose: list[Keypoint] = field(default_factory=list)


@dataclass
class Observation:
    frame_id: int
    time: float
    detections: list[Detection]
