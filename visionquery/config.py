from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class SettingsModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Tracking(SettingsModel):
    track_high_thresh: float = Field(0.25, ge=0, le=1)
    track_low_thresh: float = Field(0.1, ge=0, le=1)
    new_track_thresh: float = Field(0.25, ge=0, le=1)
    track_buffer: int = Field(30, ge=1, le=300, description="Buffer in frames at the 30 FPS reference rate")
    match_thresh: float = Field(0.8, ge=0, le=1)
    fuse_score: bool = True

    @model_validator(mode="after")
    def check_thresholds(self):
        if self.track_low_thresh >= self.track_high_thresh:
            raise ValueError("track_low_thresh must be below track_high_thresh")
        return self


class ProcessOptions(SettingsModel):
    profile: Literal["tracks", "pose", "semantic"] = "tracks"
    tracking_fps: float = Field(8, ge=2, le=30)
    semantic_fps: float = Field(1, ge=0.05, le=5)
    resolution: int = Field(640, ge=160, le=1280, multiple_of=32)
    confidence: float = Field(0.1, gt=0, lt=1)
    iou: float = Field(0.7, gt=0, lt=1)
    class_ids: list[int] | None = Field(None, max_length=80)
    batch_size: int = Field(4, ge=1, le=16)
    backend: Literal["torch", "onnx", "openvino"] = "torch"
    device: Literal["CPU", "GPU", "AUTO"] = "CPU"


class Rules(SettingsModel):
    keypoint_confidence: float = Field(0.35, ge=0, le=1)
    handshake_distance: float = Field(0.35, gt=0)
    handshake_duration: float = Field(0.45, gt=0)
    handshake_window: float = Field(2, gt=0)
    max_gap: float = Field(0.35, gt=0)
    contact_motion: float = Field(0.12, gt=0)
    walking_speed: float = Field(0.22, gt=0)
    running_speed: float = Field(0.95, gt=0)


class Settings(SettingsModel):
    data_dir: Path = Path("data")
    max_upload_mb: int = Field(1024, ge=1)
    max_duration: float = Field(3600, gt=0)
    workers: int = Field(1, ge=1, le=4)
    queue_size: int = Field(8, ge=1)
    cpu_threads: int = Field(4, ge=1, le=32)
    dense_fps: float = Field(16, ge=4, le=30)
    processing: ProcessOptions = Field(default_factory=ProcessOptions)
    tracking: Tracking = Field(default_factory=Tracking)
    rules: Rules = Field(default_factory=Rules)
    detector: str = "models/yolo11n.pt"
    pose: str = "models/yolo11n-pose.pt"
    artifact_dir: Path = Path("models")
    clip_model: str = "openai/clip-vit-base-patch32"
    clip_revision: str = "main"
    model_revision: str = "1"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_text: str = "qwen3:4b"
    ollama_vision: str = "gemma3:4b"
    gemini_model: str | None = None
    allow_cloud_video: bool = False
    provider_timeout: float = Field(90, gt=0)
    vlm_frames: int = Field(8, ge=3, le=16)
    vlm_windows: int = Field(8, ge=1, le=24)
    vlm_input_usd_per_million: float | None = Field(None, ge=0)
    vlm_output_usd_per_million: float | None = Field(None, ge=0)

    @classmethod
    def load(cls, path: Path):
        return cls.model_validate(yaml.safe_load(path.read_text()) or {}) if path.is_file() else cls()
