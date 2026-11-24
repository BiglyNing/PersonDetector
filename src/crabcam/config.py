"""Configuration: every threshold and setting lives here, loaded from YAML.

Lookup order: an explicit path, else ``config.yaml`` in the project root, else
``config.example.yaml``, else the defaults below. A YAML file only needs the
keys it changes. Unknown keys raise an error so a typo can't silently be ignored.

Thresholds are deliberately NOT editable from the UI: they are tuned on
recorded session S1 and then frozen (see docs/DESIGN.md, review point 5).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# The project root is two levels above this file: <root>/src/crabcam/config.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class CameraConfig:
    source: str = "0"            # camera index ("0") or a path to a video file
    width: int = 1920
    height: int = 1080
    fourcc: str = "MJPG"         # uncompressed 1080p over USB 2.0 manages ~5 fps
    fps: int = 30
    exposure: float | None = None  # driver units; None leaves auto exposure on
    gain: float | None = None
    loop_video: bool = True      # replay a --source video forever in the live app
    open_timeout_s: float = 10.0


@dataclass
class DetectorConfig:
    backend: str = "insightface"   # "insightface" (SCRFD + ArcFace) or "opencv" (YuNet + SFace)
    pack: str = "buffalo_l"
    det_size: int = 640            # detector input; the frame (or ROI) is downscaled to this
    det_thresh: float = 0.45       # keep weak, often blurred, faces so ByteTrack can use them
    # Doorway crop as fractions of the frame [x0, y0, x1, y1]; applied at full
    # resolution BEFORE downscaling so distant faces keep their pixels.
    roi: list[float] | None = None


@dataclass
class TrackerConfig:
    backend: str = "bytetrack"     # "bytetrack" or "iou" (simple fallback)
    lost_track_buffer: int = 30    # frames (at 30 fps) a lost track is kept
    high_conf: float = 0.6
    activation: float = 0.6
    min_iou: float = 0.1
    track_lost_s: float = 1.5      # forget our per-track state after this long unseen
    reacquire_gap_s: float = 0.5   # seen again after this gap = re-acquired, reset evidence
    overlap_iou: float = 0.05      # boxes overlapping more than this reset evidence


@dataclass
class QualityConfig:
    min_face_px: float = 36        # shorter side of the box, full-resolution pixels
    min_sharpness: float = 30.0    # variance of Laplacian on the 112x112 aligned crop
    max_yaw_deg: float = 50.0
    min_det_score: float = 0.5
    ref_face_px: float = 100.0     # faces this big or bigger get full size credit
    ref_sharpness: float = 150.0   # crops this sharp or sharper get full sharpness credit


@dataclass
class DecisionConfig:
    t_abs: float = 0.40            # absolute cosine threshold for a vote
    lead: float = 0.08             # top person must beat the runner-up by this much
    rule: str = "R2"               # confirmation rule: R1, R2 or R3
    r1_t_abs: float = 0.50         # R1: stricter threshold for a single-frame confirmation
    r1_min_sharpness: float = 80.0  # R1: the frame must be at least this sharp
    r2_min_gap_s: float = 0.3      # R2: two votes at least this far apart
    r3_min_frames: int = 3         # R3: pooled vector needs this many good frames
    pool_size: int = 5             # best-quality embeddings kept per track
    min_embed_interval_s: float = 0.12  # don't embed the same track more often than this
    recheck_interval_s: float = 2.0     # after confirmation, re-embed this often
    reset_disagree_cos: float = 0.25    # new embedding vs running mean below this = reset
    duplicate_threshold: float = 0.45   # enrollment: "same person as X?" above this


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    open_browser: bool = True
    preview_width: int = 960       # MJPEG stream width; the full frame stays in the engine
    jpeg_quality: int = 80


@dataclass
class PathsConfig:
    data_dir: str = "data"         # faces, crops, the database: never commit this
    db_file: str = "crabcam.db"    # inside data_dir


@dataclass
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)

    # Resolved absolute paths, relative paths are taken from the project root.
    @property
    def data_dir(self) -> Path:
        return _resolve(self.paths.data_dir)

    @property
    def models_dir(self) -> Path:
        # Fixed location: InsightFace downloads packs to <root>/models/<pack>.
        return PROJECT_ROOT / "models"

    @property
    def db_path(self) -> Path:
        return self.data_dir / self.paths.db_file


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _apply(section: Any, values: dict, where: str) -> None:
    """Copy YAML values onto a dataclass section, rejecting unknown keys."""
    known = {f.name for f in dataclasses.fields(section)}
    for key, value in (values or {}).items():
        if key not in known:
            raise ValueError(f"Unknown config key '{where}.{key}'")
        setattr(section, key, value)


def config_from_dict(data: dict) -> Config:
    cfg = Config()
    for name, values in (data or {}).items():
        if not hasattr(cfg, name):
            raise ValueError(f"Unknown config section '{name}'")
        _apply(getattr(cfg, name), values, name)
    return cfg


def load_config(path: str | Path | None = None) -> Config:
    """Load settings; see the module docstring for the lookup order."""
    if path is None:
        for candidate in ("config.yaml", "config.example.yaml"):
            if (PROJECT_ROOT / candidate).exists():
                path = PROJECT_ROOT / candidate
                break
    if path is None:
        return Config()
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return config_from_dict(data)
