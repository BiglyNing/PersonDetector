"""Face detector and recognizer wrappers behind two small interfaces.

    Detector.detect(frame_bgr)        -> list[Face]   (boxes + 5 landmarks, full-frame coords)
    Embedder.embed_aligned(crop_bgr)  -> unit vector  (one 112x112 aligned crop)

Two backends implement them:
  * "insightface": SCRFD-10G + ArcFace R50 from the buffalo_l pack (default).
  * "opencv":      YuNet + SFace from the OpenCV Zoo (MIT / Apache-2.0 fallback).

Both backends share one alignment function, so a stored 112x112 crop can be
re-embedded by either model.

Colour order: everything in CrabCam is BGR, as OpenCV loads it. InsightFace's
ArcFace converts BGR->RGB internally (cv2.dnn.blobFromImages(swapRB=True)), and
OpenCV's SFace expects BGR. Do not convert before calling these wrappers.
"""

from __future__ import annotations

import logging
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .config import Config

log = logging.getLogger(__name__)

# The standard ArcFace 5-point template for a 112x112 crop:
# left eye, right eye (as seen in the image), nose tip, left and right mouth corner.
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass
class Face:
    """One detected face, in full-frame pixel coordinates."""

    bbox: np.ndarray   # [x0, y0, x1, y1]
    kps: np.ndarray    # 5x2 landmarks, same order as ARCFACE_TEMPLATE
    score: float       # detector confidence

    @property
    def size(self) -> float:
        """Shorter side of the box: the face's usable resolution in pixels."""
        return float(min(self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1]))

    @property
    def area(self) -> float:
        return float((self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1]))


def align_face(img_bgr: np.ndarray, kps: np.ndarray, size: int = 112) -> np.ndarray:
    """Warp a face to the standard 112x112 crop using a similarity transform.

    A similarity transform (rotation + uniform scale + shift) maps the five
    detected landmarks as closely as possible onto the ArcFace template.
    """
    src = np.asarray(kps, dtype=np.float32).reshape(5, 2)
    dst = ARCFACE_TEMPLATE * (size / 112.0)
    matrix, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if matrix is None:  # degenerate landmarks; fall back to least squares
        matrix, _ = cv2.estimateAffinePartial2D(src, dst)
    return cv2.warpAffine(img_bgr, matrix, (size, size), borderValue=0.0)


def l2_normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


class Detector(Protocol):
    name: str

    def detect(self, img_bgr: np.ndarray) -> list[Face]: ...


class Embedder(Protocol):
    name: str
    dim: int

    def embed_aligned(self, crop_bgr: np.ndarray) -> np.ndarray: ...


def embed_face(embedder: Embedder, img_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """Align then embed one face."""
    return embedder.embed_aligned(align_face(img_bgr, kps))


def embed_with_mirror(embedder: Embedder, crop_bgr: np.ndarray) -> np.ndarray:
    """Average the embeddings of a crop and its mirror image (used at enrollment)."""
    a = embedder.embed_aligned(crop_bgr)
    b = embedder.embed_aligned(cv2.flip(crop_bgr, 1))
    return l2_normalize(a + b)


class RoiDetector:
    """Crop the frame to a region of interest (the doorway) before detecting.

    The crop is taken from the full-resolution frame, and only then does the
    underlying detector downscale it, so a face far from the camera keeps its
    pixels. Boxes and landmarks come back in full-frame coordinates.
    """

    def __init__(self, inner: Detector, roi: list[float] | None):
        self.inner = inner
        self.roi = roi
        self.name = inner.name

    def roi_pixels(self, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
        h, w = shape[:2]
        if not self.roi:
            return 0, 0, w, h
        x0, y0, x1, y1 = self.roi
        return int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)

    def detect(self, img_bgr: np.ndarray) -> list[Face]:
        x0, y0, x1, y1 = self.roi_pixels(img_bgr.shape)
        faces = self.inner.detect(img_bgr[y0:y1, x0:x1])
        offset = np.array([x0, y0], dtype=np.float32)
        for f in faces:
            f.bbox = f.bbox + np.tile(offset, 2)
            f.kps = f.kps + offset
        return faces


# --------------------------------------------------------------------------
# InsightFace backend: SCRFD-10G detector + ArcFace ResNet-50 (buffalo_l)
# --------------------------------------------------------------------------


class InsightFaceModels:
    """Loads buffalo_l with ONLY the detection and recognition models."""

    def __init__(self, cfg: Config):
        from insightface.app import FaceAnalysis

        cfg.models_dir.mkdir(parents=True, exist_ok=True)
        # root=<project> makes InsightFace use <project>/models/<pack>,
        # downloading the pack there on first run.
        self.app = FaceAnalysis(
            name=cfg.detector.pack,
            root=str(cfg.models_dir.parent),
            allowed_modules=["detection", "recognition"],
        )
        size = cfg.detector.det_size
        self.app.prepare(ctx_id=0, det_thresh=cfg.detector.det_thresh, det_size=(size, size))
        self.det_model = self.app.det_model
        self.rec_model = self.app.models["recognition"]
        self.det_size = size
        self.det_thresh = cfg.detector.det_thresh


class InsightFaceDetector:
    name = "scrfd_10g"

    def __init__(self, models: InsightFaceModels):
        self.m = models

    def detect(self, img_bgr: np.ndarray) -> list[Face]:
        if img_bgr.size == 0:
            return []
        # SCRFD letterboxes the image into a det_size x det_size input itself.
        boxes, kpss = self.m.det_model.detect(
            img_bgr, input_size=(self.m.det_size, self.m.det_size), det_thresh=self.m.det_thresh
        )
        faces = []
        for i in range(boxes.shape[0]):
            faces.append(Face(bbox=boxes[i, :4].astype(np.float32),
                              kps=kpss[i].astype(np.float32),
                              score=float(boxes[i, 4])))
        return faces


class InsightFaceEmbedder:
    name = "arcface_w600k_r50"
    dim = 512

    def __init__(self, models: InsightFaceModels):
        self.m = models

    def embed_aligned(self, crop_bgr: np.ndarray) -> np.ndarray:
        # get_feat takes BGR crops and swaps to RGB itself.
        feat = self.m.rec_model.get_feat([crop_bgr])
        return l2_normalize(feat[0])


# --------------------------------------------------------------------------
# OpenCV backend: YuNet detector + SFace recognizer (OpenCV Zoo)
# --------------------------------------------------------------------------

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
SFACE_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_recognition_sface/face_recognition_sface_2021dec.onnx")


def ensure_file(url: str, path: Path) -> Path:
    """Download a model file once; later runs use the cached copy."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        log.info("downloading %s", url)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    return path


class YuNetDetector:
    name = "yunet_2023mar"

    def __init__(self, cfg: Config, max_side: int | None = None):
        model = ensure_file(YUNET_URL, cfg.models_dir / "opencv" / "face_detection_yunet_2023mar.onnx")
        # YuNet runs at the image's own size; we set the size per call.
        self.net = cv2.FaceDetectorYN.create(str(model), "", (320, 320),
                                             score_threshold=cfg.detector.det_thresh,
                                             nms_threshold=0.3, top_k=500)
        self.max_side = max_side
        # OpenCV DNN objects are not thread-safe, and enrollment (web thread) and
        # the vision thread both detect: one call at a time.
        self._lock = threading.Lock()

    def detect(self, img_bgr: np.ndarray) -> list[Face]:
        if img_bgr.size == 0:
            return []
        scale = 1.0
        img = img_bgr
        if self.max_side and max(img.shape[:2]) > self.max_side:
            scale = self.max_side / max(img.shape[:2])
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        with self._lock:
            self.net.setInputSize((img.shape[1], img.shape[0]))
            _, rows = self.net.detect(img)
        faces = []
        if rows is None:
            return faces
        for r in rows:
            x, y, w, h = r[:4] / scale
            kps = (r[4:14].reshape(5, 2) / scale).astype(np.float32)
            faces.append(Face(bbox=np.array([x, y, x + w, y + h], dtype=np.float32),
                              kps=kps, score=float(r[14])))
        return faces


class SFaceEmbedder:
    name = "sface_2021dec"
    dim = 128

    def __init__(self, cfg: Config):
        model = ensure_file(SFACE_URL, cfg.models_dir / "opencv" / "face_recognition_sface_2021dec.onnx")
        self.net = cv2.FaceRecognizerSF.create(str(model), "")
        self._lock = threading.Lock()  # not thread-safe, see YuNetDetector

    def embed_aligned(self, crop_bgr: np.ndarray) -> np.ndarray:
        with self._lock:
            return l2_normalize(self.net.feature(crop_bgr))


def load_models(cfg: Config, backend: str | None = None) -> tuple[Detector, Embedder]:
    """Build the configured detector + embedder, wrapped with the doorway crop.

    If InsightFace fails to load (missing package, failed download), fall back
    to YuNet + SFace and log it, so the app still starts.
    """
    backend = backend or cfg.detector.backend
    if backend == "insightface":
        try:
            m = InsightFaceModels(cfg)
            det, emb = InsightFaceDetector(m), InsightFaceEmbedder(m)
        except Exception as exc:  # noqa: BLE001 - any load failure triggers the fallback
            log.error("InsightFace failed to load (%s); falling back to YuNet + SFace", exc)
            backend = "opencv"
    if backend == "opencv":
        det, emb = YuNetDetector(cfg), SFaceEmbedder(cfg)
    elif backend != "insightface":
        raise ValueError(f"unknown detector backend {backend!r}")
    return RoiDetector(det, cfg.detector.roi), emb
