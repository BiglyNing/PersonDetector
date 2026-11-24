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
import math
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

    def detect(self, img_bgr: np.ndarray, input_size: tuple[int, int] | None = None,
               det_thresh: float | None = None) -> list[Face]: ...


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


def round_up(x: float, multiple: int = 32) -> int:
    """Smallest multiple of ``multiple`` that is >= x (SCRFD needs sides divisible by 32)."""
    return int(math.ceil(x / multiple) * multiple)


def frame_shaped_size(shape: tuple[int, ...], long_side: int) -> tuple[int, int]:
    """Detector input (w, h) with the image's own aspect ratio.

    The long side becomes ``long_side`` (0 = the image's own long side, i.e. no
    downscaling) and both sides are rounded UP to multiples of 32. A 1920x1080
    frame at 640 gives 640x384 instead of 640x640: the same scale factor, so
    the same face sizes, without 256 rows of zero padding.
    """
    h, w = shape[:2]
    long_side = long_side or max(w, h)
    if w >= h:
        return round_up(long_side), round_up(long_side * h / w)
    return round_up(long_side * w / h), round_up(long_side)


def live_input_size(detector: "Detector", shape, frame_shaped: bool) -> tuple[int, int] | None:
    """The detector input the live path uses for a frame of this shape.

    Square det_size x det_size (baseline) or frame-shaped (switch frame_shaped_input),
    computed from the doorway ROI's shape when a ROI is set. None for a detector
    that runs at the image's own size (YuNet).
    """
    inner = getattr(detector, "inner", detector)
    if not getattr(inner, "takes_input_size", False):
        return None
    det_size = inner.m.det_size
    if not frame_shaped:
        return det_size, det_size
    if hasattr(detector, "roi_pixels"):
        x0, y0, x1, y1 = detector.roi_pixels(shape)
    else:
        x0, y0, x1, y1 = 0, 0, shape[1], shape[0]
    return frame_shaped_size((y1 - y0, x1 - x0), det_size)


def map_faces(faces: list[Face], x0: float, y0: float, scale: float = 1.0) -> list[Face]:
    """Map faces found in a crop (optionally resized by ``scale``) back to full-frame pixels.

    The crop starts at (x0, y0) of the full frame and was resized by ``scale``
    before detection, so: full = crop_coords / scale + (x0, y0).
    """
    offset = np.array([x0, y0], dtype=np.float32)
    for f in faces:
        f.bbox = (f.bbox / scale + np.tile(offset, 2)).astype(np.float32)
        f.kps = (f.kps / scale + offset).astype(np.float32)
    return faces


def clip_region(region, shape) -> tuple[int, int, int, int]:
    """A region [x0, y0, x1, y1] clipped to the frame, as whole pixels."""
    h, w = shape[:2]
    x0, y0, x1, y1 = region
    return max(0, int(x0)), max(0, int(y0)), min(w, int(math.ceil(x1))), min(h, int(math.ceil(y1)))


def detect_in_region(detector: "Detector", img_bgr: np.ndarray, region,
                     input_size: tuple[int, int] | None = None,
                     det_thresh: float | None = None) -> list[Face]:
    """Run the detector on one full-resolution region; return faces in full-frame coordinates.

    Used for tiles and zoom crops. SCRFD resizes the region to ``input_size``
    itself (upscaling a small region, so a small face gets more detector
    pixels); YuNet runs at the image's own size, so for YuNet the crop is
    resized here and the scale undone afterwards.
    """
    x0, y0, x1, y1 = clip_region(region, img_bgr.shape)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return []
    crop = img_bgr[y0:y1, x0:x1]
    inner = getattr(detector, "inner", detector)   # regions are absolute: skip the doorway ROI
    if input_size is not None and not getattr(inner, "takes_input_size", False):
        scale = min(input_size[0] / crop.shape[1], input_size[1] / crop.shape[0])
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        return map_faces(inner.detect(crop, det_thresh=det_thresh), x0, y0, scale)
    return map_faces(inner.detect(crop, input_size=input_size, det_thresh=det_thresh), x0, y0)


def tile_regions(shape, tile: tuple[int, int], overlap: float = 0.25) -> list[tuple[int, int, int, int]]:
    """Overlapping tiles covering the frame (the way to get detail from a fixed-size detector)."""
    h, w = shape[:2]
    tw, th = min(tile[0], w), min(tile[1], h)
    step_x, step_y = max(1, int(tw * (1 - overlap))), max(1, int(th * (1 - overlap)))
    xs = list(range(0, max(1, w - tw + 1), step_x))
    ys = list(range(0, max(1, h - th + 1), step_y))
    if xs[-1] + tw < w:
        xs.append(w - tw)
    if ys[-1] + th < h:
        ys.append(h - th)
    return [(x, y, x + tw, y + th) for y in ys for x in xs]


def nms_faces(faces: list[Face], iou_thresh: float = 0.4) -> list[Face]:
    """Greedy non-maximum suppression over faces from overlapping tiles or crops."""
    from .track import iou

    kept: list[Face] = []
    for f in sorted(faces, key=lambda f: -f.score):
        if all(iou(f.bbox, k.bbox) < iou_thresh for k in kept):
            kept.append(f)
    return kept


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

    @property
    def last_input_size(self):
        """The (w, h) tensor the network actually received on this thread's last call."""
        return getattr(self.inner, "last_input_size", None)

    def roi_pixels(self, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
        h, w = shape[:2]
        if not self.roi:
            return 0, 0, w, h
        x0, y0, x1, y1 = self.roi
        return int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)

    def detect(self, img_bgr: np.ndarray, input_size: tuple[int, int] | None = None,
               det_thresh: float | None = None) -> list[Face]:
        x0, y0, x1, y1 = self.roi_pixels(img_bgr.shape)
        faces = self.inner.detect(img_bgr[y0:y1, x0:x1], input_size=input_size, det_thresh=det_thresh)
        return map_faces(faces, x0, y0)


# --------------------------------------------------------------------------
# InsightFace backend: SCRFD-10G detector + ArcFace ResNet-50 (buffalo_l)
# --------------------------------------------------------------------------


class InsightFaceModels:
    """Loads buffalo_l with ONLY the detection and recognition models.

    ``threads`` limits ONNX Runtime's intra-op threads: the background rescan
    builds its own copy with fewer threads so it cannot starve the live path.
    """

    def __init__(self, cfg: Config, threads: int | None = None):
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
        if threads:
            self._limit_threads(threads)
        self.det_size = size
        self.det_thresh = cfg.detector.det_thresh
        # Record the tensor size that really reaches the network (the Step 0 check),
        # per thread, by wrapping SCRFD's forward(), which receives the padded input.
        self._tls = threading.local()
        original_forward = self.det_model.forward

        def forward(img, threshold):
            self._tls.input_size = (int(img.shape[1]), int(img.shape[0]))
            return original_forward(img, threshold)

        self.det_model.forward = forward

    def last_input_size(self) -> tuple[int, int] | None:
        return getattr(self._tls, "input_size", None)

    def _limit_threads(self, threads: int) -> None:
        """Rebuild both ONNX sessions with at most ``threads`` intra-op threads."""
        import onnxruntime as ort
        from insightface.model_zoo import SCRFD, ArcFaceONNX

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        det_file, rec_file = self.det_model.model_file, self.rec_model.model_file
        self.det_model = SCRFD(det_file, session=ort.InferenceSession(det_file, opts, providers=providers),
                               static_shape_sessions=False)
        self.rec_model = ArcFaceONNX(rec_file, session=ort.InferenceSession(rec_file, opts,
                                                                            providers=providers))


class InsightFaceDetector:
    name = "scrfd_10g"
    takes_input_size = True   # the ONNX input is symbolic: any (w, h) multiple of 32 works (Step 0)

    def __init__(self, models: InsightFaceModels, frame_shaped: bool = False):
        self.m = models
        self.frame_shaped = frame_shaped

    def input_size_for(self, shape: tuple[int, ...]) -> tuple[int, int]:
        """Default input: det_size x det_size (baseline), or frame-shaped (e.g. 640x384)."""
        if self.frame_shaped:
            return frame_shaped_size(shape, self.m.det_size)
        return self.m.det_size, self.m.det_size

    @property
    def last_input_size(self) -> tuple[int, int] | None:
        return self.m.last_input_size()

    def detect(self, img_bgr: np.ndarray, input_size: tuple[int, int] | None = None,
               det_thresh: float | None = None) -> list[Face]:
        if img_bgr.size == 0:
            return []
        # SCRFD letterboxes the image into the input size itself (zero padding).
        size = tuple(input_size) if input_size else self.input_size_for(img_bgr.shape)
        boxes, kpss = self.m.det_model.detect(
            img_bgr, input_size=size,
            det_thresh=self.m.det_thresh if det_thresh is None else det_thresh,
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

    takes_input_size = False  # YuNet runs at the image's own size

    def __init__(self, cfg: Config, max_side: int | None = None):
        model = ensure_file(YUNET_URL, cfg.models_dir / "opencv" / "face_detection_yunet_2023mar.onnx")
        # YuNet runs at the image's own size; we set the size per call. The network
        # keeps everything above the lowest threshold any caller uses, and detect()
        # filters per call (weak boxes are for tracking only).
        self.det_thresh = cfg.detector.det_thresh
        low = min(cfg.detector.det_thresh, cfg.sideways.track_det_thresh)
        self.net = cv2.FaceDetectorYN.create(str(model), "", (320, 320),
                                             score_threshold=low,
                                             nms_threshold=0.3, top_k=500)
        self.last_input_size: tuple[int, int] | None = None
        self.max_side = max_side
        # OpenCV DNN objects are not thread-safe, and enrollment (web thread) and
        # the vision thread both detect: one call at a time.
        self._lock = threading.Lock()

    def detect(self, img_bgr: np.ndarray, input_size: tuple[int, int] | None = None,
               det_thresh: float | None = None) -> list[Face]:
        if img_bgr.size == 0:
            return []
        thresh = self.det_thresh if det_thresh is None else det_thresh
        scale = 1.0
        img = img_bgr
        if self.max_side and max(img.shape[:2]) > self.max_side:
            scale = self.max_side / max(img.shape[:2])
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        with self._lock:
            self.net.setInputSize((img.shape[1], img.shape[0]))
            _, rows = self.net.detect(img)
        self.last_input_size = (int(img.shape[1]), int(img.shape[0]))
        faces = []
        if rows is None:
            return faces
        for r in rows:
            if float(r[14]) < thresh:
                continue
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


def load_models(cfg: Config, backend: str | None = None,
                threads: int | None = None) -> tuple[Detector, Embedder]:
    """Build the configured detector + embedder, wrapped with the doorway crop.

    If InsightFace fails to load (missing package, failed download), fall back
    to YuNet + SFace and log it, so the app still starts.
    """
    backend = backend or cfg.detector.backend
    if backend == "insightface":
        try:
            m = InsightFaceModels(cfg, threads=threads)
            det = InsightFaceDetector(m, frame_shaped=cfg.on("frame_shaped_input"))
            emb = InsightFaceEmbedder(m)
        except Exception as exc:  # noqa: BLE001 - any load failure triggers the fallback
            log.error("InsightFace failed to load (%s); falling back to YuNet + SFace", exc)
            backend = "opencv"
    if backend == "opencv":
        det, emb = YuNetDetector(cfg), SFaceEmbedder(cfg)
    elif backend != "insightface":
        raise ValueError(f"unknown detector backend {backend!r}")
    return RoiDetector(det, cfg.detector.roi), emb
