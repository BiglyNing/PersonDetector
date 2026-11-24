"""Second look: decide-at-end (version B) and the background rescan (version C).

Both run OFF the live path, so the camera preview and uploads stay responsive,
and both can only add a check-in through the same voting and confirmation
rules as the live path (rules 3-5). Their check-ins are "late": written with
method = 'second_look' and the delay in seconds.

    capture thread --(every frame)--> FrameBuffer: JPEG bytes in memory, never on disk
    vision thread  --(FrameResult)--> WindowTracker: activity windows -> RescanJob
                   --(track_end)----> EndJob (decide-at-end)
    worker thread  <-- queue of jobs, processed one at a time, yielding to the live path

Memory: ONE limit (rescan.memory_mb) covers the rolling buffer and every queued
job. A queued window pins its frames, so they survive however long it waits.
If the limit is hit, unpinned history is trimmed first; if that is not enough,
a whole job is dropped and recorded as a dropped pass (never silently).

Nothing in this module writes an image or a video to disk.
"""

from __future__ import annotations

import collections
import logging
import math
import queue
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import Config
from .decide import Observation, decide_from_observations
from .engine import EndJob, FrameResult
from .gallery import GalleryStore
from .models import (Detector, Embedder, Face, align_face, detect_in_region, embed_with_mirror,
                     frame_shaped_size, nms_faces)
from .quality import alignment_error, assess
from .track import iou

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- frame buffer

@dataclass(eq=False)
class BufferedFrame:
    """One captured frame held in memory as JPEG bytes, with its motion measurement."""

    ts: float
    index: int
    jpeg: bytes
    shape: tuple[int, int]                 # (height, width) of the full-resolution frame
    motion: float = 0.0                    # share of moving pixels in the motion region
    blobs: list[tuple[float, float, float, float]] = field(default_factory=list)  # moving regions
    pins: int = 0                          # how many windows / jobs hold this frame
    in_buffer: bool = True                 # still part of the rolling history

    @property
    def nbytes(self) -> int:
        return len(self.jpeg)

    def image(self) -> np.ndarray:
        return cv2.imdecode(np.frombuffer(self.jpeg, np.uint8), cv2.IMREAD_COLOR)


class MotionMeter:
    """Frame differencing on a small grayscale copy, inside the doorway region.

    Cheap (a 160-px-wide copy) so it can run on every captured frame. Returns
    the share of moving pixels and the moving blobs as full-resolution boxes.
    """

    def __init__(self, width: int, pixel_delta: int, roi: list[float] | None):
        self.width, self.delta, self.roi = width, pixel_delta, roi
        self.prev: np.ndarray | None = None

    def measure(self, img: np.ndarray) -> tuple[float, list[tuple[float, float, float, float]]]:
        h, w = img.shape[:2]
        scale = self.width / w
        small = cv2.resize(img, (self.width, max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        prev, self.prev = self.prev, gray
        if prev is None or prev.shape != gray.shape:
            return 0.0, []
        mask = (cv2.absdiff(gray, prev) > self.delta).astype(np.uint8)
        sh, sw = mask.shape
        x0, y0, x1, y1 = 0, 0, sw, sh
        if self.roi:
            x0, y0 = int(self.roi[0] * sw), int(self.roi[1] * sh)
            x1, y1 = int(math.ceil(self.roi[2] * sw)), int(math.ceil(self.roi[3] * sh))
            region = np.zeros_like(mask)
            region[y0:y1, x0:x1] = 1
            mask *= region
        area = max(1, (x1 - x0) * (y1 - y0))
        frac = float(mask.sum()) / area
        if frac == 0:
            return 0.0, []
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        blobs = []
        for k in range(1, n):
            bx, by, bw, bh, barea = stats[k]
            if barea >= 6:
                blobs.append((bx / scale, by / scale, (bx + bw) / scale, (by + bh) / scale))
        return frac, blobs


class FrameBuffer:
    """Recent captured frames in memory, with pinning and one shared memory limit.

    ``push`` is called by the capture thread and never blocks: frames go to a
    small queue, and an encoder thread does the JPEG encoding and motion
    measurement. ``add`` does that work synchronously (tests, headless replay).
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        rc = cfg.rescan
        self.buffer_s = rc.buffer_s
        self.limit_bytes = int(rc.memory_mb * 1024 * 1024)
        self.jpeg_quality = rc.jpeg_quality
        self.motion = MotionMeter(rc.motion_width, rc.motion_pixel_delta,
                                  rc.motion_roi if rc.motion_roi is not None else cfg.detector.roi)
        self._lock = threading.RLock()
        self._frames: collections.deque[BufferedFrame] = collections.deque()
        self._alive_bytes = 0          # bytes of every frame still referenced (history or pinned)
        self.extra_bytes = 0           # bytes held by queued end-of-track jobs (crops)
        self.peak_bytes = 0
        self.frames_in = 0
        self.encode_dropped = 0        # frames the encoder could not keep up with (reported)
        self.trimmed = 0               # history frames evicted early by the memory limit
        self.on_pressure = None        # callable() -> bool: drop one whole job; set by SecondLook
        self._q: queue.Queue = queue.Queue(maxsize=90)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # ------------------------------------------------------------ threads

    def start(self) -> "FrameBuffer":
        self._thread = threading.Thread(target=self._run, name="frame-buffer", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def push(self, frame) -> None:
        """Capture-thread hook: hand over a frame without ever waiting."""
        try:
            self._q.put_nowait(frame)
        except queue.Full:
            self.encode_dropped += 1

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                frame = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self.add(frame.image, frame.ts, frame.index)
            except Exception:  # noqa: BLE001 - a bad frame must not stop the buffer
                log.exception("frame buffer: could not store frame %s", frame.index)

    # ------------------------------------------------------------ storage

    @property
    def total_bytes(self) -> int:
        return self._alive_bytes + self.extra_bytes

    def add(self, image: np.ndarray, ts: float, index: int) -> BufferedFrame:
        frac, blobs = self.motion.measure(image)
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        bf = BufferedFrame(ts, index, buf.tobytes(), image.shape[:2], frac, blobs)
        with self._lock:
            self._frames.append(bf)
            self._alive_bytes += bf.nbytes
            self.frames_in += 1
            self._expire(ts)
            self._trim_history()
            over = self.total_bytes > self.limit_bytes
        # Dropping a job takes the SecondLook lock; never do that while holding ours.
        while over and self.on_pressure is not None and self.on_pressure():
            with self._lock:
                over = self.total_bytes > self.limit_bytes
        with self._lock:
            self.peak_bytes = max(self.peak_bytes, self.total_bytes)
        return bf

    def _forget(self, f: BufferedFrame) -> None:
        """Remove a frame from the history; its bytes are freed once nobody pins it."""
        f.in_buffer = False
        if f.pins == 0:
            self._alive_bytes -= f.nbytes

    def _expire(self, now: float) -> None:
        while self._frames and now - self._frames[0].ts > self.buffer_s:
            self._forget(self._frames.popleft())

    # The newest second of history is never trimmed: the vision thread pins those frames
    # into the open window a moment after they arrive, and trimming them first would lose
    # them silently. Past that, memory can only be freed by dropping a whole job (recorded).
    MIN_HISTORY_S = 1.0

    def _trim_history(self) -> None:
        """Over the limit: evict unpinned history frames, oldest first (not the newest second)."""
        newest = self._frames[-1].ts if self._frames else 0.0
        while self.total_bytes > self.limit_bytes:
            victim = next((f for f in self._frames
                           if f.pins == 0 and f.ts < newest - self.MIN_HISTORY_S), None)
            if victim is None:
                return
            self._frames.remove(victim)
            self._forget(victim)
            self.trimmed += 1

    def pin_range(self, t0: float, t1: float, skip: set[int]) -> list[BufferedFrame]:
        """Pin history frames with t0 <= ts <= t1 (except indices in ``skip``)."""
        out = []
        with self._lock:
            for f in self._frames:
                if t0 <= f.ts <= t1 and f.index not in skip:
                    f.pins += 1
                    out.append(f)
        return out

    def unpin(self, frames: list[BufferedFrame]) -> None:
        with self._lock:
            for f in frames:
                f.pins -= 1
                if f.pins == 0 and not f.in_buffer:
                    self._alive_bytes -= f.nbytes

    def between(self, t0: float, t1: float) -> list[BufferedFrame]:
        """History frames with t0 < ts <= t1 (not pinned; for motion lookups)."""
        with self._lock:
            return [f for f in self._frames if t0 < f.ts <= t1]

    def stats(self) -> dict:
        with self._lock:
            return {"frames": len(self._frames), "bytes": self.total_bytes,
                    "peak_bytes": self.peak_bytes, "limit_bytes": self.limit_bytes,
                    "frames_in": self.frames_in, "encode_dropped": self.encode_dropped,
                    "history_trimmed": self.trimmed}


# --------------------------------------------------------------------------- jobs

@dataclass
class FrameRecord:
    """What the live path saw in one processed frame (kept per activity window)."""

    ts: float
    dets: list[list[float]]                       # every detection box, weak ones included
    tracks: list[tuple[tuple[int, int], list[float], str]]   # (segment, box, status)
    # A segment is (track id, number of evidence resets so far): after a reset (overlap,
    # re-acquisition, embedding jump) the tracker's id may now be on someone else, so
    # "this track was confirmed" only covers the segment it was confirmed in.


@dataclass
class RescanJob:
    start: float                                  # window start, padded
    end: float                                    # window end, padded
    frames: list[BufferedFrame]                   # pinned to this job
    records: list[FrameRecord]
    confirmed_tids: set[tuple[int, int]]          # live track segments confirmed in the window
    confirmed_pids: dict[tuple[int, int], int]    # live track segment -> person id
    triggers: list[str]
    queued_at: float = 0.0                        # stream time the job was queued
    # Time spans around each trigger (an unexplained detection or motion blob). The rescan
    # works only on frames inside them; elsewhere every face was confirmed live and all
    # motion was explained, so there is nothing to look at again. Empty = the whole window.
    focus: list[tuple[float, float]] = field(default_factory=list)

    kind = "window"

    @property
    def nbytes(self) -> int:
        return sum(f.nbytes for f in self.frames)


@dataclass
class EndJobItem:
    job: EndJob
    queued_at: float
    kind = "end"

    @property
    def nbytes(self) -> int:
        return sum(c.crop.nbytes for c in self.job.candidates if c.crop is not None)


@dataclass
class LateCheckin:
    person_id: int
    score: float | None
    first_ts: float
    last_ts: float                                # when the person was last seen
    crop: np.ndarray | None
    source: str                                   # "end" (decide-at-end) or "window" (rescan)


@dataclass
class JobOutcome:
    kind: str
    start: float
    end: float
    queued_at: float
    checkins: list[LateCheckin] = field(default_factory=list)
    unknown_crops: list[tuple[np.ndarray, float | None]] = field(default_factory=list)
    conflicts: int = 0
    process_s: float = 0.0                        # CPU wall time spent on this job
    frames: int = 0
    find_calls: int = 0
    zoom_calls: int = 0
    embeds: int = 0
    tracks: int = 0
    skipped_faces: int = 0                        # faces on live-confirmed tracks (skipped per face)
    detail: list[dict] = field(default_factory=list)   # per rescanned track, for the diagnosis
    track_candidates: list = field(default_factory=list)  # diagnosis only: (track id, gated crops)


# --------------------------------------------------------------------------- activity windows

class WindowTracker:
    """Turns live results + motion into activity windows, and windows into rescan jobs.

    A window runs from the first sign of activity (a detection of any strength,
    a track, or doorway motion) to tail_s after the last sign, padded by pad_s
    on both sides. Its frames are pinned as it grows. When it closes it is
    queued if anything in it was not recognized live:
      * a detection (even a weak one) that never belonged to a confirmed track
        (this includes every track that ended unconfirmed), or
      * motion that no confirmed track explains (faces the live path never found).
    A window is never skipped because someone in it WAS recognized; the rescan
    skips per face instead. Only windows where everything was confirmed live
    are released without a rescan.
    """

    EXPLAIN_IOU = 0.2      # a detection on a confirmed track's box (+/- EXPLAIN_DT s) is explained
    EXPLAIN_DT = 0.5

    def __init__(self, cfg: Config, buffer: FrameBuffer, submit):
        self.cfg, self.buffer, self.submit = cfg, buffer, submit
        self.open: dict | None = None
        self.last_ts = -math.inf

    def observe(self, result: FrameResult) -> None:
        rc = self.cfg.rescan
        ts = result.ts
        moving = [f for f in self.buffer.between(self.last_ts, ts)
                  if f.motion >= rc.motion_min_frac]
        self.last_ts = ts
        active = bool(result.det_boxes or result.tracks or moving)
        w = self.open
        if active and w is None:
            first = min([f.ts for f in moving] + [ts])
            w = self.open = {"start": first, "last": ts, "frames": [], "indices": set(),
                             "records": [], "confirmed": {}, "moving": []}
            self._pin(w, first - rc.pad_s, ts)
        if w is None:
            return
        if active:
            w["last"] = ts
        self._pin(w, w["start"] - rc.pad_s, ts)
        w["records"].append(FrameRecord(ts, [b for b, _ in result.det_boxes],
                                        [((t.track_id, t.resets), t.bbox, t.status) for t in result.tracks]))
        for t in result.tracks:
            if t.status == "confirmed" and t.person_id is not None:
                w["confirmed"][(t.track_id, t.resets)] = t.person_id
        w["moving"] += [(f.ts, f.blobs) for f in moving]
        if ts > w["last"] + rc.tail_s + rc.pad_s:
            self._close(ts)
        elif ts - w["start"] > rc.max_window_s:
            self._close(ts)   # very long activity: cut here; the next frame opens a new window

    def flush(self) -> None:
        """End of the video: close whatever is open."""
        if self.open is not None:
            self._close(self.last_ts)

    def drop_open(self) -> tuple[float, float] | None:
        """Memory pressure with nothing queued: give up the open window (recorded by the caller)."""
        w, self.open = self.open, None
        if w is None:
            return None
        self.buffer.unpin(w["frames"])
        return w["start"], w["last"]

    def _pin(self, w: dict, t0: float, t1: float) -> None:
        new = self.buffer.pin_range(t0, t1, w["indices"])
        w["frames"] += new
        w["indices"].update(f.index for f in new)

    def _close(self, now: float) -> None:
        rc = self.cfg.rescan
        w, self.open = self.open, None
        triggers = self.triggers(w)
        if not triggers:
            self.buffer.unpin(w["frames"])
            return
        frames = sorted(w["frames"], key=lambda f: f.ts)
        job = RescanJob(start=w["start"] - rc.pad_s, end=w["last"] + rc.tail_s + rc.pad_s,
                        frames=frames, records=w["records"],
                        confirmed_tids=set(w["confirmed"]), confirmed_pids=dict(w["confirmed"]),
                        triggers=triggers, queued_at=now,
                        focus=merge_spans(w.get("trigger_ts", []), rc.focus_pad_s))
        self.submit(job)

    def triggers(self, w: dict) -> list[str]:
        """Why this window needs a second look (empty = everyone was confirmed live).

        Also records in w["trigger_ts"] WHEN each unexplained detection or motion
        happened, so the rescan can focus on those moments.
        """
        confirmed = set(w["confirmed"])
        conf_boxes = [(r.ts, b) for r in w["records"] for tid, b, _ in r.tracks if tid in confirmed]
        out, times = [], []
        for r in w["records"]:
            for d in r.dets:
                if not any(abs(t - r.ts) <= self.EXPLAIN_DT and iou(np.array(d), np.array(b)) > self.EXPLAIN_IOU
                           for t, b in conf_boxes):
                    times.append(r.ts)
                    if "unconfirmed_detection" not in out:
                        out.append("unconfirmed_detection")
                    break
        for ts, blobs in w["moving"]:
            if any(not self._explained(blob, ts, conf_boxes) for blob in blobs):
                times.append(ts)
                if "unexplained_motion" not in out:
                    out.append("unexplained_motion")
        w["trigger_ts"] = times
        return out

    @staticmethod
    def _explained(blob, ts: float, conf_boxes) -> bool:
        """Motion is explained if it lies in the body column of a confirmed person nearby in time."""
        cx = (blob[0] + blob[2]) / 2
        for t, b in conf_boxes:
            if abs(t - ts) <= 0.3:
                fw = b[2] - b[0]
                if b[0] - 1.5 * fw <= cx <= b[2] + 1.5 * fw:
                    return True
        return False


# --------------------------------------------------------------------------- processing

def merge_spans(times: list[float], pad: float) -> list[tuple[float, float]]:
    """[t - pad, t + pad] around each time, overlapping spans merged."""
    spans: list[list[float]] = []
    for t in sorted(times):
        if spans and t - pad <= spans[-1][1]:
            spans[-1][1] = t + pad
        else:
            spans.append([t - pad, t + pad])
    return [(a, b) for a, b in spans]


def pick_spread(cands: list, cap: int, min_gap_s: float = 0.1) -> list:
    """Up to ``cap`` candidates: the most usable first, but at least min_gap_s apart in time.

    The best frames of a walk-by tend to come in a burst; spacing them out keeps
    one lucky instant from supplying every vote.
    """
    chosen: list = []
    for c in sorted(cands, key=lambda c: -c.quality):
        if len(chosen) >= cap:
            break
        if all(abs(c.ts - o.ts) >= min_gap_s for o in chosen):
            chosen.append(c)
    return sorted(chosen, key=lambda c: c.ts)


def embed_crop(embedder: Embedder, crop: np.ndarray, mirror: bool) -> np.ndarray:
    return embed_with_mirror(embedder, crop) if mirror else embedder.embed_aligned(crop)


def run_end_job(job: EndJob, embedder: Embedder | None, store: GalleryStore, cfg: Config) -> JobOutcome:
    """Decide-at-end (version B): one more decision from every gated crop of a finished track.

    Crops that were already embedded live are reused; the rest are embedded now
    (most usable first, spread in time, capped). Then all of them go through
    the SAME vote and confirmation rule, in time order.
    """
    t0 = time.perf_counter()
    out = JobOutcome("end", job.first_ts, job.last_ts, job.last_ts)
    chosen = pick_spread(job.candidates, cfg.sideways.end_max_embeds, min_gap_s=0.0)
    # Already-embedded crops are free: always include them.
    chosen_ids = {id(c) for c in chosen}
    chosen += [c for c in job.candidates if c.emb is not None and id(c) not in chosen_ids]
    mirror = cfg.on("mirror_live")
    out.frames = len(chosen)     # crops looked at (replay charges embedding time per crop)
    obs = []
    for c in chosen:
        emb = c.emb
        if emb is None and c.crop is not None and embedder is not None:
            emb = embed_crop(embedder, c.crop, mirror)
            out.embeds += 1
        if emb is not None:
            obs.append(Observation(c.ts, emb, c.quality, c.sharpness))
    gallery = store.get()
    d = cfg.decision
    pid, ev = decide_from_observations(obs, gallery, d, d.rule)
    best = max((o.vote.best for o in ev.observations if o.vote and o.vote.person_id == pid),
               default=None) if pid is not None else None
    if pid is not None:
        out.checkins.append(LateCheckin(pid, best, job.first_ts, job.last_ts, job.best_crop, "end"))
    out.tracks = 1
    out.process_s = time.perf_counter() - t0
    return out


@dataclass
class _RTrack:
    """A track inside one rescan window."""

    tid: int
    box: np.ndarray
    ts: float
    vx: float = 0.0
    vy: float = 0.0
    cands: list = field(default_factory=list)
    boxes: list = field(default_factory=list)       # (ts, box) history
    skipped: int = 0                                # faces on a live-confirmed track
    found: int = 0                                  # faces found (strong enough to embed)
    seen: list = field(default_factory=list)        # diagnosis only: every face, gated or not


class CenterTracker:
    """Greedy association by predicted centre distance (tolerates gaps between find frames).

    IoU fails for a small fast face over a 2-frame gap (it can move more than
    its own width), so match on distance from the predicted centre, relative
    to face size, with a size-ratio check.
    """

    def __init__(self, max_gap_s: float = 0.6):
        self.tracks: list[_RTrack] = []
        self.max_gap_s = max_gap_s
        self.next_id = 1

    @staticmethod
    def _center(b) -> tuple[float, float, float]:
        return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(1.0, min(b[2] - b[0], b[3] - b[1]))

    def predict(self, t: _RTrack, ts: float) -> np.ndarray:
        dt = ts - t.ts
        return t.box + np.array([t.vx, t.vy, t.vx, t.vy], dtype=np.float32) * dt

    def active(self, ts: float) -> list[_RTrack]:
        return [t for t in self.tracks if 0 < ts - t.ts <= self.max_gap_s]

    def update(self, faces: list[Face], ts: float) -> list[tuple[_RTrack, Face]]:
        pairs = []
        live = [t for t in self.tracks if ts - t.ts <= self.max_gap_s]
        for ti, t in enumerate(live):
            px, py, ps = self._center(self.predict(t, ts))
            dt = ts - t.ts
            # How far (in face widths) the face may be from where we expect it. A walker
            # moves up to ~10 face widths a second (1.5 m/s, 15 cm face). With a known
            # velocity the prediction is good, so the tolerance grows slowly with the gap;
            # without one (a new track) allow the full walking speed.
            known = len(t.boxes) >= 2
            allowed = (0.8 + 3.0 * dt) if known else (1.0 + 12.0 * dt)
            for fi, f in enumerate(faces):
                fx, fy, fs = self._center(f.bbox)
                ratio = fs / ps
                dist = math.hypot(fx - px, fy - py) / ps
                if 0.5 <= ratio <= 2.0 and dist <= allowed:
                    pairs.append((dist, ti, fi))
        pairs.sort()
        used_t, used_f, out = set(), set(), []
        for _, ti, fi in pairs:
            if ti in used_t or fi in used_f:
                continue
            used_t.add(ti)
            used_f.add(fi)
            out.append((live[ti], faces[fi]))
        for fi, f in enumerate(faces):
            if fi not in used_f:
                t = _RTrack(self.next_id, f.bbox.copy(), ts)
                self.next_id += 1
                self.tracks.append(t)
                out.append((t, f))
        for t, f in out:
            dt = ts - t.ts
            if dt > 0:
                (cx0, cy0, _), (cx1, cy1, _) = self._center(t.box), self._center(f.bbox)
                t.vx, t.vy = (cx1 - cx0) / dt, (cy1 - cy0) / dt
            t.box, t.ts = f.bbox.copy(), ts
            t.boxes.append((ts, f.bbox.copy()))
        return out


def _find_region(bf: BufferedFrame, neighbours: list[BufferedFrame], live_boxes: list,
                 shape) -> tuple[float, float, float, float] | None:
    """Where to run the find pass in this frame: around motion and live detections.

    Returns None when there is no motion and no live box nearby (the frame is
    then skipped by the 'auto' search). The region is expanded upward and sideways, since a
    moving blob is mostly a body and the face sits at its top.
    """
    h, w = shape[:2]
    boxes = [b for f in neighbours for b in f.blobs] + [tuple(b) for b in live_boxes]
    if not boxes:
        return None
    x0 = min(b[0] for b in boxes) - 0.08 * w
    x1 = max(b[2] for b in boxes) + 0.08 * w
    y0 = min(b[1] for b in boxes) - 0.25 * h
    y1 = max(b[3] for b in boxes) + 0.10 * h
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)


def rescan_job(job: RescanJob, detector: Detector, embedder: Embedder, store: GalleryStore,
               cfg: Config, pause=None, search: str = "auto",
               keep_candidates: bool = False) -> JobOutcome:
    """Version C: search the window's full-resolution frames again, then decide.

    1. Find pass on every ``find_stride``-th frame at the highest useful detail
       (Step 0: the native frame size), restricted to where things moved or
       were detected (``search='auto'``; ``'full'`` searches every whole frame).
    2. Zoom crops (switch zoom_crops): re-detect on a full-resolution crop around
       each found face (sharper landmarks), and around each track's predicted
       position on the frames in between (faces the find pass missed).
    3. Track within the window; apply the SAME quality gate as live.
    4. Skip faces on tracks the live path already confirmed (per face, not per window).
    5. Embed the most usable frames per track (capped), then vote and confirm
       with the rescan's thresholds (default: the live ones) and rule.
    """
    t_start = time.perf_counter()
    rc, d = cfg.rescan, cfg.decision
    zoom = cfg.on("zoom_crops")
    mirror = cfg.on("mirror_live")
    weak = cfg.sideways.track_det_thresh
    out = JobOutcome("window", job.start, job.end, job.queued_at)
    tracker = CenterTracker()
    frames = sorted(job.frames, key=lambda f: f.ts)
    rec_ts = np.array([r.ts for r in job.records]) if job.records else np.zeros(0)

    def live_at(ts: float):
        """The live path's record nearest in time (for per-face skipping and search hints)."""
        if not len(rec_ts):
            return None
        k = int(np.argmin(np.abs(rec_ts - ts)))
        return job.records[k] if abs(rec_ts[k] - ts) <= 0.25 else None

    for k, bf in enumerate(frames):
        if job.focus and not any(a <= bf.ts <= b for a, b in job.focus):
            continue          # nothing unexplained near this moment (see RescanJob.focus)
        if pause is not None:
            pause()
        img = None
        faces: list[Face] = []
        rec = live_at(bf.ts)
        region = None
        if k % max(1, rc.find_stride) == 0:
            if search == "auto":
                # Search only where something moved or the live path saw a face. A frame
                # with neither (the padding around a pass) is skipped: a full-resolution
                # search there costs ~0.33 s and found nothing new on the stand-in data.
                region = _find_region(bf, frames[max(0, k - 2):k + 3],
                                      rec.dets if rec else [], bf.shape)
            else:
                region = (0, 0, bf.shape[1], bf.shape[0])
        if region is not None:
            img = bf.image()
            rw, rh = int(region[2] - region[0]), int(region[3] - region[1])
            # det_long_side 0 = native resolution (Step 0: the detector takes any size);
            # otherwise downscale to that long side, never upscale a whole region.
            long_side = min(rc.det_long_side, max(rw, rh)) if rc.det_long_side else 0
            size = frame_shaped_size((rh, rw), long_side)
            faces = detect_in_region(detector, img, region, input_size=size, det_thresh=weak)
            out.find_calls += 1
            # Per-face skip, BEFORE any zoom crop: a face on a track segment the live path
            # confirmed needs no more work (it was the biggest cost on ChokePoint, where
            # almost everyone is recognized live).
            if rec and job.confirmed_tids:
                confirmed_boxes = [np.array(b) for seg, b, _ in rec.tracks if seg in job.confirmed_tids]
                kept = []
                for f in faces:
                    if any(iou(b, f.bbox) > 0.3 for b in confirmed_boxes):
                        out.skipped_faces += 1
                    else:
                        kept.append(f)
                faces = kept
        # Zoom at the predicted position only for tracks seen in the last 0.2 s: a
        # stale prediction rarely finds the face again and costs a detector call per frame.
        recent = [t for t in tracker.active(bf.ts) if bf.ts - t.ts <= 0.2] if zoom else []
        if zoom and (faces or recent):
            if img is None:
                img = bf.image()
            refined = []
            seeds = [(f.bbox, f) for f in faces]
            seeds += [(tracker.predict(t, bf.ts), None) for t in recent
                      if not any(iou(tracker.predict(t, bf.ts), f.bbox) > 0.2 for f in faces)]
            for box, original in seeds:
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                side = rc.zoom_scale * max(box[2] - box[0], box[3] - box[1], 16)
                zf = detect_in_region(detector, img, (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2),
                                      input_size=(rc.zoom_input, rc.zoom_input), det_thresh=weak)
                out.zoom_calls += 1
                best = max(zf, key=lambda f: iou(f.bbox, box), default=None)
                if best is not None and iou(best.bbox, box) > 0.2:
                    refined.append(best)
                elif original is not None:
                    refined.append(original)
            faces = nms_faces(refined)
        if not faces:
            continue
        out.frames += 1
        for t, f in tracker.update(faces, bf.ts):
            if f.score < cfg.quality.min_det_score:
                continue           # weak boxes only extend tracks, never get embedded
            t.found += 1
            # Per-face skip: this face is on a track the live path already confirmed.
            if rec and any(tid in job.confirmed_tids and iou(np.array(b), f.bbox) > 0.3
                           for tid, b, _ in rec.tracks):
                t.skipped += 1
                out.skipped_faces += 1
                continue
            crop = align_face(img, f.kps)
            q = assess(f, crop, cfg.quality, usable=cfg.on("usable_frame_score"),
                       align_err_ref=cfg.sideways.align_err_ref)
            if keep_candidates:
                t.seen.append(_Cand(bf.ts, q.score, q.sharpness, crop, alignment_error(f.kps),
                                    q.ok, list(q.reasons)))
            if not q.ok:
                continue
            t.cands.append(_Cand(bf.ts, q.score, q.sharpness, crop, alignment_error(f.kps)))

    gallery = store.get()
    t_abs = d.t_abs if rc.t_abs is None else rc.t_abs
    lead = d.lead if rc.lead is None else rc.lead
    rule = rc.rule or d.rule
    decided = []
    for t in tracker.tracks:
        if not t.cands:
            if keep_candidates and t.found:
                # Found, but no frame passed the quality gate (reported by the diagnosis).
                out.detail.append({"track": t.tid, "first": t.boxes[0][0], "last": t.boxes[-1][0],
                                   "found": t.found, "candidates": 0, "embedded": 0,
                                   "person_id": None, "best": None, "best_id": None, "lead": None})
                out.track_candidates.append((t.tid, list(t.seen)))
            continue
        out.tracks += 1
        chosen = pick_spread(t.cands, rc.max_embeds_per_track)
        obs = []
        for c in chosen:
            obs.append(Observation(c.ts, embed_crop(embedder, c.crop, mirror), c.quality, c.sharpness))
            out.embeds += 1
        pid, ev = decide_from_observations(obs, gallery, d, rule, t_abs, lead)
        votes = [o.vote for o in obs if o.vote is not None]
        top = max(votes, key=lambda v: v.best if v.best is not None else -1, default=None)
        best_crop = max(t.cands, key=lambda c: c.quality).crop
        detail = {"track": t.tid, "first": t.cands[0].ts, "last": t.cands[-1].ts, "found": t.found,
                  "candidates": len(t.cands), "embedded": len(obs), "person_id": pid,
                  "best": top.best if top else None, "best_id": top.best_id if top else None,
                  "lead": top.lead if top else None,
                  "voted": sorted({v.person_id for v in votes if v.person_id is not None})}
        out.detail.append(detail)
        if keep_candidates:
            out.track_candidates.append((t.tid, list(t.seen)))
        decided.append((t, pid, top, best_crop))
    # Safety: two overlapping rescan tracks named the same person, or a rescan track named
    # someone the live path confirmed on a DIFFERENT box at the same time -> drop it.
    for t, pid, top, crop in decided:
        if pid is None:
            out.unknown_crops.append((crop, top.best if top else None))
            continue
        t0, t1 = t.cands[0].ts, t.cands[-1].ts
        clash = any(o is not t and p == pid and o.cands[0].ts <= t1 and o.cands[-1].ts >= t0
                    for o, p, _, _ in decided)
        live_clash = any(p == pid for p in job.confirmed_pids.values())
        if clash or live_clash:
            out.conflicts += 1
            continue
        out.checkins.append(LateCheckin(pid, top.best if top else None, t0, t1, crop, "window"))
    out.process_s = time.perf_counter() - t_start
    return out


@dataclass
class _Cand:
    ts: float
    quality: float
    sharpness: float
    crop: np.ndarray
    align_err: float = 0.0     # landmark misfit (px in the 112 crop), for the diagnosis
    gated: bool = True         # passed the quality gate (diagnosis keeps the others too)
    reasons: list = field(default_factory=list)   # why the gate said no


# --------------------------------------------------------------------------- the worker

class SecondLook:
    """Owns the frame buffer, the window tracker, the job queue and the worker thread.

    ``sync=True`` (headless replay, tests, evaluation) runs every job as soon as
    it is queued, in the caller's thread; otherwise one background thread works
    through the queue, yielding while the live path has unconfirmed tracks.
    """

    MAX_YIELD_S = 2.0   # never yield longer than this in a row: the queue must drain

    def __init__(self, cfg: Config, detector: Detector | None, embedder: Embedder | None,
                 store: GalleryStore, on_outcome, sync: bool = False, live_busy=None):
        self.cfg = cfg
        self.detector, self.embedder, self.store = detector, embedder, store
        self.on_outcome = on_outcome
        self.sync = sync
        self.live_busy = live_busy or (lambda: 0)
        self.rescan_on = cfg.on("rescan")
        self.buffer = FrameBuffer(cfg) if self.rescan_on else None
        self.windows = WindowTracker(cfg, self.buffer, self.submit) if self.rescan_on else None
        if self.buffer is not None:
            self.buffer.on_pressure = self._on_pressure
        self._lock = threading.RLock()   # re-entrant: closing a window inside observe() submits a job
        self._jobs: collections.deque = collections.deque()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.running_job = None
        self.queue_peak = 0
        self.dropped: list[dict] = []          # dropped passes: never silent
        self.outcomes: list[JobOutcome] = []
        self.busy_since: float | None = None   # wall time the queue last became non-empty
        self.drain_times: list[float] = []     # seconds from non-empty to empty again
        self.jobs_done = 0
        self.yielded_s = 0.0                   # total time spent pausing for the live path

    # ------------------------------------------------------------ lifecycle

    def start(self) -> "SecondLook":
        if self.buffer is not None and not self.sync:
            self.buffer.start()
        if not self.sync:
            self._thread = threading.Thread(target=self._run, name="second-look", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self.buffer is not None:
            self.buffer.stop()
        if self._thread:
            self._thread.join(timeout=5)

    # ------------------------------------------------------------ inputs

    def push_frame(self, frame) -> None:
        """Capture thread: every captured frame (never blocks)."""
        if self.buffer is not None:
            self.buffer.push(frame)

    def add_frame_sync(self, image, ts: float, index: int) -> None:
        if self.buffer is not None:
            self.buffer.add(image, ts, index)

    def observe(self, result: FrameResult) -> None:
        """Vision thread: one processed frame's results (window triggers, end jobs)."""
        for e in result.events:
            if e.type == "track_end" and e.end_job is not None:
                self.submit(EndJobItem(e.end_job, result.ts))
        if self.windows is not None:
            with self._lock:
                self.windows.observe(result)

    def flush(self) -> None:
        if self.windows is not None:
            with self._lock:
                self.windows.flush()

    def submit(self, job) -> None:
        if self.sync:
            self._process(job)
            return
        with self._lock:
            if job.kind == "end" and self.buffer is not None:
                self.buffer.extra_bytes += job.nbytes
            if not self._jobs and self.running_job is None:
                self.busy_since = time.monotonic()
            self._jobs.append(job)
            self.queue_peak = max(self.queue_peak, len(self._jobs))
        self._wake.set()

    # ------------------------------------------------------------ memory pressure

    def _on_pressure(self) -> bool:
        """Free memory by dropping ONE whole job. Returns False if nothing could be dropped."""
        with self._lock:
            victim = next((j for j in self._jobs if j.kind == "window"), None)
            if victim is not None:
                self._jobs.remove(victim)
                self._record_drop(victim.start, victim.end, "memory limit: queued job dropped")
                self.buffer.unpin(victim.frames)
                return True
            if self.windows is not None and self.windows.open is not None:
                span = self.windows.drop_open()
                self._record_drop(span[0], span[1], "memory limit: open window dropped")
                return True
        return False

    def _record_drop(self, start: float, end: float, reason: str) -> None:
        self.dropped.append({"start": round(start, 2), "end": round(end, 2), "reason": reason})
        log.warning("second look: DROPPED pass %.2f-%.2f s (%s)", start, end, reason)

    # ------------------------------------------------------------ processing

    def _pause(self) -> None:
        """Yield while the live path has unconfirmed tracks, but never for long."""
        if self.sync or not self.cfg.rescan.yield_while_live:
            return
        t0 = time.monotonic()
        while self.live_busy() and time.monotonic() - t0 < self.MAX_YIELD_S and not self._stop.is_set():
            time.sleep(0.02)
        self.yielded_s += time.monotonic() - t0

    def _process(self, job) -> JobOutcome:
        self.running_job = job
        yielded_before = self.yielded_s
        try:
            if job.kind == "end":
                out = run_end_job(job.job, self.embedder, self.store, self.cfg)
                out.queued_at = job.queued_at
            else:
                out = rescan_job(job, self.detector, self.embedder, self.store, self.cfg, self._pause)
        finally:
            if job.kind == "window" and self.buffer is not None:
                self.buffer.unpin(job.frames)
            elif job.kind == "end" and self.buffer is not None and not self.sync:
                with self._lock:
                    self.buffer.extra_bytes -= job.nbytes
            self.running_job = None
        self.outcomes.append(out)
        self.jobs_done += 1
        # One line per job, so a second look that names nobody is visible too.
        names = self.store.get().names
        verdict = ", ".join(names.get(c.person_id, "?") for c in out.checkins) or "no one named"
        log.info("second look: %s job %.1f-%.1f s (%.1f s of video, %s): %d frames, %d embeds -> %s; "
                 "took %.1f s (%.1f s paused for live), %d still queued",
                 job.kind, out.start, out.end, out.end - out.start,
                 ",".join(getattr(job, "triggers", []) or ["track end"]),
                 out.frames, out.embeds, verdict, out.process_s,
                 self.yielded_s - yielded_before, len(self._jobs))
        if self.on_outcome is not None:
            self.on_outcome(out)
        return out

    def _run(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                job = self._jobs.popleft() if self._jobs else None
                if job is not None:
                    self.running_job = job
            if job is None:
                self._wake.wait(timeout=0.5)
                self._wake.clear()
                continue
            try:
                self._process(job)
            except Exception:  # noqa: BLE001 - one bad job must not stop the worker
                log.exception("second look job failed")
                self.running_job = None
            with self._lock:
                if not self._jobs and self.busy_since is not None:
                    self.drain_times.append(time.monotonic() - self.busy_since)
                    self.busy_since = None

    def stats(self) -> dict:
        with self._lock:
            s = {"queue": len(self._jobs), "queue_peak": self.queue_peak,
                 "running": self.running_job is not None, "jobs_done": self.jobs_done,
                 "dropped_passes": list(self.dropped),
                 "drain_s_max": round(max(self.drain_times), 2) if self.drain_times else None,
                 "drain_s_last": round(self.drain_times[-1], 2) if self.drain_times else None}
        if self.buffer is not None:
            s["buffer"] = self.buffer.stats()
        return s
