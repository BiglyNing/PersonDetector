"""Enrollment and "Who is this?": from an uploaded photo to a gallery entry.

    upload -> normalize (EXIF rotation, HEIC, resize) -> detect + pick a face
           -> quality warnings -> align + embed (photo and its mirror, averaged)
           -> duplicate check -> save to SQLite -> swap the in-memory gallery

Enrollment ONLY enrolls. Nothing in this module writes attendance. After the
swap, the engine notices the new gallery version and re-matches people already
in view; any check-in still has to pass the normal confirmation rule.

"Who is this?" (identify) runs the same steps up to the embedding, then matches
instead of saving. It writes nothing at all.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import Config
from .db import Database
from .decide import vote
from .gallery import Gallery, GalleryStore
from .models import Detector, Embedder, Face, align_face, embed_with_mirror
from .quality import assess

# HEIC support (iPhone photos): registering the plugin teaches Pillow to open them.
try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIC_SUPPORTED = True
except ImportError:  # pragma: no cover - pillow-heif is a dependency
    HEIC_SUPPORTED = False

MAX_SIDE = 1600   # shrink huge phone photos; a face needs far fewer pixels than this

# Enrollment warnings are stricter than the live gate: the enrolled photo is the
# reference every future match is compared against. They warn, never block.
WARN_FACE_PX = 80
WARN_SHARPNESS = 60.0
WARN_YAW_DEG = 25.0
WARN_DET_SCORE = 0.6


class EnrollError(Exception):
    def __init__(self, code: str, message: str, extra: dict | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.extra = extra or {}


@dataclass
class FaceInfo:
    index: int
    bbox: list[float]
    score: float          # detector confidence
    size: float           # shorter side of the box, pixels
    quality: float        # 0..1 quality score (see quality.py)
    warnings: list[str]


@dataclass
class Analysis:
    image: np.ndarray                 # normalized BGR image
    faces: list[Face]
    infos: list[FaceInfo]
    default_index: int                # largest face

    def to_json(self, preview_width: int = 640) -> dict:
        """Boxes plus a small JPEG preview, so the UI can let the user pick a face."""
        h, w = self.image.shape[:2]
        scale = min(1.0, preview_width / w)
        preview = cv2.resize(self.image, None, fx=scale, fy=scale) if scale < 1 else self.image
        ok, buf = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return {
            "width": w, "height": h,
            "preview": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode(),
            "preview_scale": scale,
            "default_index": self.default_index,
            "faces": [vars(i) for i in self.infos],
        }


def decode_image(data: bytes, max_side: int = MAX_SIDE) -> np.ndarray:
    """Bytes of a JPEG/PNG/HEIC file -> upright BGR image no larger than max_side."""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise EnrollError("not_an_image",
                          "Couldn't read that file as a photo. Use a JPEG, PNG or HEIC image.") from exc
    # Phones often store rotation only in EXIF; apply it, or a sideways face is missed.
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def face_warnings(q) -> list[str]:
    """Plain-language warnings for an enrollment photo (they never block it)."""
    warnings = []
    if q.size < WARN_FACE_PX:
        warnings.append(f"The face is small ({q.size:.0f} px). A closer photo will match better.")
    if q.sharpness < WARN_SHARPNESS:
        warnings.append("The photo looks blurry.")
    if abs(q.yaw_deg) > WARN_YAW_DEG:
        warnings.append(f"The head is turned (~{abs(q.yaw_deg):.0f} degrees). A front-facing photo works best.")
    if q.det_score < WARN_DET_SCORE:
        warnings.append("The face is hard to see (low detector confidence).")
    return warnings


def crop_to_data_url(crop: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", crop)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def load_gallery(db: Database, embedder: Embedder) -> Gallery:
    """Build the gallery for the current model from SQLite.

    Templates made with a different model are re-embedded from their stored
    aligned crops (vectors from different models can't be compared).
    """
    rows = db.templates()
    current = {r["crop_path"] for r in rows if r["model"] == embedder.name}
    for r in rows:
        if r["model"] != embedder.name and r["crop_path"] not in current:
            crop = cv2.imread(str(db.abs_path(r["crop_path"])))
            if crop is None:
                continue
            vec = embed_with_mirror(embedder, crop)
            db.add_template_vector(r["person_id"], vec, embedder.name, r["crop_path"],
                                   r["source"], r["quality"])
            current.add(r["crop_path"])
    rows = db.templates(model=embedder.name)
    return Gallery.from_rows([(r["person_id"], r["name"], r["vector"]) for r in rows],
                             model=embedder.name, dim=embedder.dim)


@dataclass
class EnrollResult:
    person_id: int
    name: str
    template_id: int
    face_index: int
    warnings: list[str] = field(default_factory=list)
    crop: str = ""            # data URL of the aligned crop: what the model sees
    num_people: int = 0


class Enroller:
    def __init__(self, cfg: Config, detector: Detector, embedder: Embedder,
                 store: GalleryStore, db: Database):
        self.cfg, self.detector, self.embedder = cfg, detector, embedder
        self.store, self.db = store, db

    # ------------------------------------------------------------ shared steps

    def analyze(self, data: bytes) -> Analysis:
        img = decode_image(data)
        # Use the raw detector (no doorway crop): an upload is not a camera frame.
        detector = getattr(self.detector, "inner", self.detector)
        faces = detector.detect(img)
        if not faces:
            raise EnrollError("no_face", "No face found in this photo. Try a clear, front-facing "
                              "photo where the face is well lit and not cut off.")
        infos = []
        for i, f in enumerate(faces):
            q = assess(f, align_face(img, f.kps), self.cfg.quality)
            infos.append(FaceInfo(i, [float(x) for x in f.bbox], f.score, f.size,
                                  round(q.score, 3), face_warnings(q)))
        default = max(range(len(faces)), key=lambda i: faces[i].area)
        return Analysis(img, faces, infos, default)

    def _embed(self, analysis: Analysis, face_index: int | None) -> tuple[int, np.ndarray, np.ndarray]:
        idx = analysis.default_index if face_index is None else int(face_index)
        if not 0 <= idx < len(analysis.faces):
            raise EnrollError("bad_face_index", f"There is no face number {idx} in this photo.")
        crop = align_face(analysis.image, analysis.faces[idx].kps)
        return idx, crop, embed_with_mirror(self.embedder, crop)

    def find_duplicate(self, vec: np.ndarray, exclude: int | None = None) -> dict | None:
        """Is this face already enrolled? Returns the best match above the duplicate threshold."""
        scores = self.store.get().person_scores(vec)
        scores.pop(exclude, None)
        if not scores:
            return None
        pid, s = max(scores.items(), key=lambda kv: kv[1])
        if s < self.cfg.decision.duplicate_threshold:
            return None
        return {"person_id": pid, "name": self.store.get().names.get(pid), "score": round(s, 3)}

    # ----------------------------------------------------------------- enroll

    def enroll(self, data: bytes, name: str | None = None, face_index: int | None = None,
               add_to_person: int | None = None, allow_duplicate: bool = False,
               source: str = "upload", angled: bool = False) -> EnrollResult:
        """Add a new person (or another photo of an existing one). Writes no attendance.

        ``source`` records where the photo came from: "upload" or "camera".
        ``angled`` (switch angled_enrollment): an extra photo with the head turned on
        purpose, added to an existing person. Its "head is turned" warning is dropped,
        and it is refused if it looks more like someone else than like that person.
        """
        if angled and not self.cfg.on("angled_enrollment"):
            raise EnrollError("switched_off", "Angled photos are off (sideways.angled_enrollment).")
        if angled and add_to_person is None:
            raise EnrollError("no_person", "An angled photo is added to someone already enrolled.")
        if add_to_person is None and not (name or "").strip():
            raise EnrollError("no_name", "Please type the person's name.")
        analysis = self.analyze(data)
        idx, crop, vec = self._embed(analysis, face_index)
        warnings = analysis.infos[idx].warnings
        if angled:
            warnings = [w for w in warnings if "head is turned" not in w]
            source = "upload_angled"

        if add_to_person is not None:
            person = self.db.get_person(add_to_person)
            if person is None:
                raise EnrollError("no_person", "That person no longer exists.")
            pid, pname = person["id"], person["name"]
            if angled and not allow_duplicate:
                # A turned face matches less well; a template that looks MORE like someone
                # else would hand that person this person's walk-bys. Refuse it.
                scores = self.store.get().person_scores(vec)
                mine = scores.pop(pid, -1.0)
                if scores:
                    other, s = max(scores.items(), key=lambda kv: kv[1])
                    if s >= self.cfg.decision.duplicate_threshold and s > mine:
                        raise EnrollError("looks_like_other",
                                          f"This photo looks more like {self.store.get().names.get(other)} "
                                          f"({s:.2f}) than like {pname} ({mine:.2f}). Not added.",
                                          {"other": other, "score": round(s, 3), "own": round(mine, 3)})
        else:
            dup = None if allow_duplicate else self.find_duplicate(vec)
            if dup:
                raise EnrollError("duplicate",
                                  f"This looks like {dup['name']} (score {dup['score']:.2f}), who "
                                  "is already enrolled. Add it as another photo of them?",
                                  {"duplicate": dup, "face_index": idx})
            pname = name.strip()
            pid = self.db.add_person(pname)

        tid = self.db.add_template(pid, vec, self.embedder.name, crop, source,
                                   analysis.infos[idx].quality)
        # Copy-on-write swap: the vision thread sees either the old or the new gallery.
        g = self.store.update(lambda old: old.with_template(pid, pname, vec))
        return EnrollResult(pid, pname, tid, idx, warnings, crop_to_data_url(crop), g.num_people)

    def add_crop(self, person_id: int, crop: np.ndarray, source: str = "review") -> int:
        """Review page: a human clicked "Add this crop to <name>". Never automatic."""
        person = self.db.get_person(person_id)
        if person is None:
            raise EnrollError("no_person", "That person no longer exists.")
        crop = cv2.resize(crop, (112, 112)) if crop.shape[:2] != (112, 112) else crop
        vec = embed_with_mirror(self.embedder, crop)
        tid = self.db.add_template(person_id, vec, self.embedder.name, crop, source)
        self.store.update(lambda old: old.with_template(person_id, person["name"], vec))
        return tid

    def delete_person(self, person_id: int) -> None:
        self.db.delete_person(person_id)
        self.store.update(lambda old: old.without_person(person_id))

    def rename_person(self, person_id: int, name: str) -> None:
        if not name.strip():
            raise EnrollError("no_name", "Name can't be empty.")
        self.db.rename_person(person_id, name)
        new_name = name.strip()

        def change(old: Gallery) -> Gallery:
            names = dict(old.names)
            names[person_id] = new_name
            return Gallery(old.matrix, old.person_ids, names, old.model, old.version)

        self.store.update(change)

    # -------------------------------------------------------------- identify

    def identify(self, data: bytes) -> dict:
        """"Who is this?": match every face in the photo. Reads only; writes nothing."""
        analysis = self.analyze(data)
        gallery = self.store.get()
        d = self.cfg.decision
        results = []
        for i, f in enumerate(analysis.faces):
            crop = align_face(analysis.image, f.kps)
            vec = embed_with_mirror(self.embedder, crop)
            v = vote(vec, gallery, d.t_abs, d.lead)
            scores = sorted(gallery.person_scores(vec).items(), key=lambda kv: -kv[1])[:3]
            results.append({
                "index": i,
                "bbox": [float(x) for x in f.bbox],
                "match": gallery.names.get(v.person_id) if v.person_id is not None else None,
                "person_id": v.person_id,
                "reason": v.reason,
                "best": v.best, "runner_up": v.runner_up, "lead": v.lead,
                "top": [{"person_id": p, "name": gallery.names.get(p), "score": round(s, 3)}
                        for p, s in scores],
                "warnings": analysis.infos[i].warnings,
                "crop": crop_to_data_url(crop),
            })
        out = analysis.to_json()
        out["results"] = results
        out["roster_size"] = gallery.num_people
        return out
