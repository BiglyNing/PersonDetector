"""Shared fixtures for tests that need the real models and synthetic video.

Face images and video stay under data/ (never in tests/): fixtures write to
data/_test/. The models (buffalo_l) download once into models/ on first use.
"""

from __future__ import annotations

import shutil
import uuid

import cv2
import pytest

from crabcam.config import PROJECT_ROOT, config_from_dict, load_config
from crabcam.synth import Pass, extract_sample_faces, make_enroll_photo, render_clip, write_pass_log

TEST_ROOT = PROJECT_ROOT / "data" / "_test"

# A short clip for integration tests: A stands, visitor E stands, A walks past.
SHORT_PASSES = [
    Pass("A", "standing", 1.5, gap_after=0.8, face_px=150),
    Pass("E", "standing", 1.5, gap_after=0.8, face_px=150),
    Pass("A", "sideways", 2.0, gap_after=0.5, face_px=120, blur_px=3),
]


@pytest.fixture(scope="session")
def models():
    from crabcam.models import load_models

    return load_models(load_config())


@pytest.fixture(scope="session")
def synth(models):
    """Face patches, enrollment photos and a short clip built from InsightFace's sample photo."""
    root = TEST_ROOT / "synthetic"
    detector = models[0]
    faces = extract_sample_faces(detector, root / "faces")
    patches = {k: cv2.imread(str(v)) for k, v in faces.items()}
    enroll = {}
    for name, patch in patches.items():
        path = root / "enroll" / f"{name}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), make_enroll_photo(patch))
        enroll[name] = path
    clip = root / "short.mp4"
    rows = render_clip(clip, SHORT_PASSES, patches, fps=30, size=(960, 540))
    passes = root / "short_passes.csv"
    write_pass_log(passes, rows, roster=["A", "B", "C", "D"])
    return {"enroll": enroll, "clip": clip, "passes": passes, "patches": patches, "root": root}


@pytest.fixture
def data_dir():
    d = TEST_ROOT / "runs" / uuid.uuid4().hex[:10]
    d.mkdir(parents=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def make_app(models, data_dir):
    """Build a CrabCam app on a fresh data dir, without starting its threads."""
    from crabcam.runtime import CrabCam

    apps = []

    def make(source: str = "none", profile: str = "baseline", subdir: str | None = None, **decision):
        where = data_dir / subdir if subdir else data_dir   # subdir: a second, separate app
        cfg = config_from_dict({"paths": {"data_dir": str(where)}, "profile": profile})
        for k, v in decision.items():
            setattr(cfg.decision, k, v)
        app = CrabCam(cfg, source=source, models=models)
        apps.append(app)
        return app

    yield make
    for app in apps:
        app.db.close()
