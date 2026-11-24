"""M1 smoke test: load the face models and embed InsightFace's sample images.

Run:  uv run python scripts/check_models.py

Checks that
  * the detector finds faces in the bundled sample photo 't1' (a group photo),
  * every embedding has unit length,
  * a face scores higher against its own mirror image than against any other face.
"""

import sys
import time

import cv2
import numpy as np

from crabcam.config import load_config
from crabcam.models import embed_face, load_models


def main() -> int:
    cfg = load_config()
    t0 = time.perf_counter()
    detector, embedder = load_models(cfg)
    print(f"models loaded in {time.perf_counter() - t0:.1f}s: "
          f"{detector.name} + {embedder.name}")

    import insightface.data

    img = insightface.data.get_image("t1")  # BGR, as OpenCV loads it
    faces = detector.detect(img)
    print(f"t1: {img.shape[1]}x{img.shape[0]}, {len(faces)} faces detected")
    if len(faces) < 2:
        print("FAIL: expected several faces in t1")
        return 1

    vecs = np.stack([embed_face(embedder, img, f.kps) for f in faces])
    norms = np.linalg.norm(vecs, axis=1)
    print(f"embedding norms: min {norms.min():.4f} max {norms.max():.4f}")

    mirror = cv2.flip(img, 1)
    mirror_faces = detector.detect(mirror)
    ok = True
    for i, f in enumerate(faces):
        # The mirrored face's box centre is reflected around the image centre.
        cx = img.shape[1] - (f.bbox[0] + f.bbox[2]) / 2
        cy = (f.bbox[1] + f.bbox[3]) / 2
        mf = min(mirror_faces, key=lambda m: abs((m.bbox[0] + m.bbox[2]) / 2 - cx)
                 + abs((m.bbox[1] + m.bbox[3]) / 2 - cy))
        mv = embed_face(embedder, mirror, mf.kps)
        self_score = float(vecs[i] @ mv)
        others = [float(vecs[i] @ vecs[j]) for j in range(len(faces)) if j != i]
        best_other = max(others)
        flag = "ok" if self_score > best_other else "FAIL"
        ok &= self_score > best_other
        print(f"face {i}: mirror {self_score:.3f}  best other {best_other:.3f}  {flag}")

    if not np.allclose(norms, 1.0, atol=1e-3):
        print("FAIL: embeddings are not unit length")
        return 1
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
