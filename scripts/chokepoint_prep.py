"""Turn one ChokePoint sequence into a CrabCam evaluation session (a PROXY, not S1).

ChokePoint (Wong et al., CVPRW 2011; https://arma.sourceforge.net/chokepoint/,
Zenodo record 815657, CC BY-NC 4.0): people walking one at a time through a
portal, filmed by three cameras (800x600, 30 fps), with eye positions as ground truth.

Download first (into data/chokepoint/download/):
    groundtruth.tar.xz and P1E_S1.tar.xz from https://zenodo.org/records/815657

Run:  uv run python scripts/chokepoint_prep.py [--sequence P1E_S1]

Builds data/chokepoint/<sequence>/ with, per camera:
    <seq>_C<n>.avi            the frames as a video
    <seq>_C<n>_passes.csv     one pass per person: first..last ground-truth frame
and enroll/<person>.jpg: ONE photo per enrolled person.

ChokePoint has no separate "clear photo" per person, so the enrollment photo is
cut from the camera the README names as most frontal (C1 for P1E_S1), at the
frame where the person's eyes are furthest apart (closest to the camera). That
camera's own score is therefore optimistic (the enrollment frame is in it);
the other two cameras are the fairer proxy. Roughly a third of the people are
never enrolled and count as visitors.
"""

from __future__ import annotations

import argparse
import csv
import sys
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2

from crabcam.config import PROJECT_ROOT

ROOT = PROJECT_ROOT / "data" / "chokepoint"
FRONTAL = {"P1E_S1": "C1", "P1E_S2": "C2", "P1E_S3": "C3", "P1E_S4": "C1",
           "P1L_S1": "C1", "P1L_S2": "C2", "P1L_S3": "C3", "P1L_S4": "C1"}


def safe_extract(archive: Path, dest: Path) -> None:
    """Extract a downloaded (untrusted) archive; the 'data' filter blocks path tricks."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:*") as t:
        t.extractall(dest, filter="data")


def parse_groundtruth(xml_path: Path) -> dict[str, list[tuple[int, tuple, tuple]]]:
    """person id -> [(frame number, left eye (x, y), right eye (x, y)), ...]"""
    people: dict[str, list] = {}
    for frame in ET.parse(xml_path).getroot().iter("frame"):
        n = int(frame.get("number"))
        for person in frame.iter("person"):
            le, re_ = person.find("leftEye"), person.find("rightEye")
            if le is None or re_ is None:
                continue
            people.setdefault(person.get("id"), []).append(
                (n, (float(le.get("x")), float(le.get("y"))), (float(re_.get("x")), float(re_.get("y")))))
    return people


def frames_of(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.jpg"), key=lambda p: int(p.stem))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequence", default="P1E_S1")
    ap.add_argument("--enroll-fraction", type=float, default=0.65, help="share of people enrolled")
    args = ap.parse_args()
    seq = args.sequence
    dl = ROOT / "download"
    raw = ROOT / "raw"

    # 1. Extract: sequence archive -> one archive per camera -> JPEG frames.
    if not (raw / "groundtruth").exists():
        safe_extract(dl / "groundtruth.tar.xz", raw)
    cams = sorted({p.name.split(".")[0] for p in (raw / "groundtruth").glob(f"{seq}_C*.xml")})
    inner = raw / "archives"
    if not all((raw / "frames" / c).exists() for c in cams):
        safe_extract(dl / f"{seq}.tar.xz", inner)
        for c in cams:
            if not (raw / "frames" / c).exists():
                print(f"extracting {c} ...", flush=True)
                safe_extract(inner / f"{c}.tar.xz", raw / "frames")
    out = ROOT / seq
    out.mkdir(parents=True, exist_ok=True)

    # 2. Ground truth per camera; choose who is enrolled.
    gts = {c: parse_groundtruth(raw / "groundtruth" / f"{c}.xml") for c in cams}
    everyone = sorted(set().union(*[set(g) for g in gts.values()]))
    n_enrolled = round(len(everyone) * args.enroll_fraction)
    enrolled = everyone[:n_enrolled]
    print(f"{seq}: cameras {cams}; {len(everyone)} people, {n_enrolled} enrolled, "
          f"{len(everyone) - n_enrolled} visitors")

    # 3. One video + pass log per camera.
    for c in cams:
        folder = next((raw / "frames").rglob(c))
        frames = frames_of(folder)
        index_of = {int(p.stem): i for i, p in enumerate(frames)}
        video = out / f"{c}.avi"
        if not video.exists():
            first = cv2.imread(str(frames[0]))
            w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30,
                                (first.shape[1], first.shape[0]))
            w.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
            for p in frames:
                w.write(cv2.imread(str(p)))
            w.release()
        with open(out / f"{c}_passes.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["who", "type", "start", "end"])
            for pid, rows in sorted(gts[c].items()):
                idx = [index_of[n] for n, _, _ in rows if n in index_of]
                if not idx:
                    continue
                kind = "approaching" if pid in enrolled else "visitor"
                wr.writerow([pid, kind, f"{min(idx) / 30:.2f}", f"{(max(idx) + 1) / 30:.2f}"])
        print(f"  {c}: {len(frames)} frames -> {video.name}, {len(gts[c])} people with ground truth")

    # 4. Enrollment photos from the most frontal camera, closest frame per person.
    cam = f"{seq}_{FRONTAL.get(seq, 'C1')}"
    folder = next((raw / "frames").rglob(cam))
    enroll = out / "enroll"
    enroll.mkdir(exist_ok=True)
    for pid in enrolled:
        rows = gts[cam].get(pid)
        if not rows:
            print(f"  ! {pid} has no ground truth in {cam}; not enrolled")
            continue
        n, le, re_ = max(rows, key=lambda r: abs(r[1][0] - r[2][0]))
        img = cv2.imread(str(folder / f"{n:08d}.jpg"))
        if img is None:
            img = cv2.imread(str(next(folder.glob(f"*{n}.jpg"))))
        # Cut a generous square around the eyes so the photo shows one face.
        cx, cy = (le[0] + re_[0]) / 2, (le[1] + re_[1]) / 2
        half = max(40.0, abs(le[0] - re_[0]) * 2.2)
        x0, y0 = int(max(0, cx - half)), int(max(0, cy - half * 0.9))
        x1, y1 = int(min(img.shape[1], cx + half)), int(min(img.shape[0], cy + half * 1.5))
        cv2.imwrite(str(enroll / f"{pid}.jpg"), img[y0:y1, x0:x1])
    print(f"  enrollment photos from {cam}: {len(list(enroll.glob('*.jpg')))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
