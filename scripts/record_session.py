"""Record an evaluation session: raw camera video plus a pass log from keypresses.

    uv run python scripts/record_session.py --session data/sessions/S1 \\
        --people "Alex,Ben,Cara" --visitors "Visitor 1,Visitor 2"

Keys in the preview window:
    1-9      select a person (the list is shown on screen; visitors come after the roster)
    s        start a STANDING pass for the selected person
    a        start an APPROACHING pass
    l / r    start a CROSSING pass, glancing at the camera, walking LEFT / RIGHT
    j / k    start a CROSSING pass in SUSTAINED PROFILE, walking LEFT / RIGHT
    w        start a SIDEWAYS walk-by pass (older type, no direction)
    space    end the current pass
Left / right are as seen in the camera image (left = towards the image's left edge).
    q / Esc  stop recording
A visitor's pass is always logged with type "visitor".

Writes <session>/<clip>.avi (raw frames, MJPG, nothing drawn on them) and
<session>/<clip>_passes.csv with columns who,type,start,end,direction. Times are seconds
on the video's own timeline (frame number / fps), which is what eval_clips.py replays.

Put each enrolled person's phone photo in <session>/enroll/<Name>.jpg.

A pass log can also be written by hand afterwards (same four columns). Check it:
    uv run python scripts/record_session.py --check-log data/sessions/S1/clip_passes.csv \\
        --video data/sessions/S1/clip.avi

For testing without a camera or a person, replay a video and script the keys:
    uv run python scripts/record_session.py --session data/_test/rec --people A,B \\
        --source data/synthetic/standard.mp4 --no-window --keys "0.5:1 0.5:s 3.0:space"
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

from crabcam.capture import open_camera
from crabcam.evaluation import read_pass_log

# key -> (pass type, direction)
PASS_KEYS = {"s": ("standing", ""), "a": ("approaching", ""), "w": ("sideways", ""),
             "l": ("crossing_glance", "left"), "r": ("crossing_glance", "right"),
             "j": ("crossing_profile", "left"), "k": ("crossing_profile", "right")}


def check_log(log: Path, video: Path | None) -> int:
    passes = read_pass_log(log)   # raises with a line number on a bad row
    duration = None
    if video:
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        cap.release()
    problems = 0
    for p in passes:
        if duration is not None and p.end > duration + 0.5:
            print(f"  ! {p.who} {p.type} ends at {p.end}s, after the video ends ({duration:.1f}s)")
            problems += 1
    counts: dict[str, int] = {}
    for p in passes:
        counts[p.type] = counts.get(p.type, 0) + 1
    print(f"{log}: {len(passes)} passes " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
          + (f"; video {duration:.1f}s" if duration else ""))
    return 1 if problems else 0


def parse_keys(spec: str) -> list[tuple[float, str]]:
    """'0.5:1 0.5:s 3:space' -> [(0.5, '1'), (0.5, 's'), (3.0, ' ')]"""
    out = []
    for token in spec.split():
        t, key = token.split(":", 1)
        out.append((float(t), " " if key == "space" else key))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", type=Path, help="session folder, e.g. data/sessions/S1")
    ap.add_argument("--people", default="", help="comma-separated enrolled names")
    ap.add_argument("--visitors", default="", help="comma-separated visitor labels")
    ap.add_argument("--source", default="0", help="camera index or a video file (for testing)")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--exposure", type=float, help="manual exposure (driver units, e.g. -8 on Windows)")
    ap.add_argument("--clip", help="clip name (default: timestamp)")
    ap.add_argument("--no-window", action="store_true", help="no preview window (use with --keys)")
    ap.add_argument("--keys", default="", help="scripted keypresses 'seconds:key ...' for testing")
    ap.add_argument("--seconds", type=float, help="stop after this many seconds")
    ap.add_argument("--check-log", type=Path, help="validate a pass log (e.g. written by hand) and exit")
    ap.add_argument("--video", type=Path, help="with --check-log: the clip it belongs to")
    args = ap.parse_args()

    if args.check_log:
        return check_log(args.check_log, args.video)
    if not args.session:
        ap.error("--session is required when recording")

    roster = [p.strip() for p in args.people.split(",") if p.strip()]
    visitors = [v.strip() for v in args.visitors.split(",") if v.strip()]
    names = roster + visitors
    if not names:
        ap.error("give at least one name with --people or --visitors")
    if len(names) > 9:
        ap.error("at most 9 names per recording (keys 1-9); record in batches")

    is_camera = args.source.isdigit()
    if is_camera:
        cap, backend = open_camera(int(args.source), args.width, args.height, "MJPG", 30)
        if cap is None:
            print("Could not open the camera.", file=sys.stderr)
            return 1
        if args.exposure is not None:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            cap.set(cv2.CAP_PROP_EXPOSURE, args.exposure)
    else:
        cap = cv2.VideoCapture(args.source)
    ok, frame = cap.read()
    if not ok:
        print("No frames from the source.", file=sys.stderr)
        return 1

    # Measure the real frame rate for 2 s, so the file's timeline matches reality.
    if is_camera:
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < 2.0:
            n += cap.read()[0]
        fps = max(1.0, n / (time.perf_counter() - t0))
    else:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"Recording at {frame.shape[1]}x{frame.shape[0]}, {fps:.1f} fps")

    args.session.mkdir(parents=True, exist_ok=True)
    clip = args.clip or datetime.now().strftime("clip_%Y%m%d_%H%M%S")
    video_path = args.session / f"{clip}.avi"
    log_path = args.session / f"{clip}_passes.csv"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), fps,
                             (frame.shape[1], frame.shape[0]))
    scripted = parse_keys(args.keys)

    selected, current, rows, index = 0, None, [], 0
    while True:
        if index > 0:
            ok, frame = cap.read()
            if not ok:
                break
        writer.write(frame)                       # the raw frame, nothing drawn on it
        t = index / fps
        index += 1

        keys = []
        while scripted and scripted[0][0] <= t:
            keys.append(scripted.pop(0)[1])
        if not args.no_window:
            preview = cv2.resize(frame, (960, int(960 * frame.shape[0] / frame.shape[1])))
            for i, name in enumerate(names):
                colour = (0, 200, 255) if i == selected else (220, 220, 220)
                tag = " (visitor)" if name in visitors else ""
                cv2.putText(preview, f"{i + 1}: {name}{tag}", (10, 25 + 22 * i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
            status = f"REC {t:6.1f}s  " + (f"PASS: {current[0]} {current[1]}" if current else "no pass")
            cv2.putText(preview, status, (10, preview.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 255) if current else (200, 200, 200), 2)
            cv2.imshow("CrabCam recorder (s/a/l/r/j/k start, space end, q quit)", preview)
            k = cv2.waitKey(1) & 0xFF
            if k != 255:
                keys.append(chr(k) if k != 27 else "q")

        stop = False
        for k in keys:
            if k.isdigit() and 1 <= int(k) <= len(names):
                selected = int(k) - 1
            elif k in PASS_KEYS:
                if current:                      # a new pass ends the open one
                    rows.append((*current[:3], t, current[3]))
                who = names[selected]
                kind, direction = PASS_KEYS[k]
                current = (who, "visitor" if who in visitors else kind, t, direction)
                print(f"  {t:7.2f}s start {current[1]} {direction} pass: {who}")
            elif k == " " and current:
                rows.append((*current[:3], t, current[3]))
                print(f"  {t:7.2f}s end")
                current = None
            elif k == "q":
                stop = True
        if stop or (args.seconds and t >= args.seconds):
            break
        if not is_camera and args.no_window and not scripted and current is None and args.seconds is None:
            pass  # replaying a file: keep going to the end

    if current:
        rows.append((*current[:3], index / fps, current[3]))
    writer.release()
    cap.release()
    if not args.no_window:
        cv2.destroyAllWindows()
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["who", "type", "start", "end", "direction"])
        for who, kind, start, end, direction in rows:
            w.writerow([who, kind, f"{start:.2f}", f"{end:.2f}", direction])
    print(f"Wrote {video_path} ({index} frames, {index / fps:.1f}s) and {log_path} ({len(rows)} passes)")
    return check_log(log_path, video_path)


if __name__ == "__main__":
    sys.exit(main())
