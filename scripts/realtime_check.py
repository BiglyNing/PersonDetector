"""Run the REAL threads (capture, vision, second look) on a clip paced at its own fps,
and measure what the offline replays can only simulate.

    uv run python scripts/realtime_check.py --clip data/synthetic/sideways/sideways.mp4 --enroll data/synthetic/sideways/enroll --profile baseline
    uv run python scripts/realtime_check.py --clip data/synthetic/sideways/sideways.mp4 --enroll data/synthetic/sideways/enroll --profile upgraded

Measures, on this machine:
  * capture fps (the file is paced like a camera) and whether the frame buffer got EVERY
    captured frame (capture never falls behind for the second look);
  * processed (live) fps and detector ms per frame;
  * preview responsiveness (new annotated JPEGs per second) and upload responsiveness
    (time to analyze an enrollment photo while everything runs);
  * every check-in, live or late, scored against the pass log; late delays after the
    person left; queue peak, drain times and dropped passes.

Uses a fresh database under data/_realtime/ (deleted afterwards unless --keep).
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import threading
import time
from pathlib import Path

from crabcam.config import PROJECT_ROOT, config_from_dict, load_config
from crabcam.evaluation import ReplayResult, read_pass_log, score, summarize
from crabcam.runtime import CrabCam


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", type=Path, required=True)
    ap.add_argument("--passes", type=Path)
    ap.add_argument("--enroll", type=Path, required=True)
    ap.add_argument("--profile", choices=["baseline", "upgraded"], default="baseline")
    ap.add_argument("--drain-timeout", type=float, default=90.0, help="max seconds to wait for the queue after the clip")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--rescan-threads", type=int, help="override rescan.threads")
    ap.add_argument("--find-stride", type=int, help="override rescan.find_stride")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    base = load_config()
    run_dir = PROJECT_ROOT / "data" / "_realtime" / f"{args.profile}_{int(time.time())}"
    cfg = config_from_dict({"profile": args.profile, "paths": {"data_dir": str(run_dir)}})
    cfg.camera, cfg.detector, cfg.decision, cfg.quality = base.camera, base.detector, base.decision, base.quality
    cfg.camera.loop_video = False
    if args.rescan_threads:
        cfg.rescan.threads = args.rescan_threads
    if args.find_stride:
        cfg.rescan.find_stride = args.find_stride
    app = CrabCam(cfg, source=str(args.clip))
    for photo in sorted(args.enroll.iterdir()):
        if photo.suffix.lower() in (".jpg", ".jpeg", ".png"):
            name = photo.stem.split("__")[0]
            existing = {v: k for k, v in app.store.get().names.items()}
            app.enroller.enroll(photo.read_bytes(), None if name in existing else name,
                                add_to_person=existing.get(name), allow_duplicate=True)
    msgs: list[dict] = []
    lock = threading.Lock()

    def on_checkin(m):
        with lock:
            msgs.append(dict(m))

    app.on_checkin = on_checkin
    probe = next(p for p in sorted(args.enroll.iterdir()) if p.suffix.lower() in (".jpg", ".png"))
    print(f"profile {args.profile}: switches on = {[k for k, v in cfg.switches().items() if v]}", flush=True)
    t_start = time.monotonic()
    app.start()
    cap_fps, proc_fps, det_ms, preview_rates, analyze_ms = [], [], [], [], []
    emb_ms, total_ms = [], []
    last_seq, last_t = app.preview_seq, time.monotonic()
    next_upload = t_start + 5.0
    while app._vision_thread.is_alive():
        time.sleep(0.5)
        now = time.monotonic()
        if app.grabber and app.grabber.measured_fps:
            cap_fps.append(app.grabber.measured_fps)
        if app.fps_processed:
            proc_fps.append(app.fps_processed)
        if app.last_timings.get("detect"):
            det_ms.append(app.last_timings["detect"])
            total_ms.append(app.last_timings.get("total", 0.0))
        if app.last_timings.get("embedded"):
            emb_ms.append(app.last_timings["embed"] / app.last_timings["embedded"])
        preview_rates.append((app.preview_seq - last_seq) / (now - last_t))
        last_seq, last_t = app.preview_seq, now
        if now >= next_upload:      # an "upload" while everything runs: analyze a photo
            t0 = time.perf_counter()
            app.enroller.analyze(probe.read_bytes())
            analyze_ms.append((time.perf_counter() - t0) * 1000)
            next_upload = now + 5.0
    clip_end = time.monotonic()
    # The clip is over: wait for the second look to drain.
    sl = app.second_look
    while sl is not None and time.monotonic() - clip_end < args.drain_timeout:
        st = sl.stats()
        if st["queue"] == 0 and not st["running"]:
            break
        time.sleep(0.5)
    drained_after = time.monotonic() - clip_end
    stats = sl.stats() if sl is not None else {}
    frames_captured = None
    if sl is not None and sl.buffer is not None:
        b = sl.buffer.stats()
        frames_captured = b["frames_in"] + b["encode_dropped"]
    app.stop()

    # Score: live check-ins by their stream time; late ones by when the person was seen.
    checkins = []
    rows = set()
    for m in msgs:
        late = m["type"] == "late_checkin"
        seen = m.get("seen_ts") if late else m["ts"]
        checkins.append({"ts": seen, "done_ts": m["ts"], "name": m["name"], "track_id": m.get("track_id", -1),
                         "score": m.get("score"), "new_row": m["name"] not in rows, "late": late})
        rows.add(m["name"])
    passes = read_pass_log(args.passes or args.clip.with_name(args.clip.stem + "_passes.csv"))
    rr = ReplayResult(checkins, [], sorted(app.store.get().names.values()))
    outcomes, outside = score(passes, rr)
    s = summarize(outcomes, rr, outside)
    med = lambda xs: round(statistics.median(xs), 1) if xs else None  # noqa: E731
    report = {
        "profile": args.profile, "clip": str(args.clip),
        "rescan_threads": cfg.rescan.threads, "find_stride": cfg.rescan.find_stride,
        "capture_fps_median": med(cap_fps), "processed_fps_median": med(proc_fps),
        "detect_ms_median": med(det_ms), "embed_ms_per_face_median": med(emb_ms),
        "frame_total_ms_median": med(total_ms), "preview_fps_median": med(preview_rates[2:]),
        "upload_analyze_ms": [round(x) for x in analyze_ms],
        "buffer_frames_received": frames_captured, "second_look": stats,
        "drained_after_clip_s": round(drained_after, 1),
        "correct": s["correct"], "enrolled_passes": s["enrolled_passes"], "wrong_names": s["wrong_names"],
        "visitor_false": s["visitor_false_checkins"], "visitor_passes": s["visitor_passes"],
        "by_type": {k: f"{v['correct']} of {v['passes']}" + (f" ({v['late']} late)" if v.get("late") else "")
                    for k, v in s["by_type"].items() if v["passes"]},
        "time_to_name_median": s["time_to_checkin_median"], "time_to_name_worst": s["time_to_checkin_worst"],
        "late_n": s["late_checkins"], "late_delay_median": s["late_delay_median"],
        "late_delay_worst": s["late_delay_worst"],
        "standing_times": [round(o.time_to_checkin, 2) for o in outcomes if o.type == "standing" and o.time_to_checkin is not None],
        "per_pass": [(o.who, o.key, round(o.start, 1), o.result, o.late,
                      None if o.time_to_checkin is None else round(o.time_to_checkin, 2)) for o in outcomes],
    }
    print(json.dumps(report, indent=1, default=str))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    if not args.keep:
        shutil.rmtree(run_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
