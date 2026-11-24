"""Command line entry point: ``uv run crabcam``.

    crabcam                               start camera 0 + web UI (same as `crabcam run`)
    crabcam --source clip.mp4             web UI, replaying a video instead of a camera
    crabcam run --source clip.mp4 --headless
                                          no UI; print each check-in as one JSON line
    crabcam enroll --name "Ada" photo.jpg enroll from the command line
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import webbrowser

from .config import load_config


def _add_common(p: argparse.ArgumentParser, default=None) -> None:
    # default=SUPPRESS on subcommands keeps "crabcam --source x run" from being reset to None.
    p.add_argument("--config", default=default,
                   help="path to a config YAML (default: config.yaml, else config.example.yaml)")
    p.add_argument("--source", default=default, help="camera index (0, 1, ...) or a video file path")


def _add_run_options(p: argparse.ArgumentParser, default=None) -> None:
    flag = False if default is None else default
    p.add_argument("--headless", action="store_true", default=flag,
                   help="no web UI; print check-ins as JSON lines")
    p.add_argument("--host", default=default, help="web server host (default from config: 127.0.0.1)")
    p.add_argument("--port", type=int, default=default, help="web server port (default from config: 8000)")
    p.add_argument("--no-browser", action="store_true", default=flag, help="don't open a browser tab")
    p.add_argument("--realtime", action="store_true", default=flag,
                   help="headless: pace a video file in real time instead of every frame")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="crabcam", description="CrabCam attendance camera")
    _add_common(ap)
    _add_run_options(ap)
    sub = ap.add_subparsers(dest="command")

    run = sub.add_parser("run", help="run the camera (with the web UI unless --headless)")
    _add_common(run, argparse.SUPPRESS)
    _add_run_options(run, argparse.SUPPRESS)

    enroll = sub.add_parser("enroll", help="enroll a person from a photo")
    _add_common(enroll, argparse.SUPPRESS)
    enroll.add_argument("--name", required=True)
    enroll.add_argument("photo")
    enroll.add_argument("--face-index", type=int)
    enroll.add_argument("--allow-duplicate", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    command = args.command or "run"
    source = args.source if args.source is not None else cfg.camera.source

    if command == "enroll":
        return _enroll(cfg, args)
    if getattr(args, "headless", False):
        return _headless(cfg, source, getattr(args, "realtime", False))
    return _serve(cfg, source, args)


def _headless(cfg, source: str, realtime: bool) -> int:
    from .runtime import run_headless

    def emit(msg: dict) -> None:
        keys = ("type", "ts", "track_id", "person_id", "name", "score", "new_row", "delay_s", "source")
        print(json.dumps({k: msg.get(k) for k in keys if k in msg}), flush=True)

    app = run_headless(cfg, source, emit, realtime=realtime)
    meeting = app.book.today()
    print(json.dumps({"type": "summary", "meeting_id": meeting,
                      "present": [r["name"] for r in app.book.rows(meeting)],
                      "roster_size": app.store.get().num_people}), flush=True)
    return 0


def _enroll(cfg, args) -> int:
    from .enroll import EnrollError
    from .runtime import CrabCam

    app = CrabCam(cfg, source=None)
    try:
        with open(args.photo, "rb") as f:
            result = app.enroller.enroll(f.read(), args.name, args.face_index,
                                         allow_duplicate=args.allow_duplicate)
    except EnrollError as exc:
        print(f"error ({exc.code}): {exc.message}", file=sys.stderr)
        return 1
    print(f"enrolled {result.name} (person {result.person_id}); roster size {result.num_people}")
    for w in result.warnings:
        print(f"warning: {w}")
    return 0


def _serve(cfg, source: str, args) -> int:
    import uvicorn

    from .runtime import CrabCam
    from .server import create_app

    host = getattr(args, "host", None) or cfg.server.host
    port = getattr(args, "port", None) or cfg.server.port
    app = CrabCam(cfg, source)
    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}/"
    print(f"\n  CrabCam is starting: open {url}\n  (Ctrl+C to stop)\n", flush=True)
    if cfg.server.open_browser and not getattr(args, "no_browser", False):
        threading.Timer(2.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_app(app), host=host, port=port, log_level="warning",
                timeout_graceful_shutdown=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
