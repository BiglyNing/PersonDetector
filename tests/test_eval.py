"""Evaluation tooling: scoring rules, miss attribution, and an end-to-end replay
of the synthetic clip under R1, R2 and R3; plus the recorder's scripted mode."""

from __future__ import annotations

import subprocess
import sys

from crabcam.config import PROJECT_ROOT, load_config
from crabcam.evaluation import (Observed, PassRecord, ReplayResult, _attribute_miss, cache_clip,
                                evaluate, load_enrollment, read_pass_log, score, summarize,
                                tune_rule, with_rule)


def rr(checkins, roster=("Ada", "Ben"), observed=()):
    return ReplayResult([{"ts": t, "name": n, "track_id": 0, "score": 0.6, "new_row": True}
                         for t, n in checkins], list(observed), list(roster))


PASSES = [PassRecord("Ada", "standing", 0, 3), PassRecord("Vis", "visitor", 5, 8),
          PassRecord("Ben", "sideways", 10, 12)]


def test_scoring_counts_correct_wrong_and_visitor():
    outs, outside = score(PASSES, rr([(1.0, "Ada"), (6.0, "Ben"), (11.0, "Ada")]))
    assert [o.result for o in outs] == ["correct", "visitor_false", "wrong_name"]
    s = summarize(outs, rr([]), outside)
    assert s["wrong_names"] == 1 and s["visitor_false_checkins"] == 1 and s["false_checkins"] == 2
    assert s["by_type"]["standing"]["correct"] == 1


def test_late_checkin_within_grace_counts_for_its_own_pass():
    outs, outside = score(PASSES, rr([(3.6, "Ada")]))       # 0.6 s after Ada's pass ended
    assert outs[0].result == "correct" and not outside


def test_checkin_just_before_own_pass_starts_counts_for_it():
    # Found on ChokePoint: the detector sees a face a frame or two before the
    # annotated pass starts, and R1 can confirm on that first frame.
    outs, outside = score(PASSES, rr([(9.95, "Ben")]))
    assert outs[2].result == "correct" and not outside
    assert outs[2].time_to_checkin < 0


def test_checkin_outside_every_pass_is_a_false_checkin():
    outs, outside = score(PASSES, rr([(20.0, "Ada")]))
    s = summarize(outs, rr([]), outside)
    assert s["false_checkins_outside_passes"] == 1 and s["false_checkins"] == 1


def test_every_miss_gets_exactly_one_cause():
    nothing = [Observed(1.0, 0, 0, [], [])]
    unusable = [Observed(1.0, 1, 0, [], [])]
    wrong = [Observed(1.0, 1, 1, [], ["Ben"])]
    unconfirmed = [Observed(1.0, 1, 1, ["Ada"], ["Ada"])]
    assert _attribute_miss("Ada", nothing) == "detector"
    assert _attribute_miss("Ada", unusable) == "crop"
    assert _attribute_miss("Ada", wrong) == "recognizer"
    assert _attribute_miss("Ada", unconfirmed) == "decision"


def test_replay_rules_on_synthetic_clip(models, synth):
    detector, embedder = models
    cfg = load_config()
    enroll_dir = synth["root"] / "enroll_roster"
    enroll_dir.mkdir(exist_ok=True)
    (enroll_dir / "A.jpg").write_bytes(synth["enroll"]["A"].read_bytes())
    (enroll_dir / "B.jpg").write_bytes(synth["enroll"]["B"].read_bytes())
    gallery = load_enrollment(enroll_dir, detector, embedder)
    cache = cache_clip(synth["clip"], detector, embedder, synth["root"] / "cache")
    caches = [(cache, read_pass_log(synth["passes"]))]
    assert len(cache.frames) > 100 and cache.detect_ms
    for rule in ("R1", "R2", "R3"):
        s = evaluate(caches, with_rule(cfg, rule), gallery)
        assert s["roster_size"] == 2
        assert s["by_type"]["standing"]["correct"] == 1, rule      # A standing
        assert s["visitor_false_checkins"] == 0, rule               # E never named
        assert s["wrong_names"] == 0, rule
    th, s = tune_rule(caches, cfg, gallery, "R2")
    assert th is not None and s["false_checkins"] == 0


def test_record_session_scripted_and_check_log(synth, data_dir):
    script = PROJECT_ROOT / "scripts" / "record_session.py"
    out = subprocess.run(
        [sys.executable, str(script), "--session", str(data_dir), "--people", "A,B",
         "--visitors", "E", "--source", str(synth["clip"]), "--no-window", "--clip", "t",
         "--keys", "0.5:1 0.5:s 2.0:space 2.8:3 2.8:s 4.3:space 4.6:2 4.6:r 6.0:space"],
        capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    passes = read_pass_log(data_dir / "t_passes.csv")
    assert [(p.who, p.type, p.direction) for p in passes] == [
        ("A", "standing", ""), ("E", "visitor", ""), ("B", "crossing_glance", "right")]
    assert (data_dir / "t.avi").stat().st_size > 0
    # A hand-written log is checked the same way.
    hand = data_dir / "hand.csv"
    hand.write_text("who,type,start,end\nA,standing,0.5,2\nE,visitor,2.8,99\n", encoding="utf-8")
    out = subprocess.run([sys.executable, str(script), "--check-log", str(hand),
                          "--video", str(data_dir / "t.avi")], capture_output=True, text=True)
    assert out.returncode == 1 and "after the video ends" in out.stdout
