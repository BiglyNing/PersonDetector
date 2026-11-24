"""Unit tests for the voting rule and confirmation rules (CLAUDE.md rules 2-4)."""

import numpy as np
import pytest

from crabcam.decide import (Observation, TrackEvidence, confirm, decide_from_scores,
                            rematch, vote)
from crabcam.gallery import Gallery, GalleryStore
from helpers import basis, gallery_of, make_config, query

T_ABS, LEAD = 0.40, 0.08


# ----------------------------------------------------------------- vote()

def test_empty_roster_makes_no_decision_and_does_not_crash():
    g = Gallery.empty(dim=512)
    v = vote(query({0: 0.9}), g, T_ABS, LEAD)
    assert v.person_id is None and v.reason == "empty_roster"
    ev = TrackEvidence(make_config().decision)
    ev.add(Observation(0.0, query({0: 0.9}), 0.8, 200.0, v))
    assert confirm(ev, g, "R2") is None


def test_one_person_roster_uses_threshold_only():
    g = gallery_of({1: [0]})
    assert vote(query({0: 0.45}), g, T_ABS, LEAD).person_id == 1
    assert vote(query({0: 0.35}), g, T_ABS, LEAD).person_id is None


def test_near_tie_between_two_people_is_rejected():
    g = gallery_of({1: [0], 2: [1]})
    v = vote(query({0: 0.60, 1: 0.55}), g, T_ABS, LEAD)
    assert v.person_id is None and v.reason == "near_tie"
    assert v.best_id == 1 and v.lead == pytest.approx(0.05, abs=1e-5)
    # A clear lead wins.
    assert vote(query({0: 0.60, 1: 0.45}), g, T_ABS, LEAD).person_id == 1


def test_two_photos_of_same_person_never_compete():
    # Person 1 has two templates that both match well; person 2 is far behind.
    g = gallery_of({1: [0, 1], 2: [2]})
    q = query({0: 0.60, 1: 0.58, 2: 0.30})
    scores = g.person_scores(q)
    assert set(scores) == {1, 2}
    assert scores[1] == pytest.approx(0.60, abs=1e-5)   # best of the two photos
    v = vote(q, g, T_ABS, LEAD)
    # Per-photo ranking would see a 0.02 "tie" between the two photos; per person it's a clear win.
    assert v.person_id == 1 and v.lead == pytest.approx(0.30, abs=1e-5)


@pytest.mark.parametrize("s1, expected", [(0.40, 1), (0.3999, None), (0.4001, 1)])
def test_threshold_edge_is_inclusive(s1, expected):
    assert decide_from_scores({1: s1}, t_abs=0.40, lead=LEAD).person_id == expected


@pytest.mark.parametrize("s2, expected", [(0.50, 1), (0.5001, None), (0.4999, 1)])
def test_lead_edge_is_inclusive(s2, expected):
    # 0.75 - 0.50 = 0.25 exactly in binary floating point.
    assert decide_from_scores({1: 0.75, 2: s2}, t_abs=0.40, lead=0.25).person_id == expected


# ------------------------------------------------------ confirmation rules

def _evidence(**decision):
    return TrackEvidence(make_config(**decision).decision)


def _observe(ev, g, ts, scores, sharp=200.0, quality=0.8):
    q = query(scores)
    obs = Observation(ts, q, quality, sharp, vote(q, g, ev.cfg.t_abs, ev.cfg.lead))
    ev.add(obs)
    return obs


TWO = gallery_of({1: [0], 2: [1]})


def test_r1_one_sharp_frame_at_stricter_threshold_confirms():
    ev = _evidence(rule="R1", r1_t_abs=0.5, r1_min_sharpness=80)
    _observe(ev, TWO, 0.0, {0: 0.6})
    assert confirm(ev, TWO, "R1") == 1


def test_r1_rejects_blurry_frame_and_score_below_stricter_threshold():
    ev = _evidence(rule="R1", r1_t_abs=0.5, r1_min_sharpness=80)
    _observe(ev, TWO, 0.0, {0: 0.6}, sharp=50)        # passes t_abs but blurry
    assert confirm(ev, TWO, "R1") is None
    ev = _evidence(rule="R1", r1_t_abs=0.5, r1_min_sharpness=80)
    _observe(ev, TWO, 0.0, {0: 0.45})                 # votes (>= 0.40) but < 0.50
    assert confirm(ev, TWO, "R1") is None


def test_r2_needs_two_votes_at_least_gap_apart():
    ev = _evidence(rule="R2", r2_min_gap_s=0.3)
    _observe(ev, TWO, 0.0, {0: 0.6})
    assert confirm(ev, TWO, "R2") is None              # one vote is not enough
    _observe(ev, TWO, 0.2, {0: 0.6})
    assert confirm(ev, TWO, "R2") is None              # second vote too soon
    _observe(ev, TWO, 0.3, {0: 0.6})
    assert confirm(ev, TWO, "R2") == 1                 # 0.3 s after the first


def test_r2_vote_for_someone_else_in_between_blocks():
    ev = _evidence(rule="R2", r2_min_gap_s=0.3)
    _observe(ev, TWO, 0.0, {0: 0.6})
    _observe(ev, TWO, 0.2, {1: 0.6})                   # a vote for person 2
    _observe(ev, TWO, 0.4, {0: 0.6})
    assert confirm(ev, TWO, "R2") is None
    _observe(ev, TWO, 0.7, {0: 0.6})                   # two clean votes after it
    assert confirm(ev, TWO, "R2") == 1


def test_r2_no_decision_votes_in_between_do_not_block():
    ev = _evidence(rule="R2", r2_min_gap_s=0.3)
    _observe(ev, TWO, 0.0, {0: 0.6})
    _observe(ev, TWO, 0.15, {0: 0.2})                  # below threshold: no vote
    _observe(ev, TWO, 0.35, {0: 0.6})
    assert confirm(ev, TWO, "R2") == 1


def test_r3_needs_pooled_vector_of_three_frames():
    ev = _evidence(rule="R3", r3_min_frames=3)
    _observe(ev, TWO, 0.0, {0: 0.6})
    _observe(ev, TWO, 0.1, {0: 0.6})
    assert confirm(ev, TWO, "R3") is None
    _observe(ev, TWO, 0.2, {0: 0.6})
    assert confirm(ev, TWO, "R3") == 1


def test_r3_pooling_helps_weak_frames_that_never_vote_alone():
    # Each frame scores 0.35 against person 1 (below t_abs), but their noise
    # points in different directions, so the pooled vector scores higher.
    ev = _evidence(rule="R3", r3_min_frames=3)
    for i, ts in enumerate([0.0, 0.1, 0.2, 0.3]):
        v = np.zeros(512, dtype=np.float32)
        v[0] = 0.35
        v[100 + i] = np.sqrt(1 - 0.35 ** 2)            # independent noise axis
        ev.add(Observation(ts, v, 0.8, 200.0, vote(v, TWO, ev.cfg.t_abs, ev.cfg.lead)))
    assert all(o.vote.person_id is None for o in ev.observations)
    assert confirm(ev, TWO, "R3") == 1
    assert confirm(ev, TWO, "R2") is None              # R2 cannot, nothing voted


def test_one_person_roster_needs_second_agreeing_frame_for_every_rule():
    one = gallery_of({1: [0]})
    for rule in ("R1", "R2", "R3"):
        ev = _evidence(rule=rule, r3_min_frames=1, r1_t_abs=0.5)
        _observe(ev, one, 0.0, {0: 0.7})
        assert confirm(ev, one, rule) is None, rule
        _observe(ev, one, 0.4, {0: 0.7})
        assert confirm(ev, one, rule) == 1, rule


# ------------------------------------------------------- evidence reset

def test_reset_clears_votes_and_pooled_vector():
    ev = _evidence()
    _observe(ev, TWO, 0.0, {0: 0.6})
    _observe(ev, TWO, 0.1, {0: 0.6})
    assert ev.pooled_vector()[1] == 2
    ev.reset("overlap")
    assert ev.observations == [] and ev.pooled_vector() == (None, 0)
    assert ev.resets == ["overlap"]


def test_disagreement_with_running_mean_is_detected():
    ev = _evidence(reset_disagree_cos=0.25)
    _observe(ev, TWO, 0.0, {0: 0.9})
    assert not ev.disagrees(basis(5))                  # needs 2+ frames first
    _observe(ev, TWO, 0.1, {0: 0.9})
    assert not ev.disagrees(query({0: 0.8}))
    assert ev.disagrees(query({1: 0.9}))               # a different face


# ------------------------------------------------------------ rematch

def test_rematch_after_enrollment_confirms_from_recent_camera_evidence():
    store = GalleryStore(Gallery.empty(dim=512))
    ev = _evidence(rule="R2")
    for ts in (0.0, 0.2, 0.4):                          # seen before anyone was enrolled
        _observe(ev, store.get(), ts, {0: 0.7})
    assert confirm(ev, store.get(), "R2") is None
    store.update(lambda g: g.with_template(1, "New", basis(0)))
    assert rematch(ev, store.get(), "R2") == 1


def test_rematch_without_enough_evidence_does_not_confirm():
    store = GalleryStore(gallery_of({2: [1]}))
    ev = _evidence(rule="R2")
    _observe(ev, store.get(), 0.0, {0: 0.7})            # a single frame only
    store.update(lambda g: g.with_template(1, "New", basis(0)))
    assert rematch(ev, store.get(), "R2") is None
