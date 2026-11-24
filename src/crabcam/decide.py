"""Match and decide: per-person scores, the voting rule, and confirmation.

Nothing here touches the camera, the models or the database, so every rule can
be unit-tested with hand-made vectors and scores (tests/test_decide.py).

Vocabulary
  vote          one embedding's verdict: a person id, or None (no decision)
  evidence      a track's votes and its pooled vector since the last reset
  confirmation  a rule (R1/R2/R3) deciding the evidence is enough; only then
                is attendance written
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import DecisionConfig
from .gallery import Gallery
from .models import l2_normalize


@dataclass
class Vote:
    person_id: int | None      # who this vote is for; None = no decision
    best_id: int | None        # top-scoring person, even when not accepted (debug overlay)
    best: float | None         # top person's score; None for an empty roster
    runner_up: float | None    # second person's score; None with fewer than two people
    lead: float | None         # best - runner_up
    reason: str                # ok | empty_roster | below_threshold | near_tie


def decide_from_scores(scores: dict[int, float], t_abs: float, lead: float) -> Vote:
    """The voting rule from docs/DESIGN.md, applied to per-person scores."""
    if not scores:
        return Vote(None, None, None, None, None, "empty_roster")  # no decisions
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    p1, s1 = ranked[0]
    s2 = ranked[1][1] if len(ranked) > 1 else None
    gap = s1 - s2 if s2 is not None else None
    if s1 < t_abs:
        return Vote(None, p1, s1, s2, gap, "below_threshold")
    if gap is not None and gap < lead:
        return Vote(None, p1, s1, s2, gap, "near_tie")  # too close to another teammate
    return Vote(p1, p1, s1, s2, gap, "ok")  # one-person roster: threshold only


def vote(q: np.ndarray, gallery: Gallery, t_abs: float, lead: float) -> Vote:
    return decide_from_scores(gallery.person_scores(q), t_abs, lead)


@dataclass
class Observation:
    """One embedded frame of a track."""

    ts: float
    emb: np.ndarray        # unit vector
    quality: float         # 0..1, weights the pooled vector
    sharpness: float       # Laplacian variance of the aligned crop (R1 needs a sharp frame)
    vote: Vote | None = None


@dataclass
class TrackEvidence:
    """A track's votes and pooled vector since its last reset."""

    cfg: DecisionConfig
    observations: list[Observation] = field(default_factory=list)
    resets: list[str] = field(default_factory=list)   # reasons, for the debug overlay and tests

    MAX_OBSERVATIONS = 30  # recent embeddings kept for re-matching after an upload

    def reset(self, reason: str) -> None:
        """Clear votes and the pooled vector (rule 6: evidence reset)."""
        self.observations = []
        self.resets.append(reason)

    def add(self, obs: Observation) -> None:
        self.observations.append(obs)
        if len(self.observations) > self.MAX_OBSERVATIONS:
            self.observations.pop(0)

    def running_mean(self) -> np.ndarray | None:
        if not self.observations:
            return None
        return l2_normalize(np.sum([o.emb for o in self.observations], axis=0))

    def pool(self) -> list[Observation]:
        """The best ``pool_size`` observations by quality."""
        ranked = sorted(self.observations, key=lambda o: -o.quality)
        return ranked[: self.cfg.pool_size]

    def pooled_vector(self) -> tuple[np.ndarray | None, int]:
        """Quality-weighted average of the pool, re-normalized to unit length."""
        pool = self.pool()
        if not pool:
            return None, 0
        weights = np.array([max(o.quality, 1e-3) for o in pool], dtype=np.float32)
        vec = (weights[:, None] * np.stack([o.emb for o in pool])).sum(axis=0)
        return l2_normalize(vec), len(pool)

    def votes_for(self, person_id: int) -> int:
        return sum(1 for o in self.observations if o.vote and o.vote.person_id == person_id)

    def disagrees(self, emb: np.ndarray) -> bool:
        """Does a new embedding disagree sharply with the running mean? (needs 2+ frames)"""
        if len(self.observations) < 2:
            return False
        mean = self.running_mean()
        return float(mean @ emb) < self.cfg.reset_disagree_cos


# --------------------------------------------------------------------------
# Confirmation rules. Each looks at the evidence right after a new observation
# was added and returns a person id when it fires, else None.
# --------------------------------------------------------------------------


def rule_r1(ev: TrackEvidence, gallery: Gallery) -> int | None:
    """R1: one vote from a sharp frame at a stricter threshold."""
    last = ev.observations[-1]
    v = last.vote
    if v is None or v.person_id is None:
        return None
    if v.best >= ev.cfg.r1_t_abs and last.sharpness >= ev.cfg.r1_min_sharpness:
        return v.person_id
    return None


def rule_r2(ev: TrackEvidence, gallery: Gallery) -> int | None:
    """R2: two votes for the same person >= r2_min_gap_s apart, none for anyone else between."""
    obs = ev.observations
    last = obs[-1]
    p = last.vote.person_id if last.vote else None
    if p is None:
        return None
    for earlier in reversed(obs[:-1]):
        q = earlier.vote.person_id if earlier.vote else None
        if q is None:
            continue           # a "no decision" vote doesn't break the chain
        if q != p:
            return None        # someone else was voted for in between
        # Timestamps are floats (0.7 - 0.4 = 0.29999...), so allow 1 microsecond.
        if last.ts - earlier.ts >= ev.cfg.r2_min_gap_s - 1e-6:
            return p
    return None


def rule_r3(ev: TrackEvidence, gallery: Gallery) -> int | None:
    """R3: a vote from the pooled vector of at least r3_min_frames good frames."""
    vec, n = ev.pooled_vector()
    if vec is None or n < ev.cfg.r3_min_frames:
        return None
    return vote(vec, gallery, ev.cfg.t_abs, ev.cfg.lead).person_id


RULES = {"R1": rule_r1, "R2": rule_r2, "R3": rule_r3}


def confirm(ev: TrackEvidence, gallery: Gallery, rule: str) -> int | None:
    """Run the configured rule, plus the one-person-roster safeguard.

    With only one person enrolled there is no runner-up to beat, so the vote
    leans on the threshold alone; we then also require a second agreeing frame
    (rule 3), whatever the confirmation rule.
    """
    if not ev.observations or gallery.num_people == 0:
        return None
    pid = RULES[rule](ev, gallery)
    if pid is None:
        return None
    if gallery.num_people == 1 and ev.votes_for(pid) < 2:
        return None
    return pid


def display_vote(ev: TrackEvidence, gallery: Gallery, rule: str) -> Vote | None:
    """The vote shown on the debug overlay: the pooled vote for R3, else the latest frame's."""
    if rule == "R3":
        vec, _ = ev.pooled_vector()
        return vote(vec, gallery, ev.cfg.t_abs, ev.cfg.lead) if vec is not None else None
    return ev.observations[-1].vote if ev.observations else None


def provisional_person(ev: TrackEvidence) -> int | None:
    """Most recent person voted for since the last reset (the amber name)."""
    for o in reversed(ev.observations):
        if o.vote and o.vote.person_id is not None:
            return o.vote.person_id
    return None


def decide_from_observations(observations: list[Observation], gallery: Gallery,
                             cfg: DecisionConfig, rule: str, t_abs: float | None = None,
                             lead: float | None = None) -> tuple[int | None, TrackEvidence]:
    """One decision from a finished track's observations (decide-at-end and the rescan).

    The observations are replayed in time order through exactly the live
    machinery: each gets a fresh vote (rule 3), a sharp disagreement with the
    running mean resets the evidence (rule 6), and after each one the
    confirmation rule (rule 4, plus the one-person-roster safeguard) is asked.
    The first confirmation wins. ``t_abs`` / ``lead`` default to the live
    values; the rescan may set its own in config.
    """
    t_abs = cfg.t_abs if t_abs is None else t_abs
    lead = cfg.lead if lead is None else lead
    # A copy of the config with the (possibly rescan-specific) thresholds, so
    # R3's pooled vote and R1's checks read the same numbers.
    from dataclasses import replace

    run_cfg = replace(cfg, t_abs=t_abs, lead=lead)
    ev = TrackEvidence(run_cfg)
    ev.MAX_OBSERVATIONS = max(TrackEvidence.MAX_OBSERVATIONS, len(observations))
    for o in sorted(observations, key=lambda o: o.ts):
        if ev.disagrees(o.emb):
            ev.reset("embedding_jump")
        o.vote = vote(o.emb, gallery, t_abs, lead)
        ev.add(o)
        pid = confirm(ev, gallery, rule)
        if pid is not None:
            return pid, ev
    return None, ev


def rematch(ev: TrackEvidence, gallery: Gallery, rule: str) -> int | None:
    """Re-score a track's recent embeddings against a new gallery (after an upload).

    Votes are recomputed against the new gallery and replayed in time order
    through the same confirmation rule, so a check-in after an upload is still
    camera evidence passing rules 3-5, never the upload itself.
    """
    old = ev.observations
    ev.observations = []
    confirmed = None
    for o in old:
        o.vote = vote(o.emb, gallery, ev.cfg.t_abs, ev.cfg.lead)
        ev.add(o)
        if confirmed is None:
            confirmed = confirm(ev, gallery, rule)
    return confirmed
