"""The attendance record: today's meeting, check-ins, manual fixes, CSV export.

``record_checkin`` is the ONLY automatic path to an attendance row, and it only
accepts a "checkin" event, which the engine emits only when a confirmation
rule fires. Enrollment and "Who is this?" never call anything in this module.

Manual corrections (mark present, remove, reassign) are explicit human actions
from the Attendance page.
"""

from __future__ import annotations

import csv
import io
from datetime import datetime, timedelta

from .db import Database, now_iso
from .engine import EngineEvent


class AttendanceBook:
    def __init__(self, db: Database):
        self.db = db

    def today(self) -> int:
        """Today's meeting id (created on first use, reopened after a restart)."""
        return self.db.meeting_for()

    def record_checkin(self, event: EngineEvent) -> bool:
        """Write (or refresh) the row for a confirmed check-in. Returns True if new."""
        if event.type != "checkin" or event.person_id is None:
            raise ValueError("only confirmed check-in events can write attendance")
        meeting = self.today()
        thumb = None
        if not self._has_row(meeting, event.person_id) and event.crop is not None:
            thumb = self.db.save_image("attendance", event.crop, ".jpg")
        return self.db.upsert_attendance(meeting, event.person_id, now_iso(), event.score,
                                         thumb, "auto")

    def record_late_checkin(self, person_id: int, score: float | None, crop,
                            delay_s: float) -> bool:
        """A second-look check-in (decide-at-end or rescan), ``delay_s`` after the person left.

        Same UNIQUE(meeting, person) upsert as a live check-in, method 'second_look'.
        Someone already present only gets last_seen updated. Returns True if new.
        Only SecondLook outcomes, which passed the same vote + confirmation rules,
        call this.
        """
        meeting = self.today()
        seen_at = (datetime.now() - timedelta(seconds=max(0.0, delay_s))).isoformat(timespec="seconds")
        if self._has_row(meeting, person_id):
            return self.db.upsert_attendance(meeting, person_id, seen_at, None, None, "second_look",
                                             touch_only=True)
        thumb = self.db.save_image("attendance", crop, ".jpg") if crop is not None else None
        return self.db.upsert_attendance(meeting, person_id, seen_at, score, thumb, "second_look",
                                         delay_s=round(delay_s, 2), touch_only=True)

    def flag_disputed(self, event: EngineEvent) -> None:
        """A re-check after confirmation voted for someone else: flag the row for Review.

        ``event.person_id`` is the person the track was confirmed as (the row to
        flag); ``event.candidate_id`` is who the re-check voted for. Nothing is
        changed automatically; a human decides on the Attendance page.
        """
        if event.type != "disputed" or event.person_id is None:
            raise ValueError("expected a disputed event")
        self.db.flag_attendance(self.today(), event.person_id)

    def mark_present(self, person_id: int, meeting_id: int | None = None) -> bool:
        meeting = meeting_id or self.today()
        return self.db.upsert_attendance(meeting, person_id, now_iso(), None, None, "manual")

    def remove(self, person_id: int, meeting_id: int | None = None) -> None:
        self.db.delete_attendance(meeting_id or self.today(), person_id)

    def reassign(self, from_person: int, to_person: int, meeting_id: int | None = None) -> None:
        """Move a row to the right person (a wrong name). Keeps one row per person."""
        meeting = meeting_id or self.today()
        rows = {r["person_id"]: r for r in self.db.attendance(meeting)}
        src = rows.get(from_person)
        if src is None:
            raise KeyError("no attendance row for that person in this meeting")
        self.db.delete_attendance(meeting, from_person)
        self.db.upsert_attendance(meeting, to_person, src["first_seen"], src["best_score"],
                                  src["thumbnail_path"], "manual")

    def rows(self, meeting_id: int | None = None) -> list[dict]:
        return self.db.attendance(meeting_id or self.today())

    def export_csv(self, meeting_id: int | None = None) -> str:
        meeting = meeting_id or self.today()
        date = next((m["date"] for m in self.db.list_meetings() if m["id"] == meeting), "")
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["date", "name", "first_seen", "last_seen", "best_score", "method", "flagged"])
        for r in self.db.attendance(meeting):
            score = "" if r["best_score"] is None else f"{r['best_score']:.3f}"
            w.writerow([date, r["name"], r["first_seen"], r["last_seen"], score, r["method"],
                        "yes" if r["flagged"] else ""])
        return out.getvalue()

    def _has_row(self, meeting: int, person_id: int) -> bool:
        return any(r["person_id"] == person_id for r in self.db.attendance(meeting))
