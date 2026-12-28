"""Bounded Fazwatch inspection on confirmed shelter entry; no route vision."""
from dataclasses import dataclass

from .hiding import MAX_HIDDEN
from .motor import Command

OPEN_WAIT = 1.25
TAB_SETTLE = .25
CAMERA_DWELL = 1.5
MAX_TRIES = 2


@dataclass(frozen=True)
class WatchStep:
    command: Command = Command()
    point: tuple | None = None
    terminal: str | None = None


def unknown(image, camera):
    return "unknown"


class ShelterWatch:
    """Only an observed watch bar permits a camera click or closing Tab.

    A missing bar is not a closed watch until a playable frame confirms it.
    A failed/unverified closure ends the session rather than pressing E.
    """
    def __init__(self, tab, points, log, assess=unknown):
        self.tab, self.points, self.log = tab, tuple(points[:3]), log
        self.assess = assess
        self.phase = "idle"
        self.last_entry = self.closed_at = None
        self.danger_until = 0.
        self.open_tries = self.close_tries = self.index = 0
        self.until = 0.

    @property
    def active(self):
        return self.phase != "idle"

    def _emit(self, name, now, **details):
        self.log(name, time=now, **details)

    def abandon(self, now, reason):
        if self.active:
            self._emit("watch_failed", now, reason=reason)
        self.phase = "idle"

    def _open(self, now):
        self.open_tries += 1
        self.phase, self.until = "opening", now + OPEN_WAIT
        return WatchStep(Command(tap="tab"))

    def _close(self, now, open_seen):
        self.phase, self.until = "closing", now + OPEN_WAIT
        if open_seen:
            self.close_tries += 1
            return WatchStep(Command(tap="tab"))
        return WatchStep()

    def _closed(self, now):
        self.phase, self.closed_at = "idle", now
        self._emit("watch_closed", now)
        return WatchStep()

    def _terminal(self, now, reason):
        self.abandon(now, reason)
        return WatchStep(terminal=reason)

    def step(self, now, hidden_at, image, *, open_seen, playable, inside):
        if not self.active:
            if hidden_at is None or hidden_at == self.last_entry:
                return None
            self.last_entry = hidden_at
            self.danger_until = 0.
            self.open_tries = self.close_tries = self.index = 0
            if not self.tab or not self.points:
                self._emit("watch_failed", now, reason="camera_coordinates_unconfigured")
                return None
            if open_seen or not (playable and inside):
                self._emit("watch_failed", now, reason="unconfirmed_inside")
                return WatchStep(terminal="watch_open_or_shelter_unconfirmed") if open_seen else None
            return self._open(now)

        if hidden_at != self.last_entry:
            return self._terminal(now, "shelter_state_changed")
        if now >= hidden_at + MAX_HIDDEN:
            if playable and not open_seen:
                return self._closed(now)
            return self._terminal(now, "watch_not_closed_at_hidden_limit")

        if self.phase == "opening":
            if open_seen:
                self._emit("watch_open", now, attempts=self.open_tries)
                self.phase, self.until = "tab", now + TAB_SETTLE
                return WatchStep(point=self.tab)
            if now < self.until:
                return WatchStep()
            if playable and inside:
                if self.open_tries < MAX_TRIES:
                    return self._open(now)
                self.abandon(now, "open_not_confirmed")
                return self._closed(now)
            return self._terminal(now, "open_state_unknown")

        if self.phase == "closing":
            if playable and not open_seen:
                return self._closed(now)
            if now >= self.until:
                if open_seen and self.close_tries < MAX_TRIES:
                    return self._close(now, True)
                return self._terminal(now, "close_not_confirmed")
            return WatchStep()

        if not open_seen:
            # Drop out safely if the watch was closed externally; in ambiguous
            # frames never click or toggle until the screen is understood.
            if playable:
                self._emit("watch_failed", now, reason="watch_closed_early")
                return self._closed(now)
            return self._close(now, False)

        if now < self.until:
            return WatchStep()
        if self.phase == "camera":
            try:
                score = self.assess(image, self.index)
            except Exception:
                score = "unknown"
            if score not in ("clear", "danger", "unknown"):
                score = "unknown"
            self._emit("watch_camera", now, camera=self.index + 1, assessment=score)
            if score == "danger":
                self.danger_until = hidden_at + MAX_HIDDEN
            self.index += 1
        if self.index >= len(self.points):
            return self._close(now, True)
        self.phase, self.until = "camera", now + CAMERA_DWELL
        return WatchStep(point=self.points[self.index])

    def click_failed(self, now):
        self._emit("watch_failed", now, reason="camera_click_rejected")
        # A fresh watch frame is needed before a closing Tab.
        self.phase, self.until = "closing", now
