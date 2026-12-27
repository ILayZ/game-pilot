"""Local, bounded hiding during an offline route escape.

Only visual prompts establish entry/exit. Detector silence is not evidence
of safety; a fresh series of clear observations is required before early exit.
"""
from .motor import Command
from .policy import HIDE_AT_LEAST

PROMPT_STABLE = .15
PROMPT_GAP = .5
CONFIRM_TIME = 2.5
MAX_TRIES = 2
MAX_HIDDEN = 30.0
CLEAR_TIME = 1.0
OUT_TIME = 1.0     # the exit prompt stayed on every recorded frame inside, so this long without it means outside
THREAT_MEMORY = 5.0


class RouteHiding:
    def __init__(self, enter, leave, press, log):
        self.enter, self.leave, self.press, self.log = enter, leave, press, log
        self.phase = "idle"
        self.first = self.last = self.clear_since = self.gone_since = self.gone_last = self.clear_last = None
        self.attempts = 0
        self.until = self.deadline = 0.
        self.hidden_at = None
        self.blocked = False
        self.failure = None

    @property
    def active(self):
        return self.phase != "idle"

    def _emit(self, kind, now, node, reason, **data):
        self.log(kind, time=now, node=round(node, 1), reason=reason, **data)

    def _hold(self, now, phase, key):
        self.phase = phase
        # Small dispatch margin: the game must receive the full 0.4 s.
        self.until = now + max(.4, self.press.get(key, 0.)) + .05
        self.deadline = self.until + CONFIRM_TIME
        self.attempts += 1
        return Command(frozenset({key}))

    def _entered(self, now, node, reason):
        self.phase, self.hidden_at = "hidden", now
        self.attempts = 0
        self.clear_since = self.clear_last = self.gone_since = None
        self._emit("hide_entered", now, node, reason)

    def _left(self, now, node, reason):
        self._emit("hide_left", now, node, reason)
        self.phase = "idle"
        self.first = self.last = None
        self.blocked = True
        return Command()

    def _fail(self, now, node, reason, terminal=False):
        self._emit("hide_failed", now, node, reason, attempts=self.attempts)
        self.phase = "idle"
        self.first = self.last = None
        self.blocked = True
        if terminal:
            self.failure = reason
        return Command()

    def step(self, now, node, reflex, eligible, threat, recent_threat):
        """Return a command while hiding, or None to delegate to the route.

        threat=True/False/None means present/clear/unknown on a fresh detector
        result. A visible enemy does not prohibit trying an escape into cover:
        the chance of being seen entering is explicitly recorded, not assumed safe.
        """
        playing = reflex is not None and reflex.playing
        prompt = playing and reflex.hide_prompt
        inside = playing and reflex.exit_prompt
        if self.failure:
            return Command()
        if self.phase == "idle":
            if inside:  # e.g. F8 resumed inside a shelter; never walk blindly
                self._entered(now, node, "exit_prompt_already_visible")
                return Command()
            if not eligible:
                self.blocked = False
            if not prompt or not eligible or not recent_threat or self.blocked:
                self.first = self.last = None
                return None
            if self.last is None or now - self.last > PROMPT_GAP:
                self.first = now
            self.last = now
            if now - self.first < PROMPT_STABLE:
                return Command()   # brake to keep the prompt in view
            self.attempts = 0
            self._emit("hide_start", now, node, "stable_hide_prompt",
                       enemy_visible=threat is True)
            return self._hold(now, "enter_hold", self.enter)

        if self.phase in ("enter_hold", "leave_hold"):
            if now < self.until and playing:
                key = self.enter if self.phase == "enter_hold" else self.leave
                return Command(frozenset({key}))
            self.phase = "enter_wait" if self.phase == "enter_hold" else "leave_wait"
            return Command()  # a release tick is mandatory before any retry

        if self.phase == "enter_wait":
            if inside:
                self._entered(now, node, "exit_prompt_confirmed")
            elif now >= self.deadline:
                if self.attempts < MAX_TRIES and prompt:
                    return self._hold(now, "enter_hold", self.enter)
                return self._fail(now, node, "entry_not_confirmed")
            return Command()

        if self.phase == "hidden":
            if not playing or inside:
                self.gone_since = None
            elif self.gone_since is None:
                self.gone_since = now
            elif now - self.gone_since >= OUT_TIME:
                return self._left(now, node, "exit_prompt_lost")
            if playing and threat is False and inside:
                if self.clear_last is None or now - self.clear_last > PROMPT_GAP:
                    self.clear_since = now
                self.clear_last = now
            else:
                self.clear_since = self.clear_last = None
            age = now - self.hidden_at
            clear = self.clear_since is not None and now - self.clear_since >= CLEAR_TIME
            if age >= MAX_HIDDEN or (age >= HIDE_AT_LEAST and clear):
                if not inside:
                    return self._fail(now, node, "exit_prompt_missing", terminal=True)
                self._emit("hide_exit_attempt", now, node,
                           "hard_limit" if age >= MAX_HIDDEN else "minimum_and_clear",
                           enemy_visible=threat is True)
                self.gone_since = self.gone_last = None
                return self._hold(now, "leave_hold", self.leave)
            return Command()

        # Exit requires a sustained absence on playable frames, not a black
        # screen, loading frame or a single flicker of the exit template.
        if playing and not inside:
            if self.gone_last is None or now - self.gone_last > PROMPT_GAP:
                self.gone_since = now
            self.gone_last = now
            if now - self.gone_since >= PROMPT_STABLE:
                return self._left(now, node, "exit_prompt_gone")
        else:
            self.gone_since = self.gone_last = None
        if now >= self.deadline:
            if self.attempts < MAX_TRIES and inside:
                self.gone_since = self.gone_last = None
                return self._hold(now, "leave_hold", self.leave)
            return self._fail(now, node, "exit_not_confirmed", terminal=True)
        return Command()
