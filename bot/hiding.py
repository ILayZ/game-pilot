"""Local, bounded hiding during an offline route escape.

Only visual prompts establish entry/exit. Detector silence is not evidence
of safety; a fresh series of clear observations is required before early exit.
"""
import json
from pathlib import Path

from .motor import Command
from .route import SHARP, TURN_SPEED
from .policy import HIDE_AT_LEAST

PROMPT_STABLE = .15
PROMPT_GAP = .5
CONFIRM_TIME = 2.5
MAX_TRIES = 2
MAX_HIDDEN = 30.0
CLEAR_TIME = 1.0
OUT_TIME = 1.0     # this long without the exit prompt: pushed out, or still inside with the prompt gone (28.12)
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
                if prompt:                   # "hide" is offered only outside
                    return self._left(now, node, "exit_prompt_lost")
                self._emit("hide_exit_attempt", now, node, "exit_prompt_lost", enemy_visible=threat is True)
                self.gone_since = self.gone_last = None
                return self._hold(now, "leave_hold", self.leave)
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


# Candidates from route frames are only hints. A live, debounced prompt
# remains mandatory for entry; no tap or route progress comes from memory.
MEMORY_POINTS = 24
MEMORY_NEAR = 3
SHELTER_RANGE = 18       # at most 3.6 seconds of the taught route
SHELTER_LOOK = 2.0       # one short look, never an open-ended search
SHELTER_TURN = 60.0      # don't spin more than 60 degrees in an exposed spot


class ShelterMemory:
    """Route-bound shelter hints, conservative reverse-escape approach."""

    def __init__(self, route, observer, log):
        self.route, self.log = route, log
        self.nodes = set()
        self.target = self.started = self.deadline = self.last_at = None
        self.first = self.last = self.last_node = None
        self.fix = self.fix_at = None
        self.path = Path(route.folder) / "hide-spots.json" if getattr(route, "folder", None) else None
        self.signature = getattr(route, "signature", None)
        if self.path and self.signature:
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if raw.get("route") == self.signature:
                    self.nodes = {i for i in raw["nodes"] if type(i) is int and 0 <= i < len(route.nodes)}
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                pass
        # The taught frames are small grayscale JPEGs. Use an extra strict
        # matched prompt on two consecutive nodes, not generic E text.
        if observer:
            cached = getattr(route, "hide_prompt_candidates", None)
            if cached is None:
                cached, previous = set(), False
                for i, node in enumerate(route.nodes):
                    seen = node.image is not None and observer.route_hide_prompt(node.image)
                    if seen and previous:
                        cached.add(i)
                    previous = seen
                route.hide_prompt_candidates = cached
            self.nodes.update(cached)

    def observe(self, now, fix, prompt):
        """Learn only stable visual prompts paired with strong localization."""
        strong = (fix is not None and fix.points >= MEMORY_POINTS and .8 <= fix.scale <= 1.25)
        # A miss/weak match must not erase or renew the last reliable pose.
        # It is an escape-target hint only; learning still requires a strong
        # fix paired with the current live prompt.
        if strong:
            self.fix, self.fix_at = fix, now
        elif self.fix_at is not None and not 0 <= now - self.fix_at <= PROMPT_GAP:
            self.fix = self.fix_at = None
        if not prompt or not strong:
            self.first = self.last = self.last_node = None
            return
        if self.last is None or now - self.last > PROMPT_GAP or abs(fix.node - self.last_node) > MEMORY_NEAR:
            self.first = now
        self.last, self.last_node = now, fix.node
        if now - self.first < PROMPT_STABLE or fix.node in self.nodes:
            return
        if not 0 <= fix.node < len(self.route.nodes):
            return
        self.nodes.add(fix.node)
        self.log("hide_spot_remembered", time=now, node=fix.node, points=fix.points)
        if self.path and self.signature:
            try:
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps({"route": self.signature, "nodes": sorted(self.nodes)}), encoding="utf-8")
                tmp.replace(self.path)
            except OSError:
                self.log("hide_memory_error", time=now, node=fix.node, reason="cannot_save")

    def nearby(self, f, now):
        """A remembered nearby shelter on a fresh fix, a hint only, no command."""
        fix, at = self.fix, self.fix_at
        if (f.off_route or not fix or at is None or not 0 <= now - at <= PROMPT_GAP or
                abs(fix.node - f.place) > MEMORY_NEAR):
            return None
        candidates = [i for i in self.nodes if abs(i - fix.node) <= MEMORY_NEAR]
        return min(candidates, key=lambda i: (abs(i - fix.node), i)) if candidates else None

    def begin_escape(self, f, now):
        """Only pick a short, already taught reverse corridor, never a guess."""
        self.cancel()
        fix, at = self.fix, self.fix_at
        self.fix = self.fix_at = None
        if (f.off_route or not fix or at is None or not 0 <= now - at <= PROMPT_GAP or
                abs(fix.node - f.place) > MEMORY_NEAR):
            return
        origin = int(f.place)
        for i in sorted(self.nodes, reverse=True):
            if not f.start <= i <= origin or not 1 <= origin - i <= SHELTER_RANGE:
                continue
            corridor = f.route.nodes[i:origin + 1]
            # A turn-only node is traversable; an interaction, side/backward
            # motion, or a sharp corner is not a verified reverse corridor.
            if (any(n.tap or not n.hold <= {"w", "shift"} for n in corridor[1:]) or
                    any(abs((n.heading - corridor[-1].heading + 180) % 360 - 180) > SHARP * 3 for n in corridor)):
                continue
            self.target = i
            self.log("hide_target", time=now, node=round(f.place, 1), target=i, reason="remembered_reverse_corridor")
            break

    def cancel(self):
        self.target = self.started = self.deadline = self.last_at = None
        self.turned = 0.

    def _abort(self, f, now, reason):
        self.log("hide_target_failed", time=now, node=round(f.place, 1), target=self.target, reason=reason)
        if self.started is not None:
            # Give back the time spent looking, bounded by the fixed look budget.
            f.flee_until += min(SHELTER_LOOK, max(0., now - self.started))
            f.recovery.previous = None
        self.cancel()

    def seek(self, f, now, reflex, threat):
        """GP-18 does the running; near the remembered node take one short look.

        No stop/turn on unknown or visible danger. If localization fails to
        reach this short corridor during the ordinary escape, abandon the hint.
        """
        if self.target is None:
            return None
        if not f.fleeing or f.off_route or now >= f.flee_until + SHELTER_LOOK:
            self._abort(f, now, "escape_finished")
            return None
        if f.turning_away or f.place > self.target + MEMORY_NEAR:
            return None
        if f.place < self.target - MEMORY_NEAR:
            self._abort(f, now, "passed")
            return None
        if not reflex or not reflex.playing or threat is not False:
            self._abort(f, now, "threat_or_unknown")
            return None
        if self.started is None:
            self.started, self.deadline = now, now + SHELTER_LOOK
            self.last_at = now
            self.log("hide_target_arrived", time=now, node=round(f.place, 1), target=self.target)
        if now >= self.deadline:
            self._abort(f, now, "prompt_missing")
            return None
        dt = max(0., min(now - self.last_at, .3))
        self.last_at = now
        # Observe from the original taught direction if reachable with a
        # modest turn; don't turn back towards a chaser by 180 degrees.
        # If we are still facing the reverse direction, simply look around
        # that direction by at most 60 degrees in total.
        wanted = (f.route.nodes[self.target].heading - f.heading + 180) % 360 - 180
        limit = min(TURN_SPEED * dt, SHELTER_TURN - self.turned)
        turn = max(-limit, min(limit, wanted))
        self.turned += abs(turn)
        f.heading += turn
        f.recovery.previous = None
        return Command(turn=turn)
