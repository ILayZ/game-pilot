"""GP-42 synthetic CPU replay. No device, wall clock, or game dependencies.

Supply a fresh decision-only Follower (or adapter) for each pass. For
Follower.step the observation is a grayscale frame. If decisions depend on
external events, the adapter must restore them before each step. A matching
prefix cannot establish what would happen after a changed command.
"""
from dataclasses import dataclass
from math import isfinite
import re


@dataclass(frozen=True)
class Receipt:
    sha: str
    route: str  # versioned route signature
    flags: tuple[str, ...]  # active options, one per entry
    count: int
    # Factory restores these snapshots on a fresh route for each run.
    start: int | None = None
    history: object | None = None
    initial_fix: object | None = None


@dataclass(frozen=True)
class Flee:
    at: float
    angle: float = 0.


@dataclass(frozen=True)
class TurnResult:
    at: float
    segments: tuple[tuple[float, float], ...]
    ok: bool


@dataclass(frozen=True)
class Tick:
    index: int
    now: float
    delay: float
    observation: object
    expected: object  # original Command, including hold, tap, turn and smooth
    before: tuple[Flee, ...] = ()
    after: tuple[Flee | TurnResult, ...] = ()


@dataclass(frozen=True)
class Result:
    commands: tuple
    first_difference: int | None


def replay(receipt, ticks, fresh):
    """Validate a complete trace, then compare commands exactly from tick zero.

    The caller supplies immutable observations and a fresh isolated controller.
    Receipt identifies the recording, not an attestation of the running code.
    """
    if (not re.fullmatch(r"[0-9a-f]{40}", receipt.sha)
            or not receipt.route.strip() or not isinstance(receipt.flags, tuple)
            or type(receipt.count) is not int or receipt.count <= 0):
        raise ValueError("invalid receipt")
    for flag in receipt.flags:
        if not isinstance(flag, str) or not flag.strip():
            raise ValueError("invalid active flag")
        # Hide recovery and direct flee_until changes are absent from Tick.
        if flag.partition("=")[0].strip().removeprefix("--").replace("_", "-") == "alarm-hide":
            raise ValueError("alarm-hide replay requires unrecorded state changes")
    ticks = tuple(ticks)
    if len(ticks) != receipt.count:
        raise ValueError("tick count differs from receipt")
    previous = -float("inf")
    for i, tick in enumerate(ticks):
        if (tick.index != i or tick.observation is None or tick.expected is None
                or not isfinite(tick.now) or tick.now < previous
                or not isfinite(tick.delay) or tick.delay < 0):
            raise ValueError(f"invalid tick {i}")
        if not isinstance(tick.before, tuple) or not isinstance(tick.after, tuple):
            raise ValueError("ordered event tuples required")
        for event in tick.before:
            if (not isinstance(event, Flee) or not isfinite(event.at)
                    or not previous <= event.at <= tick.now or not isfinite(event.angle)):
                raise ValueError("invalid pre-step event")
            previous = event.at
        previous = tick.now
        reconciled = False
        for event in tick.after:
            if (not isinstance(event, (Flee, TurnResult)) or not isfinite(event.at)
                    or event.at < previous):
                raise ValueError("invalid post-step event")
            if isinstance(event, TurnResult):
                if reconciled or type(event.ok) is not bool or not isinstance(event.segments, tuple):
                    raise ValueError("invalid turn result")
                reconciled = True
                sent = tick.now
                for at, angle in event.segments:
                    if not sent <= at <= event.at or not isfinite(angle):
                        raise ValueError("invalid turn segment")
                    sent = at
            elif not isfinite(event.angle):
                raise ValueError("invalid flee angle")
            previous = event.at

    controller = fresh(receipt)
    commands = []
    for tick in ticks:
        for event in tick.before:
            controller.flee(event.at, event.angle)
        command = controller.step(tick.observation, tick.now, tick.delay)
        commands.append(command)
        if command != tick.expected:
            return Result(tuple(commands), tick.index)
        for event in tick.after:
            if isinstance(event, TurnResult):
                controller.reconcile_turn(command, event.segments, event.ok)
            else:
                controller.flee(event.at, event.angle)
    return Result(tuple(commands), None)
