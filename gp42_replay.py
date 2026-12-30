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
    flags: tuple[str, ...]
    count: int


@dataclass(frozen=True)
class Tick:
    index: int
    now: float
    delay: float
    observation: object
    expected: object  # original Command, including hold, tap, turn and smooth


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
    ticks = tuple(ticks)
    if len(ticks) != receipt.count:
        raise ValueError("tick count differs from receipt")
    previous = -float("inf")
    for i, tick in enumerate(ticks):
        if (tick.index != i or tick.observation is None or tick.expected is None
                or not isfinite(tick.now) or tick.now < previous
                or not isfinite(tick.delay) or tick.delay < 0):
            raise ValueError(f"invalid tick {i}")
        previous = tick.now

    controller = fresh(receipt)
    commands = []
    for tick in ticks:
        command = controller.step(tick.observation, tick.now, tick.delay)
        commands.append(command)
        if command != tick.expected:
            return Result(tuple(commands), tick.index)
    return Result(tuple(commands), None)
