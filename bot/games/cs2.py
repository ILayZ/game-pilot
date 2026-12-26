"""Counter-Strike 2, только офлайн. Черновик: на живой игре не проверен. Бот ходит по карте, стрелять не умеет.

Автоматический ввод на серверах с VAC считается читом и вредит другим игрокам. Поэтому нужен запуск с -insecure:
с ним игра не пускает на такие серверы. По трансляции параметр не проверить, поэтому годится только локальный cs2.exe.
"""
from ..profile import Profile, prompt

PROFILE = Profile(
    name="cs2", processes=("cs2.exe",), title="counter-strike", required_argument="-insecure",
    run=frozenset({"w"}),                  # Shift здесь замедляет, а не ускоряет
    prompt=prompt("Counter-Strike 2", "first-person",
                  "armed players of the other team.",
                  "the player's own hands and weapon, teammates (a coloured marker above the head), dead bodies, posters, the radar."))
