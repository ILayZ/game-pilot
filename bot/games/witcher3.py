"""The Witcher 3. Черновик: на живой игре не проверен. Бот ходит и убегает, драться не умеет."""
from ..profile import STREAM, Profile, prompt

PROFILE = Profile(
    name="witcher3", processes=("witcher3.exe", STREAM), title="witcher",
    prompt=prompt("The Witcher 3: Wild Hunt", "third-person",
                  "monsters, wolves and other hostile animals, bandits and soldiers with drawn weapons, anyone with a red health bar.",
                  "Geralt (the white-haired player character in the middle, seen from behind), his horse Roach, peaceful villagers, the minimap."))
