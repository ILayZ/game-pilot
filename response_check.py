"""Отвечает ли игра на ввод и через сколько. Запускать до серии: игра снята с паузы, персонаж стоит в спокойном месте.

    python response_check.py --game fnaf

Поворачивает камеру вправо и обратно, ждёт изменения картинки. Код выхода 1: хоть раз ответа не было, серию не начинать.
"""
import argparse
import sys
import time

import cv2
import numpy as np

CHANGED = 4.0           # средняя разница яркости: картинка точно сдвинулась (в покое 0.01-0.5)
TURN = 200              # отсчётов мыши


def view(image):
    return cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (144, 90), interpolation=cv2.INTER_AREA).astype(np.int16)


def response(grab, act, limit=3.0, clock=time.monotonic, sleep=time.sleep):
    """Секунд от ввода до изменения картинки или None."""
    before = view(grab())
    start = clock()
    act()
    while clock() - start < limit:
        if np.abs(view(grab()) - before).mean() > CHANGED:
            return clock() - start
        sleep(0.01)
    return None


def turn(drive, i):
    """Поворот туда или обратно. Фокус проверяется прямо перед отправкой: пока снимали кадр, окно могло смениться."""
    drive.check()
    drive.mouse(TURN if i % 2 == 0 else -TURN, 0)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--game", default="fnaf")
    a.add_argument("--times", type=int, default=6)
    a = a.parse_args()
    from bot.game import GameWindow
    from bot.profile import load
    from drive import Drive
    p = load(a.game)
    drive = Drive(p.counts_per_degree, GameWindow(p.processes, p.title, p.required_argument))
    drive.focus()
    found = []
    for i in range(a.times):
        found.append(response(drive.window.grab, lambda: turn(drive, i)))
        time.sleep(1.0)
    print("отклик, с:", " ".join("нет" if t is None else f"{t:.2f}" for t in found))
    if None in found:
        sys.exit("Игра отвечает не на каждый ввод: трансляция зависла, игра на паузе или окно не то")


if __name__ == "__main__":
    main()
