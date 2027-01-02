"""Five Nights at Freddy's: Security Breach, русский интерфейс, трансляция Steam Remote Play."""
import cv2
import numpy as np

from ..policy import Do
from ..profile import GAMES, STREAM, Profile

PROMPT = """Screenshot from the first-person horror game Five Nights at Freddy's: Security Breach.
Reply with JSON only: {"scene": "...", "threat": "...", "near": true or false, "open": "...", "objective": "...", "tab": "..."}

scene:
- "play": ordinary first-person view, including crouching behind furniture
- "hiding": the player is inside a closed hiding place (locker, photo booth, cart) and looks out of it
- "watch": full-screen map or security camera interface with tabs on top
- "gameover": game over screen
- "other": pause menu, loading screen or tip, static noise, black screen

threat: where the closest animatronic or security robot stands: "left", "center" or "right" third of the image, "none" if there is none.
Security robots are white humanoids on wheels, often with a cap and a flashlight; far ones look small. A robot's face or body may fill the whole screen.
Not threats: the player's hand, flashlight or golden blaster, arcade machines, posters, wall decorations, the yellow bear head charging station, signs, subtitles.
near: true if the threat is within a few steps, otherwise false.
open: which third of the image has the clearest walkable way forward: "left", "center" or "right"; "none" if a wall, machine or furniture right in front blocks the whole view.
objective: the current objective, copied exactly, if its text is on screen (the "Задание обновлено" notice at the top, or the tasks tab of the watch). Otherwise null. Subtitles are not objectives.
tab: for "watch" the open tab: "cameras" (Камеры), "map" (Карта), "tasks" (Задания) or "messages" (Сообщения). Otherwise null."""


def close_face(gray):
    """Маска лица робота, который схватил игрока, или None: большое белое пятно с двумя тёмными глазами.

    Лицо везде одинаковое, и по нему бот узнавал место, где робот ловил его при показе.
    Монти вплотную тоже подходит."""
    size = gray.size
    for level in 100, 120, 140, 170, 200:    # яркость лица зависит от света вокруг
        white = cv2.threshold(gray, level, 255, cv2.THRESH_BINARY)[1]
        if cv2.countNonZero(white) < .04 * size:    # большого белого пятна нет, на следующих уровнях тем более
            break
        contours, tree = cv2.findContours(white, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        for i, outer in enumerate(contours):
            if tree[0][i][3] >= 0 or cv2.contourArea(outer) < .08 * size:
                continue
            eyes, j = [], tree[0][i][2]
            while j >= 0:
                area = cv2.contourArea(contours[j])
                if .003 * size < area < .05 * size and len(contours[j]) >= 5:    # меньше точек эллипс не задают
                    (x, y), (a, b), _ = cv2.fitEllipse(contours[j])
                    if (np.isfinite((x, y, a, b)).all() and min(a, b) > .38 * max(a, b) > 0
                            and .85 < area / (np.pi * a * b / 4) < 1.15):
                        eyes.append((x, y, area, max(a, b)))
                j = tree[0][j][0]
            if any(1.2 * p[3] < q[0] - p[0] < 5 * p[3] and .4 < p[2] / q[2] < 2.5 and abs(p[1] - q[1]) < .6 * (q[0] - p[0])
                   for p in eyes for q in eyes):
                mask = cv2.drawContours(np.zeros_like(gray), [cv2.convexHull(outer)], -1, 255, -1)
                return cv2.dilate(mask, np.ones((13, 13), np.uint8))
    return None


PROFILE = Profile(
    name="fnaf", processes=(STREAM,), title="security breach", prompt=PROMPT,
    taps={Do.HIDE: "e", Do.USE: "e", Do.LEAVE_HIDING: "e", Do.OPEN_WATCH: "tab", Do.CLOSE_WATCH: "tab", Do.RETRY: "enter"},
    press={"e": 0.4},                      # на короткое нажатие E игра не реагирует (проверено вживую)
    hide_template=GAMES / "fnaf_hide.png", hide_area=(523, 468, 772, 520),
    use_template=GAMES / "fnaf_key_e.png", use_area=(480, 468, 640, 520),   # записи: с подсказкой от 0.77, без неё до 0.64
    exit_template=GAMES / "fnaf_exit.png", exit_area=(150, 65, 290, 130),      # от 0.80 против 0.59
    pause_template=GAMES / "fnaf_pause.png", pause_area=(470, 120, 680, 210),
    over_template=GAMES / "fnaf_over.png", over_area=(349, 142, 803, 238),   # «Игра окончена»
    done_template=GAMES / "fnaf_done.png", done_area=(200, 62, 376, 106), done_corner=(34, 11, 182, 45),   # «Задание обновлено»: от 0.75 против 0.58
    overlay=((0, 0, .4, .18), (0, .62, .36, 1), (0, .72, 1, 1), (.8, .25, 1, .72)),   # задание, рука, субтитры и бег, заряд
    hint=(.36, .655, .64, .715),         # «Нажать E Нажать кнопку»
    messages=((.28, .08, .72, .36),),      # «Задание обновлено»
    hide=close_face,
    menu_bar=(55, 48, 27),                 # шапка Faz-Watch
    enemies_model=GAMES / "fnaf_enemies.onnx", enemies=("chica", "monty", "guard"), chasers=("chica", "monty"),
    tested=True)
