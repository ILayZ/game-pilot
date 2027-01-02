"""Автономный проход по показанному маршруту в ViZDoom/Freedoom, без экрана, на процессоре (#131).

    python doom_run.py teach                     # один показ маршрута -> routes/doom_map01
    python doom_run.py once --before "turn:25"   # один проход; --before: сдвинуть старт
    python doom_run.py series --jobs 4           # старты из doom_protocol.json: бот и слепой повтор клавиш

Бот видит только картинку: World отдаёт ему кадр, Follower возвращает команду, Hands превращает её в клавиши и мышь.
Координаты читает только Judge, после решения бота, и обратно они не передаются.
Игра стоит, пока бот думает: про управление в реальном времени этот опыт не говорит. К FNAF результат не относится.
"""
import argparse
import csv
import hashlib
import json
import math
import shutil
import statistics
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np

from bot.game import Hands
from bot.motor import Command
from bot.route import STEP, Follower, Matcher, Node, Route, small

HERE = Path(__file__).parent
PROTOCOL = HERE / "doom_protocol.json"
RATE = 35                                    # тиков игры в секунду
SCALE = 10.0                                 # отсчётов «мыши» на градус


class World:
    """Кадр и ввод. Как бэкенд для Hands: key() и move() копятся до tick()."""
    def __init__(self, protocol):
        import vizdoom as v
        self.game = g = v.DoomGame()
        self.tmp = tempfile.TemporaryDirectory()
        g.set_doom_config_path(str(Path(self.tmp.name) / "vizdoom.ini"))       # иначе файл настроек появляется в рабочей папке
        g.set_doom_game_path(str(wad(protocol)))
        g.set_doom_map(protocol["map"])
        g.set_screen_resolution(v.ScreenResolution.RES_640X400)
        g.set_screen_format(v.ScreenFormat.BGR24)
        g.set_window_visible(False)
        g.set_mode(v.Mode.PLAYER)
        for hide in (g.set_render_hud, g.set_render_weapon, g.set_render_crosshair, g.set_render_messages):
            hide(False)
        b = v.Button
        g.set_available_buttons([b.MOVE_FORWARD_BACKWARD_DELTA, b.MOVE_LEFT_RIGHT_DELTA, b.TURN_LEFT_RIGHT_DELTA])
        g.add_game_args("-nomonsters")
        g.set_seed(protocol["seed"])
        g.set_episode_timeout(0)
        g.init()
        self.pace = protocol["pace"]         # обычный шаг Doom 25: около 290 единиц/с при коридоре в 128
        self.down, self.dx, self.tics = set(), 0, 0

    def reset(self):
        self.game.new_episode()
        self.down, self.dx, self.tics = set(), 0, 0
        self.tick(RATE)                      # первые тики после старта игра не принимает повороты

    @property
    def now(self):
        return self.tics / RATE

    def grab(self):
        return self.game.get_state().screen_buffer

    def key(self, name, pressed):
        (self.down.add if pressed else self.down.discard)(name)

    def move(self, dx):
        self.dx += dx

    def tick(self, tics):
        """Поворот делается в первый тик, клавиши держатся все."""
        for _ in range(tics):
            pace = self.pace * (2 if "shift" in self.down else 1)
            ahead, aside = (pace * ((a in self.down) - (b in self.down)) for a, b in ("ws", "da"))
            self.game.make_action([ahead, aside, self.dx / SCALE], 1)
            self.dx = 0
            self.tics += 1

    def close(self):
        self.game.close()
        self.tmp.cleanup()


def position(world):
    """Настоящее место игрока. Вызывает только Judge."""
    import vizdoom as v
    return tuple(world.game.get_game_variable(x) for x in (v.GameVariable.POSITION_X, v.GameVariable.POSITION_Y))


class Judge:
    """Независимая оценка по координатам игры. Боту ничего не отдаёт."""
    def __init__(self, world, goal=None, path=None):
        self.world, self.goal, self.path, self.track = world, goal, path, []

    def look(self):
        self.track.append(position(self.world))

    def report(self):
        """Зона засчитана, если бот остановился в ней: проскочить через неё мало."""
        x, y = self.track[-1]
        left = math.dist((x, y), self.goal["centre"])
        off = [min(math.dist(p, q) for q in self.path) for p in self.track]
        return dict(goal=left <= self.goal["radius"], distance=round(left), off_median=round(statistics.median(off)), off_max=round(max(off)))


def wad(protocol):
    import vizdoom as v
    path = Path(v.__file__).with_name(protocol["wad"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != protocol["wad_sha256"]:
        raise SystemExit(f"{path.name}: не тот файл, на котором записан протокол")
    return path


def perform(world, script, each=lambda: None, turned=lambda degrees: None):
    """Те же команды, что у drive.py: w:1.5, w+shift:0.4, turn:-30. each: после каждого тика."""
    hands = Hands(world, lambda: True, SCALE)
    for item in script.split():
        what, _, amount = item.partition(":")
        amount = float(amount)
        if what == "turn":
            steps = max(1, math.ceil(abs(amount) / 10))
            for _ in range(steps):
                hands.apply(Command(turn=amount / steps))
                world.tick(1)
                each()
            turned(amount)
        else:
            hands.apply(Command(frozenset(what.split("+"))))
            for _ in range(round(amount * RATE)):
                world.tick(1)
                each()
            hands.release()
    for _ in range(RATE // 2):               # после клавиш игрок ещё скользит
        world.tick(1)
        each()


def teach(world, protocol, folder):
    """Один показ: узел каждые STEP секунд хода и после каждого поворота, как в teach.py."""
    world.reset()
    judge, nodes, state = Judge(world), [], dict(heading=0.0, last=0)

    def node():
        nodes.append(Node(frozenset(world.down), state["heading"], None, small(world.grab())))
        state["last"] = world.tics

    def each():
        judge.look()
        if world.down and world.tics - state["last"] >= round(STEP * RATE):
            node()

    def turned(degrees):
        state["heading"] += degrees
        node()
    judge.look()
    node()
    perform(world, protocol["lesson"], each, turned)
    node()
    Route.save(folder, nodes)
    (folder / "truth.json").write_text(json.dumps(judge.track), encoding="utf-8")       # только для Judge
    return judge.track


def autonomous(world, protocol, folder, prelude):
    """Один проход бота. Маршрут копируется: память об обходах из прошлых попыток не переходит."""
    cv2.setRNGSeed(protocol["seed"])         # RANSAC: попытка повторяется точь-в-точь
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(folder, tmp, dirs_exist_ok=True, ignore=shutil.ignore_patterns("truth.json"))
        world.reset()
        perform(world, prelude)
        judge = Judge(world, protocol["goal"], json.loads((folder / "truth.json").read_text()))
        follower = Follower(Route(tmp, Matcher(protocol["fov"])))
        hands = Hands(world, lambda: True, SCALE)
        began, spent, lost, back, searching, seen, steps = world.now, [], 0, 0, True, 0, 0
        start_search = False
        wall = time.perf_counter()
        while not (follower.done or follower.lost) and world.now - began < protocol["seconds"]:
            image = world.grab()
            start = time.perf_counter()
            command = follower.step(small(image), world.now - began, delay=0.0)
            spent.append(time.perf_counter() - start)
            now = bool(follower.search)
            if steps == 0:
                start_search = searching = now       # не узнал место сразу: это поиск старта, а не потеря дороги
            elif now != searching:
                lost, back, searching = lost + now, back + (not now), now
            steps += 1
            seen += follower.fix is not None
            hands.apply(command)
            world.tick(protocol["tics"])
            judge.look()
        hands.release()
        wall = time.perf_counter() - wall
        end = "done" if follower.done else "lost" if follower.lost else "timeout"
        r = judge.report()
        return dict(arm="bot", end=end, success=end == "done" and r["goal"], **r, game_s=round(world.now - began, 1), steps=steps,
                    seen=round(seen / max(1, steps), 2), start_search=start_search, lost=lost,
                    recovered=back - (start_search and back > 0), dodges=follower.dodges, wanders=follower.wanders,
                    p50_ms=round(1000 * np.percentile(spent, 50)), p95_ms=round(1000 * np.percentile(spent, 95)),
                    wall_s=round(wall, 1), fps=round(steps / wall, 1))


def replay(world, protocol, folder, prelude):
    """Контроль: те же клавиши показа вслепую."""
    world.reset()
    perform(world, prelude)
    judge = Judge(world, protocol["goal"], json.loads((folder / "truth.json").read_text()))
    began = world.now
    perform(world, protocol["lesson"], judge.look)
    r = judge.report()
    return dict(arm="replay", end="done", success=r["goal"], **r, game_s=round(world.now - began, 1))


def signature(protocol, folder):
    """Отпечаток маршрута: команды и кадры показа."""
    return Route(folder, Matcher(protocol["fov"])).signature


def attempt(job):
    """Одна попытка в своём процессе. Ошибка: отдельный исход, серию не прерывает."""
    protocol, folder, arm, start = job
    cv2.setNumThreads(1)
    row, world = dict(start=start["name"], kind=start["kind"], before=start["before"], arm=arm), None
    try:
        world = World(protocol)
        row |= (autonomous if arm == "bot" else replay)(world, protocol, folder, start["before"])
    except Exception as e:
        row |= dict(end="error", success=False, error=f"{type(e).__name__}: {e}")
    finally:
        if world:
            world.close()
    return row


def series(protocol, folder, jobs, out):
    if signature(protocol, folder) != protocol["route"]:
        raise SystemExit("маршрут не тот, что в протоколе: сначала teach с версиями из протокола")
    work = [(protocol, folder, arm, start) for start in protocol["starts"] for arm in ("bot", "replay")]
    rows = []
    with ProcessPoolExecutor(jobs) as pool:
        for row in pool.map(attempt, work):
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    out.parent.mkdir(exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        table = csv.DictWriter(f, list(dict.fromkeys(k for row in rows for k in row)))
        table.writeheader()
        table.writerows(rows)
    for line in summary(rows):
        print(line)


def summary(rows):
    for kind in dict.fromkeys(r["kind"] for r in rows):
        for arm in ("bot", "replay"):
            part = [r for r in rows if (r["kind"], r["arm"]) == (kind, arm)]
            ends = {e: sum(r["end"] == e for r in part) for e in ("lost", "timeout", "error")}
            yield f"{kind} {arm}: {sum(r['success'] for r in part)}/{len(part)}, не дошли сами: {ends}"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=("teach", "once", "series"))
    a.add_argument("--route", type=Path, default=HERE / "routes" / "doom_map01")
    a.add_argument("--before", default="")
    a.add_argument("--jobs", type=int, default=1)
    a.add_argument("--out", type=Path, default=HERE / "results" / "doom_series.csv")
    a = a.parse_args()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    have = {name: version(name) for name in protocol["versions"]}
    if have != protocol["versions"]:
        print("версии другие, результат может отличаться:", have)
    if a.what == "series":
        return series(protocol, a.route, a.jobs, a.out)
    world = World(protocol)
    try:
        if a.what == "teach":
            end = teach(world, protocol, a.route)[-1]
            print("показ закончен в", [round(v) for v in end], "отпечаток", signature(protocol, a.route))
        else:
            for run in (autonomous, replay):
                print(json.dumps(run(world, protocol, a.route, a.before), ensure_ascii=False))
    finally:
        world.close()


if __name__ == "__main__":
    main()
