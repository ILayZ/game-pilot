"""Бот для игр от первого и третьего лица. Игра задаётся профилем: bot/games/*.py, по умолчанию fnaf.

    python play.py                  # наблюдение: печатает решения, ввода нет
    python play.py --game witcher3   # другая игра
    python play.py --control        # настоящий ввод
    python play.py --control --now --objective "..."   # игра стоит на паузе: снять, играть, снова пауза
    python play.py --control --turn-test   # один оборот на 360 градусов, чтобы подобрать --counts-per-degree

F8 в окне игры: старт и пауза. F9: выход. Потеря фокуса ставит на паузу.
После паузы бот помнит, какие кнопки маршрута нажал: если начали попытку заново, перезапустите play.py.
Время работы ограничено.
Кадры окна игры уходят в Gemini: закройте уведомления поверх игры.
"""
import argparse, ctypes, json, os, queue, threading, time
from collections import deque
from dataclasses import replace
from pathlib import Path

import cv2
from PIL import Image

from bot.cue import DangerAlert, Listener, loopback
from bot.game import GameWindow, Hands, NoInput, WindowsInput
from bot.motor import Command, Motor
from bot.policy import Do, decide
from bot.profile import load, names
from bot import scan
from bot.reflex import ReflexObserver, playing, watch_open
from bot.shelter_watch import ShelterWatch
from bot.enemies import CHASE_SURE, Detector, Watcher
from bot.hiding import (RouteHiding, ShelterMemory, GuardAlarm, THREAT_MEMORY,
                        MEMORY_NEAR, ALARM_BLINK, ALARM_NEAR, ALARM_PASSING, ALARM_PROBE, ALARM_WINDOW)
from bot.tracking import Tracker
from bot.patrol import Patrol
from bot.latency import Cadence, Profile, RunWriter
from bot.series_control import cancelled, reason as stop_reason, request as request_stop
from bot.reflex import playing as series_playing
from bot.recorder import Recorder, RecordedInput
from bot.route import Follower, Matcher, Route, small
from bot.route_graph import GRAPH_FILE, GraphError, RouteGraph
from bot.graph_playback import GraphRoutes, GraphRun
from bot.west_arcade import Mission, Resume
from bot.state import BotState, Scene, View
from bot.strategist import PASSED, SCAN_MODEL, DailyLimit, ask, describe, encode, look, model

TICK = 0.05          # с
LOOK_HIDDEN = 7.0    # с: в укрытии спешить некуда, а запросов в сутки всего 500 на модель
SAME_SCAN = 2        # столько раз подряд картинка не изменилась между вопросами: осматриваемся, а не спрашиваем
SAME_STOP = 8        # и столько: заканчиваем запуск
LOST_VIEWS = 12      # столько ответов «не игра» подряд: заканчиваем запуск
SLIDE = 0.7          # с: упёрлись: сначала шаг вбок, он ничего не стоит
GRAB_NEAR, GRAB_SURE = .95, .6     # высота и уверенность: охранник вплотную, игра держит бота
GRAB_LIMIT, GRAB_FRESH = 3.0, .5    # с: дольше не стоим; старше кадру не верим
REST_REACH = 15      # узлов: ушли от рубильника дальше, ожидание уже ни к чему
SLIDE_EVERY = 7.0    # с: если опять упёрлись раньше, осматриваемся
LOOK_EVERY = 4.0     # с: бесплатный лимит 15 запросов в минуту


def pressed(key) -> bool:
    return bool(ctypes.windll.user32.GetAsyncKeyState(key) & 0x8001)


SEEN_AFTER = 0.17    # с: через столько поворот виден на экране (трансляция, замер вживую 0,11-0,19)
SPIN = 30            # градусов за 0,2 с: кадр смазан, рамкам не верим
EYES_HZ = 5     # Гц по умолчанию до замеров на ноутбуке


class MotionStats:
    """One aggregate per run, actual quantized mouse input."""
    def __init__(self):
        self.standing_turn_seconds = self.max_speed_change = 0.
        self.w_stops = 0
        self.reset_tick()

    def reset_tick(self):
        self.at = None
        self.speed = 0.
        self.walking = False

    def record(self, at, held, turn):
        dt = TICK if self.at is None else min(.3, max(.001, at - self.at))
        speed = turn / dt
        walking = "w" in held
        self.w_stops += int(self.walking and not walking)
        if turn and not ({"w", "a", "s", "d"} & held):
            self.standing_turn_seconds += dt
        self.max_speed_change = max(self.max_speed_change, abs(speed - self.speed))
        self.at, self.speed, self.walking = at, speed, walking

    def report(self):
        return dict(standing_turn_seconds=round(self.standing_turn_seconds, 3),
                    w_stops=self.w_stops,
                    max_turn_speed_change_deg_s=round(self.max_speed_change, 3))


class Session:
    """От F8 до паузы: между сессиями сохраняем только историю нажатий маршрута."""
    def __init__(self, profile, window, hands, log, objective=None, frames=None, guide="", route=None, offline=False, history=None, recorder=None, audio_alert=False, alarm_hide=False, shelter_cameras=False, smooth=False, motion_stats=None):
        self.profile, self.skills = profile, frozenset(profile.taps)
        self.window, self.hands, self._log = window, hands, log
        self.recorder = recorder
        self.smooth = smooth
        self.motion_stats = motion_stats
        self.submissions = {}
        self.last_result = float("-inf")
        self.yaw, self.yaws = 0.0, deque([(float("-inf"), 0.0)], maxlen=64)     # (когда поворот виден на экране, сумма градусов)
        self.tracker = Tracker(profile.chasers)
        self.patrol = None
        self.grab_from, self.grab_at = None, float("-inf")     # когда охранник схватил и когда его видели вплотную
        if recorder:
            recorder.reset()
            frames = None    # в этом режиме только кольцевая запись
        self.state, self.motor, self.observer = BotState(objective=objective, exit_known=bool(profile.exit_template)), Motor(profile), ReflexObserver(profile)
        self.frames = frames        # фоновая запись снимков сессии
        self.answers, self.busy, self.last_look = queue.Queue(), False, float("-inf")
        self.walking, self.shown = False, None
        self.guide = f"\n\nLevel guide:\n{guide}" if guide else ""
        self.finished = None            # причина закончить раньше времени
        self.asked_image, self.same = None, 0
        self.lost = 0                   # ответов «не игра» подряд, обзор их не обнуляет
        self.scan, self.ways = None, queue.Queue()
        self.graph = None
        if isinstance(route, GraphRoutes):
            if not offline:
                raise GraphError("graph playback requires offline mode")
            if route.graph.required_goals and not profile.done_template:
                raise GraphError("graph goals require visual interaction confirmation")
            self.graph = history if isinstance(history, GraphRun) and history.routes is route else GraphRun(route, self.log)
            self.graph.log = self.log
        self.route, self.offline = (None if self.graph else route), offline      # offline: Gemini не спрашиваем совсем
        self.mission_key = None
        self.rest = None                # (узел, до какого времени переждать после рубильника)
        self.mission = Mission.load(self.route) if profile.name == "fnaf" and self.route else None
        if isinstance(history, Resume):
            if self.mission and not history.mission.ended and history.history.route is route:
                self.mission, history = history.mission, history.history
            else:
                history = None
        self.follower, self.noted = None, 0.0
        self.hiding = (RouteHiding(profile.taps[Do.HIDE], profile.taps[Do.LEAVE_HIDING], profile.press, self.log)
                       if offline and profile.hide_template and profile.exit_template
                       and Do.HIDE in profile.taps and Do.LEAVE_HIDING in profile.taps else None)
        self.shelter_watch = (ShelterWatch(profile.watch_camera_tab, profile.shelter_cameras, self.log)
                              if shelter_cameras and self.hiding else None)
        self.watch_unverified = False
        self.hide_threat_at = float("-inf")
        self.left_shelter = False
        self.hide_nodes = set()
        self.shelters = ShelterMemory(self.route, self.observer, self.log) if self.hiding and self.route else None
        self.eyes, self.told = None, float("-inf")
        self.cadence = Cadence(EYES_HZ)
        self.profile_loop = self.accepted = self.frame_at = None
        if self.route:
            image = window.grab()
            if self.shelter_watch and watch_open(image, profile.menu_bar):
                self.watch_unverified = True
                self.finished = "часы открыты до подтвержденного входа"
            else:
                self._join_route(image, history)
        self.audio = None
        self.audio_started_at = None
        self.alert = DangerAlert(self.log) if audio_alert and self.hiding else None
        self.alarm = GuardAlarm(self.log) if alarm_hide and self.hiding else None
        self.alarm_nonplaying = float("-inf")
        self.slide_at, self.slide_key = float("-inf"), "d"
        if route and profile.enemies_model and Path(profile.enemies_model).exists():      # сети нет: идём без зрения
            self.eyes = Watcher(Detector(profile.enemies_model, profile.enemies, profile.fov))

    def log(self, kind, **data):
        if self.recorder:
            reason = None
            if kind == "route_end":
                if data.get("over"):
                    reason = "game_over"
                elif data.get("lost"):
                    reason = "lost"
                elif data.get("unresolved"):
                    reason = "interaction_failed"
            elif kind == "interaction_failed":
                reason = kind
            if reason:
                self.recorder.event(kind, details=data)
                self.recorder.trigger(reason)
            elif kind.startswith(("hide_", "alert_", "alarm_", "watch_")) or kind in ("recovery_candidate", "route_recovered", "search_match"):
                self.recorder.event(kind, details=data)
        self._log(kind, **data)

    def _dispatch(self, command, route_follower=None):
        if self.recorder:
            self.recorder.event("command", hold=sorted(command.hold), tap=command.tap, turn=command.turn)
        stats = self.profile_loop
        if stats:
            dispatch = time.monotonic()
            stats.add("policy", dispatch - self.captured)
        ok = False
        try:
            if getattr(command, "smooth", False):
                end = self.frame_at + TICK - .005 if self.frame_at is not None else None
                ok = self.hands.apply(command, until=end)
            else:
                ok = self.hands.apply(command)
        finally:
            if self.smooth:
                segments = self.hands.last_segments
                if route_follower is not None:
                    route_follower.reconcile_turn(command, segments, ok)
                for sent_at, turn in segments:
                    self.yaw += turn
                    self.yaws.append((sent_at + SEEN_AFTER, self.yaw))
            if self.motion_stats:
                self.motion_stats.record(time.monotonic(), self.hands.down, self.hands.last_turn)
        if stats:
            sent = time.monotonic()
            stats.add("dispatch", sent - dispatch)
            if ok and self.accepted is not None and command.hold:
                stats.add("escape", sent - self.accepted)
        if command.turn and not self.smooth:
            self.yaw += command.turn
            self.yaws.append((time.monotonic() + SEEN_AFTER, self.yaw))
        if self.recorder:
            self.recorder.event("dispatch", ok=ok, down=sorted(self.hands.down))
        return ok

    def start_audio(self, source=loopback):
        if self.audio is None:
            # F8 creates a new listener. Never act on a queued observation from
            # before its capture session, even if it is younger than 1 second.
            self.audio_started_at = time.monotonic()
            self.audio = Listener(source)

    def _audio_events(self, react=True):
        if self.alert:
            self.alert.advance(time.monotonic())
        while self.audio:
            try:
                kind, at, data = self.audio.events.get_nowait()
            except queue.Empty:
                break
            now = time.monotonic()
            data.update(source_time=at, age=round(now - at, 4))
            self.log(kind, **data)
            if self.recorder:
                self.recorder.event(kind, **data)
            if kind == "audio_error":
                self.audio_started_at = None
                if self.alert:
                    self.alert.end(now, "audio_error")
            elif kind == "danger_cue" and react and self.alert and self.follower:
                self.alert.offer(now, at, data.get("score"), self.audio_started_at)

    def _close_eyes(self):
        eyes, self.eyes = self.eyes, None
        if eyes is not None and not eyes.close():
            self.log("eyes_close_timeout")

    def close(self):
        """Сначала отпускаем клавиши, даже если детектор ещё обрабатывает кадр."""
        try:
            self._abandon_watch("session_stopped")
            self.hands.release()
        finally:
            try:
                if self.profile_loop:
                    self.profile_loop.finish()
                if self.alert:
                    self.alert.end(time.monotonic(), "pause")
                if self.alarm:
                    self.alarm.end(time.monotonic(), "pause")
                self.audio_started_at = None
                if self.audio:
                    if not self.audio.close():
                        self.log("audio_close_timeout")
                    self._audio_events(react=False)
                    self.audio = None
            finally:
                self._close_eyes()

    def history(self):
        """Что передать следующей сессии. Попытка кончилась: ничего."""
        if self.graph:
            # F8 never resets confirmed goals or blindly restarts a segment.
            # Deliberately fail closed on pause: restart play.py from a fresh
            # attempt and visually verified start anchor.
            if not self.graph.done:
                self.graph.stop("paused_restart_required")
            return self.graph
        over = self.state.view is not None and self.state.view.scene is Scene.GAMEOVER
        if self.finished or over or not self.follower:
            return None
        if self.mission:
            return None if self.mission.ended else Resume(self.follower.history, self.mission)
        return self.follower.history

    def _mission_event(self, data):
        if data:
            self.log("mission", **data)
            if self.recorder:
                self.recorder.event("mission", **data)

    def _join_route(self, image, history):
        """Найти себя на маршруте и идти по нему."""
        fix = self.route.locate(small(image))
        self.follower = Follower(self.route, self.profile.press, history=history, initial_fix=fix,
                                 success=self.observer.done if self.profile.done_template else None, smooth=self.smooth)
        self.log("route", found=fix and fix.node, points=fix and fix.points, total=len(self.route.nodes))

    def _waits(self, f, now):
        """Рубильник ответил: переждать на месте. Поиск дороги не отменяет ожидание, побег отменяет."""
        if not self.rest:
            return False
        node, until = self.rest
        reason = "danger" if f.fleeing else "time" if now >= until else "passed" if f.place > node + REST_REACH else None
        if reason:
            self.rest = None
            self.log("wait_end", node=node, place=round(f.place, 1), reason=reason)
            return False
        if f.search or f.recovery or f.relock:
            return False
        f.pause_walk(now)
        return True

    def _grabbed(self, f, now):
        """Охранник схватил: игра 1-2 с не слушает ввод. Не считаем ни узлы, ни повороты, потом идём с того же места."""
        if self.eyes and not self.eyes.error:
            at, enemies = self.eyes.seen
            if now - at < GRAB_FRESH and any(
                    e.name == "guard" and e.height >= GRAB_NEAR and e.sure >= GRAB_SURE for e in enemies):
                self.grab_at = at
        if now - self.grab_at >= GRAB_FRESH:
            if self.grab_from is not None:
                self.log("guard_grab_end", place=round(f.place, 1), seconds=round(now - self.grab_from, 2))
                self.grab_from = None
            return False
        if f.fleeing or f.search or f.key_node is not None or f.check:
            return False
        if self.grab_from is None:
            self.grab_from = now
            self.log("guard_grab", place=round(f.place, 1))
            if self.alarm:
                self.alarm.grabbed(now, f.place)
        if now - self.grab_from > GRAB_LIMIT:
            return False
        f.pause_walk(now)
        return True

    def _yield_to_patrol(self, f, now):
        if not self.patrol or f.key_node is not None or f.check or f.asked is not None:
            return False
        action = self.patrol.action(now, f.fleeing, f.search)
        if action and action != "hold":
            event = dict(track=self.patrol.track, side=self.patrol.side, place=round(f.place, 1))
            self.log("guard_" + action, **event)
            if self.recorder:
                self.recorder.event("guard_" + action, **event)
        if action in ("step", "hold", "recover", "pass", "clear") and not (f.fleeing or f.search):
            f.pause_walk(now)
        return action in ("step", "hold", "recover")

    def _graph_tick(self, image, now):
        g = self.graph
        self.walking = False
        if self.observer.over(image):
            g.stop("game_over")
        if g.failure or g.done:
            self.hands.release()
            self.finished = g.failure or "граф маршрута пройден"
            return False
        self._watch_enemies(image, now)
        edge = g.next_edge(small(image), now)
        if edge:
            self.route = g.routes.routes[edge.id]
            self.follower = Follower(self.route, self.profile.press, start=0,
                                     success=self.observer.done if self.profile.done_template else None, smooth=self.smooth)
            self.shelters = ShelterMemory(self.route, self.observer, self.log) if self.hiding else None
            self.hide_nodes = set()
            self.mission_key = None
            self.noted = 0.
        # This tick never moves: the next fresh frame goes through the normal
        # Follower/Session safety and detector path.
        self.hands.release()
        if g.failure:
            self.finished = g.failure
            return False
        return True

    def _graph_end(self, image, now):
        g, f = self.graph, self.follower
        if self.alarm and self.alarm.target is not None:
            self.alarm.skip(now, f, "edge_ended")
        self.hands.release()
        self.walking = False
        if f.failure:
            g.stop(f.failure)
        elif f.done:
            if self.hiding and self.hiding.active:
                g.stop("unresolved_shelter_on_edge")
            elif g.arrive(small(image), now, f.history.confirmed):
                self.follower = None
        else:
            touched = bool(f.history.pending or f.history.held or f.history.confirmed or f.history.skipped
                           or f.history.tries or f.key_node is not None or f.check or f.asked is not None
                           or self.hiding and self.hiding.active)
            if g.abandon(small(image), now, touched=touched):
                self.follower = None
        if g.done or g.failure:
            self.finished = g.failure or "граф маршрута пройден"
            self.log("route_end", done=g.done, lost=bool(g.failure), graph=True,
                     confirmed=list(g.confirmed), reason=g.failure)
            return False
        return True

    def _follow(self, image, now) -> bool:
        f = self.follower
        if self.offline and self.observer.over(image):
            self.hands.release()
            if self.alarm:
                self.alarm.end(now, "game_over")
            if self.hiding and self.hiding.active:
                self.log("hide_failed", time=now, node=round(f.place, 1), reason="game_over",
                         phase=self.hiding.phase)
            if self.mission:
                self._mission_event(self.mission.end())
            if self.graph:
                self.graph.stop("game_over")
            self.log("route_end", done=False, lost=False, over=True, place=round(f.place, 1))
            self.follower, self.finished = None, "игра окончена"
            return False
        if self.graph and (f.done or f.lost or f.failure or self.graph.expired(now)):
            return self._graph_end(image, now)
        if self.alarm and (not self.state.reflex or not self.state.reflex.playing):
            self.alarm_nonplaying = now
            self.alarm.first = None
        self._watch_enemies(image, now)
        known = set(f.history.confirmed)
        if self.hiding and not f.failure:
            # Measure the E hold from the decision, after capture/detection.
            hide_now = time.monotonic() if self.frame_at is not None else now
            command = self._hide_route(f, hide_now)
            if command is not None:
                self.walking = False
                self._log_recovery_candidates(f)
                f.listen(small(image))
                self._log_confirmed(f, known, now)
                if self.hiding.failure:
                    self.hands.release()
                    self.finished = self.hiding.failure
                    return False
                return self._dispatch(command, route_follower=f if self.smooth else None)
        if self._waits(f, now):
            self.walking = False
            return self._dispatch(Command())
        if self._grabbed(f, now):
            self.walking = False
            return self._dispatch(Command())
        if self._yield_to_patrol(f, now):
            self.walking = False
            if self.finished:
                self.hands.release()
                return False
            return self._dispatch(Command(frozenset({"s" if self.patrol.backing else self.patrol.side})))
        recovery = f.recovery
        prior_fix = f.fix
        if self.smooth:
            f.smooth_suspended = bool(self.alarm and self.alarm.target is not None)
        command = f.step(small(image), now)
        self._log_recovery_candidates(f)
        if (self.hiding and self.state.reflex and self.state.reflex.playing
                and self.state.reflex.hide_prompt and f.fix and f.fix is not prior_fix
                and not (f.search or f.fleeing or f.recovery)
                and f.fix.node not in self.hide_nodes):
            self.hide_nodes.add(f.fix.node)
            self.log("hide_spot_seen", time=now, node=f.fix.node, points=f.fix.points)
        if self.shelters:
            localized = (not (f.search or f.fleeing or f.recovery) and f.fix is not prior_fix
                         and self.state.reflex and self.state.reflex.playing)
            self.shelters.observe(now, f.fix if localized else None,
                                  localized and self.state.reflex.hide_prompt)
        if recovery and f.recovery is None:
            self.log("route_recovered", node=f.fix.node, points=f.fix.points,
                     low=round(recovery.low, 1), high=round(recovery.high, 1))
        self._log_confirmed(f, known, now)
        if self.recorder:
            self.recorder.event("route", place=f.place, heading=f.heading, search=f.search, fleeing=f.fleeing,
                                fix=None if not f.fix else dict(node=f.fix.node, points=f.fix.points,
                                                               error=f.fix.error, scale=f.fix.scale),
                                holding=f.key_node, pending=sorted(f.history.pending),
                                held=sorted(f.history.held), confirmed=sorted(f.history.confirmed),
                                skipped=sorted(f.history.skipped), tries=dict(f.history.tries), waiting=f.check and f.check[0],
                                **({"edge": self.graph.active.id} if self.graph and self.graph.active else {}))
        if self.graph and (f.done or f.lost or f.failure):
            return self._graph_end(image, now)
        if f.failure:
            self.hands.release()
            self.log("interaction_failed", reason=f.failure, place=round(f.place, 1), pending=sorted(f.history.pending),
                     frame=self._save(image) if self.frames else None)
            self.finished = f.failure
            return False
        self.walking = "w" in command.hold and not command.turn
        if self.offline and (f.done or f.lost):
            self.hands.release()
        if now - self.noted >= 1 or f.done or f.lost:
            self.noted = now
            name = self._save(image) if self.frames else None
            self.log("follow", place=round(f.place, 1), search=f.search, dodges=f.dodges, drift=f.drift and round(f.drift), points=f.fix and f.fix.points, error=f.fix and round(f.fix.error, 1),
                     fleeing=f.fleeing, seen=self.eyes and [[e.name, round(e.sure, 2), round(e.angle), round(e.height, 2)] for e in self.eyes.seen[1]],
                     heading=round(f.heading), hold=sorted(command.hold), frame=name,
                     **({"taught_wait": getattr(f, "taught_wait", False)} if getattr(self, "series_mode", False) else {}))
        if f.done or f.lost:
            unresolved = sorted((f.history.skipped | f.history.pending) - f.history.confirmed)
            self.log("route_end", done=f.done and not unresolved, lost=f.lost, place=round(f.place, 1),
                     node=f.arrival.node if f.done and f.arrival else None,
                     points=int(f.arrival.points) if f.done and f.arrival else None,
                     unresolved=unresolved, held=sorted(f.history.held),
                     **({"mission": self.mission.summary()} if self.mission else {}))
            self.follower = None
            if self.offline:
                self.finished = "маршрут пройден" if f.done else "потерял маршрут"
                if f.done and unresolved:
                    self.finished = f"остались непроверенные действия: {unresolved}"
                return False
        return self._dispatch(command, route_follower=f if self.smooth else None)

    def _log_recovery_candidates(self, f):
        for event in f.search_events:
            self.log("search_match", **event)
        f.search_events.clear()
        for event in f.wander_events:
            self.log("wander", **event)
        f.wander_events.clear()
        for event in f.recovery_events:
            self.log("recovery_candidate", **event)
        f.recovery_events.clear()

    def _log_confirmed(self, f, known, now):
        # Both ordinary route ticks and hiding ticks may confirm a previously
        # pending route press. Shelter E never changes f.key_node.
        for node in sorted(f.history.confirmed - known):
            if self.mission:
                self._mission_event(self.mission.confirm(node))
                if node in self.mission.waits:
                    self.rest = node, now + self.mission.waits[node]
                    self.log("wait_start", node=node, seconds=self.mission.waits[node])
            self.log("interaction_confirmed", node=node, tries=f.history.tries.get(node, 0),
                     **({"edge": self.graph.active.id} if self.graph and self.graph.active else {}))
        if self.mission:
            if f.key_node is not None and f.key_node != self.mission_key:
                self._mission_event(self.mission.press(f.key_node))
            self.mission_key = f.key_node

    def _hide_route(self, f, now):
        h = self.hiding
        # Fresh detector result only. Unknown is never counted as clear.
        threat = None
        if self.eyes and not self.eyes.error:
            at, enemies = self.eyes.seen
            after_watch = self.shelter_watch.closed_at if self.shelter_watch else None
            if 0 <= now - at < .6 and (after_watch is None or at > after_watch):
                threat = any(e.name in self.profile.enemies and e.sure >= CHASE_SURE for e in enemies)
                if threat:
                    self.hide_threat_at = at
        reflex = self.state.reflex
        # A recovery only follows a chase, so it is a threat by itself. A plain
        # search counts only while an enemy or a guard was seen recently.
        # After a shelter the bot is still finding the route, but nobody chases it.
        self.left_shelter = self.left_shelter and not f.fleeing
        chased = f.fleeing or f.recovery is not None and not f.recovery.wide and not self.left_shelter
        recent = chased or now - self.hide_threat_at <= THREAT_MEMORY
        eligible = chased or bool(f.search) and recent
        before = h.phase
        alarm_reverse = bool(self.alarm and self.alarm.reverse)
        alarm_eligible, alarm_command = self._alarm_route(f, now, reflex, threat)
        # The reverse approach borrows GP-18 locomotion, not its visual
        # threat eligibility. A real accepted chase takes ownership.
        if (alarm_reverse or self.alarm and self.alarm.reverse) and not h.active:
            eligible = False
        # The existing visual escape and shelter logic has priority. Sound
        # can only offer a hide at the live prompt; no direction or search.
        audio_eligible = False
        if self.alert:
            self.alert.advance(now)
            if self.alert.active and not self.alert.spent:
                if h.active:
                    self.alert.spend(now, "existing_hide")
                elif eligible or threat is True:
                    self.alert.action(now, "visual_priority")
                elif f.key_node is not None or f.check is not None or f.history.pending:
                    self.alert.action(now, "press_pending")
                else:
                    audio_eligible = True
                    known = self.shelters.nearby(f, now) if self.shelters else None
                    if reflex and reflex.playing and reflex.hide_prompt and not h.blocked:
                        self.alert.action(now, "confirm_hide_prompt", known_shelter=known)
                    else:
                        self.alert.action(now, "follow_route", known_shelter=known)
        alarm_until = ((self.alarm.until or 0.) if self.alarm and
                       (self.alarm.hiding or alarm_eligible) else 0.)
        if self.shelter_watch and h.hidden_at == self.shelter_watch.last_entry:
            alarm_until = max(alarm_until, self.shelter_watch.danger_until)
        command = h.step(now, f.place, reflex, eligible or audio_eligible or alarm_eligible,
                         threat, recent or audio_eligible or alarm_eligible,
                         alarm_until=alarm_until)
        if command is None and alarm_command is not None:
            command = alarm_command
        if command is None and self.shelters and not h.active and not h.blocked and not (self.alarm and self.alarm.reverse):
            command = self.shelters.seek(f, now, reflex, threat)
        if command is None:
            return None
        # Never route a shelter E press through InteractionHistory.
        if before == "idle" and h.active:
            if self.alarm and alarm_eligible:
                self.alarm.hiding = True
                self.alarm.target = None
                self.alarm.reverse = False
            if self.alert and self.alert.active and not self.alert.spent:
                self.alert.spend(now, "hide_attempt" if audio_eligible and h.phase == "enter_hold"
                                 else "visual_hide")
            if self.shelters:
                self.shelters.cancel()
            f.suspend_for_hide()
        f.at = now
        if before in ("leave_wait", "hidden") and h.phase == "idle" and not h.failure:
            f.recover_after_hide(now)
            self.left_shelter, self.hide_threat_at = True, float("-inf")
            if self.alarm and self.alarm.hiding:
                self.alarm.end(now, "left_shelter")
        elif before == "enter_wait" and h.phase == "idle" and not h.failure:
            f.resume_failed_hide(now)
            if self.alarm and self.alarm.hiding:
                if f.fleeing:
                    f.recover_after_hide(now)
                    self.left_shelter = True
                    self.hide_threat_at = float("-inf")
                self.alarm.end(now, "entry_not_confirmed")
        return command

    def _alarm_abort(self, f, now, reason, visual=False):
        a = self.alarm
        if a.reverse:
            if self.shelters:
                self.shelters.cancel()
            if visual:
                # The actual chaser can start a fresh escape immediately.
                f.flee_until = 0.
            else:
                f.recover_after_hide(now)
                self.left_shelter = True
                self.hide_threat_at = float("-inf")
        a.skip(now, f, reason)

    def _alarm_route(self, f, now, reflex, threat):
        a = self.alarm
        if not a:
            return False, None
        if a.active and now >= a.until and a.target is not None:
            self._alarm_abort(f, now, "window_elapsed")
        a.advance(now)
        if not a.active:
            return False, None
        if self.grab_from is not None and now - self.grab_from <= GRAB_LIMIT and not (a.decided or f.fleeing or self.hiding.active):
            return False, None      # пока держат, игра не слушает ввод: укрытие выберем, когда отпустят
        if self.hiding.active:
            if not a.decided:
                a.skip(now, f, "existing_hide")
            return False, None
        pending = (f.key_node is not None or f.check is not None or f.asked is not None
                   or f.history.pending or self.rest is not None
                   or (reflex and reflex.use_since is not None))
        if not (pending or f.fleeing or f.recovery) and a.undecided(f, self.shelters, now, reflex and reflex.playing):
            return False, None
        if pending or (f.fleeing or f.recovery or f.search or f.relock) and not a.reverse:
            if not a.decided or a.target is not None:
                self._alarm_abort(f, now, "press_pending" if pending else "visual_priority")
            return False, None
        if not reflex or not reflex.playing:
            a.unseen = now if a.unseen is None else a.unseen
            if now - a.unseen >= ALARM_BLINK:
                if a.target is not None:
                    self._alarm_abort(f, now, "not_playing")
                elif not a.decided:
                    a.skip(now, f, "not_playing")
            return False, None
        a.unseen = None
        if not a.decided:
            a.select(f, self.shelters, now)
            if a.reverse:
                f.flee(now)
                # Same retreat mechanics and same checked corridor as GP-19.
        if a.target is None:
            # До укрытия не дойти или его не нашли, но подсказка попалась по дороге.
            passing = reflex.hide_prompt and now < a.until - ALARM_WINDOW + ALARM_PASSING and not self.hiding.blocked
            return (True, Command()) if passing else (False, None)
        prompt = reflex.hide_prompt and not self.hiding.blocked      # подсказка уже есть: дать время нажать
        if now >= a.deadline and not prompt or f.off_route or (a.reverse and not f.fleeing):
            self._alarm_abort(f, now, "approach_timeout_or_lost")
            return False, None
        if a.reverse and a.look_until is None:      # обычный побег короче: бежим, пока не добежим до укрытия
            f.flee_until = max(f.flee_until, min(now + .3, a.deadline))
        if a.reverse and f.turning_away:
            return False, None
        if abs(a.target - f.place) > ALARM_NEAR and not reflex.hide_prompt and a.look_until is None:
            passed = a.reverse and f.place < a.target or not a.reverse and f.place > a.target
            if passed and abs(a.target - f.place) > MEMORY_NEAR:
                self._alarm_abort(f, now, "passed")
            if not passed or a.target is None:
                return False, None
        # Forward: keep following until the taught target or its live prompt.
        # Reverse: brake near the target rather than overshooting it.
        if not a.reverse and f.place < a.target and not reflex.hide_prompt and a.look_until is None:
            return False, None
        if a.look_until is None:
            a.look_until = now + sum(seconds for _, seconds in ALARM_PROBE)
            a.deadline = max(a.deadline, a.look_until + .1)
        if now >= a.look_until and not prompt:
            self._alarm_abort(f, now, "prompt_missing")
            return False, None
        # Brake only within the bounded look window; RouteHiding alone may
        # press E, and only after two stable live prompt observations.
        f.pause_walk(now)
        if f.recovery:
            f.recovery.previous = None
        if reflex.hide_prompt:
            return True, Command()
        left = a.look_until - now
        for key, seconds in reversed(ALARM_PROBE):
            if left <= seconds:
                return True, Command(frozenset({key}))
            left -= seconds
        return True, Command()

    def _yaw(self, at):
        """Куда повёрнута камера на кадре, снятом в момент at."""
        return next(turn for seen, turn in reversed(self.yaws) if seen <= at or seen == self.yaws[0][0])

    def _watch_enemies(self, image, now):
        """Показать кадр сети и бежать назад, если впереди тот, кто гонится."""
        if not self.eyes:
            return
        # Онлайн решение может быть принято заметно позже самого снимка.
        captured = self.frame_at if self.frame_at is not None else now
        if self.cadence.due(captured):
            if self.recorder:
                self.submissions[captured] = self.recorder.frame
                if len(self.submissions) > 64:
                    del self.submissions[next(iter(self.submissions))]
                self.recorder.event("submit", source_time=captured)
            if self.patrol:
                self.patrol.capture(image, captured)
            self.eyes.show(image, captured)
        at, enemies = self.eyes.seen
        if (self.shelter_watch and self.shelter_watch.closed_at is not None
                and at <= self.shelter_watch.closed_at):
            return  # do not consume a result from before Fazwatch closed
        if self.frame_at is not None:
            now = time.monotonic()
        chosen = None
        if at > self.last_result:
            self.last_result = at
            stale = now - at >= .6
            if self.profile_loop:
                self.profile_loop.add("frame_age", now - at)
                self.profile_loop.count("stale" if stale else "fresh")
            yaw = self._yaw(at)
            turning = abs(yaw - self._yaw(at - .2)) > SPIN
            rows = [] if stale or self.eyes.error else self.tracker.update(at, enemies, turning, yaw)
            chosen = self.tracker.pick(rows)
            if self.alarm and self.follower:
                reflex = self.state.reflex
                playing = bool(reflex and reflex.playing and at > self.alarm_nonplaying
                               and not self.eyes.error)
                self.alarm.observe(now, at, enemies, playing, self.follower.place)
                if chosen and self.alarm.target is not None:
                    self._alarm_abort(self.follower, now, "visual_priority", visual=True)
            if self.graph:
                maybe_chaser = any(e.name in self.profile.chasers and e.sure >= CHASE_SURE for e in enemies)
                # Same accepted tracker result as the ordinary escape logic.
                # A rejected but visible chaser is uncertainty, not clearance.
                threat = None if stale or self.eyes.error else (True if chosen else None if maybe_chaser else False)
                self.graph.observe_threat(now, threat)
            if self.patrol and rows:
                self.patrol.observe(rows, at, yaw, turning)
            candidates = []
            for i, e in enumerate(enemies):
                row = rows[i] if rows else None
                reason = "stale" if stale else "detector_error"
                if row:
                    reason = None if row is chosen else "lower_rank" if row.accepted else row.reason
                candidates.append(dict(name=e.name, score=e.sure, angle=e.angle, height=e.height,
                                       box=e.box, rejected=reason, track=row.id if row else None,
                                       decision=row.reason if row else reason, ttc=row.ttc if row else None))
            if self.recorder:
                self.recorder.event("result", source_frame=self.submissions.pop(at, None),
                                    source_time=at, age=now-at, stale=stale, turning=turning, candidates=candidates)
            elif candidates:
                self.log("tracks", source_time=at, turning=turning, candidates=candidates)
        if self.eyes.error:
            if self.recorder:
                self.recorder.event("detector_error", error=self.eyes.error)
            self.log("eyes_error", error=self.eyes.error)
            self._close_eyes()
        elif at > self.told and now - at < 0.6:
            self.told = at
            enemy = chosen.enemy if chosen else None
            started = enemy and self.follower is not None and not (self.hiding and self.hiding.active) and self.follower.flee(now, enemy.angle)
            if started and self.profile_loop:
                self.accepted = now
                self.profile_loop.count("accepted")
            if self.recorder and enemy:
                self.recorder.event("threat", source_time=at, name=enemy.name, started=started)
            if started:
                if self.shelters:
                    self.shelters.begin_escape(self.follower, now)
                self.log("flee", name=enemy.name, sure=round(enemy.sure, 2), angle=round(enemy.angle), height=round(enemy.height, 2),
                         place=round(self.follower.place, 1), late=round(now - at, 2), frame=self._save(image) if self.frames else None)

    def _save(self, image):
        return self.frames.save(image)

    def _ask(self, image, at, objective):
        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        self.answers.put(look(rgb, at, self.profile.prompt + self.guide, objective, fov=self.profile.fov, places=self.state.places))

    def _ask_way(self, image, objective, ways):
        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        goal = (scan.GOAL.format(objective) if objective else "") + self.guide
        if self.state.places:
            goal += PASSED.format(", ".join(map(str, self.state.places)))
        raw, way, error, use, start = "", None, None, None, time.monotonic()
        for prefer in (SCAN_MODEL, None):
            try:
                use = model(prefer)
                raw = ask(encode(rgb, rgb.width), scan.PROMPT.format(goal=goal), use=use)
                way = scan.parse(raw, self.profile.fov)
                break
            except Exception as e:       # сеть, лимит или формат: вторая модель, потом запасной путь scan
                error = f"{error or ''} {use}: {describe(e, use)}".strip()
        ways.put((way, raw, error, round(time.monotonic() - start, 2)))

    def _scan(self, image, now) -> bool:
        """Обзор вместо обычного такта. Обычные вопросы к Gemini в это время не задаются."""
        def send(picture):
            self.last_look = time.monotonic()
            if self.frames:
                self.log("frame", name=self._save(picture))
            threading.Thread(target=self._ask_way, args=(picture, self.state.objective, self.ways), daemon=True).start()
        if self.scan is None:
            self.scan, self.ways = scan.Scan(send, now), queue.Queue()   # опоздавший ответ прошлого обзора сюда не попадёт
            self.log("scan")
        while not self.ways.empty():
            way, raw, error, seconds = self.ways.get()
            self.log("way", degrees=way, raw=raw, error=error, seconds=seconds)
            self.scan.answer(way)
        command = self.scan.step(image, now)
        self.walking = False
        if self.scan.done:
            if self.scan.stuck_camera:
                self.log("camera", error="камера не поворачивается")
            self.scan, self.motor, self.shown = None, Motor(self.profile), None
            self.state = self.state.see(View(now, Scene.PLAY))   # путь выбран: прямо
        return self._dispatch(command)

    def _abandon_watch(self, reason):
        watch = self.shelter_watch
        if watch and watch.active:
            self.watch_unverified = True
            watch.abandon(time.monotonic(), reason)

    def _watch_tick(self, image, now):
        """Own all watch frames before any route, mission or chase observation."""
        watch = self.shelter_watch
        if not watch:
            return None
        open_seen = watch_open(image, self.profile.menu_bar)
        if self.observer.over(image):
            self._abandon_watch("game_over")
            return None  # normal route-end logging handles it without input
        if self.observer.paused(image) and watch.active:
            self._abandon_watch("paused")
            self.hands.release()
            self.finished = "игра на паузе во время просмотра камер"
            return False
        h, f = self.hiding, self.follower
        if not f or h.phase != "hidden":
            if open_seen or watch.active:
                self._abandon_watch("outside_confirmed_shelter")
                self.hands.release()
                self.finished = "часы вне подтвержденного укрытия"
                return False
            return None
        if open_seen and not watch.active and watch.last_entry == h.hidden_at:
            self.watch_unverified = True
            self.log("watch_failed", time=now, reason="unexpected_reopened_watch")
            self.hands.release()
            self.finished = "часы открылись после окончания проверки"
            return False
        playable = playing(image, self.profile.menu_bar) and not self.observer.paused(image)
        inside = playable and self.observer._found(image, self.observer.exit_template, self.observer.exit_area)
        result = watch.step(now, h.hidden_at, image, open_seen=open_seen,
                            playable=playable, inside=inside)
        if result is None:
            return None
        self.walking = False
        f.at = now
        h.clear_since = h.clear_last = h.gone_since = h.gone_last = None
        # The next fresh local detector observations must earn the normal
        # 1-second clear interval from scratch.
        if self.alarm:
            self.alarm_nonplaying = now
            self.alarm.first = None
        if result.terminal:
            self.watch_unverified = True
            self.hands.release()
            self.finished = result.terminal
            return False
        if not self._dispatch(result.command):
            self._abandon_watch("input_not_allowed")
            self.finished = "ввод в часы прерван"
            return False
        if result.point is not None and not self.hands.click_at(result.point):
            if not self.hands.allowed():
                self._abandon_watch("input_not_allowed")
                self.finished = "ввод в часы прерван"
                return False
            watch.click_failed(now)
        return True

    def step(self) -> bool:
        if self.watch_unverified:
            self.hands.release()
            return False
        if not self.window.focused():      # до снимка: иначе в кадр попадёт чужое окно
            self._abandon_watch("focus_lost")
            self.hands.release()
            return False
        now = time.monotonic()
        self.frame_at = now
        self.accepted = None
        if self.profile_loop:
            self.profile_loop.tick(now, TICK)
        image = self.window.grab()
        if self.profile_loop:
            self.captured = time.monotonic()
            self.profile_loop.size = list(image.shape[1::-1])
            self.profile_loop.add("capture", self.captured - now)
        if not self.window.focused():
            self._abandon_watch("focus_lost")
            self.hands.release()
            return False
        if self.recorder:
            self.recorder.capture(image)
        if self.shelter_watch:
            handled = self._watch_tick(image, now)
            if handled is not None:
                return handled
        self._audio_events()
        if self.mission:
            self.mission.advance()
            if self.mission.frame == 1:
                self._mission_event(self.mission.event("started"))
            if self.mission.final and self.mission.template is not None and not self.mission.complete:
                self._mission_event(self.mission.observe(small(image)))
        self.state = self.state.sense(self.observer.observe(image, now, self.walking))
        while not self.answers.empty():
            answer = self.answers.get()
            self.busy = False
            self.log("look", seconds=round(answer.seconds, 2), raw=answer.raw, error=answer.error)
            if answer.view:
                if (self.recorder and answer.view.scene is Scene.GAMEOVER
                        and (not self.state.view or self.state.view.scene is not Scene.GAMEOVER)):
                    self.recorder.trigger("game_over")
                if self.mission and answer.view.scene is Scene.GAMEOVER and not self.mission.ended:
                    self._mission_event(self.mission.end())
                    self.follower = None
                self.state = self.state.see(answer.view)
                self.lost = self.lost + 1 if answer.view.scene is Scene.OTHER else 0
        if self.lost >= LOST_VIEWS:
            self.finished = "игры долго не видно, запросы бережём"
            self.hands.release()
            return False
        if self.offline:
            if self.follower:
                return self._follow(image, now)
            if self.graph:
                return self._graph_tick(image, now)
            self.finished = "место на маршруте не найдено"
            return False
        try:
            model()
        except DailyLimit as e:
            self.finished = str(e)
            self.hands.release()
            return False
        if self.scan:
            if not self.state.hidden and decide(self.state, now, self.skills).do is not Do.USE:
                return self._scan(image, now)
            self.scan, self.motor, self.ways = None, Motor(self.profile), queue.Queue()   # кнопка или укрытие важнее обзора
        if not self.busy and now - self.last_look >= (LOOK_HIDDEN if self.state.hidden else LOOK_EVERY):
            if self.asked_image is not None and not self.state.hidden and scan.alike([self.asked_image, image]):
                self.same += 1
            else:
                self.same = 0
            self.asked_image = image
            if self.same >= SAME_STOP:
                self.finished = "ничего не меняется, запросы бережём"
                self.hands.release()
                return False
            if self.same >= SAME_SCAN:
                self.last_look = now
                return self._scan(image, now)
            self.busy, self.last_look = True, now
            if self.frames:
                self.log("frame", name=self._save(image))
            threading.Thread(target=self._ask, args=(image, now, self.state.objective), daemon=True).start()

        now = time.monotonic()
        action = decide(self.state, now, self.skills)
        if self.follower and action.do in (Do.WAIT, Do.EXPLORE, Do.SCAN, Do.OPEN_WATCH, Do.USE) and not self.state.hidden:
            return self._follow(image, now)
        reflex = self.state.reflex
        if action.do is Do.SCAN and reflex.stuck_since is not None and action.basis == reflex.stuck_since and now - self.slide_at > SLIDE_EVERY:
            self.slide_at, self.slide_key = now, "a" if self.slide_key == "d" else "d"
            self.log("slide", key=self.slide_key)
        if now - self.slide_at < SLIDE and action.do in (Do.SCAN, Do.EXPLORE):
            self.walking = False
            return self._dispatch(Command(frozenset({"w", self.slide_key})))
        if action.do is Do.SCAN:
            return self._scan(image, now)
        command = self.motor.step(action, now)
        if action.do is Do.USE and command.tap:
            self.state = replace(self.state, used_at=now)
        self.walking = "w" in command.hold and not command.turn
        if (action.do, action.turn) != self.shown or command.tap:
            self.shown = action.do, action.turn
            self.log("action", do=action.do.value, turn=action.turn.value, tap=command.tap)
        return self._dispatch(command)


def turn_test(hands):
    for _ in range(40):
        if not hands.apply(Command(turn=9.0)):
            return
        time.sleep(TICK)


def smooth_mode(choice, route, turn_test=False):
    """Плавная ходьба включена по умолчанию, если есть маршрут."""
    return bool(route and not turn_test) if choice is None else choice


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--game", default="fnaf", choices=names())
    a.add_argument("--control", action="store_true", help="отправлять настоящий ввод")
    a.add_argument("--now", action="store_true", help="игра на паузе: начать без F8 и в конце вернуть паузу")
    a.add_argument("--objective", help="начальное задание для Gemini")
    a.add_argument("--guide", type=Path, help="текст с ориентирами уровня, например guides/west_arcade.txt")
    a.add_argument("--route", type=Path, help="папка маршрута, записанного teach.py")
    a.add_argument("--record-failures", action="store_true", help="кольцевая запись, F7 сохранить")
    a.add_argument("--audio-cue", action="store_true", help="FNAF: слушать системный звук, только журнал")
    a.add_argument("--alarm-hide", action="store_true", help="FNAF offline: переждать тревогу охранника в ближайшем укрытии")
    a.add_argument("--audio-alert", action="store_true", help="FNAF offline: сигнал разрешает укрытие по живой подсказке")
    a.add_argument("--smooth", action=argparse.BooleanOptionalAction, default=None, help="плавная ходьба по маршруту; включена сама, --no-smooth возвращает прежнюю")
    a.add_argument("--offline", action="store_true", help="только маршрут, без Gemini")
    a.add_argument("--shelter-cameras", action="store_true", help="FNAF offline: смотреть камеры из укрытия")
    a.add_argument("--guard-avoid", action="store_true", help="уходить в сторону от патруля FNAF")
    a.add_argument("--guard-timeout", type=float, default=.6, help="максимум секунд на шаг в сторону")
    a.add_argument("--eyes-hz", type=int, choices=(5, 10, 15), default=EYES_HZ)
    a.add_argument("--cv-threads", type=int, choices=range(1, 33))
    a.add_argument("--profile-loop", action="store_true", help="замер тактов по сессиям после 5 с прогрева")
    a.add_argument("--turn-test", action="store_true")
    a.add_argument("--counts-per-degree", type=float, help="чувствительность мыши (иначе из профиля), подобрать через --turn-test")
    a.add_argument("--minutes", type=float, default=4.0)
    a.add_argument("--series-stop-file", type=Path, help=argparse.SUPPRESS)
    a.add_argument("--series-log", type=Path, help=argparse.SUPPRESS)
    parser = a
    a = parser.parse_args()
    if a.series_stop_file or a.series_log:
        runs = (Path(__file__).resolve().parent/"runs").resolve()
        if not (a.series_stop_file and a.series_log and a.game=="fnaf"
                and a.control and a.now and a.offline and a.route):
            raise SystemExit("служебные параметры серии требуют FNAF offline --now --control --route")
        a.series_stop_file, a.series_log = a.series_stop_file.resolve(), a.series_log.resolve()
        if (not a.series_log.is_relative_to(runs) or not a.series_stop_file.is_relative_to(runs)
                or a.series_log.parent!=a.series_stop_file.parent or a.series_log.exists()):
            raise SystemExit("некорректная или существующая папка журнала серии")
        if cancelled(a.series_stop_file):
            raise SystemExit("Попытка остановлена до старта")
    if not (a.turn_test or a.offline) and not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("Задайте переменную окружения GEMINI_API_KEY")
    if a.now and not a.control:
        raise SystemExit("--now работает только вместе с --control")
    if not 0 < a.guard_timeout <= 1:
        parser.error("--guard-timeout: от 0 до 1 секунды, не включая 0")
    if a.cv_threads:
        cv2.setNumThreads(a.cv_threads)
    if a.smooth and (not a.route or a.turn_test):
        parser.error("--smooth требует --route")
    a.smooth = smooth_mode(a.smooth, a.route, a.turn_test)
    if a.alarm_hide and (a.game != "fnaf" or not a.offline or not a.route or a.turn_test):
        parser.error("--alarm-hide требует --game fnaf --offline --route")
    if a.audio_alert and (a.game != "fnaf" or not a.offline or not a.route or a.turn_test):
        parser.error("--audio-alert требует --game fnaf --offline --route")
    if a.shelter_cameras and (a.game != "fnaf" or not a.offline or not a.route or a.turn_test):
        parser.error("--shelter-cameras требует --game fnaf --offline --route")
    if a.guard_avoid and a.game != "fnaf":
        parser.error("--guard-avoid доступен только для fnaf")
    if a.audio_cue and a.game != "fnaf":
        parser.error("--audio-cue доступен только для fnaf")
    profile = load(a.game)
    guide = a.guide.read_text(encoding="utf-8") if a.guide else ""
    route = None
    if a.route:
        matcher = Matcher(profile.fov, profile.overlay, profile.messages, profile.hint)
        if (a.route / GRAPH_FILE).exists():
            if not a.offline or a.turn_test:
                parser.error("graph route requires --offline and cannot be used with --turn-test")
            try:
                graph = RouteGraph.load(a.route)
                if graph.required_goals and not profile.done_template:
                    raise GraphError("graph goals require visual interaction confirmation")
                route = GraphRoutes.load(graph, matcher)
            except GraphError as exc:
                parser.error(str(exc))
        else:
            route = Route(a.route, matcher)
    scale = a.counts_per_degree or profile.counts_per_degree
    if not profile.tested:
        print(f"Профиль {profile.name} на живой игре ещё не проверен: начните без --control, потом --turn-test")
    window = GameWindow(profile.processes, profile.title, profile.required_argument)
    path = a.series_log or Path(__file__).parent / "runs" / time.strftime("play_%Y%m%d_%H%M%S.jsonl")
    path.parent.mkdir(exist_ok=True)
    began = time.monotonic()

    recorder = Recorder(path.with_suffix(".failures")) if a.record_failures else None

    def log(kind, **data):
        line = json.dumps({"t": round(time.monotonic() - began, 2), "event": kind, **data}, ensure_ascii=False)
        if recorder:
            recorder.log(path, line)
            return
        writer.log(line)

    deadline = None
    stop_latched = False
    def stopped():
        nonlocal stop_latched
        # F9 pressed during a fragment must also stop the outer loop, even if
        # GetAsyncKeyState's edge bit was consumed by allowed().
        stop_latched = stop_latched or pressed(0x78)
        return stop_latched
    backend = WindowsInput(window) if a.control else NoInput()
    if recorder:
        backend = RecordedInput(backend, recorder, a.control)
    hands = Hands(backend,
                  lambda: window.focused() and time.monotonic() < deadline and (not (a.smooth or a.shelter_cameras) or not stopped()) and not cancelled(a.series_stop_file), scale)
    print("УПРАВЛЕНИЕ: ввод будет отправляться" if a.control else "НАБЛЮДЕНИЕ: ввода нет")
    print("Перейдите в окно игры. F8: старт и пауза, F9: выход.")
    pressed(0x77), pressed(0x78)     # сбросить старые нажатия
    session = None
    history = None
    saving = False
    writer = None if recorder else RunWriter(path)
    profiles = []
    series_reason, series_end_at, series_paused = "program_failed", None, False
    motion = MotionStats()
    def new_session(history=None):
        motion.reset_tick()
        current = Session(profile, window, hands, log, a.objective, None if a.series_log else writer, guide, route, a.offline, history, recorder,
                          audio_alert=a.audio_alert, alarm_hide=a.alarm_hide, shelter_cameras=a.shelter_cameras, smooth=a.smooth, motion_stats=motion)
        current.series_mode = bool(a.series_log)
        current.cadence = Cadence(a.eyes_hz)
        if a.guard_avoid:
            current.patrol = Patrol(a.guard_timeout)
        if a.profile_loop:
            stats = Profile(a.eyes_hz)
            profiles.append(stats)
            current.profile_loop = stats
            if current.eyes:
                current.eyes.profile = stats
        return current

    try:
        if a.now:
            from drive import Drive
            drive = (Drive(scale, window, cancelled=lambda: cancelled(a.series_stop_file))
                     if a.series_log else Drive(scale, window))
            eyes = ReflexObserver(profile)
            if a.series_log:
                drive.check()
            else:
                drive.focus()
            if not profile.pause_template or eyes.paused(window.grab()):
                drive.run("esc:0.08 wait:0.6")
            deadline = time.monotonic() + a.minutes * 60
            session = new_session()
            if a.audio_cue or a.audio_alert:
                session.start_audio()
            log("start", objective=a.objective)
        while True:
            if a.series_log and cancelled(a.series_stop_file):
                series_reason = "f9" if stop_reason(a.series_stop_file)=="f9" else "stop_requested"
                break
            if stopped():
                series_reason = "f9"
                request_stop(a.series_stop_file,"f9")
                break
            start = time.monotonic()
            if deadline and start >= deadline:
                print("Время вышло.")
                series_reason = "time_limit"
                break
            if session is None and isinstance(history, Resume) and pressed(0x75) and window.focused():
                log("mission", **history.mission.end("new_attempt"))
                history = None
            if pressed(0x77) and window.focused():
                if a.series_log:
                    series_reason = "f9"  # manual intervention ends this comparative attempt
                    request_stop(a.series_stop_file,"f9")
                    break
                hands.release()
                deadline = deadline or start + a.minutes * 60
                if a.turn_test:
                    turn_test(hands)
                    break
                if session:
                    history = session.history()
                    session.close()
                    session = None
                else:
                    session = new_session(history)
                    if a.audio_cue or a.audio_alert:
                        session.start_audio()
                    history = None
                if isinstance(history, Resume):
                    pressed(0x75)  # сбросить F6, нажатую до паузы
                log("start" if session else "pause")
                while ctypes.windll.user32.GetAsyncKeyState(0x77) & 0x8000:
                    time.sleep(0.01)
                pressed(0x77)
            if recorder and session:
                manual = pressed(0x76)
                if manual and not saving and window.focused():
                    recorder.trigger("manual")
                saving = manual
            if session:
                tick_start = time.monotonic()
                active = session.step()
                if a.profile_loop:
                    session.profile_loop.add("tick", time.monotonic() - tick_start)
            if session and not active:
                log("pause", reason=session.finished or "окно игры не впереди или время вышло")
                if a.now:
                    series_reason = ("f9" if stop_reason(a.series_stop_file)=="f9" else
                                     "stop_requested" if stop_reason(a.series_stop_file) else
                                     "focus_lost" if not window.focused() else "session_end")
                    break
                history = session.history()
                session.close()
                session = None
            time.sleep(max(0.005, TICK - (time.monotonic() - start)))
    finally:
        series_end_at = round(time.monotonic()-began,2)
        try:
            if session:
                session.close()
            else:
                hands.release()
            view = session.state.view if session else None
            if a.series_log:
                if window.focused():
                    image = window.grab()
                    if not (eyes.paused(image) or eyes.over(image)) and series_playing(image, profile.menu_bar):
                        # Stop-file must not block the final, focus-checked pause.
                        Drive(scale, window).run("esc:0.08 wait:0.6")
                    if window.focused():
                        image = window.grab()
                        series_paused = bool(eyes.paused(image) or eyes.over(image))
            elif a.now and window.focused() and (a.offline or view and view.scene is not Scene.GAMEOVER):
                if a.shelter_cameras:
                    image = window.grab()
                    if watch_open(image, profile.menu_bar) or session and session.watch_unverified:
                        print("Закройте часы и поставьте игру на паузу вручную: автоматический ввод остановлен.")
                    elif not profile.pause_template or not eyes.paused(image):
                        drive.run("esc:0.08")
                elif not profile.pause_template or not eyes.paused(window.grab()):
                    drive.run("esc:0.08")
        finally:
            log("motion_summary", smooth=a.smooth, **motion.report())
            if a.series_log:
                log("series_end", reason=series_reason, paused=series_paused,
                    end_t=series_end_at, finished=session.finished if session else None)
            journal_complete = False
            if recorder:                 # после паузы: пока пишем на диск, игра не должна идти
                drained = recorder.close()
                journal_complete = bool(drained and not recorder.drops.get("logs") and not recorder.errors)
                print("Запись завершена:", drained, "пропуски:", dict(recorder.drops), "ошибки:", list(recorder.errors))
            if writer:
                drained = writer.close()
                journal_complete = bool(drained and not writer.drops.get("logs") and not writer.errors)
                if not drained or writer.drops or writer.errors:
                    print("Журнал:", drained, dict(writer.drops), list(writer.errors))
            if a.series_log:
                receipt = path.with_suffix(".status.json")
                temp = receipt.with_suffix(".tmp")
                temp.write_text(json.dumps(dict(version=1,journal_complete=journal_complete)), encoding="utf-8")
                temp.replace(receipt)
            if profiles:
                report = path.with_suffix(".latency.json")
                report.write_text(json.dumps([p.report() for p in profiles], indent=2), encoding="utf-8")
                print("Замеры:", report)
        print("Остановлено, клавиши отпущены. Журнал:", path)


if __name__ == "__main__":
    main()
