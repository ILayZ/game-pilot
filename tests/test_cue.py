import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from bot.cue import CueStream, Listener, danger
from tests.benchmark_recorder import session_for

TONES = (687, 1562, 2562, 2609, 3703)


def signal(rate, tones=TONES):
    t = np.arange(round(.56 * rate)) / rate
    return sum(.05 * np.sin(2 * np.pi * f * t) for f in tones)


class Source:
    rate = 48000

    def __init__(self, fail=False):
        self.fail = fail
        self.closed = threading.Event()
        self.blocks = iter(np.array_split(signal(self.rate), 4))

    def read(self):
        if self.fail:
            raise OSError("no output")
        return next(self.blocks, np.zeros(0))

    def close(self):
        self.closed.set()


class CueTest(unittest.TestCase):
    def test_rates_and_negatives(self):
        for rate in (44100, 48000):
            x = signal(rate)
            self.assertTrue(danger(x, rate))
            self.assertFalse(danger(np.zeros_like(x), rate))
            self.assertFalse(danger(np.random.default_rng(42).normal(size=len(x)), rate))
            for f in TONES:
                self.assertFalse(danger(signal(rate, [f]), rate))
                self.assertFalse(danger(signal(rate, set(TONES) - {f}), rate))

    def test_cue_is_heard_through_game_sound(self):
        """В записях игры на самый слабый тон приходится 0,8-1,1 % мощности, остальное музыка и шаги."""
        rate = 48000
        t = np.arange(rate // 10) / rate
        tones = sum(np.sin(2 * np.pi * f * t) for f in TONES)
        music = 7.3 * np.sin(2 * np.pi * 110 * t) + 6.8 * np.sin(2 * np.pi * 220 * t)     # каждый тон около 0,95 %
        self.assertTrue(danger(.01 * (tones + music), rate))
        self.assertFalse(danger(.01 * (tones * .7 + music), rate))

    def test_a_minute_of_noise_is_not_a_cue(self):
        noise = np.random.default_rng(3).normal(scale=.1, size=60 * 16000)
        self.assertEqual(CueStream(16000).feed(noise), [])

    def test_overlap_and_debounce(self):
        for rate in (44100, 48000):
            stream = CueStream(rate)
            chunks = np.array_split(np.r_[np.zeros(657), signal(rate), signal(rate)], 17)
            events = [i for chunk in chunks for i in stream.feed(chunk)]
            self.assertEqual(len(events), 1)
            self.assertGreater(events[0], 657)
            self.assertLessEqual(events[0], 657 + .56 * rate)

    def test_error_and_repeated_cleanup(self):
        for _ in range(3):
            source = Source(fail=True)
            listener = Listener(lambda: source)
            self.assertTrue(source.closed.wait(2))
            self.assertTrue(listener.close())
            self.assertEqual(listener.events.get(timeout=1)[0], "audio_error")
        broken = Listener(Mock(side_effect=OSError("unavailable")))
        self.assertEqual(broken.events.get(timeout=2)[0], "audio_error")
        self.assertTrue(broken.close())

    def test_session_logs_without_changing_dispatch(self):
        source = Source()
        commands = []
        for enabled in (False, True):
            session = session_for(None)
            self.addCleanup(session.close)
            session._log = Mock()
            if enabled:
                session.start_audio(lambda: source)
                event = session.audio.events.get(timeout=2)
                self.assertEqual(event[0], "danger_cue")
                session.audio.events.put(event)
            with patch.object(session.hands, "apply", wraps=session.hands.apply) as apply:
                self.assertTrue(session.step())
                commands.append(apply.call_args)
            if enabled:
                self.assertTrue(any(c.args[0] == "danger_cue" and "source_time" in c.kwargs
                                    for c in session._log.call_args_list))
                session.window.focused = lambda: False
                self.assertFalse(session.step())
            session.close()
            if enabled:
                self.assertTrue(source.closed.is_set())
        self.assertEqual(commands[0], commands[1])

    def test_capture_failure_keeps_playing(self):
        session = session_for(None)
        self.addCleanup(session.close)
        source = Source(fail=True)
        session.start_audio(lambda: source)
        self.assertTrue(source.closed.wait(2))
        self.assertTrue(session.step())

    def test_partial_wasapi_setup_releases_com(self):
        from bot import sound
        ole = Mock()
        ole.CoInitializeEx.return_value = ole.CoCreateInstance.return_value = 0
        with patch.object(sound, "ole", ole), patch.object(sound, "call", side_effect=[OSError(), 0]) as call:
            with self.assertRaises(OSError):
                sound.Loopback()
            self.assertEqual(call.call_args.args[1], 2)
            ole.CoUninitialize.assert_called_once()

    def test_wasapi_stop_and_release_order(self):
        from bot import sound
        ole = Mock()
        ole.CoInitializeEx.return_value = ole.CoCreateInstance.return_value = 0
        fmt = bytearray(18)
        fmt[14] = 32
        with (patch.object(sound, "ole", ole), patch.object(sound, "call") as call,
              patch.object(sound.C, "string_at", return_value=fmt)):
            device = sound.Loopback()
            call.reset_mock()
            device.close()
            device.close()
            self.assertEqual([c.args[1] for c in call.call_args_list], [11, 2, 2, 2, 2])
            ole.CoTaskMemFree.assert_called_once()
            ole.CoUninitialize.assert_called_once()
