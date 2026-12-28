"""GP-22: tests use only generated tones/noise; no game audio is stored."""
import unittest
import threading
from unittest.mock import patch

import numpy as np

from bot.cue import CueStream, Listener, TONES


def tones(rate, seconds, frequencies=TONES, noise=0.0):
    n = round(rate * seconds)
    t = np.arange(n) / rate
    return sum(np.sin(2 * np.pi * f * t) for f in frequencies) + noise * np.random.default_rng(42).normal(size=n)


class LocalToneRuleTest(unittest.TestCase):
    def test_quiet_tones_under_loud_music_are_detected_at_multiple_volumes(self):
        for rate in (16000, 44100, 48000):
            t = np.arange(rate) / rate
            # A loud low-frequency masker makes each cue tone less than 0.75% of total power,
            # but local contrast is high. The same sound at different gains must agree.
            x = tones(rate, 1, noise=1.) + 24 * np.sin(2 * np.pi * 110 * t)
            outputs = [CueStream(rate).feed(x * amplitude) for amplitude in (.02, .002, .00002)]
            self.assertTrue(outputs[0], msg=f"rate={rate}")
            self.assertEqual(outputs[0], outputs[1])
            self.assertEqual(outputs[0], outputs[2])

    def test_scored_event_matches_independent_formula(self):
        rate = 16000
        n, hop = 1600, 400
        samples = tones(rate, .475, noise=1.)
        bins = [round(f / 10) for f in TONES]
        scores = []
        for start in range(0, 16 * hop, hop):
            x = samples[start:start + n]
            power = np.abs(np.fft.rfft((x - np.mean(x)) * np.hanning(n))) ** 2
            row = []
            for k in bins:
                background = [power[j] for d in range(4, 13) for j in (k - d, k + d)
                              if all(abs(j - b) > 2 for b in bins if b != k)]
                row.append(np.log10(sum(power[k-1:k+2]) / (3 * np.median(background))))
            scores.append(row)
        expected = min(np.mean(scores, axis=0))
        [(end, score)] = CueStream(rate).feed_scored(samples)
        self.assertEqual(end, n + 15 * hop)
        self.assertAlmostEqual(score, expected, places=12)

    def test_equivalent_chunks_and_five_second_refractory(self):
        rate = 16000
        x = tones(rate, 12, noise=.2)
        one = CueStream(rate).feed(x)
        stream = CueStream(rate)
        many = [end for chunk in np.array_split(x, 391) for end in stream.feed(chunk)]
        self.assertEqual(one, many)
        self.assertEqual(len(one), 3)
        self.assertEqual(one[0], round(.1 * rate) + 15 * round(.025 * rate))
        self.assertTrue(all(b - a >= 5 * rate for a, b in zip(one, one[1:])))

    def test_four_of_five_noise_click_and_speech_like_harmonics_absent(self):
        rate = 16000
        for f in TONES:
            self.assertEqual(CueStream(rate).feed(tones(rate, 2, tuple(g for g in TONES if g != f), .2)), [], f)
        rng = np.random.default_rng(928)
        self.assertEqual(CueStream(rate).feed(rng.normal(size=rate * 30)), [])
        self.assertEqual(CueStream(rate).feed(np.zeros(rate)), [])
        self.assertEqual(CueStream(rate).feed(np.full(rate, .2)), [])
        click = np.zeros(rate)
        click[rate // 2] = .9
        self.assertEqual(CueStream(rate).feed(click), [])
        t = np.arange(rate * 2) / rate
        phase = 2 * np.pi * (125 * t + 3 * t**2)
        voice = (0.4 + 0.3 * np.sin(2 * np.pi * 4 * t)) * sum(np.sin(h * phase) / h for h in range(1, 25))
        self.assertEqual(CueStream(rate).feed(voice), [])

    def test_exact_rule_noiseless_close_tone_leakage_and_optional_guard(self):
        # The registered rule by itself can see a Hann sidelobe of the adjacent line.
        # The optional guard is a distinct, uncalibrated variant, never silently applied.
        for rate in (8000, 16000, 44100, 48000):
            for f in (2562, 2609):
                x = tones(rate, .6, tuple(g for g in TONES if g != f))
                self.assertTrue(CueStream(rate).feed(x))
                self.assertEqual(CueStream(rate, reject_leakage=True).feed(x), [])
            self.assertTrue(CueStream(rate, reject_leakage=True).feed(tones(rate, .6, noise=.2)))

    def test_gap_resets_overlap_and_history_without_restarting_debounce(self):
        rate = 16000
        stream = CueStream(rate)
        short = tones(rate, .3, noise=.1)
        self.assertEqual(stream.feed(short), [])
        stream.reset()
        self.assertEqual(stream.feed(short), [])
        stream.reset()
        events = stream.feed(tones(rate, .6, noise=.1))
        self.assertEqual(len(events), 1)
        stream.reset()
        self.assertEqual(stream.feed(tones(rate, 1, noise=.1)), [])

    def test_listener_reports_timestamp_and_score_but_not_raw_sound(self):
        class Source:
            rate = 16000
            def __init__(self):
                self.blocks = iter(np.array_split(tones(self.rate, .6, noise=.1), 8))
                self.closed = threading.Event()
            def read(self):
                return next(self.blocks, np.zeros(0))
            def close(self):
                self.closed.set()
        source = Source()
        listener = Listener(lambda: source)
        self.addCleanup(listener.close)
        kind, at, data = listener.events.get(timeout=2)
        self.assertEqual(kind, 'danger_cue')
        self.assertGreater(at, 0.)
        self.assertEqual(set(data), {'rate', 'score'})
        self.assertGreaterEqual(data['score'], .5)
        self.assertTrue(listener.close())
        self.assertTrue(source.closed.is_set())

    def test_listener_resets_on_explicit_device_discontinuity(self):
        class Source:
            rate = 16000
            def __init__(self):
                self.discontinuous = False
                short = tones(self.rate, .3, noise=.1)
                self.blocks = iter(((False, short), (True, np.zeros(0)), (False, short)))
                self.finished = threading.Event()
            def read(self):
                try:
                    self.discontinuous, chunk = next(self.blocks)
                    return chunk
                except StopIteration:
                    self.finished.set()
                    return np.zeros(0)
            def close(self):
                pass
        source = Source()
        listener = Listener(lambda: source)
        self.addCleanup(listener.close)
        self.assertTrue(source.finished.wait(2))
        self.assertTrue(listener.close())
        self.assertTrue(listener.events.empty())

    def test_wasapi_read_discards_packets_before_discontinuity(self):
        from bot import sound
        device = sound.Loopback.__new__(sound.Loopback)
        device.capture = object()
        device.channels = 1
        packets = iter(((0, 1), (1, 2), (0, 3)))
        state = {'packet': next(packets)}

        def call(_, index, *args):
            packet = state['packet']
            if index == 5:
                sound.C.cast(args[0], sound.C.POINTER(sound.C.c_uint)).contents.value = 2 if packet else 0
            elif index == 3:
                flags, value = packet
                sound.C.cast(args[0], sound.C.POINTER(sound.C.c_void_p)).contents.value = value
                sound.C.cast(args[1], sound.C.POINTER(sound.C.c_uint)).contents.value = 2
                sound.C.cast(args[2], sound.C.POINTER(sound.C.c_uint)).contents.value = flags
            elif index == 4:
                state['packet'] = next(packets, None)
            else:
                raise AssertionError(index)
        def samples(address, size):
            return np.full(size // 4, address.value, dtype=np.float32).tobytes()

        with patch.object(sound, 'call', side_effect=call), patch.object(sound.C, 'string_at', side_effect=samples):
            np.testing.assert_array_equal(device.read(), [2, 2, 3, 3])
            self.assertTrue(device.discontinuous)
            np.testing.assert_array_equal(device.read(), [])
            self.assertFalse(device.discontinuous)
