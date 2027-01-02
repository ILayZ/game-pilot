import unittest

import numpy as np

from response_check import response


class ResponseTest(unittest.TestCase):
    def measure(self, lag):
        """Картинка меняется через lag секунд после ввода. None: зависла."""
        now, sent = [0.0], []
        def grab():
            shown = sent and lag is not None and now[0] - sent[0] >= lag
            return np.full((720, 1152, 3), 90 if shown else 20, np.uint8)
        return response(grab, lambda: sent.append(now[0]), clock=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s))

    def test_delay_is_measured(self):
        self.assertAlmostEqual(self.measure(.15), .15, delta=.02)

    def test_frozen_picture_has_no_response(self):
        self.assertIsNone(self.measure(None))
