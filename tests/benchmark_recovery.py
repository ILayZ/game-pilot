"""python -m tests.benchmark_recovery — стоимость одного направления обзора."""
from time import perf_counter

import cv2
import numpy as np

from bot.route import Matcher, Node, Recovery, Route, SEARCH_SPAN
from tests.test_route import view


def benchmark(n=15):
    cv2.setNumThreads(1)
    route = Route.__new__(Route)
    route.matcher = Matcher()
    rng = np.random.default_rng(42)
    images = [cv2.add(view(i * 35), rng.integers(0, 25, (360, 576), dtype=np.uint8)) for i in range(10)]
    features = [route.matcher.features(im) for im in images]
    route.nodes = [Node(frozenset(), 0, features=features[i % 10]) for i in range(120)]
    base, full, ticks = [], [], []
    for i in range(n + 2):
        gray = images[i % len(images)]
        t = perf_counter()
        route.locate(gray, 40, SEARCH_SPAN, SEARCH_SPAN)
        baseline = perf_counter() - t
        recovery = Recovery(70)
        recovery.low = 40
        parts = []
        while True:
            t = perf_counter()
            complete, fix = recovery.scan(route, gray, len(route.nodes), 0)
            parts.append(perf_counter() - t)
            if complete:
                assert fix is not None
                break
        if i >= 2:
            base.append(baseline)
            full.append(sum(parts))
            ticks.extend(parts)
    print("OpenCV", cv2.__version__, "median features", np.median([len(p) for p, _ in features]))
    for name, samples in (("local", base), ("wide", full), ("batch", ticks)):
        print(name, len(samples), "p50/p95 ms", np.round(np.percentile(samples, [50, 95])*1000, 1))


if __name__ == "__main__":
    benchmark()
