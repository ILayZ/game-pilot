"""Писать звук вывода рядом с прогонами: python runs/listen.py МИНУТ -> runs/sound_НАЧАЛО.npz (16 кГц, моно). Совмещать по времени файлов кадров."""
import sys, time
sys.path.insert(0, ".")
import numpy as np
from bot.sound import Loopback
ear, start, parts, clock = Loopback(), time.time(), [], []
print("частота", ear.rate, "каналов", ear.channels, flush=True)
step, n = ear.rate // 16000, 0
end = start + 60 * float(sys.argv[1])
while time.time() < end:
    time.sleep(0.1)
    x = ear.read()
    m = len(x) // step * step
    if m:
        y = x[:m].reshape(-1, step).mean(1)
        n += len(y); parts.append(y); clock.append((time.time(), n))      # когда пришёл отсчёт n: тишина может не передаваться
np.savez_compressed(f"runs/sound_{int(start)}.npz", x=(np.concatenate(parts) * 32767).clip(-32768, 32767).astype(np.int16) if parts else np.zeros(0, np.int16), clock=np.array(clock))
print("отсчётов", n, "громкость", float(np.sqrt(np.mean(np.concatenate(parts) ** 2))) if parts else 0)
