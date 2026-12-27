"""Отобрать разные кадры из runs/play_* в det/images (имя: прогон_кадр.jpg)."""
import random,sys
sys.path.insert(0,'.')
from det.play_runs import records, selected
runs = selected()
import cv2,numpy as np
from bot.reflex import playing
rng = random.Random(1)
seen, n = [], 0
from pathlib import Path
output = Path("det/images")
output.mkdir(parents=True, exist_ok=True)
for run, log in runs:
    ps = sorted(log.with_suffix("").glob("*.jpg"))
    if len(ps) < 25: continue
    over = any(row.get("over") is True for row in records(log))
    tail=ps[-22:-2] if over else []
    cand=rng.sample(tail,min(8,len(tail)))+rng.sample(ps[5:-3],4);took=0
    for p in cand:
        dest = output / f'{run}_{p.name}'
        ready = dest.exists()       # уже размечен: не заменяем, но учитываем
        im=cv2.imread(str(dest if ready else p))
        if im is None: continue
        g=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(24,15)).astype(np.float32)
        s=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)[...,1].mean()
        if g.mean()<6 or s<25 or not playing(cv2.resize(im,(1152,720))): continue        # чёрное, помехи
        v=(g-g.mean())/(g.std()+1)
        if ready:
            seen.append(v)
            took += 1
            if took >= 6: break
            continue
        if any(np.abs(v-w).mean()<.22 for w in seen): continue
        if not cv2.imwrite(str(dest), im, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(dest)
        seen.append(v)
        n += 1
        took += 1
        if took >= 6: break
print(n, "кадров")
