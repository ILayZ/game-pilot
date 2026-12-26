"""Править маршрут по кускам.
python splice.py cut МАРШРУТ N НОВЫЙ       первые N узлов в новую папку
python splice.py join ПОКАЗ МАРШРУТ K [ГРАД]      ПОКАЗ + узлы МАРШРУТА с K-го -> МАРШРУТ (старый в МАРШРУТ.old); ГРАД прибавить к курсам показа (сдвиг из runs/meet.py)
"""
import json, shutil, sys
from pathlib import Path


def read(folder):
    folder = Path(folder)
    return [(n, (folder / f"{i:04d}.jpg").read_bytes()) for i, n in enumerate(json.loads((folder / "route.json").read_text(encoding="utf-8")))]


def write(folder, nodes, cache=None):
    folder = Path(folder)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for i, (_, image) in enumerate(nodes):
        (folder / f"{i:04d}.jpg").write_bytes(image)
    (folder / "route.json").write_text(json.dumps([n for n, _ in nodes]), encoding="utf-8")
    if cache:
        (folder / "cache.npz").write_bytes(cache)


def cache(folder):
    f = Path(folder) / "cache.npz"
    return f.read_bytes() if f.exists() else None


if __name__ == "__main__":
    if sys.argv[1] == "cut":
        write(sys.argv[4], read(sys.argv[2])[:int(sys.argv[3])], cache(sys.argv[2]))
    else:
        part, full, k = sys.argv[2], Path(sys.argv[3]), int(sys.argv[4])
        shift = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
        nodes = [({**n, "heading": n["heading"] + shift}, image) for n, image in read(part)] + read(full)[k:]
        old, c = Path(str(full) + ".old"), cache(full)
        shutil.rmtree(old, ignore_errors=True)
        full.rename(old)
        write(full, nodes, c)
    print("узлов:", len(read(sys.argv[4] if sys.argv[1] == "cut" else sys.argv[3])))
