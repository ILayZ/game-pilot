"""Собрать det/colab: архив с кадрами и блокнот для обучения детектора на видеокарте Google Colab.

    python det/colab.py det/set3 det/cmp/b.pt      # набор YOLO и сеть, с которой начать
Проверочная часть (images/test) в архив не попадает: сравнивать сети будем дома, на кадрах, которых обучение не видело.
"""
import json, sys, zipfile
from pathlib import Path

INTRO = """# Обучение детектора врагов

1. Меню **Среда выполнения → Сменить среду выполнения → T4 GPU → Сохранить**.
2. Меню **Среда выполнения → Выполнить все**.
3. Под второй ячейкой появится кнопка **Выбрать файлы**: укажите `dataset.zip`.
4. В конце браузер сам скачает `trained.zip`. Положите его в папку `det/colab`.

Архив попадает только во временную машину Colab и удаляется вместе с ней."""

GPU = """import torch
assert torch.cuda.is_available(), "Видеокарты нет. Меню: Среда выполнения -> Сменить среду выполнения -> T4 GPU, затем Выполнить все"
print("Видеокарта:", torch.cuda.get_device_name(0))
%pip install -q ultralytics==8.4.260 onnx"""

UPLOAD = """import os
from google.colab import files
if not os.path.exists("dataset.zip"):
    name = next(iter(files.upload()))     # браузер мог назвать файл "dataset (1).zip"
    os.replace(name, "dataset.zip")"""

UNPACK = """import pathlib, zipfile
DATA = pathlib.Path("data").resolve()
zipfile.ZipFile("dataset.zip").extractall(DATA)
names = (DATA / "train.txt").read_text().split("\\n")
missing = [n for n in names if not (DATA / "images/train" / n).exists()]
assert not missing, missing[:3]
(DATA / "list.txt").write_text("\\n".join(str(DATA / "images/train" / n) for n in names))
(DATA / "set.yaml").write_text(f"path: {DATA}\\ntrain: list.txt\\nval: images/dev\\nnames: {{0: chica, 1: monty, 2: guard}}\\n")
print("Кадров для обучения с повторами:", len(names), "| для выбора эпохи:", len(list((DATA / "images/dev").glob("*.jpg"))))"""

TRAIN = """from ultralytics import YOLO, settings
settings.update({"sync": False})          # не отправлять статистику
EPOCHS = 60
YOLO(str(DATA / "start.pt")).train(data=str(DATA / "set.yaml"), epochs=EPOCHS, imgsz=512, batch=32, device=0, workers=2,
    project=str(pathlib.Path("fit").resolve()), name="c", exist_ok=True, plots=False,
    hsv_v=.6, hsv_h=.01, close_mosaic=10, patience=20, verbose=False)"""

SAVE = """out = pathlib.Path("fit/c")
with zipfile.ZipFile("trained.zip", "w") as z:
    for k in ("best", "last"):
        z.write(out / f"weights/{k}.pt", f"{k}.pt")
        z.write(YOLO(str(out / f"weights/{k}.pt")).export(format="onnx", imgsz=(320, 512), opset=12, simplify=False), f"{k}.onnx")
    z.write(out / "results.csv", "results.csv")
files.download("trained.zip")"""


def cell(kind, text):
    c = dict(cell_type=kind, metadata={}, source=text.splitlines(keepends=True))
    return c | dict(execution_count=None, outputs=[]) if kind == "code" else c


def main(data, start, out="det/colab"):
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = [line.rsplit("/", 1)[-1] for line in (data / "train.txt").read_text(encoding="utf-8").split("\n")]
    with zipfile.ZipFile(out / "dataset.zip", "w") as z:
        z.write(start, "start.pt")
        for p in sorted((data / "images/train").glob("*.jpg")) + sorted((data / "images/dev").glob("*.jpg")):
            # старые кадры исходная сеть уже видела: выбирать по ним эпоху нельзя, отдаём их в обучение
            part = "dev" if p.parent.name == "dev" and p.name.startswith("n_") else "train"
            label = data / "labels" / p.parent.name / (p.stem + ".txt")
            if part == "train" and p.parent.name == "dev":
                names += [p.name] * (3 if {x.split()[0] for x in label.read_text().splitlines()} & {"0", "1"} else 1)
            z.write(p, f"images/{part}/{p.name}")
            z.write(label, f"labels/{part}/{label.name}")
        z.writestr("train.txt", "\n".join(names))
    cells = [cell("markdown", INTRO)] + [cell("code", t) for t in (GPU, UPLOAD, UNPACK, TRAIN, SAVE)]
    (out / "train.ipynb").write_text(json.dumps(dict(cells=cells, metadata=dict(
        accelerator="GPU", colab=dict(provenance=[], gpuType="T4"), kernelspec=dict(name="python3", display_name="Python 3")),
        nbformat=4, nbformat_minor=0), ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(names), "строк,", round((out / "dataset.zip").stat().st_size / 1e6), "МБ ->", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
