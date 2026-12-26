"""Замер задержки VLM через OpenAI-совместимый API.

    pip install pillow
    python bench.py                      # встроенные нарисованные сцены
    python bench.py --images shots/      # свои кадры; ответ берётся из имени: left_01.png, right_02.png, none_03.png
                                         # если в папке есть prompt.txt, вопрос берётся из него, а ответ = часть имени до "_"
Ключ: переменная окружения GEMINI_API_KEY. Для Kilo (--provider kilo) ключ не нужен.
"""
import argparse, base64, io, json, os, statistics, time, urllib.error, urllib.request
from pathlib import Path
from PIL import Image

URLS = {"gemini": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "kilo": "https://api.kilo.ai/api/gateway/v1/chat/completions"}
MODELS = {"gemini": "gemini-3.5-flash-lite", "kilo": "particle-ai/particle-1:free"}
PROMPT = ("Security office in a survival game: a lit doorway on the left and one on the right. "
          "A bear-like animatronic may stand in a doorway. Which door must be closed? "
          "Answer with one word: LEFT, RIGHT or NONE.")


def encode(path, width):
    im = Image.open(path).convert("RGB")
    im = im.resize((width, round(im.height * width / im.width)))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def ask(provider, model, image, prompt=PROMPT, timeout=15):
    """Возвращает (секунды, ответ, ошибка)."""
    body = {"model": model, "max_tokens": 500, "messages": [{"role": "user", "content": [
        {"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": image}}]}]}
    headers = {"Content-Type": "application/json", "User-Agent": "vlm-bench/0.1"}
    if provider == "gemini":
        body["reasoning_effort"] = "none"
        headers["Authorization"] = "Bearer " + os.environ["GEMINI_API_KEY"]
    else:
        body["reasoning"] = {"enabled": False}
    start = time.perf_counter()
    try:
        req = urllib.request.Request(URLS[provider], json.dumps(body).encode(), headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            text = json.load(r)["choices"][0]["message"].get("content") or ""
        return time.perf_counter() - start, text.strip(), None
    except urllib.error.HTTPError as e:
        return None, None, f"{e.code} {e.read().decode()[:300]}"
    except Exception as e:
        return None, None, repr(e)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--provider", choices=URLS, default="gemini")
    a.add_argument("--model")
    a.add_argument("--images", type=Path, default=Path(__file__).parent / "scenes")
    a.add_argument("--width", type=int, default=640)
    a.add_argument("--repeat", type=int, default=3)
    a.add_argument("--interval", type=float, default=4.0, help="4 с = 15 запросов в минуту")
    a = a.parse_args()
    if a.provider == "gemini" and not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("Задайте переменную окружения GEMINI_API_KEY")
    names = {"scene_10": "LEFT", "scene_01": "RIGHT", "scene_00": "NONE"}
    files = sorted(p for p in a.images.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
    if not files:
        raise SystemExit(f"Нет картинок в {a.images}")
    prompt_file = a.images / "prompt.txt"
    prompt = prompt_file.read_text(encoding="utf-8-sig").strip() if prompt_file.exists() else PROMPT
    model, times, right, judged = a.model or MODELS[a.provider], [], 0, 0
    begin, total = time.monotonic(), len(files) * a.repeat
    for i, path in enumerate(files * a.repeat):
        time.sleep(max(0, begin + i * a.interval - time.monotonic()))
        truth = names.get(path.stem) or path.stem.split("_")[0].upper()
        truth = truth if prompt_file.exists() or truth in {"LEFT", "RIGHT", "NONE"} else None
        sec, text, err = ask(a.provider, model, encode(path, a.width), prompt)
        if err:
            print(f"{path.name}: ошибка {err}")
            continue
        times.append(sec)
        if truth:
            judged += 1
            right += text.upper().strip(" .*") == truth
        print(f"{path.name}: {sec:.2f} с, ответ {text!r}, ожидалось {truth}")
    if times:
        print(f"\n{model}: ответов {len(times)}/{total}, верно {right}/{judged}, "
              f"медиана {statistics.median(times):.2f} с, максимум {max(times):.2f} с")


if __name__ == "__main__":
    main()
