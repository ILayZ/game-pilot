"""Общий поиск журналов для det/pick.py и det/replay.py."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re


def discover(root, since=""):
    for path in sorted(Path(root).glob("play_*.jsonl")):
        match = re.fullmatch(r"play_([0-9]{8}_[0-9]{6})\.jsonl", path.name)
        if not match or not path.is_file():
            continue
        run = match[1]
        try:
            datetime.strptime(run, "%Y%m%d_%H%M%S")
        except ValueError:
            continue
        if run >= since:
            yield run, path


def records(log):
    with log.open(encoding="utf-8-sig") as file:
        for line in file:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:  # оборванная запись
                continue
            if isinstance(row, dict):
                yield row


def selected():
    parser = argparse.ArgumentParser()
    parser.add_argument("since", nargs="?", default="", help="нижняя граница YYYYMMDD[_HHMMSS] включительно")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--list-runs", action="store_true", help="только имена, без модели и записи файлов")
    args = parser.parse_args()
    runs = discover(args.runs, args.since)
    if args.list_runs:
        for run, _ in runs:
            print(run)
        parser.exit()
    return runs
