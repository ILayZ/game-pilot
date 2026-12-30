"""Private, content-bound A/B input receipts. No game/window access."""
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys

SCHEMA = 2


def digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=True,
                         separators=(",", ":"), allow_nan=False).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _file(path):
    if path.is_symlink():
        raise ValueError("fingerprint: symbolic link is not supported")
    try:
        before = path.stat()
    except FileNotFoundError:
        return {"state": "missing"}
    if not stat.S_ISREG(before.st_mode):
        raise ValueError("fingerprint: expected regular file")
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (
            after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError("fingerprint: file changed while reading")
    return {"state": "present", "sha256": hasher.hexdigest(), "bytes": before.st_size}


def _within(base, path):
    if not path.resolve().is_relative_to(base.resolve()):
        raise ValueError("fingerprint: input outside its root")
    return path


def route_fingerprint(path):
    """Include all leaf bytes, including pre-existing caches and learned memory."""
    path = Path(path)
    if path.is_symlink() or not path.is_dir() or not (path / "route.json").is_file():
        raise ValueError("route: missing or unsupported route directory")
    entries = {}
    def failed(exc):
        raise exc
    for parent, directories, files in os.walk(path, onerror=failed, followlinks=False):
        for name in sorted(directories + files):
            child = _within(path, Path(parent) / name)
            if child.is_symlink():
                raise ValueError("route: symbolic link is not supported")
            key = child.relative_to(path).as_posix()
            entries[key] = {"state": "directory"} if child.is_dir() else _file(child)
            if entries[key]["state"] == "missing":
                raise ValueError("route: input disappeared")
    if "route.json" not in entries:
        raise ValueError("route: route.json disappeared")
    return {"sha256": digest(entries), "files": sum(x["state"] == "present" for x in entries.values())}


def _git(root, *args):
    try:
        return subprocess.check_output(["git", "-C", str(root), *args],
                                       stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("code: Git checkout and readable HEAD required") from exc


def _code(root):
    head = _git(root, "rev-parse", "HEAD").decode("ascii").strip()
    if len(head) not in (40, 64) or any(c not in "0123456789abcdef" for c in head):
        raise ValueError("code: invalid Git HEAD")
    status = _git(root, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    names = _git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    if _git(root, "ls-files", "-u", "-z"):
        raise ValueError("code: unresolved Git merge")
    entries = {}
    for raw in sorted(set(names.split(b"\x00")) - {b""}):
        name = os.fsdecode(raw)
        path = _within(root, root / name)
        entries[name] = _file(path)
    if (_git(root, "rev-parse", "HEAD").decode("ascii").strip() != head or
            _git(root, "status", "--porcelain=v1", "-z", "--untracked-files=all") != status or
            _git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard") != names):
        raise ValueError("code: checkout changed while reading")
    # Hash names and bytes; only digest, SHA and dirty-state flag enter the receipt.
    return {"sha": head, "dirty": bool(status), "sha256": digest(entries),
            "status_sha256": hashlib.sha256(status).hexdigest()}


def capture(root, config):
    """Freeze code, actual route and FNAF profile resources and run settings."""
    from bot.games.fnaf import PROFILE
    root = Path(root).resolve()
    project = Path(__file__).resolve().parents[1]
    def resource(path):
        if path is None:
            return {"state": "not_configured"}
        return _file(_within(root, root / Path(path).relative_to(project)))
    try:
        route = route_fingerprint(root / config.route)
        model = resource(PROFILE.enemies_model)
        templates = {name: resource(getattr(PROFILE, name)) for name in (
            "hide_template", "use_template", "exit_template", "pause_template",
            "over_template", "done_template")}
        packages = {}
        for package in ("numpy", "opencv-python", "opencv-python-headless", "pillow",
                        "psutil", "scipy", "pywin32"):
            try:
                packages[package] = version(package)
            except PackageNotFoundError:
                packages[package] = None
        settings = {"config": config.as_json(), "python": platform.python_version(),
                    "platform": sys.platform, "machine": platform.machine(),
                    "logical_cpus": os.cpu_count(), "packages": packages,
                    "mode": "fnaf/offline/control/now; reload per attempt; isolated route"}
        return {"schema": SCHEMA, "code": _code(root), "route": route,
                "model": model, "templates": templates, "settings": digest(settings),
                "runtime": {k: v for k, v in settings.items() if k != "config"}}
    except OSError as exc:
        raise ValueError("fingerprint: cannot read input") from exc


def snapshot_route(source, target, expected):
    """Each arm starts from identical seed memory, with private mutable copies."""
    source, target = Path(source), Path(target)
    if target.exists() or target.resolve().is_relative_to(source.resolve()):
        raise ValueError("route snapshot: invalid destination")
    if route_fingerprint(source) != expected:
        raise ValueError("route snapshot: source changed")
    # Never use hard links: those would let route learning mutate the seed.
    shutil.copytree(source, target, symlinks=True)
    if route_fingerprint(target) != expected:
        raise ValueError("route snapshot: copied inputs do not match")
