"""Prepare a private benchmark seed once and clean up each trial copy."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


MARKER = ".larp-benchmark-seed-v1"


class Commands:
    def __init__(self):
        self.interrupted = None

    def interrupt(self, signum, _frame):
        self.interrupted = signum

    def check(self):
        if self.interrupted is not None:
            raise SystemExit(128 + self.interrupted)

    def run(self, args, **kwargs):
        self.check()
        child = subprocess.Popen(args, start_new_session=True, **kwargs)
        try:
            while True:
                self.check()
                try:
                    status = child.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    continue
                self.check()
                return status
        finally:
            # The outer benchmark may signal just this wrapper. Stop the
            # child's group before the caller removes its working directory.
            self.stop(child)

    @staticmethod
    def stop(child):
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                break
            if sig == signal.SIGTERM:
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    child.poll()
                    try:
                        os.killpg(child.pid, 0)
                    except ProcessLookupError:
                        break
                    time.sleep(0.05)
        child.wait()


def command(config, name):
    args = config[name]
    if (not isinstance(args, list) or not args
            or not all(isinstance(arg, str) for arg in args)
            or not any("{snapshot}" in arg for arg in args)):
        raise ValueError(f"{name} must be an argument array containing {{snapshot}}")
    return args


def with_snapshot(args, snapshot):
    return [arg.replace("{snapshot}", str(snapshot)) for arg in args]


def prepare_snapshot(snapshot, prepare, commands):
    import fcntl

    if any((parent / marker).exists() for parent in (snapshot, *snapshot.parents)
           for marker in (".larp-root", ".git")):
        raise ValueError("snapshot must be outside source checkouts")
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    # The lock stays outside the seed so trial launchers never copy it.
    lock_path = snapshot.with_name(f".{snapshot.name}.lock")
    with lock_path.open("a", encoding="utf-8") as lock:
        while True:
            commands.check()
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(0.1)
        if snapshot.is_symlink():
            raise ValueError(f"snapshot must not be a symlink: {snapshot}")
        if snapshot.is_dir():
            info = snapshot.stat()
            if ((snapshot / MARKER).is_file() and not (snapshot / MARKER).is_symlink()
                    and (snapshot / "data").is_dir() and not (snapshot / "data").is_symlink()
                    and info.st_uid == os.getuid() and info.st_mode & 0o077 == 0):
                return
            raise ValueError(f"snapshot is not a private seed created by this wrapper: {snapshot}")
        if snapshot.exists():
            raise ValueError(f"snapshot is not a directory: {snapshot}")
        with tempfile.TemporaryDirectory(prefix=f".{snapshot.name}-prepare-", dir=snapshot.parent) as work:
            package = Path(work) / "seed"
            package.mkdir(mode=0o700)
            staging = package / "data"
            staging.mkdir()
            status = commands.run(with_snapshot(prepare, staging), stdout=sys.stderr)
            if status:
                raise subprocess.CalledProcessError(status, prepare)
            if not any(staging.iterdir()):
                raise ValueError("prepare did not populate the snapshot directory")
            (package / MARKER).touch()
            commands.check()
            package.rename(snapshot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("launcher_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("requires Linux")
    commands = Commands()
    signal.signal(signal.SIGTERM, commands.interrupt)
    signal.signal(signal.SIGINT, commands.interrupt)
    try:
        config_path = args.config.resolve(strict=True)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        snapshot = config_path.parent / config["snapshot"]
        if not snapshot.name or snapshot.name == "..":
            raise ValueError("snapshot must name a seed directory")
        snapshot = snapshot.parent.resolve() / snapshot.name
        prepare = command(config, "prepare")
        launch = command(config, "launch")
        prepare_snapshot(snapshot, prepare, commands)
        with tempfile.TemporaryDirectory(prefix=f".{snapshot.name}-trial-", dir=snapshot.parent) as work:
            trial = Path(work) / "snapshot"
            trial.mkdir()
            status = commands.run(["cp", "-a", "--reflink=auto", str(snapshot / "data") + "/.", str(trial)],
                                  stdout=sys.stderr)
            if status:
                raise subprocess.CalledProcessError(status, "restore snapshot")
            status = commands.run(with_snapshot(launch, trial) + args.launcher_args)
        commands.check()
    except subprocess.CalledProcessError as err:
        print(f"{parser.prog}: {err}", file=sys.stderr)
        status = err.returncode
    except (OSError, ValueError, KeyError, TypeError) as err:
        parser.error(str(err))
    except KeyboardInterrupt:
        return 130
    return status if status >= 0 else 128 - status


if __name__ == "__main__":
    sys.exit(main())
