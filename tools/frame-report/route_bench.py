"""Run a balanced comparison against timestamped presentation logs on POSIX."""
import argparse
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import time

from frame_report import _UNKNOWN_BUSY, _logical_lines, _starts_new_line, log_encoding, summarize, timestamp, windows

ANSI = re.compile(r"\x1b\[[0-9;]*m")
ORDER = ("baseline", "candidate", "candidate", "baseline")
BOUNDARY_SLACK = timedelta(seconds=6)
SHUTDOWN_TIMEOUT = 8
METRICS = ("fps", "median_window_p95", "median_window_p99", "worst", "draws", "dropped",
           "peak_vram_used_mb", "peak_shared_used_mb")


def seconds(scene, key, default=None, minimum=0):
    value = scene.get(key, default)
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"{key} must be a finite number of seconds >= {minimum}")
    return value


def load_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    command = config["command"]
    if not isinstance(command, list) or not command or not all(isinstance(x, str) for x in command):
        raise ValueError("command must be a nonempty array of arguments")
    if not any("{binary}" in x for x in command):
        raise ValueError("command must include {binary}")
    names = set()
    scenes = config["scenes"]
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("scenes must be a nonempty array")
    for scene in scenes:
        name = scene["name"]
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name) or name in names:
            raise ValueError(f"invalid or duplicate scene name: {name!r}")
        names.add(name)
        if not scene["start_pattern"]:
            raise ValueError(f"{name}: start_pattern must be nonempty")
        for key in ("start_pattern", "reject_pattern"):
            if key in scene:
                scene[key] = re.compile(scene[key])
        if not isinstance(scene.get("args", []), list) or not all(isinstance(x, str) for x in scene.get("args", [])):
            raise ValueError(f"{name}: args must be an array of strings")
        for key in ("snapshot", "input_script"):
            if key in scene:
                source = (path.parent / scene[key]).resolve(strict=True)
                if key == "input_script" and not source.is_file():
                    raise ValueError(f"{source}: input script must be a file")
                scene[key] = str(source)
        scene["duration"] = seconds(scene, "duration", minimum=20)
        scene["settle"] = seconds(scene, "settle", 5)
        scene["startup_timeout"] = seconds(scene, "startup_timeout", 180, 1)
        scene["shutdown_timeout"] = seconds(scene, "shutdown_timeout", SHUTDOWN_TIMEOUT, 1)
        scene["min_draws"] = scene.get("min_draws", 1)
        if type(scene["min_draws"]) is not int or scene["min_draws"] < 0:
            raise ValueError(f"{name}: min_draws must be a nonnegative integer")
    return command, scenes


def substitute(arg, values):
    return re.sub(r"\{(binary|snapshot|input_script|output|log|scene)\}",
                  lambda match: values[match[1]], arg)


def stop(process, shutdown_timeout=SHUTDOWN_TIMEOUT):
    # The launcher and its children share this run's private process group.
    for sig, grace in ((signal.SIGTERM, shutdown_timeout), (signal.SIGKILL, 3)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            process.poll()
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            continue
        break
    process.wait(timeout=3)


def complete_rows(rows, start, end, min_draws):
    selected = []
    previous = None
    for row in rows:
        at = timestamp(row["utc"])
        if previous is not None and at <= previous and at <= end and previous >= start:
            raise ValueError("non-increasing presentation timestamps intersect the capture")
        if previous is not None and start <= previous < at <= end:
            if row.get("draws") is None or row["draws"] < min_draws:
                raise ValueError("presentation report is below the configured draw threshold")
            # A long present can delay the next five-second report. Preserve
            # the resulting hitch while rejecting gaps the report cannot explain.
            if at - previous > BOUNDARY_SLACK + timedelta(milliseconds=row["worst"]):
                raise ValueError("unexplained gap between presentation reports")
            selected.append(row)
        previous = at
    if len(selected) < 2:
        raise ValueError("too few complete presentation windows")
    if timestamp(selected[0]["utc"]) - start > BOUNDARY_SLACK + timedelta(seconds=5):
        raise ValueError("missing reports at the start of measurement")
    if end - timestamp(selected[-1]["utc"]) > BOUNDARY_SLACK:
        raise ValueError("missing reports at the end of measurement")
    return selected


def await_capture(process, log, scene):
    deadline = time.monotonic() + scene["startup_timeout"]
    start = end = None
    report = None
    at_end = False
    pending_legacy = False
    exited = False
    captured = None
    reject = scene.get("reject_pattern")
    # Let the writer emit the encoding marker, if it uses one.
    while log.stat().st_size < 2 and process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.2)
    with log.open(encoding=log_encoding(log), errors="replace") as source:
        while True:
            if not exited and time.monotonic() >= deadline:
                # The launcher may have exited during the last sleep.
                if process.poll() is None:
                    break
                exited = True
            while True:
                position = source.tell()
                raw = source.readline()
                if not raw:
                    break
                if not raw.endswith("\n") and not exited:
                    source.seek(position)
                    break
                line = ANSI.sub("", raw)
                if reject and reject.search(line):
                    raise ValueError(f"rejected log event: {line.strip()}")
                # After exit the rest of the log can still invalidate a complete capture.
                if captured is not None:
                    continue
                if start is None and scene["start_pattern"].search(line):
                    start = timestamp(line.split()[0]) + timedelta(seconds=scene["settle"])
                    end = start + timedelta(seconds=scene["duration"])
                    deadline = time.monotonic() + scene["settle"] + scene["duration"] + 15
                # With no settling time the start line can also open the first report.
                marker = "times between presents over " in line
                if pending_legacy and (marker or _starts_new_line(line)):
                    captured = (start, end)
                elif end is not None and marker:
                    at = timestamp(line.split()[0])
                    # windows() drops incomplete reports. Validate each marker
                    # before replacing it, even within the boundary slack.
                    if report is not None and next(windows(report), None) is None:
                        if at_end or at > end:
                            raise ValueError("missing final FPS report before the next presentation marker")
                        raise ValueError("missing FPS report before the next presentation marker")
                    if at > end:
                        captured = (start, end)
                    elif start <= at:
                        report = [line]
                        at_end = at == end
                elif report is not None:
                    report.append(line)
                    # A continuation can finish the dropped count or the busy
                    # share. At the exact endpoint there may be no later marker.
                    if not at_end or ("dropped per frame:" not in line and _starts_new_line(line)):
                        continue
                    row = next(windows(report), None)
                    # The old ending is also a possible wrap just before
                    # "; the card ...". Only a record boundary settles it.
                    pending_legacy = (
                        row is not None and row["prep"] is not None and row["gpu_busy_pct"] is None
                        and not any(_UNKNOWN_BUSY in joined for _, joined in _logical_lines(report))
                    )
                    if row is not None and not pending_legacy:
                        captured = (start, end)
            if exited:
                if captured is not None:
                    return captured
                if pending_legacy and process.returncode == 0:
                    return start, end
                raise ValueError(f"launcher exited before capture completed ({process.returncode})")
            if process.poll() is not None:
                # The writer may have flushed a continuation between EOF and exit.
                exited = True
                continue
            if captured is not None:
                return captured
            time.sleep(0.2)
    raise ValueError("timed out waiting for the scene marker or complete capture")


def run_trial(command, scene, binary, folder):
    folder.mkdir()
    log = folder / "play.log"
    values = dict(binary=str(binary), snapshot=scene.get("snapshot", ""),
                  input_script=scene.get("input_script", ""), output=str(folder),
                  log=str(log), scene=scene["name"])
    args = [substitute(arg, values) for arg in command + scene.get("args", [])]
    env = os.environ.copy()
    if "input_script" in scene:
        env["LARP_INPUT_SCRIPT"] = scene["input_script"]
    with (folder / "launcher.log").open("wb") as launcher, log.open("xb") as output:
        # A direct invocation can write the log on stdout. An adapter may use
        # {log} instead, leaving its own stdout and stderr in launcher.log.
        writes_log = any("{log}" in arg for arg in command + scene.get("args", []))
        process = subprocess.Popen(args, env=env, start_new_session=True,
                                   stdout=launcher if writes_log else output, stderr=launcher)
        try:
            start, end = await_capture(process, log, scene)
        finally:
            stop(process, scene.get("shutdown_timeout", SHUTDOWN_TIMEOUT))
    with log.open(encoding=log_encoding(log), errors="replace") as source:
        rows = complete_rows(windows(source), start, end, scene["min_draws"])
    result = summarize(rows)
    result["capture_start"] = start.isoformat()
    result["capture_end"] = end.isoformat()
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def benchmark(command, scenes, binaries, hashes, output, blocks):
    output.mkdir(parents=True)
    results = {"binary_sha256": hashes, "scenes": {}}
    report = output / "comparison.json"
    rejected = False
    for scene in scenes:
        name = scene["name"]
        runs = []
        pairs = []
        included = []
        result = results["scenes"][name] = {"runs": runs, "blocks": pairs}
        for block in range(1, blocks + 1):
            block_runs = []
            for index, arm in enumerate(ORDER, 1):
                label = f"{name}-{(block - 1) * len(ORDER) + index:02d}-{arm}"
                print(label, flush=True)
                record = dict(arm=arm, run=label, block=block)
                try:
                    record.update(run_trial(command, scene, binaries[arm], output / label))
                except ValueError as err:
                    rejected = True
                    record["rejected"] = str(err)
                    print(f"{label} rejected: {err}", file=sys.stderr)
                runs.append(record)
                block_runs.append(record)
                report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
            complete = all("rejected" not in run for run in block_runs)
            delta = {}
            if complete:
                included.extend(block_runs)
                for key in METRICS:
                    values = [run[key] for run in block_runs]
                    if all(value is not None for value in values):
                        first_baseline, first_candidate, second_candidate, second_baseline = values
                        baseline_total = first_baseline + second_baseline
                        candidate_total = first_candidate + second_candidate
                        delta[key] = round((candidate_total - baseline_total) / 2, 3)
            pairs.append(dict(block=block, complete=complete, delta=delta))
            report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        means = {}
        for arm in binaries:
            means[arm] = {}
            for key in METRICS:
                values = [run[key] for run in included if run["arm"] == arm and run[key] is not None]
                means[arm][key] = round(statistics.mean(values), 3) if values else None
        result["means"] = means
        spread = result["delta_range"] = {}
        for key in METRICS:
            values = [pair["delta"][key] for pair in pairs if key in pair["delta"]]
            if values:
                spread[key] = dict(count=len(values), min=min(values), max=max(values))
        report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return rejected


def interrupt(_signal, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "baseline", "candidate", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--blocks", type=int, default=1, help="number of A/B/B/A blocks per scene")
    args = parser.parse_args()
    if os.name != "posix" or args.blocks < 1:
        parser.error("requires POSIX and at least one comparison block")
    signal.signal(signal.SIGTERM, interrupt)
    try:
        command, scenes = load_config(args.config.resolve())
        binaries = {arm: getattr(args, arm).resolve(strict=True) for arm in ("baseline", "candidate")}
        hashes = {arm: hashlib.sha256(path.read_bytes()).hexdigest() for arm, path in binaries.items()}
        return int(benchmark(command, scenes, binaries, hashes, args.output.resolve(), args.blocks))
    except (OSError, ValueError, KeyError, TypeError, re.error, subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
