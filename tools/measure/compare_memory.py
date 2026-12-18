#!/usr/bin/env python3
"""Compare two sample_memory.py summaries from a controlled A/B capture."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

SCHEMA_ID = "larp-memory-pressure@1"
REPORT_SCHEMA_ID = "larp-memory-comparison@1"
MIN_SAMPLE_COVERAGE = 0.90
METRICS = (
    ("peak_process_working_set_mib", "Peak process working set", "MiB", "lower"),
    ("peak_process_private_mib", "Peak process private", "MiB", "lower"),
    (
        "peak_process_private_working_set_mib",
        "Peak process private working set",
        "MiB",
        "lower",
    ),
    ("peak_system_commit_mib", "Peak system commit", "MiB", "lower"),
    ("min_commit_headroom_mib", "Minimum commit headroom", "MiB", "higher"),
    ("min_physical_available_mib", "Minimum physical available", "MiB", "higher"),
    ("peak_pages_input_per_sec", "Peak pages input/sec", "pages/s", "observe"),
    ("peak_page_reads_per_sec", "Peak page reads/sec", "reads/s", "observe"),
    ("peak_disk_read_mib_per_sec", "Peak disk read", "MiB/s", "observe"),
    ("peak_disk_read_latency_ms", "Peak disk read latency", "ms", "lower"),
    ("process_page_faults_delta", "Process page faults", "faults", "observe"),
)


def load_summary(path: Path) -> dict:
    """Load a summary and reject values that would make a comparison misleading."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: cannot read valid summary JSON: {exc}") from exc

    if not isinstance(data, dict) or data.get("schema") != SCHEMA_ID:
        raise ValueError(f"{path}: expected a {SCHEMA_ID!r} summary object")

    duration = data.get("duration_sec_requested")
    interval = data.get("interval_ms")
    metrics = data.get("metrics")
    if (
        isinstance(duration, bool)
        or not isinstance(duration, (int, float))
        or (isinstance(duration, float) and not math.isfinite(duration))
        or duration <= 0
    ):
        raise ValueError(f"{path}: duration_sec_requested must be positive and finite")
    if isinstance(interval, bool) or not isinstance(interval, int) or interval <= 0:
        raise ValueError(f"{path}: interval_ms must be a positive integer")
    if not isinstance(metrics, dict):
        raise TypeError(f"{path}: metrics must be an object")

    samples = metrics.get("samples")
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 0:
        raise ValueError(f"{path}: metrics.samples must be a non-negative integer")

    for key, _, _, _ in METRICS:
        value = metrics.get(key)
        if value is None:
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or (isinstance(value, float) and not math.isfinite(value))
            or value < 0
        ):
            raise ValueError(
                f"{path}: metrics.{key} must be a finite non-negative number or null"
            )
    return data


def compare(
    before: dict, after: dict, before_label="Before", after_label="After"
) -> dict:
    """Compare summary metrics; missing values stay unavailable, never zero."""
    warnings = []
    left_info = (
        before["duration_sec_requested"],
        before["interval_ms"],
        before["metrics"]["samples"],
    )
    right_info = (
        after["duration_sec_requested"],
        after["interval_ms"],
        after["metrics"]["samples"],
    )
    left_duration, left_interval, left_samples = left_info
    right_duration, right_interval, right_samples = right_info

    if max(left_duration, right_duration) / min(left_duration, right_duration) > 1.10:
        warnings.append(
            "Capture durations differ by more than 10%; compare peaks cautiously."
        )
    if left_interval != right_interval:
        warnings.append(
            "Sample intervals differ; peak values are not directly comparable."
        )
    if left_samples == 0 or right_samples == 0:
        warnings.append("At least one capture contains no samples.")

    left_coverage = left_samples * left_interval / (left_duration * 1000.0)
    right_coverage = right_samples * right_interval / (right_duration * 1000.0)
    for label, samples, coverage in (
        (before_label, left_samples, left_coverage),
        (after_label, right_samples, right_coverage),
    ):
        if samples > 0 and coverage < MIN_SAMPLE_COVERAGE:
            warnings.append(
                f"{label} sample coverage is incomplete ({coverage:.1%} of the requested window; "
                f"expected at least {MIN_SAMPLE_COVERAGE:.0%})."
            )

    if (
        left_samples > 0
        and right_samples > 0
        and (
            max(left_coverage, right_coverage) / min(left_coverage, right_coverage)
            > 1.10
        )
    ):
        warnings.append(
            "Sample coverage differs by more than 10% relative to duration and interval; "
            "check capture completeness."
        )
    if left_samples < 2 or right_samples < 2:
        warnings.append("At least one capture has fewer than two samples.")

    results = []
    for key, label, unit, direction in METRICS:
        old = before["metrics"].get(key)
        new = after["metrics"].get(key)
        delta = percent = None
        status = "n/a"
        if old is not None and new is not None:
            delta = new - old
            percent = delta / abs(old) * 100 if old else (0.0 if delta == 0 else None)
            if percent is not None and not math.isfinite(percent):
                percent = None
            if direction == "observe":
                status = "observe"
            elif delta == 0:
                status = "same"
            elif (direction == "lower" and delta < 0) or (
                direction == "higher" and delta > 0
            ):
                status = "better"
            else:
                status = "worse"
        results.append(
            {
                "key": key,
                "label": label,
                "unit": unit,
                "direction": direction,
                "before": old,
                "after": new,
                "delta": delta,
                "change_percent": percent,
                "assessment": status,
            }
        )

    def capture(label, info):
        return {
            "label": label,
            "duration_sec_requested": info[0],
            "interval_ms": info[1],
            "samples": info[2],
        }

    return {
        "schema": REPORT_SCHEMA_ID,
        "delta_definition": "after - before",
        "before": capture(before_label, left_info),
        "after": capture(after_label, right_info),
        "warnings": warnings,
        "metrics": results,
    }


def _format(value, unit, signed=False):
    if value is None:
        return "n/a"
    precision = 2 if unit == "ms" else 0 if unit == "faults" else 1
    number = f"{value:+,.{precision}f}" if signed else f"{value:,.{precision}f}"
    return f"{number} {unit}"


def render_markdown(report: dict) -> str:
    before, after = report["before"], report["after"]
    lines = [
        "# Memory A/B comparison",
        f"Delta: {after['label']} - {before['label']}; direction is shown per metric.",
        f"{before['label']}: {before['duration_sec_requested']:g}s, {before['interval_ms']}ms, {before['samples']} samples",
        f"{after['label']}: {after['duration_sec_requested']:g}s, {after['interval_ms']}ms, {after['samples']} samples",
        "",
        "| Metric | Direction | Before | After | Change | Assessment |",
        "|---|---|---:|---:|---:|---|",
    ]
    for item in report["metrics"]:
        change = _format(item["delta"], item["unit"], signed=True)
        if item["change_percent"] is not None:
            change += f" ({item['change_percent']:+.1f}%)"
        lines.append(
            f"| {item['label']} | {item['direction']} | "
            f"{_format(item['before'], item['unit'])} | {_format(item['after'], item['unit'])} | "
            f"{change} | {item['assessment']} |"
        )
    if report["warnings"]:
        lines.extend(
            ["", "Warnings:", *(f"- {warning}" for warning in report["warnings"])]
        )
    lines.extend(
        [
            "",
            "Use the same scene, settings and workload for both captures; this report compares measurements, not causation.",
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare two memory-pressure summary JSON files."
    )
    parser.add_argument("before", type=Path, help="baseline summary JSON")
    parser.add_argument("after", type=Path, help="candidate summary JSON")
    parser.add_argument("--before-label", default="Before")
    parser.add_argument("--after-label", default="After")
    parser.add_argument(
        "--json", action="store_true", help="emit JSON instead of Markdown"
    )
    args = parser.parse_args(argv)

    try:
        report = compare(
            load_summary(args.before),
            load_summary(args.after),
            args.before_label,
            args.after_label,
        )
    except (TypeError, ValueError) as exc:
        print(f"compare_memory.py: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(render_markdown(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
