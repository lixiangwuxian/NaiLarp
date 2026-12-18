"""Synthetic A/B tests for the memory summary comparator."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_memory as cm


def summary(metrics=None, duration=300.0, interval=1000):
    return {
        "schema": cm.SCHEMA_ID,
        "duration_sec_requested": duration,
        "interval_ms": interval,
        "metrics": {"samples": 300, **(metrics or {})},
    }


class CompareMemoryTests(unittest.TestCase):
    def test_metric_directions_and_observations(self):
        before = summary(
            {
                "peak_process_private_mib": 4500.0,
                "peak_process_private_working_set_mib": 3200.0,
                "min_commit_headroom_mib": 6000.0,
                "peak_pages_input_per_sec": 12.0,
                "peak_page_reads_per_sec": 6.0,
                "peak_disk_read_mib_per_sec": 75.0,
                "process_page_faults_delta": 1000,
            }
        )
        after = summary(
            {
                "peak_process_private_mib": 4200.0,
                "peak_process_private_working_set_mib": 3000.0,
                "min_commit_headroom_mib": 7200.0,
                "peak_pages_input_per_sec": 3.0,
                "peak_page_reads_per_sec": 1.5,
                "peak_disk_read_mib_per_sec": 90.0,
                "process_page_faults_delta": 1500,
            }
        )

        metrics = {item["key"]: item for item in cm.compare(before, after)["metrics"]}
        self.assertEqual(metrics["peak_process_private_mib"]["assessment"], "better")
        self.assertEqual(
            metrics["peak_process_private_working_set_mib"]["assessment"], "better"
        )
        self.assertEqual(metrics["min_commit_headroom_mib"]["assessment"], "better")
        self.assertEqual(metrics["peak_pages_input_per_sec"]["assessment"], "observe")
        self.assertEqual(metrics["peak_page_reads_per_sec"]["assessment"], "observe")
        self.assertEqual(metrics["peak_disk_read_mib_per_sec"]["assessment"], "observe")
        self.assertEqual(metrics["process_page_faults_delta"]["assessment"], "observe")
        self.assertEqual(metrics["peak_process_private_mib"]["delta"], -300.0)

    def test_missing_metric_is_not_treated_as_zero(self):
        before = summary({"peak_process_private_mib": None})
        after = summary({"peak_process_private_mib": 1200.0})
        metric = next(
            item
            for item in cm.compare(before, after)["metrics"]
            if item["key"] == "peak_process_private_mib"
        )
        self.assertIsNone(metric["delta"])
        self.assertIsNone(metric["change_percent"])
        self.assertEqual(metric["assessment"], "n/a")

    def test_incomparable_capture_settings_warn(self):
        before = summary(
            {"peak_process_private_mib": 1000.0}, duration=300, interval=1000
        )
        after = summary({"peak_process_private_mib": 900.0}, duration=600, interval=500)
        warnings = cm.compare(before, after)["warnings"]
        self.assertTrue(any("duration" in warning.lower() for warning in warnings))
        self.assertTrue(any("interval" in warning.lower() for warning in warnings))

    def test_sample_coverage_warns_when_both_captures_are_incomplete(self):
        before = summary({}, duration=300, interval=1000)
        after = summary({}, duration=300, interval=1000)
        before["metrics"]["samples"] = 2
        after["metrics"]["samples"] = 2

        warnings = cm.compare(before, after)["warnings"]

        self.assertTrue(
            any("Before" in warning and "90%" in warning for warning in warnings)
        )
        self.assertTrue(
            any("After" in warning and "90%" in warning for warning in warnings)
        )

    def test_sample_coverage_warns_when_capture_is_incomplete(self):
        before = summary({}, duration=300, interval=1000)
        after = summary({}, duration=315, interval=1000)
        after["metrics"]["samples"] = 240

        warnings = cm.compare(before, after)["warnings"]

        self.assertTrue(
            any("sample coverage" in warning.lower() for warning in warnings)
        )

    def test_sample_coverage_is_normalized_for_different_durations(self):
        before = summary({}, duration=300, interval=1000)
        after = summary({}, duration=600, interval=1000)
        after["metrics"]["samples"] = 600

        warnings = cm.compare(before, after)["warnings"]

        self.assertFalse(
            any("sample coverage" in warning.lower() for warning in warnings)
        )

    def test_loader_rejects_wrong_schema_non_finite_and_negative_metrics(self):
        with tempfile.TemporaryDirectory(prefix="larp-compare-memory-") as directory:
            path = Path(directory) / "summary.json"
            for data, message in (
                ({"schema": "other"}, "expected"),
                (summary({"peak_process_private_mib": float("nan")}), "finite"),
                (summary({"process_page_faults_delta": -1}), "non-negative"),
            ):
                path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    cm.load_summary(path)

    def test_cli_markdown_and_json_outputs(self):
        with tempfile.TemporaryDirectory(prefix="larp-compare-memory-") as directory:
            before = Path(directory) / "before.json"
            after = Path(directory) / "after.json"
            before.write_text(
                json.dumps(
                    summary(
                        {
                            "peak_process_private_mib": 1000.0,
                            "peak_process_private_working_set_mib": 700.0,
                        }
                    )
                ),
                encoding="utf-8",
            )
            after.write_text(
                json.dumps(
                    summary(
                        {
                            "peak_process_private_mib": 800.0,
                            "peak_process_private_working_set_mib": 600.0,
                        }
                    )
                ),
                encoding="utf-8",
            )

            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(cm.main([str(before), str(after)]), 0)
            self.assertIn("after - before", output.getvalue().lower())
            self.assertIn("Peak process private", output.getvalue())
            self.assertIn("Peak process private working set", output.getvalue())

            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(cm.main([str(before), str(after), "--json"]), 0)
            report = json.loads(output.getvalue())
            self.assertEqual(report["schema"], "larp-memory-comparison@1")
            self.assertEqual(report["metrics"][1]["assessment"], "better")


if __name__ == "__main__":
    unittest.main()
