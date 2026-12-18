from datetime import timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import frame_report
import route_bench


class RouteTests(unittest.TestCase):
    def test_rejects_duplicate_and_backward_presentation_timestamps(self):
        start = frame_report.timestamp("2026-01-01T00:00:00Z")
        end = start + timedelta(seconds=20)
        for seconds in ((0, 5, 10, 5, 10, 15, 20), (0, 5, 10, 10, 15, 20)):
            rows = [{"utc": (start + timedelta(seconds=s)).isoformat(), "draws": 200, "worst": 50}
                    for s in seconds]
            with self.subTest(seconds=seconds):
                with self.assertRaisesRegex(ValueError, "non-increasing presentation timestamps"):
                    route_bench.complete_rows(rows, start, end, 100)

    def test_ignores_windows_crossing_capture_boundaries(self):
        start = frame_report.timestamp("2026-01-01T00:00:02Z")
        end = start + timedelta(seconds=20)
        rows = [{"utc": f"2026-01-01T00:00:{s:02}Z", "draws": 200, "worst": 50}
                for s in (0, 5, 10, 15, 20, 25)]
        self.assertEqual(route_bench.complete_rows(rows, start, end, 100), rows[2:5])
        with self.assertRaisesRegex(ValueError, "draw threshold"):
            route_bench.complete_rows(rows, start, end, 201)
        with self.assertRaisesRegex(ValueError, "end of measurement"):
            route_bench.complete_rows(rows[:4], start, end, 100)

        long = dict(rows[4], worst=5000)
        self.assertEqual(route_bench.complete_rows([*rows[:3], long], start, end, 100),
                         [rows[2], long])
        with self.assertRaisesRegex(ValueError, "unexplained gap"):
            route_bench.complete_rows([*rows[:3], rows[4]], start, end, 100)

    @unittest.skipUnless(os.name == "posix", "the launcher requires POSIX")
    def test_launches_in_order_and_summarizes_scene(self):
        fixture = """import os
from pathlib import Path
import sys
binary, snapshot, scene = sys.argv[1:]
assert Path(binary).read_text() in ("baseline", "candidate")
assert Path(snapshot).read_text() == "frozen"
assert Path(os.environ["LARP_INPUT_SCRIPT"]).read_text() == "input"
assert scene == "fixture"
print("2026-01-01T00:00:00Z checkpoint reached", flush=True)
for s in range(0, 31, 5):
    print(f"2026-01-01T00:00:{s:02}Z times between presents over 100 frames:"
          " median 20, 95th percentile 23, 99th 28, longest 30", flush=True)
    print("50 fps, 20 ms/frame, 300 draws/frame; dropped per frame: 0", flush=True)
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "adapter.py").write_text(fixture, encoding="utf-8")
            (root / "snapshot").write_text("frozen", encoding="utf-8")
            (root / "input.txt").write_text("input", encoding="utf-8")
            config = {"command": [sys.executable, str(root / "adapter.py"), "{binary}", "{snapshot}"],
                      "scenes": [{"name": "fixture", "start_pattern": "checkpoint reached",
                                  "snapshot": "snapshot", "input_script": "input.txt",
                                  "args": ["{scene}"], "duration": 20, "min_draws": 100}]}
            path = root / "scenes.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            for arm in ("baseline", "candidate"):
                (root / arm).write_text(arm, encoding="utf-8")
            out = root / "results"
            subprocess.run([sys.executable, route_bench.__file__, path, root / "baseline",
                            root / "candidate", out], check=True, capture_output=True, timeout=10)
            result = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
            scene = result["scenes"]["fixture"]
            self.assertEqual([run["arm"] for run in scene["runs"]], list(route_bench.ORDER))
            self.assertEqual(scene["means"]["candidate"]["median_window_p99"], 28)
            self.assertEqual(scene["means"]["baseline"]["fps"], 50)
            self.assertEqual(scene["blocks"][0]["delta"]["fps"], 0)

    def test_rejected_block_is_reported_and_later_blocks_are_paired(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "results"
            arms = dict(baseline=Path("baseline"), candidate=Path("candidate"))

            def summary(fps):
                return dict.fromkeys(route_bench.METRICS, None) | {"fps": fps}

            attempts = [ValueError("unexplained gap"), summary(100), summary(100), summary(10)]
            attempts.extend(summary(fps) for fps in (40, 42, 44, 40, 50, 51, 51, 50))
            with patch.object(route_bench, "run_trial", side_effect=attempts) as trial:
                self.assertTrue(route_bench.benchmark(
                    [], [{"name": "fixture"}], arms, {}, output, 3,
                ))
            self.assertEqual(trial.call_count, 12)
            result = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
            scene = result["scenes"]["fixture"]
            self.assertEqual(scene["runs"][0]["rejected"], "unexplained gap")
            self.assertEqual(scene["blocks"], [
                {"block": 1, "complete": False, "delta": {}},
                {"block": 2, "complete": True, "delta": {"fps": 3}},
                {"block": 3, "complete": True, "delta": {"fps": 1}},
            ])
            self.assertEqual(scene["means"]["baseline"]["fps"], 45)
            self.assertEqual(scene["means"]["candidate"]["fps"], 47)
            self.assertEqual(scene["delta_range"]["fps"], {"count": 2, "min": 1, "max": 3})


if __name__ == "__main__":
    unittest.main()
