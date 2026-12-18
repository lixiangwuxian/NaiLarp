from datetime import timedelta
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import frame_report
import route_bench


class CaptureTests(unittest.TestCase):
    start = frame_report.timestamp("2026-01-01T00:00:00Z")
    bounds = (start, start + timedelta(seconds=20))
    marker = " times between presents over 100 frames: median 50, 95th percentile 55, longest 60\n"
    exact = "2026-01-01T00:00:20Z" + marker
    later = "2026-01-01T00:00:25Z" + marker
    fps = ("20 fps, 50 ms/frame (7 ms preparing), 300 draws/frame; dropped per frame: 0 "
           "without a host pipeline (0 being made), 3 indirect executions; the card about 81% busy\n")

    def reports_through_15s(self):
        return "".join(f"2026-01-01T00:00:{s:02}Z" + self.marker + self.fps for s in (0, 5, 10, 15))

    def capture(self, reports, continuation=None, *, on_exit=False, duration=20, start_pattern="ready"):
        scene = dict(start_pattern=re.compile(start_pattern), reject_pattern=re.compile("device lost"),
                     startup_timeout=30, settle=0, duration=duration)
        process = Mock(returncode=0)
        process.poll.return_value = 0
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "run.log"
            log.write_text("2026-01-01T00:00:00Z ready\n" + reports, encoding="utf-8")
            if continuation is None:
                return route_bench.await_capture(process, log, scene)

            # Append only after the reader encounters temporary EOF.
            def append_chunk(_=None):
                with log.open("a", encoding="utf-8") as writer:
                    writer.write(continuation)
                return process.returncode

            if on_exit:
                process.poll.side_effect = append_chunk
                self.addCleanup(process.poll.assert_called_once)
                return route_bench.await_capture(process, log, scene)

            # The launcher stays live before and after the continuation.
            process.poll.side_effect = [None, None]
            with patch.object(route_bench.time, "sleep", side_effect=append_chunk) as wait:
                bounds = route_bench.await_capture(process, log, scene)
                wait.assert_called_once()
                return bounds

    def test_only_exact_boundary_requires_its_fps_line(self):
        with self.assertRaisesRegex(ValueError, "exited before capture completed"):
            self.capture(self.exact)
        self.assertEqual(self.capture(self.exact + self.fps), self.bounds)
        self.assertEqual(self.capture(self.later), self.bounds)

    def test_next_marker_cannot_replace_missing_final_fps_within_boundary_slack(self):
        prefix = self.reports_through_15s()
        with self.assertRaisesRegex(ValueError, "missing final FPS"):
            self.capture(prefix + self.exact + self.later + self.fps)
        self.assertEqual(self.capture(prefix + self.exact + self.fps + self.later), self.bounds)

    def test_next_marker_rejects_truncated_zero_draw_report_at_start(self):
        reports = self.reports_through_15s() + self.exact + self.fps
        zero_draws = self.fps.replace("300 draws", "0 draws")
        for partial in (zero_draws.split(" busy")[0], zero_draws.split(": 0 ")[0] + ":"):
            with self.subTest(partial=partial), self.assertRaisesRegex(ValueError, "missing FPS report"):
                self.capture(reports.replace(self.fps, partial + "\n", 1))

    def summarize_from_first_marker(self, first_fps):
        reports = self.reports_through_15s().replace(self.fps, first_fps, 1)
        reports += self.exact + self.fps + self.later + self.fps
        bounds = self.capture(reports, start_pattern="times between presents over ", duration=20.5)
        rows = route_bench.complete_rows(frame_report.windows(reports.splitlines()), *bounds, 100)
        return frame_report.summarize(rows)

    def test_start_marker_rejects_truncated_first_report_without_settle(self):
        partial = self.fps.replace("300 draws", "0 draws").replace("81% busy", "81%")
        with self.assertRaisesRegex(ValueError, "missing FPS report"):
            self.summarize_from_first_marker(partial)

    def test_start_marker_keeps_all_complete_windows_without_settle(self):
        self.assertEqual(self.summarize_from_first_marker(self.fps)["frames"], 400)

    def test_next_marker_rejects_truncated_interior_report(self):
        reports = self.reports_through_15s() + self.exact + self.fps
        marker = "2026-01-01T00:00:10Z" + self.marker
        partial = self.fps.split("; the card")[0] + "\n; the card\n"
        with self.assertRaisesRegex(ValueError, "missing FPS report"):
            self.capture(reports.replace(marker + self.fps, marker + partial))

    def test_complete_reports_allow_boundary_slack(self):
        reports = self.reports_through_15s() + self.exact + self.fps
        for capture, frames in ((reports, 400), (reports.split(self.fps, 1)[1], 300)):
            with self.subTest(frames=frames):
                bounds = self.capture(capture)
                rows = route_bench.complete_rows(frame_report.windows(capture.splitlines()), *bounds, 100)
                self.assertEqual(frame_report.summarize(rows)["frames"], frames)

    def test_incomplete_fps_fields_do_not_finish_capture(self):
        for fps in (self.fps.replace("50 ms/frame", "ms/frame"),
                    self.fps.replace("300 draws/frame", "draws/frame"),
                    self.fps.replace("7 ms preparing", "ms preparing"),
                    self.fps.replace(": 0", ":")):
            with self.subTest(fps=fps):
                with self.assertRaisesRegex(ValueError, "exited before capture completed"):
                    self.capture(self.exact + fps)
        self.assertEqual(self.capture(self.exact + self.fps), self.bounds)

    def test_fractional_end_requires_the_last_in_range_fps_report(self):
        def summarize(last_fps):
            reports = self.reports_through_15s() + self.exact + last_fps + self.later
            start, end = self.capture(reports, duration=20.5)
            rows = route_bench.complete_rows(frame_report.windows(reports.splitlines()), start, end, 100)
            return frame_report.summarize(rows)

        zero_draws = self.fps.replace("300 draws", "0 draws")
        for incomplete in ("", zero_draws.replace("81% busy", "81%"), self.fps.replace("300 draws", "draws")):
            with self.subTest(incomplete=incomplete), self.assertRaisesRegex(ValueError, "missing final FPS"):
                summarize(incomplete)
        with self.assertRaisesRegex(ValueError, "draw threshold"):
            summarize(zero_draws)
        self.assertEqual(summarize(self.fps)["frames"], 400)

    def test_exit_rejects_trailing_event_already_in_log_or_flushed_at_poll(self):
        reports = self.reports_through_15s() + self.exact + self.fps
        for newline in ("", "\n"):
            rejected = "INFO shutting down\nERROR device lost" + newline
            with self.subTest(newline=newline, tail="buffered"), self.assertRaisesRegex(ValueError, "device lost"):
                self.capture(reports + rejected)
            with self.subTest(newline=newline, tail="at exit"), self.assertRaisesRegex(ValueError, "device lost"):
                self.capture(reports, rejected, on_exit=True)
        bounds = self.capture(reports + "INFO finished")
        rows = route_bench.complete_rows(frame_report.windows(reports.splitlines()), *bounds, 100)
        self.assertEqual(frame_report.summarize(rows)["frames"], 400)

    def test_wrapped_dropped_value_completes_the_final_window(self):
        for wrapped, dropped in ((self.fps.replace(": 0", ":\n2"), 2),
                                 (self.fps.replace("per frame", "per\nframe"), 0)):
            with self.subTest(wrapped=wrapped):
                self.assertEqual(self.capture(self.exact + wrapped), self.bounds)
                row, = frame_report.windows((self.exact + wrapped).splitlines())
                self.assertEqual(row["prep"], 7)
                self.assertEqual(row["dropped"], dropped)

    def test_dropped_prefix_and_partial_busy_tail_do_not_finish_capture(self):
        prefix, tail = self.fps.split(": 0 ")
        for partial in ("1", "12", "12 " + tail.split(" busy")[0]):
            with self.subTest(partial=partial):
                reports = self.exact + prefix + ": " + partial + "\n"
                with self.assertRaisesRegex(ValueError, "exited before capture completed"):
                    self.capture(reports)
                self.assertEqual(list(frame_report.windows(reports.splitlines())), [])

    def test_capture_waits_for_continuation_of_multi_digit_dropped_count(self):
        prefix, rest = self.fps.split(": 0 ")
        reports = self.exact + prefix + ": 1\n"
        for tail, busy in (("the card about 81% busy", 81),
                           ("the card a\nbout 81% busy", 81),
                           ("the card's busy\nshare unknown (no card clock)", None)):
            with self.subTest(tail=tail):
                continuation = "2 " + rest.replace("the card about 81% busy", tail)
                self.assertEqual(self.capture(reports, continuation), self.bounds)
                row, = frame_report.windows((reports + continuation).splitlines())
                self.assertEqual(row["dropped"], 12)
                self.assertEqual(row["gpu_busy_pct"], busy)

    def test_preparation_without_busy_share_ends_at_record_boundary(self):
        reports = self.exact + self.fps.split("; the card")[0] + "\n"
        row, = frame_report.windows(reports.splitlines())
        self.assertEqual((row["prep"], row["dropped"]), (7, 0))
        self.assertIsNone(row["gpu_busy_pct"])
        for boundary in ("INFO next event\n", self.later):
            with self.subTest(boundary=boundary):
                self.assertEqual(self.capture(reports, boundary), self.bounds)
        self.assertEqual(self.capture(reports), self.bounds)

    def test_exit_drains_truncated_busy_share_before_accepting_legacy_report(self):
        reports = self.exact + self.fps.split("; the card")[0] + "\n"
        for suffix in ("", "\n", "\n; something", "\n2026-01-01T00:00:21Z INFO next event\n", "\n" + self.later):
            with self.subTest(suffix=suffix):
                error = "missing final FPS" if suffix.endswith(self.later) else "exited before capture completed"
                with self.assertRaisesRegex(ValueError, error):
                    self.capture(reports, "; the card" + suffix, on_exit=True)

    def test_exit_drains_complete_busy_share_with_or_without_newline(self):
        reports = self.exact + self.fps.split("; the card")[0] + "\n"
        for partial in ("", "; the"):
            for ending in ("\n", ""):
                with self.subTest(partial=partial, ending=ending):
                    tail = "; the card about 95% busy" + ending
                    self.assertEqual(self.capture(reports + partial, tail[len(partial):], on_exit=True), self.bounds)
                    row, = frame_report.windows((reports + tail).splitlines())
                    self.assertEqual(row["gpu_busy_pct"], 95)

    def test_exit_checks_rejected_events_after_capture_completes(self):
        legacy = self.exact + self.fps.split("; the card")[0] + "\n"
        for reports, completion in ((legacy, "; the card about 95% busy\n"),
                                    (legacy, self.later),
                                    (legacy, "2026-01-01T00:00:21Z INFO next event\n"),
                                    ("", self.later)):
            with self.subTest(reports=reports, completion=completion):
                tail = completion + "INFO shutting down\nERROR device lost"
                with self.assertRaisesRegex(ValueError, "rejected log event: ERROR device lost"):
                    self.capture(reports, tail, on_exit=True)

    def test_exit_ignores_later_markers_after_capture_completes(self):
        reports = self.exact + self.fps.split("; the card")[0] + "\n"
        tail = "; the card about 95% busy\n" + self.later + "INFO shutting down\n"
        self.assertEqual(self.capture(reports, tail, on_exit=True), self.bounds)

    def test_exit_drains_even_when_poll_reaches_deadline(self):
        with patch.object(route_bench, "time") as clock:
            # Startup, first read and scene start precede the exit poll.
            clock.monotonic.side_effect = [0, 0, 0, 36]
            self.assertEqual(self.capture(self.exact, self.fps.rstrip(), on_exit=True), self.bounds)
            clock.sleep.assert_not_called()

    def test_deadline_checks_for_exit_during_sleep(self):
        scene = dict(start_pattern=re.compile("ready"), startup_timeout=30, settle=0, duration=20)
        with tempfile.TemporaryDirectory() as tmp, patch.object(route_bench, "time") as clock:
            log = Path(tmp) / "run.log"
            log.write_text("2026-01-01T00:00:00Z ready\n" + self.exact + self.fps.rstrip(), encoding="utf-8")
            for status in (0, None):
                with self.subTest(status=status):
                    process = Mock(returncode=status)
                    process.poll.side_effect = [None, status]
                    clock.monotonic.side_effect = [0, 0, 0, 36]
                    if status is None:
                        with self.assertRaisesRegex(ValueError, "timed out"):
                            route_bench.await_capture(process, log, scene)
                    else:
                        self.assertEqual(route_bench.await_capture(process, log, scene), self.bounds)

    def test_legacy_report_rejects_trailing_text_without_semicolon(self):
        reports = self.exact + self.fps.split("; the card")[0]
        self.assertEqual(list(frame_report.windows((reports + " the card\n").splitlines())), [])
        row, = frame_report.windows((reports + "  \n").splitlines())
        self.assertIsNone(row["gpu_busy_pct"])

    def test_short_wrap_before_busy_share_waits_for_continuation(self):
        prefix = self.fps.split("; the card")[0].replace("0 without", "0\nwithout")
        reports = self.exact + prefix + "\n"
        for tail, busy in (("; the card about 81% busy", 81),
                           (";\nthe card\nabout 81%\nbusy", 81),
                           ("; the card'\ns\nbusy share unknown (no card clock)", None)):
            with self.subTest(tail=tail):
                self.assertEqual(self.capture(reports, tail + "\n"), self.bounds)
                row, = frame_report.windows((reports + tail).splitlines())
                self.assertEqual(row["gpu_busy_pct"], busy)
        with self.assertRaisesRegex(ValueError, "missing final FPS"):
            self.capture(reports, "; the card\n" + self.later)

    def test_semicolon_requires_the_rest_of_the_busy_share(self):
        prefix = self.fps.split("; the card")[0]
        for partial, rest in ((";", "the card about 81% busy"), ("; the card", "about 81% busy")):
            with self.subTest(partial=partial):
                reports = self.exact + prefix + partial + "\n"
                self.assertEqual(list(frame_report.windows(reports.splitlines())), [])
                with self.assertRaisesRegex(ValueError, "missing final FPS"):
                    self.capture(reports + self.later)
                self.assertEqual(self.capture(reports, rest + "\n"), self.bounds)
                row, = frame_report.windows((reports + rest).splitlines())
                self.assertEqual(row["gpu_busy_pct"], 81)

    def test_abbreviated_preparation_waits_for_the_busy_share(self):
        prefix = self.exact + self.fps.split(": 0 ")[0] + ": "
        for first, continuation, dropped, busy in (
                ("0; the card about 80% busy", None, 0, 80),
                ("1", "2; the card about 80% busy\n", 12, 80),
                ("0; the card", "about 80% busy\n", 0, 80),
                ("0;", "the card's busy share unknown (no card clock)\n", 0, None)):
            with self.subTest(first=first, continuation=continuation):
                reports = prefix + first + "\n"
                if continuation:
                    self.assertEqual(list(frame_report.windows(reports.splitlines())), [])
                self.assertEqual(self.capture(reports, continuation), self.bounds)
                row, = frame_report.windows((reports + (continuation or "")).splitlines())
                self.assertEqual((row["prep"], row["dropped"], row["gpu_busy_pct"]), (7, dropped, busy))

    def test_busy_share_cannot_complete_truncated_pipeline_counts(self):
        reports = self.exact + self.fps.replace("indirect executions;", "indirect;")
        self.assertEqual(list(frame_report.windows(reports.splitlines())), [])
        with self.assertRaisesRegex(ValueError, "missing final FPS"):
            self.capture(reports + self.later)
        self.assertEqual(self.capture(self.exact + self.fps), self.bounds)

    def test_legacy_fps_requires_dropped_but_no_preparation_field(self):
        legacy = "20 fps, 50 ms/frame, 300 draws/frame; dropped per frame: 0\n"
        with self.assertRaisesRegex(ValueError, "exited before capture completed"):
            self.capture(self.exact + legacy.replace(": 0", ":"))
        self.assertEqual(self.capture(self.exact + legacy), self.bounds)
        row, = frame_report.windows([self.exact, legacy])
        self.assertIsNone(row["prep"])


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

    @unittest.skipUnless(os.name == "posix", "the launcher requires POSIX")
    def test_trial_passes_shutdown_timeout_to_launcher_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "scenes.json"
            config.write_text(json.dumps({
                "command": [sys.executable, "-c", "", "{binary}"],
                "scenes": [{"name": "fixture", "start_pattern": "ready",
                            "duration": 20, "shutdown_timeout": 60}],
            }), encoding="utf-8")
            command, (scene,) = route_bench.load_config(config)
            with patch.object(route_bench, "await_capture", side_effect=ValueError("fixture")):
                with patch.object(route_bench, "stop", wraps=route_bench.stop) as stop:
                    with self.assertRaisesRegex(ValueError, "fixture"):
                        route_bench.run_trial(command, scene, Path(sys.executable), root / "trial")
            self.assertEqual(stop.call_args.args[1], 60)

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
