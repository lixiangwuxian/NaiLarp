import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import warm_snapshot


WRITE = "from pathlib import Path; import sys; (Path(sys.argv[1]) / 'blob').write_text('warm')"


def invocation(root, prepare, launch):
    config = root / "snapshot.json"
    config.write_text(json.dumps({
        "snapshot": "cache",
        "prepare": [sys.executable, "-c", prepare, "{snapshot}", str(root)],
        "launch": [sys.executable, "-c", launch, "{snapshot}", str(root)],
    }), encoding="utf-8")
    return [sys.executable, warm_snapshot.__file__, str(config)]


@unittest.skipUnless(sys.platform == "linux", "requires Linux")
class WarmSnapshotTests(unittest.TestCase):
    def test_prepares_once_for_concurrent_launches_and_reuses_across_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepare = (
                "from pathlib import Path; import sys, time; "
                "p = Path(sys.argv[1]); time.sleep(0.15); "
                "(p / 'blob').write_text('warm'); "
                "Path(sys.argv[2]).open('a').write('prepared\\n'); print('preparation log')"
            )
            launch = (
                "from pathlib import Path; import sys; "
                "print((Path(sys.argv[1]) / 'blob').read_text(), *sys.argv[2:])"
            )
            config = root / "snapshot.json"
            config.write_text(json.dumps({
                "snapshot": "cache",
                "prepare": [sys.executable, "-c", prepare, "{snapshot}", str(root / "calls")],
                "launch": [sys.executable, "-c", launch, "{snapshot}"],
            }), encoding="utf-8")
            invoke = [sys.executable, warm_snapshot.__file__, str(config)]

            with subprocess.Popen(invoke + ["baseline"], stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True) as first:
                with subprocess.Popen(invoke + ["candidate"], stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, text=True) as second:
                    first_output, first_log = first.communicate(timeout=10)
                    second_output, second_log = second.communicate(timeout=10)
                    self.assertEqual(first_output.strip(), "warm baseline")
                    self.assertEqual(second_output.strip(), "warm candidate")
                    self.assertEqual((first_log + second_log).strip(), "preparation log")
                    self.assertEqual((first.returncode, second.returncode), (0, 0))
            repeated = subprocess.run(invoke + ["again"], check=True, capture_output=True,
                                      text=True, timeout=10)
            self.assertEqual(repeated.stdout.strip(), "warm again")
            self.assertEqual((root / "calls").read_text().splitlines(), ["prepared"])

    def test_failed_preparation_never_publishes_partial_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp) / "cache"
            commands = warm_snapshot.Commands()
            with self.assertRaises(subprocess.CalledProcessError):
                warm_snapshot.prepare_snapshot(
                    snapshot, [sys.executable, "-c", WRITE + "; sys.exit(1)", "{snapshot}"], commands,
                )
            self.assertFalse(snapshot.exists())
            self.assertEqual(list(snapshot.parent.glob(".cache-prepare-*")), [])
            warm_snapshot.prepare_snapshot(snapshot, [sys.executable, "-c", WRITE, "{snapshot}"], commands)
            self.assertEqual((snapshot / "data" / "blob").read_text(), "warm")

    def test_rejects_snapshot_in_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for marker in (".git", ".larp-root"):
                (root / marker).touch()
                with self.assertRaisesRegex(ValueError, "outside source checkouts"):
                    warm_snapshot.prepare_snapshot(root / "cache", [], warm_snapshot.Commands())
                self.assertFalse((root / "cache").exists())
                (root / marker).unlink()

    def test_rejects_preexisting_directory_without_wrapper_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp) / "cache"
            snapshot.mkdir()
            (snapshot / "important").write_text("keep")
            with self.assertRaisesRegex(ValueError, "not a private seed"):
                warm_snapshot.prepare_snapshot(snapshot, [], warm_snapshot.Commands())
            self.assertEqual((snapshot / "important").read_text(), "keep")

    def test_cli_rejects_seed_symlinks_without_touching_the_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "existing"
            warm_snapshot.prepare_snapshot(
                target, [sys.executable, "-c", WRITE, "{snapshot}"], warm_snapshot.Commands(),
            )
            (root / "cache").symlink_to(target, target_is_directory=True)
            result = subprocess.run(invocation(root, WRITE, "sys.exit(99)"),
                                    capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 2)
            self.assertIn(b"snapshot must not be a symlink", result.stderr)
            self.assertTrue((root / "cache").is_symlink())
            self.assertEqual((target / "data" / "blob").read_text(), "warm")

    def test_cli_preserves_failed_preparation_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = subprocess.run(invocation(root, WRITE + "; sys.exit(7)", ""),
                                    capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 7)
            self.assertFalse((root / "cache").exists())
            self.assertEqual(list(root.glob(".cache-prepare-*")), [])

    def test_failed_or_signalled_benchmark_discards_trial_and_preserves_seed(self):
        exits = ("sys.exit(7)", "os.kill(os.getpid(), signal.SIGTERM)")
        for ending, status in zip(exits, (7, 143)):
            with self.subTest(ending=ending), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                launch = ("from pathlib import Path; import os, signal, sys; "
                          "(Path(sys.argv[1]) / 'blob').write_text('dirty'); " + ending)
                result = subprocess.run(invocation(root, WRITE, launch), capture_output=True, timeout=10)
                self.assertEqual(result.returncode, status)
                self.assertEqual(list(root.glob(".cache-trial-*")), [])
                self.assertEqual((root / "cache" / "data" / "blob").read_text(), "warm")

    def test_wrapper_sigterm_stops_active_child_before_removing_work_directory(self):
        wait = """from pathlib import Path
import signal, sys, time
data, root = map(Path, sys.argv[1:])
def stop(*_):
    (root / "stopped").write_text((data / "blob").read_text())
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
(data / "blob").write_text("in use")
(root / "ready").touch()
time.sleep(30)
"""
        for phase in ("prepare", "launch"):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                prepare, launch = (wait, "") if phase == "prepare" else (WRITE, wait)
                child = subprocess.Popen(invocation(root, prepare, launch), stderr=subprocess.PIPE)
                try:
                    deadline = time.monotonic() + 5
                    while not (root / "ready").exists() and child.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.02)
                    self.assertTrue((root / "ready").exists(), f"{phase} never became ready")
                finally:
                    child.terminate()
                    try:
                        _, stderr = child.communicate(timeout=5)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.communicate()
                        raise
                self.assertEqual(child.returncode, 143, stderr)
                self.assertEqual((root / "stopped").read_text(), "in use")
                self.assertEqual(list(root.glob(".cache-prepare-*")), [])
                self.assertEqual(list(root.glob(".cache-trial-*")), [])
                self.assertEqual((root / "cache").exists(), phase == "launch")
