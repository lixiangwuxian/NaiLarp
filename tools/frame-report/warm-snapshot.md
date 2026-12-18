# Reuse a warmed benchmark snapshot

`warm_snapshot.py` wraps a launcher on Linux, including Proton. It needs
Python and GNU `cp`. The first invocation runs a preparation command and
saves a private seed locally. Later invocations restore a fresh trial copy
from that seed, including across separate benchmark commands.

Keep the configuration, runtime inputs, cache, logs, and trial output
outside the source checkout. For example, save `warm.json` in a local
benchmark directory:

```json
{
  "snapshot": "local-cache/route-1",
  "prepare": ["/outside/bench/warm-route", "{snapshot}"],
  "launch": ["/outside/bench/launch-trial", "{snapshot}"]
}
```

```sh
python tools/frame-report/warm_snapshot.py /outside/bench/warm.json baseline.exe
```

The paths in the command arrays run as given. The `snapshot` path is
relative to the configuration file. The wrapper passes trailing arguments
such as the binary, scene, or log path to the launcher unchanged. In a
paired benchmark, use the wrapper as the configured launcher command and
pass its normal trial arguments after the path to `warm.json`.

The preparation command receives an existing temporary directory on the same
filesystem. Populate it with the save, settings, and pipeline data after
warming the full measured route. Exit successfully once all writes have
finished. Use ordinary files and directories so the wrapper can remove
partial state without filesystem-specific privileges. The wrapper publishes a
complete owner-only seed and serializes concurrent initial launches. It
rejects symlink seed paths, existing directories without its private seed
marker, and paths inside Git or LARP checkouts. Choose a new path when
migrating an older seed.
Preparation output goes to stderr so it stays out of the trial's stdout.

The launch command receives a writable trial copy. The copy uses reflinks
where available. Keep both the preparation and launch commands in the
foreground and keep their subprocesses in the same process group. The wrapper
stops that group and removes trial and preparation directories after success,
failure, SIGTERM, or Ctrl-C. An uncatchable kill cannot run cleanup. Save any
logs you need to keep outside the trial directory.

Use a new seed path when the route inputs, settings, or driver change. The
launcher can overlay a matching warm manifest for each executable on its trial
copy. Check startup logs and shader-cache misses when validating a warmed
run. Allow time for the initial preparation in the runner's `startup_timeout`.
Set the scene's `shutdown_timeout` high enough to remove a full trial copy.
For large caches, start with 60 seconds and check that no trial directories
remain after the run.
