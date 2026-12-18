# Frame timing validation

- Use `frame_report.py` to analyze a captured LARP log. Use `route_bench.py`
  for repeated baseline and candidate runs when a POSIX launcher can restore
  a snapshot and emit a timestamped scene marker. See [the README](README.md)
  for the configuration and launcher contract.
- Keep private launchers, inputs, snapshots, binaries, runtime state, logs,
  captures, and reports outside checkouts marked with `.larp-root`. Use
  generated log fixtures for tests.
- Restore the same save, settings, and cache seed before each run. Match the
  camera path and settle time, confirm the intended scene was rendered, and
  take visual captures outside timed windows. Record binary revisions, runtime
  and driver settings, window coverage, and the reason for any excluded run.
- Report logged p99 summaries as medians of window p99s. A pooled percentile or
  1% low requires individual frame intervals.
- Run `python -m unittest discover -s tools/frame-report` from the repository
  root after changing the parser or runner. These tests use synthetic logs
  and require only Python. Report hardware runs separately.
