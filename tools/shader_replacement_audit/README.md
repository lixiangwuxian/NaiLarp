# Shader replacement audit

Compare two extracted LARP shader-replacement directories and optionally their play logs. The tool is read-only and uses only the Python standard library. It requires Python 3.9 or newer on Windows or Linux; no third-party packages are needed.

Example PowerShell invocation:

    py -3 tools/shader_replacement_audit/shader_replacement_audit.py OLD\bin\shader-replace NEW\bin\shader-replace --old-log OLD\bin\play.log --new-log NEW\bin\play.log

Example Linux invocation:

    python3 tools/shader_replacement_audit/shader_replacement_audit.py "$OLD/bin/shader-replace" "$NEW/bin/shader-replace" --old-log "$OLD/bin/play.log" --new-log "$NEW/bin/play.log"

The default report shows counts for added, removed, changed and unchanged files, and lists only content-changed files with SHA-256 hashes and byte sizes. It pairs `.interface` sidecars with matching `.dxil` files using case-insensitive relative-path keys (preserving original paths in the report), and compares the latest shader-replacement and static-sampler log summaries. Add `--json` for the full machine-readable report. Add `--verbose` to list all added/removed files and per-file sidecar details.

A missing sidecar is reported as an observation, not an error: not every replacement requires one. Pairing uses case-insensitive relative-path keys, but a pair is accepted only when exactly one `.dxil` and one `.interface` file share that key. Case-fold collisions (for example, `a.DXIL` and `A.dxil`) remain unpaired and are listed as missing/orphan sidecars; original paths are preserved in the report. With #3447 some `.interface` files will be generated at build time from HLSL, so "interface added" between two releases is expected for those shaders. This audits prebuilt release packages; it does not run shader translation or replace the translator A/B tooling.

Run tests with:

    python3 -m unittest discover -s tools/shader_replacement_audit -t tools -p 'test_*.py' -v
