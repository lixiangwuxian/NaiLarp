# Issues and bug reports

Read this guide before creating or updating a GitHub issue or bug report.

## Issue and bug-report workflow
- **Start at the grouped backlog (issue 2714):** Check issue 2714 (*Backlog: open issues grouped into fixes*) before claiming work or filing a new issue. When closing or merging duplicates, name it in code format (`` `#2714` ``), never as a link (see `docs/backlog-maintenance.md`).
- **Updating the backlogs:** Don't edit the `#2714` or `#2704` descriptions. Claims, list fixes and *Backlog update* comments, and who may post each, are in `docs/backlog-maintenance.md`.
- **Mandatory search before filing:** Before running `gh issue create` (or opening a new issue), **always search** open and recently closed issues (`gh issue list -R larpcitybackup/larp --state all --search "<keywords>"`).
- **Append to existing issues instead of opening a new one:** If an open issue matches on repro steps or diagnostic signature (a crash code or GPU symptom alone is a search clue, not a match: `0x887A0006` is both a world-entry crash and a mid-session hang), **post your hardware, build commit, and logs as a comment (`gh issue comment`) on that existing issue** — do NOT open a duplicate.
- **Required fields for bug reports:** Exact **LARP version/commit**, **cache state (`fresh cache` vs `existing cache` from which prior version)**, GPU + driver, OS/Proton, profile (`series-s` / `series-x`), env vars/mods, and `bin\larp.exe zip-logs` (plus `LARP_D3D12_DRED=1` for `0x887A0005` / `0x887A0006` GPU hangs).
- **Diagnostics are the user's to publish:** an agent posts a log, `zip-logs` archive or settings file only with the user's explicit approval to post that specific file to that specific issue or PR; inspecting or redacting it first is necessary but is not that approval (the archive carries settings, and its redaction covers only a few Windows profile-path patterns). Ask for the relevant env vars, not the whole environment.
- **Stay strictly on-topic:** No speculative threads, off-topic chat, or logless one-liners.
