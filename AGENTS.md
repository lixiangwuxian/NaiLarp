# AGENTS.md — Contributor & AI Agent Rules for `larpcitybackup/larp`

Keep work focused, verified, and lightweight. All AI agents (Claude Code, Codex, Cursor, Copilot, custom harnesses) and contributors must follow these rules before creating issues, opening PRs, or posting reviews.

## Read Before You Act
- Before writing or changing code, read `docs/agents/coding.md` and follow it.
- Before opening or substantially updating a PR, read `docs/agents/pull-requests.md` and follow it.
- Before writing, changing or running a test, read `docs/agents/testing.md` and follow it.
- Before writing error handling, a panic path (`unwrap`, `expect`), arithmetic or an `as` cast that sizes or addresses memory, a log line or a message a player may see, read `docs/agents/errors.md` and follow it.
- Before writing or changing `unsafe`, an `extern "C"` / `extern "system"` function or hook, a `repr(C)` type, or code that drops or frees a resource a GPU submission may still use, read `docs/agents/unsafe.md` and follow it.
- Before touching a per-draw, per-dispatch, per-descriptor or per-copy path, or changing a hasher or a build profile setting, read `docs/agents/hot-paths.md` and follow it.
- Before adding or changing a thread, lock, atomic, or a wait on the GPU or a fence, read `docs/agents/concurrency.md` and follow it.
- Before changing shader translation (`crates/larp-shader/`, `shaders/`), a shader replacement, the shader cache or its keys (`shader_cache.rs`, `larp_shader::SWITCHES`), or code that reproduces console behaviour (an HLE function, a format decoder), or before making a shader or pipeline timing claim, read `docs/agents/shaders.md` and follow it.
- Before a commit, merge, rebase, cherry-pick, force-push, or removing a branch or worktree, discarding uncommitted changes, or when bringing a PR up to date, read `docs/agents/git.md` and follow it.
- Before stating that something works, writing a PR description or report, writing a claim about the code, or acting on a review finding, read `docs/agents/verifying.md` and follow it.
- Before reviewing a PR (as a reviewer, or when asked to check one) or approving a fork CI run, read `docs/agents/reviewing.md` and follow it.
- Before working on NVIDIA Reflex 2 Frame Warp, read `docs/agents/reflex2-framewarp.md` and follow it.

## 1. Hard Invariants (Never Violate)
- **PSO blob scoping (`crates/larp-gpu/src/pipeline/blobs.rs`):** Never weaken native Windows per-adapter / per-driver / per-PIX scoping. `legacy_windows_blobs_are_ignored_and_incomplete_identity_reuses_only_memory` must pass.
- **Platform gating (`CONTRIBUTING.md` Rule 2):** never break Windows NVIDIA `main`. A change that is correct and no slower everywhere ships everywhere. A workaround is gated on the property that causes the problem (a driver behaviour, a device feature or limit, a vkd3d-proton behaviour), read where larp can read it; `on_wine()` and `is_amd()` only when Wine or the vendor itself is the cause (`docs/agents/coding.md`). AMD-only work may also target `amd-test`; Linux work targets `main`.
- **No binaries or copyrighted assets:** Never commit `.exe`, `.dll`, `.pdb`, `.zip`, game dumps, proprietary SDKs, or trademarked game titles.
- **Pure LF on `linux/*`:** Every `linux/*.sh` and `linux/*.env` file must be pure LF (`0` CR bytes) and pass `bash -n`.
- **Valid `locales/*.json`:** Every locale file must parse as valid UTF-8 JSON (checked in Hygiene CI).
- **Shader cache impact:** Classify changes as `Cache: NONE` when they do not touch `crates/larp-shader/`, `shaders/`, `crates/larp-gpu/src/shader_cache.rs`, or blob keys; classify changes that touch those areas as `Cache: PARTIAL` / `Cache: FULL`. Do not require assignment to a release milestone: milestones are optional planning metadata and must only be used when maintainers explicitly establish a current release scope. Do not recreate obsolete release milestones merely to satisfy automation or historical guidance. Any new `crates/larp-shader/src/` module outside `emit/by_hash/*.rs` and `emit/sites/table.rs` must be registered in `larp_shader::sources()` (`crates/larp-shader/src/lib.rs`) so stale translations are never silently reused.

## 2. Issues & Bug Reports
- Before creating or updating an issue or bug report, read `docs/agents/issues.md`.

## 3. Opening Pull Requests
- Keep each PR focused on one useful change; check for genuine duplicates and relevant existing work first.
- Check the PR catalog (`#120` and `#121`) for overlapping work in the relevant area before opening a PR.
- A linked issue is useful context, not a universal admission requirement. Do not reject a clear, reproducible fix only because no issue exists.
- State the purpose, user/project benefit, risk, relevant evidence and anything not verified.
- Apply verification requirements according to the change's risk and claims; do not require unrelated checks or boilerplate.

## 4. Reviewing Pull Requests (Humans & Review Agents)
- The review's primary purpose is to prevent harmful, unsafe, incompatible or demonstrably incorrect changes from entering `main`; it is not a search for reasons to reject imperfect work.
- A useful, in-scope PR with fixable defects gets `REQUEST-CHANGES`, a concrete repair plan and remains open. Do not close it merely because it needs work.
- Missing optional evidence or an external dependency is not grounds for `DECLINE`. Use `COMMENT` or the `parked` label as appropriate; keep the PR available for completion.
- Reserve `DECLINE` for demonstrably harmful or malicious changes, or hard-invariant violations that cannot reasonably be repaired in the proposed PR. Close exact duplicates as duplicates and harmless out-of-scope submissions as `not planned`, not as harmful work.
- Optional improvements and harmless style preferences are non-blocking. Re-review the delta after fixes.
- Review related PRs together, choose a safe merge order, and merge them one at a time; do not combine unrelated PRs into one change.
- Read existing reviews first, verify the exact head SHA, inspect affected callers and invariants, and report concrete findings with file and line references.
- Apply the fork-CI safety rules in `docs/agents/reviewing.md`.

## 5. Release Candidates & Revert-First Policy
- **Soak before tagging stable:** Test release candidates on Windows NVIDIA, Windows AMD, and Linux/Proton (pre-release channels) before cutting a stable tag.
- **Revert first on regressions:** When a merged PR causes a confirmed visual, crash, or performance regression, **revert it first** cleanly instead of stacking speculative band-aid fixes on top of a broken commit.

## 6. Instruction Files Stay Lean
- `AGENTS.md` (and `CLAUDE.md`, which imports it) holds only invariants and one-line rules; agents load it whole on every task. Detail goes in one doc per activity under `docs/agents/` (`coding.md`, `pull-requests.md`, `errors.md`, `unsafe.md`, `hot-paths.md`, `concurrency.md`, `shaders.md`, `git.md`, `verifying.md`, `testing.md`, `reviewing.md`; later e.g. `debugging.md`), read only for that activity. A new rule adds one line here, or falls under its doc's trigger line, and its explanation goes in the activity's doc, not a new file. A new doc adds its trigger line to "Read Before You Act".
