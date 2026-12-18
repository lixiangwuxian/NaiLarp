# Preparing a pull request
Read this guide when opening or substantially updating a PR. Read `coding.md` and `testing.md` only for the code and tests you are changing.

## Purpose before paperwork
A PR should explain the problem, the benefit, the scope and the risk. A linked issue is useful, but not mandatory when the change is clear and independently justified. Do not invent an issue or reproduction merely to satisfy a form.

Before opening a PR, search for genuinely overlapping work in the backlog and open PRs. Build on an existing implementation where practical. Close exact duplicates with a pointer to the better PR; do not treat a merely related change as a duplicate. Existing `goal:*` labels may be used to group and browse PRs, but they are optional planning metadata, not an admission gate or a reason to reject useful work.

Keep one coherent purpose per PR. Necessary tests, documentation and small supporting changes belong with that purpose. Unrelated cleanup and speculative refactors belong elsewhere.

## Risk classification
Choose the lowest category that accurately describes what the changed code can affect. File location alone does not determine risk.

- **LOW:** documentation, localization, isolated UI/text, or a local change with no meaningful effect on shared state, resource lifetime, compatibility or performance.
- **MEDIUM:** ordinary application logic, shared helpers, configuration, input/audio behaviour, or changes that affect multiple callers.
- **HIGH:** unsafe/FFI, GPU resource lifetime, D3D12/Vulkan synchronization, shader translation/cache semantics, concurrency/atomics, security boundaries, or a claimed optimization on a hot path.

When uncertain between two categories, use the higher one and explain why.

## Author verification and evidence
The author is responsible for focused checks that establish the changed behaviour and support the PR's claims. Choose the smallest meaningful verification for the actual change; do not run broad suites merely because they exist.

- **LOW:** inspect the diff and run relevant lightweight checks. Add a test only when it meaningfully verifies behaviour.
- **MEDIUM:** exercise affected behaviour and important caller/error paths; add a regression test when there is a meaningful test seam.
- **HIGH:** identify the relevant invariants and failure modes, then provide focused tests or the strongest practical evidence for them. Hardware or driver validation belongs here only when the changed contract cannot be established by source inspection or automated checks.

For a bug fix, add a regression test when the defect can be meaningfully reproduced in a test. If no useful test can exercise it, explain the limitation and provide the strongest practical alternative. Do not add a ceremonial test that cannot fail for the original defect.

For a performance claim or optimization, provide a focused before/after measurement when it can be measured meaningfully. Use the same input and environment, describe the method and result, and avoid unsupported claims. A narrow function-level measurement does not imply a requirement to build or test the entire application locally. Do not benchmark unrelated paths merely because the changed code is near them.

For Rust changes, run the narrowest useful `cargo test` first: target the changed test with a filter, then run the affected crate's relevant tests when needed to cover interactions. Include dependent or caller crates only when the changed interface or behaviour reaches them. A workspace-wide `cargo test --workspace` on every iteration recompiles and reruns large amounts of unrelated code, slowing feedback without adding useful signal for a one-function change. Do not make it a routine local gate; CI owns broad workspace, integration and platform-matrix validation.

Do not run a full workspace build or test suite locally when focused checks adequately establish the change; repository-wide builds, integration coverage and platform/configuration matrices belong to CI. Report exactly what ran and what did not. Never claim hardware validation, benchmarks or CI results that were not observed.

## If evidence or access is missing
Missing evidence is not proof that the implementation is harmful.

- If the author can reasonably provide a missing focused test or measurement, keep the PR open and request that specific work.
- If validation requires hardware, credentials, an upstream decision or another external dependency, record the missing gate and park the PR open.
- If the code is useful but has a fixable defect, request changes with a concrete repair path. Do not close it merely because it is not ready today.

A PR must still not merge while a required safety or correctness check remains unresolved. Keeping useful work open is not permission to bypass the gate.

## PR description
Keep the summary short and lead with the benefit. Include:

- What problem is solved and what changed.
- Why the change is useful and its intended scope.
- Risk category and affected subsystems/platforms.
- Relevant focused tests, CI, measurements or hardware checks actually performed.
- Important checks not performed and why.
- Related issue or overlapping PR, if any.

Mention new environment variables, configuration switches, hot-path work, cache impact and compatibility effects only when applicable. Do not fill irrelevant sections with `N/A`.
