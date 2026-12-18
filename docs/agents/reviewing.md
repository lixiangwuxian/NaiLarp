# Reviewing: details for AGENTS.md
This guide applies to every PR review, by a person or an agent. The goal is to keep harmful changes out of `main` while helping useful changes become safe and mergeable. Do not treat review as a contest to find the largest number of objections.

## 1. Decide whether the change is harmful
Start with the actual change and its likely effect, not paperwork. Project scope is the LARP compatibility layer and the runtime, tooling and CI that support it; use the repository's stated purpose and current behaviour, not a missing label, as the scope test.

- Is it demonstrably harmful, unsafe, incompatible with a hard invariant, or based on a false premise that makes the change fundamentally wrong?
- Does it introduce a security, data-loss, crash, corruption, compatibility or material performance regression on a supported configuration?
- Is it an exact duplicate of a better active PR, or explicitly outside the project's scope?
- If none applies, assess whether the change is useful and can be completed. Missing issue links, incomplete evidence, imperfect tests, or fixable implementation defects do not by themselves make a useful PR harmful.

A PR can be useful without being ready. Keep that distinction explicit.

## 2. Findings and severity
Every finding must identify the changed code, the triggering input/state, the actual or credible consequence, and a concrete repair where possible.

- **blocker:** a reachable path causes data loss/corruption, a crash, a security problem, a broken hard invariant, or another serious regression. Must be fixed before merge.
- **should:** a reachable, material correctness, compatibility, reliability or performance defect, or a required risk-specific check that the author can reasonably complete. Fix before merge.
- **nit:** harmless style, wording or optional improvement. Non-blocking.
- **follow-up:** useful but non-essential improvement, latent issue, or work outside this PR. Never hold the PR.

Cosmetic documentation nits (typos, grammar, formatting, style or minor wording improvements) must not block approval when the implementation is otherwise safe and ready. Leave them as optional suggestions or follow-ups. A factual documentation error that materially misleads users about security, API behaviour, data loss or important system constraints is not cosmetic and must be assessed by its actual impact. For a documentation-only PR, assess the documentation's correctness and completeness as part of the change, but do not block it for unrelated cosmetic nits.

A rule citation without a concrete reason is not enough. Do not speculate about code you did not inspect. Findings must concern this PR's changes; pre-existing problems belong in a separate, clearly labelled note.

## 3. Choose the right outcome
- **`APPROVE`:** the change is useful, safe, and ready under the checks appropriate to its risk. Nits and follow-ups may remain.
- **`REQUEST-CHANGES`:** the change is useful or potentially useful, but contains fixable defects or author-actionable missing evidence. Give a short, ordered repair list. Keep the PR open.
- **`COMMENT`:** no code change is currently required from the author, but a non-blocking concern or an external validation/maintainer decision remains. State exactly what remains unverified. Do not use this to disguise a blocking defect.
- **`PARK` (label `parked`):** use only when progress is temporarily blocked by an external dependency, unavailable hardware, an upstream decision, or a superseding stack. Keep the PR open; record the reason, owner if known, and the condition for resuming. Do not close a useful PR just to park it.
- **`DECLINE`:** reserve for a demonstrably harmful or malicious change, or a hard-invariant violation that cannot reasonably be repaired in the proposed PR. Explain the concrete harm and close it. Do not use for missing polish, incomplete but repairable work, absent optional tests, or lack of an issue link.
- **Out of scope:** a harmless submission outside project scope may be closed as `not planned`, with a brief explanation. Do not describe it as harmful.
- **Duplicate:** close as a duplicate with a link to the better active PR; do not label it harmful or use `DECLINE` as a substitute for duplicate handling.

GitHub's review API does not provide a `PARK` event. Use a normal `COMMENT` review plus the `parked` label and keep the PR open.

## 4. Review for engineering value and risk
Review the behaviour and engineering consequences of the change, not a mechanical list of files or stylistic preferences. Use the risk categories and author evidence described in `docs/agents/pull-requests.md`.

Think independently about whether the implementation is the most effective reasonable solution for its purpose:

- Consider algorithmic and data-structure complexity, including time and memory growth as inputs and workloads scale. Identify avoidable repeated work, unnecessary traversal, allocation, copying and contention.
- Look for opportunities to reduce latency, CPU/GPU work, memory traffic, synchronization and resource pressure without changing required behaviour.
- Do not impose artificial restrictions on implementation techniques. SIMD, intrinsics, specialized data structures, batching, caching, GPU acceleration and other low-level techniques are valid options when they produce a justified benefit and preserve correctness and maintainability.
- Evaluate concurrency, resource ownership, lifetime, error handling, compatibility, security boundaries and failure behaviour wherever the changed behaviour can affect them.
- Consider interactions with callers, surrounding architecture, supported platforms and realistic workload sizes. Prefer focused solutions over unnecessary abstraction, dependencies or broad refactors.
- Distinguish measurable defects from theoretical preferences. Do not demand an optimization, abstraction, test or rewrite without explaining the concrete problem it solves.

These are prompts for engineering judgement, not a requirement to comment on every category in every PR. Follow relevant project invariants and specialized guides when the change touches their subject. A low-level implementation is not inherently better: its benefit, correctness and maintenance cost must be proportionate.

## 5. Review mechanics and validation
- Read existing reviews and comments before starting; do not repeat resolved findings.
- Verify the exact current PR head SHA and cite real `file:line` locations.
- Read the changed code, relevant callers, surrounding logic and tests.
- Review only the PR's own new changes on subsequent rounds, plus earlier code touched by those changes. State which commits were reviewed.
- Separate required fixes from optional suggestions. Group related findings into one concise review and order them by severity.
- When requesting changes, say what to change and how to verify the fix.
- Do not reopen already settled arguments without new evidence.
- Pre-existing defects alone do not block this PR.

Independently assess whether the author's evidence is credible and sufficient for the actual risk. Run additional targeted checks only to answer a concrete unresolved question; do not repeat tests or measurements without a reason. Inspect relevant CI results and report only checks actually observed. A required check that is unavailable remains an explicit gate, not a silently waived one. Author and CI responsibilities are defined in `pull-requests.md`.

## Parallel agent sessions and community reviews
Use the universal agents and sessions already available. Do not create extra agents, mandatory specialist roles, or a fixed review team just to satisfy a review count.

- The same universal agent may perform independent review passes in separate parallel sessions. A pass is independent when it has an isolated context, inspects the current diff itself, reviews the same exact head SHA, and does not read another session's findings before reaching its own conclusion. Different models, GitHub accounts, or human operators are not required.
- The PR author's own sessions may perform self-review and catch defects, but do not count as independent approval. A second session using the same GitHub identity cannot bypass GitHub's restriction on approving one's own PR. Never use alternate accounts to simulate independent GitHub approvals.
- Keep the distinction between a technical review pass and a GitHub review event. Multiple sessions using one account can provide independent technical analysis, but GitHub still records that account as one reviewer. Summarize useful session findings together rather than posting duplicate reviews or comments.

### Reviews from people outside the project
Public-repository reviews from non-members are useful and must not be ignored. Treat a reviewer as external when they are neither an organization member nor a designated project maintainer. A repository collaborator who is not an organization member remains external for this policy.

- Read and assess every substantive external review, regardless of the reviewer's membership or repository permissions. Address concrete findings on their merits; do not dismiss them merely because the author is not a member.
- Four or more substantive reviews from **distinct external GitHub accounts** on the same current head SHA form one **community review quorum**. This satisfies the project's external review-count threshold and gives **any project member permission to submit the PR to the Merge Queue**; no extra internal review is needed solely to meet that policy threshold.
- The quorum does not satisfy GitHub's required-review rules. The current branch ruleset requires Code Owner approval, so a PR without that approval remains ineligible for actual queue admission until the required approval is recorded. The quorum is **not an approval, an automatic merge, or permission to bypass required reviews, unresolved blockers, CI, branch protection, or other merge-queue requirements**.
- Count at most one review per GitHub account. This distinguishes accounts, not verified real-world people, so obvious coordinated or sockpuppet activity must not be treated as independent evidence. Exclude the PR author, bots, duplicate or copied reviews, reactions, and comments that contain no actual review of the changes. A qualifying review must show that the reviewer examined the proposed changes and provide a reasoned verdict or concrete findings.
- Reviews on an older head do not count toward the current-head quorum until the reviewer confirms that their conclusions still apply after the update.
- Do not use a vote or majority to dismiss a verified blocker. Resolve substantive findings individually. Repeated unsupported claims do not become valid through repetition.

GitHub's platform rules remain separate: in a public repository, users can normally submit reviews unless code review limits are enabled; branch protection can require approvals from reviewers with write permission. External reviews may count toward this project's Merge Queue admission permission without satisfying GitHub's required-approval rule. Do not claim that they satisfy a protected-branch requirement unless GitHub shows that they do.

## Approving fork CI runs
A fork PR's `pull_request` CI run gets a read-only `GITHUB_TOKEN` and no repository secrets. The realistic harm of approving one is wasted runner time, unless a privileged job consumes what it produces.

### Before approving
- Only approve runs for a PR's current head: runs queued for commits a later push replaced test code nobody will merge.
- Inspect changes to anything that changes what CI executes: `.github/workflows/`, `**/build.rs`, `**/Cargo.toml`, `Cargo.lock` (new crates and their build scripts), `.cargo/config.toml`, `rust-toolchain.toml`.
- Scan the PR's added Rust lines for things a larp change has no reason to do in CI: network access, spawning processes, reading tokens or the environment wholesale, encoded blobs.

### Invariant for privileged workflows
Jobs triggered by `workflow_run` or `pull_request_target` run with the base repository's permissions. They must never check out PR code or read artifacts from a PR's run; reading the PR's metadata through the API (files, labels, line counts) is safe.

## Re-reviewing resolved change requests
A new `COMMENT` review does **not** clear an earlier `CHANGES_REQUESTED` review from the same reviewer. This procedure supplements [AGENTS.md §4](../../AGENTS.md#4-reviewing-pull-requests-humans--review-agents); it does not waive required runtime evidence or grant anyone repository permissions.

### Who can do what
- **Any reviewer:** re-review the exact head, account for their previous findings, and post the remaining gate. Outside contributors should supply the review ID, fixed head and resolution summary when requesting maintainer action; they need not have triage access to do useful review work.
- **A reviewer with dismissal permission, or an authorized maintainer:** dismiss a resolved review, subject to the repository's review-dismissal restrictions. Do not assume that posting a review grants permission to dismiss it.
- **Someone with triage access or higher:** synchronize labels. Other contributors should request the label transition rather than attempt it or claim it occurred.

### Distinguish the remaining gate
Use `REQUEST-CHANGES` (`CHANGES_REQUESTED` on GitHub) for unresolved author-actionable findings, including evidence the author must supply. Use `COMMENT`, not `APPROVE`, for maintainer-policy or external hardware/soak holds with no outstanding author action. Name that remaining gate explicitly.

### Retire only a verified, resolved review
1. Read all reviews and comments and re-review the **exact current head SHA**. Map every blocking finding from your earlier review to a verified fix or an outstanding item. If any remains unresolved, keep that change request active and state what remains.
2. If all your blocking findings are fixed, identify your earlier review by reviewer, review ID and reviewed commit. Immediately before dismissal, re-fetch the head and reviews; if the head changed, re-review it first. A newer `COMMENT` alone is never evidence that the earlier findings are resolved.
3. With the necessary permission, dismiss **only your own resolved** `CHANGES_REQUESTED` review, recording the fixed head and resolved findings in the reason. Otherwise, ask a maintainer to dismiss that exact review with that reason; do not silently treat it as cleared. A maintainer acting on that request must verify the resolution first, not dismiss unrelated reviewers' decisions to make the aggregate state green.
4. Submit a fresh `COMMENT` review on the verified head naming the remaining external gate, not `APPROVE` while required evidence is missing. Re-fetch the reviews to verify the dismissal and the new review. If dismissal is still awaiting a maintainer, say so; the new comment does not supersede it. Another active change request still blocks the PR.

### Synchronize labels without clearing other gates
After verifying an updated head **and** an author re-request for review, a triager may move `pr:author-action` to `pr:review` only if no other author action remains. Keep outstanding hardware/evidence or maintainer holds visible (`needs-evidence`, `pr:maintainer` as applicable). If you cannot change labels, request the transition from a maintainer. A label change is not an approval and must not hide another reviewer's unresolved gate.
