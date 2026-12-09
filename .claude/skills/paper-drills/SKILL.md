---
name: paper-drills
description: Turn a research paper, book chapter, blog post, or ML topic into a PaperForge problem pack: hard, LeetCode-style implementation problems (statement, starter code, pytest tests, reference solution, hints, mutants) in the current workspace's pack folder that its PaperForge app reads and displays, solved with PyTorch/NumPy/MPI. Use this whenever Astarag hands over a paper or resource (PDF path, arXiv id/link, alphaXiv link, URL, chapter) to learn from, even with no other instruction, especially when working in the paperforge folder; and whenever he asks for problems, exercises, drills, "tensortonic/Deep-ML style" or "leetcode for this paper", a prerequisite learning plan, more/harder problems, fixes to a pack, or help with his attempt on a PaperForge problem. Do not use it when he explicitly asks for a summary, explainer or visualization of a paper (that is asd-paper-visualizer or sequential-explanation).
---

# Paper Drills

You turn a paper into a **problem pack**: a sequence of implementation problems that the user
solves in the PaperForge app (left pane: statement; right pane: editor + PyTorch/MPI runner).
The goal is not coverage. The goal is that someone who solves every problem in the pack could
re-derive and re-implement the paper's central method from memory, and knows *why* each
design choice is there.

### Locations: always the current workspace, never a fixed path

Resolve these from the workspace you were invoked in (`WS` = `git rev-parse --show-toplevel`, else the
working directory) before touching any file. Never write into a PaperForge copy outside `WS`.

- **`PF`, the PaperForge app:** the folder in `WS` that holds `runner/server.py` and `start.sh`
  (`find "$WS" -maxdepth 3 -path '*/runner/server.py' -not -path '*/node_modules/*'`, then take its parent's parent).
  Usually `WS/paperforge/`, or `WS` itself when the workspace *is* PaperForge.
  If `WS` has none, stop and ask: copy PaperForge into this workspace, or say which folder to use.
- **`PACKS`, where packs go:**
  - If `WS/Makefile` has a `DRILLS` table (rows `name:packs-dir:pack+pack`), packs live next to the
    lesson they drill: `WS/<topic>/paperforge-packs/<pack-id>/`. Add a row for a new pack, or `+pack` to an existing row.
  - Otherwise use `PF/packs/<pack-id>/`.
- **Python:** `PF/.venv/bin/python` (torch, numpy, pytest; mpi4py only for `mpi` problems). If it is missing, run
  `uv sync` in `PF` (when `PF/pyproject.toml` exists). MPI: `mpirun`.
- **Validator:** `PF/scripts/validate_pack.py` if it exists, else this skill's `scripts/validate_pack.py`.
- **Run the app:** the Makefile target (`make <name>-drills`) when there is one, else `PAPERFORGE_PACKS=<PACKS> PF/start.sh`.

- File format (the contract with the app): read `references/pack-format.md` before writing any file.
- How to design problems that are actually hard and diagnostic: read `references/problem-design.md`
  before drafting problems.

## Default behaviour when handed a resource

If the user just gives a paper/resource with no other instruction, run this whole workflow: make the pack
folder, copy the source in, write `plan.md` + `pack.json`, and stop at the plan checkpoint. The app picks the pack up
automatically: it scans `PACKS/*/pack.json` on every page load. Problems listed in `pack.json` that
don't have a `problem.md` yet show up dimmed as "not generated yet". So a plan-only pack is a valid,
visible state, and problems can be generated and validated one at a time.

For a non-PDF resource (URL, blog post, book chapter), save a copy into the pack: `source.md` or `source.pdf`.
Set `paper.pdf` in pack.json to that file's name, or to "" if there's nothing to save.

## Workflow

### 1. Read the whole paper

Read all of it, including the appendix: derivations, algorithm boxes and implementation details
usually live there, and that is where good problems come from. For a long PDF read in page chunks.
If the paper links code, skim it for the real implementation details: shapes, masking,
loss weighting, the off-by-one in position alignment, and so on.

While reading, build a **paper map** for yourself:
- **Central claim**: one sentence.
- **Mechanism**: the equations/algorithm that produce the claim, numbered as in the paper.
- **Load-bearing details**: the things a naive reimplementation gets wrong
  (stop-gradients, alignment offsets, normalisation, which parameters get which gradient).
- **Checkable facts**: identities, invariances, or equalities that you can verify numerically
  on small tensors. These become tests.
- **Empirical claims you can reproduce in miniature**: a CPU-scale toy that shows the same
  qualitative effect in under ~30 s.
- **Systems aspects**: memory (what it avoids materialising), parallelism, kernels.
  If the method involves distribution (data/tensor/pipeline/expert parallel, collectives),
  that is an MPI problem.
- **Prerequisites**: concepts or earlier papers the method builds on that the user
  must already be able to implement.

### 2. Plan first, then stop for review

Create `PACKS/<pack-id>/` and copy the source PDF into it as `paper.pdf`. Copy, don't move:
the user's original stays where it is. Any prerequisite papers you fetch go in
`PACKS/<pack-id>/refs/`. Each pack folder is self-contained: paper, plan, problems, attempts.

Write `plan.md` and `pack.json` (with the problem list, no problem folders yet) and show the user
the plan. Wait for their go-ahead before generating problems. The plan is cheap to change. 10
generated problems are not.

`plan.md` contains:
1. **The paper in 5 lines**: the claim and the mechanism.
2. **Prerequisite map**: what this paper builds on. For each prerequisite, say whether to
   (a) assume it, (b) cover it with 1-2 warm-up problems inside this pack, or (c) give it
   its own prerequisite pack (only when it is a whole method in its own right, e.g. a paper that
   builds on DeepSeek-V3 MTP *modules* might need an `mtp-foundations` pack). Recommend, and let
   the user decide. A prerequisite pack follows this same workflow and gets listed in `depends_on`.
3. **Milestones and problems**: for each problem, give its title, difficulty, runtime, the paper section,
   and one line on *what understanding it proves*. Order them so each one uses the previous one.
4. **The capstone ("boss") problem**: the end-to-end method at toy scale.

Size: typically 6-10 problems per pack. Fewer, harder problems beat many shallow ones.

### 3. Generate the problems

For each problem, write `problem.md`, `starter.py`, `tests.py`, `solution.py`, `hints.md`, and
`mutants/` (plausible wrong solutions; see below), in the format from `references/pack-format.md`.

Write the solution first, then the tests, then the mutants, then the starter, then the statement.
Writing the statement last means it describes what the tests actually check.

### 4. Verify. Do not skip this.

Run `PF/.venv/bin/python <validator> PACKS/<pack-id>`, with the validator resolved under "Locations"
(or the workspace's `make <name>-drills-validate` target, which does the same).
It checks the structure and then, for every problem:
- the reference solution passes all tests,
- the starter fails,
- **every mutant fails at least one test.** This is the guard against facile tests. A mutant
  is a realistic misconception, e.g. forgetting the stop-gradient, aligning `t+k` as `t+k+1`,
  averaging over the wrong axis, or computing the right forward with the wrong gradient routing. If a
  mutant passes, the tests don't actually test understanding: strengthen them.
- the tests run within `timeout_s`.

Fix everything until it's clean. Report the validator output to the user honestly.

### 5. Hand off

Tell the user: the pack id, the milestone list, which problem to start with, and how to open it
(`make <name>-drills`, or `PAPERFORGE_PACKS=<PACKS> PF/start.sh`; then pick the pack in the sidebar). Keep it short.

## Helping with an attempt

When the user asks about their attempt, read `PACKS/<pack>/attempts/<pid>/attempt.py` and
`last_result.json` (written by the app), plus the problem files. Diagnose it against the paper's
reasoning, not just the failing assert. Point at the misconception and give the smallest hint
that unblocks it. Don't paste the solution unless they ask. The user can also paste the
app's "Copy as Markdown" output, which contains the statement, their code and the results.

## Extending or fixing a pack

Add problems by appending to `pack.json` with the next `NN`. Never renumber existing folders,
and never touch `attempts/`. Re-run the validator after any change.
