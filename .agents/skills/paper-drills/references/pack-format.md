# Problem Pack Format (contract between the skill and the PaperForge app)

A **pack** is one paper (or one prerequisite paper) turned into a sequence of problems.
Packs live in `<PACKS>/<pack-id>/`, where `PACKS` is resolved from the current workspace (see SKILL.md,
"Locations"): `<topic>/paperforge-packs/` when the workspace Makefile has a `DRILLS` table, else
`<paperforge>/packs/`. The app lists every pack in the folder given by `PAPERFORGE_PACKS`; nothing else
needs registering. (The tree below shows that folder as `packs/`.)

```
packs/
  <pack-id>/                      # kebab-case, e.g. "mtp-done-right"
    paper.pdf                     # copy of the source paper (pack.json paper.pdf = "paper.pdf")
    refs/                         # optional: prerequisite papers fetched while planning
    pack.json                     # metadata + problem order
    plan.md                       # the learning plan (rendered in the app's "Plan" tab)
    problems/
      <NN-slug>/                  # NN = 2-digit order, e.g. "03-kl-gradient-recovery"
        problem.md                # statement shown in the left pane
        starter.py                # what the editor opens with
        tests.py                  # pytest tests; imports from `solution`
        solution.py               # reference solution (hidden until the user reveals it)
        hints.md                  # optional; progressive hints separated by lines of `---`
        files/                    # optional fixtures the tests may read (small!)
        mutants/                  # plausible WRONG solutions; each must fail >=1 test.
          forgot_stopgrad.py      # Used only by the validator; the app ignores this folder.
```

Each mutant file starts with a one-line docstring naming the misconception it encodes.

## pack.json

```json
{
  "id": "mtp-done-right",
  "title": "Multi-Token Prediction Done Right (Soft-MTP)",
  "paper": {
    "title": "Multi-Token Prediction Done Right",
    "authors": ["Jayden Teoh"],
    "arxiv": "2610.38331",
    "pdf": "paper.pdf",
    "code": "https://github.com/JaydenTeoh/Soft-MTP"
  },
  "summary": "One paragraph: the central claim and what the problems build toward.",
  "depends_on": ["mtp-foundations"],
  "created": "2026-11-14",
  "problems": [
    {
      "id": "01-shared-head-ntp-mtp-loss",
      "title": "NTP + MTP loss with a shared LM head",
      "difficulty": "medium",
      "runtime": "torch",
      "concepts": ["shared output head", "offset targets", "loss weighting"],
      "paper_refs": ["§3.1", "Alg. 1"],
      "milestone": "Foundations"
    }
  ]
}
```

- `difficulty`: `"medium" | "hard" | "boss"` (no "easy"; boss = capstone that combines earlier pieces).
- `runtime`: `"python"` (numpy only), `"torch"`, or `"mpi"`.
- `depends_on`: other pack ids that should be done first (may be empty).
- `milestone`: groups problems in the sidebar.
- The order of `problems` is the intended solving order. Each `id` must match a folder name.

## problem.md

YAML frontmatter followed by Markdown. KaTeX math is supported (`$...$`, `$$...$$`).

```markdown
---
id: 03-kl-gradient-recovery
title: KL gradient recovery via straight-through routing
difficulty: hard
runtime: torch          # python | torch | mpi
mpi_procs: 4            # only for runtime: mpi
timeout_s: 60           # wall-clock limit for the test run (default 30)
entrypoint: soft_mtp_backward   # the function/class name the tests import
paper_refs: ["§5.1", "Eq. 4-7"]
---

## Context
Why this piece of the paper matters (2-5 sentences, cite the section).

## Task
Precise spec: function signature, shapes, dtypes, what to return.

## Examples
Small worked example(s) with concrete tensors/numbers.

## Constraints
e.g. "Must not materialize a T×V logit matrix for the teacher", "No torch.autograd.grad on the KL directly".

## What the tests check
A bullet list naming each test and what property it verifies (not the expected values).
```

## starter.py

Runnable Python with the signature(s) and `raise NotImplementedError` bodies. It may include
a `if __name__ == "__main__":` block for scratch experimentation. The **Run** button
executes this file as a script; **Submit** runs `tests.py` against it.

## tests.py

- Plain pytest. `from solution import <entrypoint>` — the app saves the editor buffer as
  `solution.py` in a temp dir next to `tests.py` (and `files/`).
- Tests must be deterministic (`torch.manual_seed`, fixed numpy RNG) and fast
  (whole file well under `timeout_s` on a laptop CPU).
- Test names are human-readable: `test_gradient_equals_kl_gradient_at_mtp_hidden_state`.
  The app shows per-test pass/fail with the assertion message, so put informative
  messages in asserts (`assert torch.allclose(a, b, atol=1e-5), f"max err {(a-b).abs().max():.2e}"`).
- Tests should check *properties from the paper* (identities, invariances, gradient equalities,
  shapes, no-leak conditions), not only golden values.
- For `runtime: mpi` the runner executes `mpirun -n <mpi_procs> python -m pytest tests.py`.
  Every rank runs every test; use `mpi4py.MPI.COMM_WORLD`. A test passes only if it passes on all
  ranks. Keep cross-rank asserts symmetric (all ranks assert) so no rank hangs.

## solution.py

Reference implementation that passes all tests. It is the answer key: correct, idiomatic, commented
where the paper's reasoning shows up in code.

## hints.md

```markdown
Look at which tensor the residual term depends on.
---
The NTP hidden state at position t+k is numerically equal to ... (stronger hint)
---
Write h0_aug = h0 + (hk.detach() - hk) on the aligned slice.
```

## Attempts (written by the app, not the skill)

The app persists the user's work at `packs/<pack-id>/attempts/<problem-id>/attempt.py` and the
last test result at `attempts/<problem-id>/last_result.json`. Every explicit Save (button / ⌘S) and every Submit also
keeps a timestamped copy in `attempts/<problem-id>/history/<YYYYmmdd-HHMMSS>_<label>.py` (e.g. `_submit-3of7`), so Claude Code can read them
when helping. The skill must never overwrite `attempts/`.
