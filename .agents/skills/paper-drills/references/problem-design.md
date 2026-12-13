# Designing problems that build real understanding

The user explicitly does not want "basic and facetious" questions. A problem earns its place
only if solving it forces the solver to understand something in the paper that they could
not get from reading the abstract. Use this file to design and to self-critique.

## The test for every problem

Before keeping a problem, answer these three questions in one line each (put them in `plan.md`):
1. **What misconception does it kill?** Name it. If you can't name it, the problem is filler.
2. **Could someone pass it without understanding the paper?** E.g. by reading the starter,
   by calling one library function, or by pattern-matching the docstring. If yes, redesign it.
3. **Does it feed a later problem?** Problems should compose toward the capstone.

## Problem archetypes (mix them; don't use only "implement function X")

| Archetype | What the solver does | Example (Soft-MTP) |
|---|---|---|
| **Equation → code** | Implement a loss/operator from the math, with real shapes, masks and offsets | NTP + K-head MTP loss with shared head, correct `t+k+1` targets and per-head normalisation |
| **Prove it numerically** | Implement both sides of an identity and show they match under autograd | Show `∇_{h^(k)} CE = W^T(p^(k) - x)` and that it splits as `g_KL + g_res`, matching autograd to 1e-6 |
| **Gradient surgery** | Change *which* parameters receive *which* gradient without changing the forward | The straight-through `h0[:, k:] += hk.detach() - hk` trick; tests check forward unchanged, NTP grads unchanged, MTP-hidden grads equal the KL gradient |
| **Derive, then code** | Hand-derive a gradient/closed form, implement it with no autograd, test against autograd | Manual backward of softmax-CE through a shared linear head |
| **Systems constraint** | Same math, under a memory/compute constraint the paper cares about | Recover the KL gradient without materialising the teacher's T×V logits (chunked/fused CE) |
| **Distributed (MPI)** | Implement the method under a parallelism scheme with collectives | Vocab-parallel CE across ranks (allreduce max/sum-exp), and show that the gradient-recovery trick still holds when the LM head is sharded |
| **Measure the claim** | A small, seeded experiment that reproduces a qualitative result | Estimate the SNR of `g_KL` vs `g_res` over minibatches and show `g_res` is the noisier one |
| **Find the bug** | Given a subtly wrong implementation, fix it (tests pin down the bug) | An MTP loss with the teacher not detached, so the NTP head drifts toward the MTP head |
| **Capstone** | Assemble the whole method at toy scale | Tiny trunk + NTP/MTP heads; train standard MTP vs Soft-MTP on a synthetic language and compare the MTP-head acceptance rate |

## Difficulty calibration

The bar: a strong ML engineer who has read the paper once should need **30-90 minutes** per hard
problem and should have to re-open the paper at least once. If a problem would take 10 minutes,
it is a warm-up at best: merge it into a harder one. Generic ML exercises (softmax gradient,
an allreduce average, attention from scratch) are **never** problems on their own. They only
appear as a sub-step inside a problem about the paper's own mechanism.

- **medium**: one well-specified mechanism, but with a real trap (an offset, a stop-gradient, a
  normalisation). About 20-40 lines of solution.
- **hard**: needs the paper's reasoning, not just its formulas, e.g. gradient routing,
  an identity proof, or a memory constraint. The solver will need to re-read a section.
- **boss**: composes 3+ earlier problems; may include a small training loop or a multi-rank setup.

No "easy". Warm-ups for prerequisites are still at least medium: they test the prerequisite's
load-bearing detail, not its API.

## Writing tests that discriminate

- **Test properties, not golden numbers.** Autograd equality, forward invariance under gradient
  surgery, symmetry, conservation, matching a naive-but-correct reference on random seeded
  inputs, gradients being zero where they must be, no in-place mutation of inputs.
- **Use the reference implementation inside the tests** when that helps, e.g. a slow explicit-KL
  version to compare against the fast trick. Write it in tests.py, not imported from solution.py.
- **Randomise shapes** over a few seeded configs (B, T, V, d, K), including edge cases:
  K=1, T=K+2, odd V. A solution hard-coded to the example shape should fail.
- **Pin each mutant to a test.** For each misconception in `mutants/`, there should be a
  test whose failure message names it ("NTP-head gradient changed: did you forget to detach the
  teacher?"). The failure message is teaching material, so write it like a hint.
- **Use float64** for identity checks, so tolerances can be tight (1e-8) and float error can't
  mask a real bug.
- **Keep them fast**: small dims, CPU, the whole file in a few seconds (MPI: under ~20 s).

## Writing the statement

- Lead with *why this piece matters in the paper*, in 2-5 sentences with section refs.
- Give exact signatures, shapes and dtypes. Ambiguity in the spec is not difficulty, it's noise.
- Give one small worked example.
- State the constraints that make it non-trivial ("may not call `torch.autograd.grad` on a KL
  term", "must not allocate a (T, V) tensor for the teacher").
- In "What the tests check", list each property without leaking the values.
- Do not put the derivation in the statement if deriving it *is* the problem. Put it in hints.

## Hints

2-4 progressive hints, from conceptual nudge to near-solution. The last hint may give the key
line but not the full solution.

## Anti-patterns (redesign if you see these)

- The test only checks shapes or that it runs.
- The solution is a single call to a library function.
- The starter already contains the hard part as a comment.
- A test compares to `solution.py` output (circular and it leaks); compare against an independent reference in tests.py.
- Toy problems unrelated to the paper's mechanism ("implement softmax") unless it is a
  prerequisite with a real trap (e.g. numerically stable log-softmax under vocab sharding).
- Ten problems that each test one formula: merge them into fewer, deeper problems.
