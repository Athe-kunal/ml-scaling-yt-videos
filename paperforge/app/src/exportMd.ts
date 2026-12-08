import type { Pack, Problem, ProblemSummary, SubmitResult, RunResult } from "./types";

export function buildMarkdown(o: {
  pack: Pack; prob: ProblemSummary; problem: Problem; code: string;
  submit: SubmitResult | null; run: RunResult | null; includeTests: boolean;
}): string {
  const { pack, prob, problem, code, submit, run, includeTests } = o;
  const testNames = [...problem.tests.matchAll(/^\s*def (test_\w+)/gm)].map((m) => m[1]);
  const L: string[] = [];
  L.push(`# ${pack.title}`);
  if (pack.paper?.title) L.push(`Paper: ${pack.paper.title}${pack.paper.arxiv ? ` (arXiv ${pack.paper.arxiv})` : ""}`);
  L.push("", `## Problem: ${prob.title}`,
    `- Difficulty: ${prob.difficulty}`, `- Runtime: ${prob.runtime}`,
    `- Paper refs: ${(prob.paper_refs ?? []).join(", ") || "n/a"}`, "",
    "### Statement", problem.body.trim(), "",
    "### My current code", "```python", code.trimEnd(), "```", "",
    "### Test names", ...testNames.map((n) => `- ${n}`), "");
  if (includeTests) L.push("### tests.py", "```python", problem.tests.trimEnd(), "```", "");
  if (submit) {
    L.push(`### Latest submit: ${submit.passed}/${submit.total} passed${submit.timed_out ? " (TIMED OUT)" : ""}`);
    for (const t of submit.tests) {
      L.push(`- ${t.status === "passed" ? "PASS" : "FAIL"} ${t.name}`);
      if (t.status !== "passed" && t.message) L.push("  ```", ...t.message.trim().split("\n").slice(0, 40).map((l) => "  " + l), "  ```");
    }
    if (submit.stderr.trim()) L.push("", "stderr:", "```", submit.stderr.trim().slice(-3000), "```");
    L.push("");
  }
  if (run) {
    L.push(`### Latest run (exit ${run.exit_code}${run.timed_out ? ", timed out" : ""})`);
    if (run.stdout.trim()) L.push("stdout:", "```", run.stdout.trim().slice(-3000), "```");
    if (run.stderr.trim()) L.push("stderr:", "```", run.stderr.trim().slice(-3000), "```");
    L.push("");
  }
  return L.join("\n");
}
