export interface ProblemSummary {
  id: string; title: string; difficulty: "medium" | "hard" | "boss";
  runtime: "python" | "torch" | "mpi"; concepts?: string[]; paper_refs?: string[];
  milestone?: string; solved?: boolean; ready?: boolean;
}
export interface Pack {
  id: string; title: string;
  paper?: { title?: string; authors?: string[]; arxiv?: string; pdf?: string; code?: string };
  summary?: string; depends_on?: string[]; created?: string; problems: ProblemSummary[];
}
export interface TestResult { name: string; status: string; message: string; duration: number }
export interface SubmitResult {
  tests: TestResult[]; passed: number; total: number; all_passed: boolean; timed_out: boolean;
  exit_code: number | null; duration: number; stdout: string; stderr: string; timestamp?: string;
}
export interface RunResult { stdout: string; stderr: string; exit_code: number | null; timed_out: boolean; duration: number }
export interface Problem {
  meta: Record<string, unknown>; body: string; starter: string; tests: string; hints: string[];
  has_solution: boolean; attempt: string | null; last_result: SubmitResult | null;
}
