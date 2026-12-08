import type { Pack, Problem, RunResult, SubmitResult } from "./types";

async function j<T>(r: Response): Promise<T> {
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json() as Promise<T>;
}
const post = (url: string, code: string) =>
  fetch(url, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ code }) });

const pb = (p: string, i: string) => `/api/packs/${p}/problems/${i}`;
export const api = {
  packs: () => fetch("/api/packs").then(j<Pack[]>),
  pack: (p: string) => fetch(`/api/packs/${p}`).then(j<{ pack: Pack; plan: string }>),
  problem: (p: string, i: string) => fetch(pb(p, i)).then(j<Problem>),
  solution: (p: string, i: string) => fetch(pb(p, i) + "/solution").then(j<{ solution: string }>),
  save: (p: string, i: string, code: string, snapshot = false) =>
    fetch(pb(p, i) + "/attempt", { method: "PUT", headers: { "content-type": "application/json" }, body: JSON.stringify({ code, snapshot }) }),
  history: (p: string, i: string) => fetch(pb(p, i) + "/history").then(j<{ name: string; size: number }[]>),
  historyGet: (p: string, i: string, n: string) => fetch(pb(p, i) + "/history/" + n).then(j<{ name: string; code: string }>),
  run: (p: string, i: string, code: string) => post(pb(p, i) + "/run", code).then(j<RunResult>),
  submit: (p: string, i: string, code: string) => post(pb(p, i) + "/submit", code).then(j<SubmitResult>),
};
