import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Editor, { type OnMount } from "@monaco-editor/react";
import type { editor as MEditor, Position as MPosition } from "monaco-editor";
import { Group, Panel, Separator } from "react-resizable-panels";
import { api } from "./api";
import Markdown from "./Markdown";
import { buildMarkdown } from "./exportMd";
import type { Pack, Problem, ProblemSummary, RunResult, SubmitResult } from "./types";

type Ed = Parameters<OnMount>[0];
type Mon = Parameters<OnMount>[1];
let defProviderRegistered = false;

// Click-through navigation for a single-file starter: Cmd/Ctrl+click or F12 on a name jumps to its
// `def` / `class` / module-level assignment; Ctrl+- (or the "← back" action) returns. Any jump of more than
// a few lines (including Cmd+↓ to the end of the file) is recorded, so it can be undone with Ctrl+-.
function setupNavigation(ed: Ed, monaco: Mon) {
  if (!defProviderRegistered) {
    defProviderRegistered = true;
    monaco.languages.registerDefinitionProvider("python", {
      provideDefinition(model: MEditor.ITextModel, position: MPosition) {
        const w = model.getWordAtPosition(position);
        if (!w) return null;
        const name = w.word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
        for (const re of [`^\\s*(?:async\\s+)?(?:def|class)\\s+${name}\\b`, `^${name}\\s*(?::[^=]*)?=`]) {
          const m = model.findMatches(re, false, true, true, null, false);
          if (m.length) return m.map((x: MEditor.FindMatch) => ({ uri: model.uri, range: x.range }));
        }
        return null;
      },
    });
  }
  const stack: { lineNumber: number; column: number }[] = [];
  let last = ed.getPosition() ?? { lineNumber: 1, column: 1 };
  let goingBack = false;
  ed.onDidChangeCursorPosition((e) => {
    if (!goingBack && Math.abs(e.position.lineNumber - last.lineNumber) > 5) {
      stack.push(last); if (stack.length > 50) stack.shift();
    }
    last = e.position;
  });
  ed.addAction({
    id: "paperforge.back", label: "Go back (previous location)",
    keybindings: [monaco.KeyMod.WinCtrl | monaco.KeyCode.Minus, monaco.KeyMod.CtrlCmd | monaco.KeyCode.BracketLeft],
    run: () => {
      const p = stack.pop(); if (!p) return;
      goingBack = true; ed.setPosition(p); ed.revealLineInCenter(p.lineNumber); goingBack = false; ed.focus();
    },
  });
}

type Tab = "description" | "hints" | "tests" | "solution" | "plan";
const TABS: Tab[] = ["description", "hints", "tests", "solution", "plan"];

function useLS<T>(key: string, init: T): [T, (v: T) => void] {
  const [v, setV] = useState<T>(() => {
    try { const s = localStorage.getItem(key); return s ? (JSON.parse(s) as T) : init; } catch { return init; }
  });
  return [v, (n: T) => { setV(n); try { localStorage.setItem(key, JSON.stringify(n)); } catch { /* ignore */ } }];
}

const Badge = ({ kind, children }: { kind: string; children: React.ReactNode }) => (
  <span className={`badge b-${kind}`}>{children}</span>
);

export default function App() {
  const [dark, setDark] = useLS("pf.dark", true);
  const [packs, setPacks] = useState<Pack[]>([]);
  const [sel, setSel] = useLS<{ pack: string; pid: string } | null>("pf.sel", null);
  const [err, setErr] = useState("");
  const [side, setSide] = useLS("pf.side", true);
  const sideRef = useRef(side); sideRef.current = side;

  useEffect(() => {                       // Cmd/Ctrl+\ toggles the sidebar (capture: works inside Monaco too)
    const h = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "\\") { e.preventDefault(); e.stopPropagation(); setSide(!sideRef.current); }
    };
    window.addEventListener("keydown", h, true);
    return () => window.removeEventListener("keydown", h, true);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => { document.documentElement.dataset.theme = dark ? "dark" : "light"; }, [dark]);
  const refresh = useCallback(() => api.packs().then(setPacks).catch((e) => setErr(String(e))), []);
  useEffect(() => { refresh(); }, [refresh]);
  useEffect(() => {
    if (!sel && packs[0]?.problems[0]) setSel({ pack: packs[0].id, pid: packs[0].problems[0].id });
  }, [packs, sel]); // eslint-disable-line react-hooks/exhaustive-deps

  const cur = useMemo(() => {
    const pack = packs.find((p) => p.id === sel?.pack);
    const prob = pack?.problems.find((p) => p.id === sel?.pid);
    return pack && prob ? { pack, prob } : null;
  }, [packs, sel]);

  return (
    <div className="app">
      {!side && <button className="rail" title="Show sidebar (⌘\)" onClick={() => setSide(true)}>»</button>}
      <aside className="side" hidden={!side}>
        <div className="brand"><span className="logo">PF</span> PaperForge
          <button className="icon" title="Toggle theme" onClick={() => setDark(!dark)}>{dark ? "☾" : "☀"}</button>
          <button className="icon hide" title="Hide sidebar (⌘\)" onClick={() => setSide(false)}>«</button></div>
        {err && <div className="err">Runner unreachable: {err}</div>}
        {packs.map((p) => (
          <PackTree key={p.id} pack={p} packs={packs} sel={sel} onPick={(pid) => setSel({ pack: p.id, pid })}
            onJump={(pack) => { const t = packs.find((x) => x.id === pack); if (t?.problems[0]) setSel({ pack, pid: t.problems[0].id }); }} />
        ))}
        {!packs.length && !err && <div className="muted pad">No packs found in packs/.</div>}
      </aside>
      <main className="main">
        {cur ? <ProblemView key={cur.pack.id + cur.prob.id} pack={cur.pack} prob={cur.prob} dark={dark} onSolved={refresh} />
          : <div className="empty">Select a problem from the sidebar.</div>}
      </main>
    </div>
  );
}

function PackTree({ pack, packs, sel, onPick, onJump }: {
  pack: Pack; packs: Pack[]; sel: { pack: string; pid: string } | null;
  onPick: (pid: string) => void; onJump: (pack: string) => void;
}) {
  const [open, setOpen] = useState(true);
  const groups = new Map<string, ProblemSummary[]>();
  pack.problems.forEach((p) => { const m = p.milestone || "Problems"; groups.set(m, [...(groups.get(m) ?? []), p]); });
  const done = pack.problems.filter((p) => p.solved).length;
  return (
    <div className="pack">
      <div className="packhead" onClick={() => setOpen(!open)}>
        <span className="chev">{open ? "▾" : "▸"}</span><span className="ptitle">{pack.title}</span>
        <span className="muted count">{done}/{pack.problems.length}</span>
      </div>
      {open && (<>
        {!!pack.depends_on?.length && (
          <div className="deps">do first: {pack.depends_on.map((d) => (
            packs.some((p) => p.id === d)
              ? <a key={d} onClick={() => onJump(d)}>{d}</a> : <span key={d} className="muted">{d} (missing)</span>))}</div>)}
        {[...groups].map(([m, ps]) => (
          <div key={m}>
            <div className="milestone">{m}</div>
            {ps.map((p) => (
              <div key={p.id} className={`prow ${sel?.pack === pack.id && sel.pid === p.id ? "active" : ""} ${p.ready === false ? "pending" : ""}`} title={p.ready === false ? "planned, not generated yet" : undefined} onClick={() => onPick(p.id)}>
                <span className={`dot ${p.solved ? "solved" : ""}`} title={p.solved ? "solved" : "unsolved"} />
                <span className="pname">{p.title}</span>
                <Badge kind={p.runtime}>{p.runtime}</Badge>
                <Badge kind={p.difficulty}>{p.difficulty}</Badge>
              </div>))}
          </div>))}
      </>)}
    </div>
  );
}

function ProblemView({ pack, prob, dark, onSolved }: { pack: Pack; prob: ProblemSummary; dark: boolean; onSolved: () => void }) {
  const [problem, setProblem] = useState<Problem | null>(null);
  const [plan, setPlan] = useState("");
  const [code, setCode] = useState("");
  const [tab, setTab] = useState<Tab>("description");
  const [hintsShown, setHintsShown] = useState(0);
  const [solution, setSolution] = useState<string | null>(null);
  const [confirmSol, setConfirmSol] = useState(false);
  const [submit, setSubmit] = useState<SubmitResult | null>(null);
  const [run, setRun] = useState<RunResult | null>(null);
  const [busy, setBusy] = useState<"" | "run" | "submit">("");
  const [saved, setSaved] = useState<"" | "saving" | "saved" | "snapshot">("");
  const [includeTests, setIncludeTests] = useState(false);
  const [copied, setCopied] = useState(false);
  const [conTab, setConTab] = useState<"tests" | "output">("tests");
  const dirty = useRef(false);
  // The editor is uncontrolled: pushing `value` back into Monaco replaces the whole text with
  // forceMoveMarkers, which throws the cursor to the end of the file. Only load() writes into it.
  const editorRef = useRef<Parameters<OnMount>[0] | null>(null);
  const load = useCallback((c: string) => { setCode(c); const ed = editorRef.current; if (ed && ed.getValue() !== c) ed.setValue(c); }, []);

  useEffect(() => {
    api.problem(pack.id, prob.id).then((p) => {
      setProblem(p); load(p.attempt ?? p.starter); setSubmit(p.last_result);
    });
    api.pack(pack.id).then((r) => setPlan(r.plan));
  }, [pack.id, prob.id, load]);

  const save = useCallback(async (c: string) => {
    await api.save(pack.id, prob.id, c); dirty.current = false; setSaved("saved");  // no "saving…" flash per pause
  }, [pack.id, prob.id]);
  const [history, setHistory] = useState<{ name: string; size: number }[]>([]);
  const refreshHistory = useCallback(() => { api.history(pack.id, prob.id).then(setHistory).catch(() => setHistory([])); }, [pack.id, prob.id]);
  useEffect(() => { refreshHistory(); }, [refreshHistory]);
  const snapshot = useCallback(async (c: string) => {
    setSaved("saving"); await api.save(pack.id, prob.id, c, true); dirty.current = false; setSaved("snapshot"); refreshHistory();
  }, [pack.id, prob.id, refreshHistory]);
  const restore = async (name: string) => {
    if (!name) return;
    const { code: c } = await api.historyGet(pack.id, prob.id, name);
    dirty.current = true; load(c);
  };

  useEffect(() => {
    if (!dirty.current) return;
    const t = setTimeout(() => save(code), 800);
    return () => clearTimeout(t);
  }, [code, save]);

  const doRun = useCallback(async () => {
    setBusy("run"); setConTab("output");
    try { await save(code); setRun(await api.run(pack.id, prob.id, code)); }
    catch (e) { setRun({ stdout: "", stderr: String(e), exit_code: -1, timed_out: false, duration: 0 }); }
    setBusy("");
  }, [code, pack.id, prob.id, save]);

  const doSubmit = useCallback(async () => {
    setBusy("submit"); setConTab("tests");
    try { const r = await api.submit(pack.id, prob.id, code); setSubmit(r); dirty.current = false; setSaved("saved"); onSolved(); refreshHistory(); }
    catch (e) { setSubmit({ tests: [], passed: 0, total: 0, all_passed: false, timed_out: false, exit_code: -1, duration: 0, stdout: "", stderr: String(e) }); }
    setBusy("");
  }, [code, pack.id, prob.id, onSolved, refreshHistory]);

  const handlers = useRef({ doRun, doSubmit, snapshot, code });
  handlers.current = { doRun, doSubmit, snapshot, code };
  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      if (!(e.metaKey || e.ctrlKey)) return;
      const act = e.key === "Enter" ? (e.shiftKey ? "submit" : "run") : e.key.toLowerCase() === "s" ? "save" : null;
      if (!act) return;
      e.preventDefault(); e.stopPropagation();
      if (act === "submit") void handlers.current.doSubmit();
      else if (act === "run") void handlers.current.doRun();
      else void handlers.current.snapshot(handlers.current.code);
    };
    window.addEventListener("keydown", h, true);
    return () => window.removeEventListener("keydown", h, true);
  }, []);

  const reveal = async () => { setSolution((await api.solution(pack.id, prob.id)).solution); setConfirmSol(false); };
  const copy = async () => {
    if (!problem) return;
    await navigator.clipboard.writeText(buildMarkdown({ pack, prob, problem, code, submit, run, includeTests }));
    setCopied(true); setTimeout(() => setCopied(false), 1500);
  };
  const reset = () => { if (problem && confirm("Reset editor to starter code?")) { dirty.current = true; load(problem.starter); } };

  if (!problem) return <div className="empty">Loading…</div>;
  const title = (problem.meta.title as string) || prob.title;

  return (
    <Group orientation="horizontal" className="split">
      <Panel defaultSize="45%" minSize="25%">
        <div className="left">
          <div className="phead"><h1>{title}</h1>
            <div><Badge kind={prob.difficulty}>{prob.difficulty}</Badge> <Badge kind={prob.runtime}>{prob.runtime}</Badge>
              {(prob.paper_refs ?? []).map((r) => <span key={r} className="ref">{r}</span>)}</div></div>
          <div className="tabs">{TABS.map((t) => (
            <button key={t} className={tab === t ? "on" : ""} onClick={() => setTab(t)}>{t}</button>))}</div>
          <div className="tabbody">
            {tab === "description" && <Markdown text={problem.body} dark={dark} />}
            {tab === "hints" && (problem.hints.length === 0 ? <p className="muted">No hints for this problem.</p> : (<>
              {problem.hints.slice(0, hintsShown).map((h, i) => (
                <div key={i} className="hint"><div className="hl">Hint {i + 1}</div><Markdown text={h} dark={dark} /></div>))}
              {hintsShown < problem.hints.length &&
                <button className="btn" onClick={() => setHintsShown(hintsShown + 1)}>Reveal hint {hintsShown + 1} of {problem.hints.length}</button>}
            </>))}
            {tab === "tests" && <Markdown text={"```python\n" + problem.tests + "\n```"} dark={dark} />}
            {tab === "solution" && (solution !== null ? <Markdown text={"```python\n" + solution + "\n```"} dark={dark} />
              : !problem.has_solution ? <p className="muted">No solution available.</p>
              : confirmSol ? (<div className="warn"><p>Peek at the reference solution? Try the hints first.</p>
                <button className="btn danger" onClick={reveal}>Yes, reveal</button> <button className="btn" onClick={() => setConfirmSol(false)}>Cancel</button></div>)
              : <button className="btn" onClick={() => setConfirmSol(true)}>Reveal solution</button>)}
            {tab === "plan" && <Markdown text={plan || "_No plan.md_"} dark={dark} />}
          </div>
        </div>
      </Panel>
      <Separator className="sep" />
      <Panel defaultSize="55%" minSize="30%">
        <Group orientation="vertical" className="split">
          <Panel defaultSize="65%" minSize="20%">
            <div className="right">
              <div className="toolbar">
                <button className="btn" disabled={!!busy} onClick={doRun}>{busy === "run" ? "Running…" : "▶ Run"}<kbd>⌘↵</kbd></button>
                <button className="btn primary" disabled={!!busy} onClick={doSubmit}>{busy === "submit" ? "Testing…" : "Submit"}<kbd>⌘⇧↵</kbd></button>
                <button className="btn" onClick={() => snapshot(code)} title="Save attempt.py and keep a timestamped copy in attempts/<problem>/history/">Save<kbd>⌘S</kbd></button>
                <select className="btn ghost" value="" onChange={(e) => restore(e.target.value)} title="Restore a saved version">
                  <option value="">History ({history.length})</option>
                  {history.map((h) => <option key={h.name} value={h.name}>{h.name.replace(/\.py$/, "")}</option>)}
                </select>
                <button className="btn ghost" onClick={reset}>Reset</button>
                <span className="muted small">{saved === "saving" ? "saving…" : saved === "snapshot" ? "saved + snapshot" : saved === "saved" ? "autosaved" : ""}</span>
                <span className="spacer" />
                <label className="small"><input type="checkbox" checked={includeTests} onChange={(e) => setIncludeTests(e.target.checked)} /> include tests</label>
                <button className="btn" onClick={copy}>{copied ? "Copied ✓" : "Copy as Markdown"}</button>
              </div>
              <div className="editor">
                <Editor key={`${pack.id}/${prob.id}`} language="python" theme={dark ? "vs-dark" : "light"} defaultValue={code}
                  onMount={(ed, monaco) => { editorRef.current = ed; setupNavigation(ed, monaco); }}
                  onChange={(v) => { dirty.current = true; setCode(v ?? ""); }}
                  options={{ fontFamily: "'JetBrains Mono', monospace", fontSize: 13, minimap: { enabled: false },
                    scrollBeyondLastLine: false, automaticLayout: true, tabSize: 4, fontLigatures: true }} />
              </div>
            </div>
          </Panel>
          <Separator className="sep h" />
          <Panel defaultSize="35%" minSize="10%">
            <Console tab={conTab} setTab={setConTab} submit={submit} run={run} busy={busy} />
          </Panel>
        </Group>
      </Panel>
    </Group>
  );
}

function Console({ tab, setTab, submit, run, busy }: {
  tab: "tests" | "output"; setTab: (t: "tests" | "output") => void;
  submit: SubmitResult | null; run: RunResult | null; busy: string;
}) {
  return (
    <div className="console">
      <div className="tabs small">
        <button className={tab === "tests" ? "on" : ""} onClick={() => setTab("tests")}>
          tests{submit && <span className={submit.all_passed ? "ok" : "bad"}> {submit.passed}/{submit.total}</span>}</button>
        <button className={tab === "output" ? "on" : ""} onClick={() => setTab("output")}>output</button>
        {busy && <span className="muted small pad">{busy === "run" ? "running…" : "running tests…"}</span>}
      </div>
      <div className="conbody">
        {tab === "tests" && (!submit ? <p className="muted">Submit to run the tests.</p> : (<>
          {submit.timed_out && <div className="bad">Timed out after {submit.duration}s (process group killed).</div>}
          {submit.tests.map((t) => (
            <details key={t.name} className={`tr ${t.status === "passed" ? "pass" : "fail"}`} open={t.status !== "passed"}>
              <summary><span className="mark">{t.status === "passed" ? "✓" : "✗"}</span> {t.name}
                <span className="muted dur">{t.duration.toFixed(2)}s</span></summary>
              {t.message && <pre>{t.message}</pre>}
            </details>))}
          {!submit.tests.length && submit.stderr && <pre className="bad">{submit.stderr}</pre>}
          {submit.tests.length > 0 && submit.stderr.trim() && <details><summary className="muted">stderr</summary><pre>{submit.stderr}</pre></details>}
        </>))}
        {tab === "output" && (!run ? <p className="muted">Run to see output.</p> : (<>
          <div className="muted small">exit {run.exit_code}{run.timed_out ? " (timed out)" : ""} · {run.duration}s</div>
          {run.stdout && <pre>{run.stdout}</pre>}
          {run.stderr && <pre className="bad">{run.stderr}</pre>}
        </>))}
      </div>
    </div>
  );
}
