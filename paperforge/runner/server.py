"""PaperForge runner: serves packs and executes code. Bind 127.0.0.1 only."""
import json, os, re, shutil, signal, subprocess, sys, tempfile, time
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
PACKS = Path(os.environ.get("PAPERFORGE_PACKS", ROOT / "packs")).resolve()
PY = sys.executable
MPIRUN = shutil.which("mpirun") or "/opt/homebrew/bin/mpirun"

app = FastAPI(title="PaperForge runner")


class Code(BaseModel):
    code: str
    snapshot: bool = False
    label: str = ""


def write_snapshot(pack, pid, code, label=""):
    """Keep a timestamped copy in attempts/<pid>/history/ so earlier versions are never lost."""
    h = attempt_dir(pack, pid) / "history"
    h.mkdir(parents=True, exist_ok=True)
    tag = re.sub(r"[^\w.-]+", "-", label).strip("-")[:40]
    name = time.strftime("%Y%m%d-%H%M%S") + (f"_{tag}" if tag else "") + ".py"
    (h / name).write_text(code)
    return name


def pack_dir(pack: str) -> Path:
    if not re.fullmatch(r"[\w.-]+", pack) or not (PACKS / pack / "pack.json").exists():
        raise HTTPException(404, "pack not found")
    return PACKS / pack


NOT_READY = "---\ntitle: Not generated yet\n---\n_This problem is in the plan but has not been generated yet. Ask your agent to generate it (paper-drills skill)._\n"


def prob_dir(pack: str, pid: str) -> Path:
    d = pack_dir(pack) / "problems" / pid
    if not re.fullmatch(r"[\w.-]+", pid) or not d.is_dir():
        raise HTTPException(404, "problem not found")
    return d


def read(p: Path, default=""):
    return p.read_text() if p.exists() else default


def parse_problem(text: str):
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.S)
    if not m:
        return {}, text
    return (yaml.safe_load(m.group(1)) or {}), m.group(2)


def attempt_dir(pack, pid):
    return pack_dir(pack) / "attempts" / pid


def load_result(pack, pid):
    f = attempt_dir(pack, pid) / "last_result.json"
    try:
        return json.loads(f.read_text()) if f.exists() else None
    except Exception:
        return None


@app.get("/api/packs")
def list_packs():
    out = []
    for d in sorted(PACKS.iterdir()) if PACKS.exists() else []:
        f = d / "pack.json"
        if f.exists():
            p = json.loads(f.read_text())
            for pr in p.get("problems", []):
                r = load_result(d.name, pr["id"])
                pr["solved"] = bool(r and r.get("passed") and r.get("total", 0) > 0 and r["passed"] == r["total"])
                pr["ready"] = (d / "problems" / pr["id"] / "problem.md").exists()
            out.append(p)
    return out


@app.get("/api/packs/{pack}")
def get_pack(pack: str):
    d = pack_dir(pack)
    p = json.loads((d / "pack.json").read_text())
    for pr in p.get("problems", []):
        r = load_result(pack, pr["id"])
        pr["solved"] = bool(r and r.get("total", 0) > 0 and r["passed"] == r["total"])
        pr["ready"] = (d / "problems" / pr["id"] / "problem.md").exists()
    return {"pack": p, "plan": read(d / "plan.md")}


@app.get("/api/packs/{pack}/problems/{pid}")
def get_problem(pack: str, pid: str):
    d = prob_dir(pack, pid)
    meta, body = parse_problem(read(d / "problem.md", NOT_READY))
    hints = [h.strip() for h in re.split(r"^\s*---\s*$", read(d / "hints.md"), flags=re.M) if h.strip()]
    att = attempt_dir(pack, pid) / "attempt.py"
    return {
        "meta": meta, "body": body,
        "starter": read(d / "starter.py"), "tests": read(d / "tests.py"),
        "hints": hints, "has_solution": (d / "solution.py").exists(),
        "attempt": att.read_text() if att.exists() else None,
        "last_result": load_result(pack, pid),
    }


@app.get("/api/packs/{pack}/problems/{pid}/solution")
def get_solution(pack: str, pid: str):
    d = prob_dir(pack, pid)
    if not (d / "solution.py").exists():
        raise HTTPException(404, "no solution")
    return {"solution": read(d / "solution.py")}


@app.put("/api/packs/{pack}/problems/{pid}/attempt")
def save_attempt(pack: str, pid: str, body: Code):
    prob_dir(pack, pid)
    ad = attempt_dir(pack, pid)
    ad.mkdir(parents=True, exist_ok=True)
    (ad / "attempt.py").write_text(body.code)
    snap = write_snapshot(pack, pid, body.code, body.label or "saved") if body.snapshot else None
    return {"ok": True, "snapshot": snap}


@app.get("/api/packs/{pack}/problems/{pid}/history")
def list_history(pack: str, pid: str):
    prob_dir(pack, pid)
    h = attempt_dir(pack, pid) / "history"
    files = sorted(h.glob("*.py"), reverse=True) if h.is_dir() else []
    return [{"name": f.name, "size": f.stat().st_size} for f in files]


@app.get("/api/packs/{pack}/problems/{pid}/history/{name}")
def get_history(pack: str, pid: str, name: str):
    prob_dir(pack, pid)
    f = attempt_dir(pack, pid) / "history" / name
    if not re.fullmatch(r"[\w.-]+\.py", name) or not f.exists():
        raise HTTPException(404, "snapshot not found")
    return {"name": name, "code": f.read_text()}


def run_proc(cmd, cwd, timeout, env=None):
    """Run in own process group; kill the whole group on timeout."""
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         start_new_session=True, env=env)
    timed_out = False
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = p.communicate()
    return {"stdout": out or "", "stderr": err or "", "exit_code": p.returncode,
            "timed_out": timed_out, "duration": round(time.time() - t0, 3)}


def child_env():
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["OMPI_MCA_rmaps_base_oversubscribe"] = "1"
    return env


def meta_of(pack, pid):
    return parse_problem(read(prob_dir(pack, pid) / "problem.md"))[0]


@app.post("/api/packs/{pack}/problems/{pid}/run")
def run(pack: str, pid: str, body: Code):
    meta = meta_of(pack, pid)
    d = prob_dir(pack, pid)
    timeout = float(meta.get("timeout_s", 30))
    with tempfile.TemporaryDirectory(prefix="pf_run_") as tmp:
        tmp = Path(tmp)
        if (d / "files").is_dir():
            shutil.copytree(d / "files", tmp / "files")
        (tmp / "main.py").write_text(body.code)
        if meta.get("runtime") == "mpi":
            cmd = [MPIRUN, "-n", str(meta.get("mpi_procs", 2)), "--oversubscribe", PY, "main.py"]
        else:
            cmd = [PY, "main.py"]
        return run_proc(cmd, tmp, timeout, child_env())


def parse_junit(path: Path):
    res = []
    if not path.exists():
        return res
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return res
    for tc in root.iter("testcase"):
        status, msg = "passed", ""
        for tag, st in (("failure", "failed"), ("error", "error"), ("skipped", "skipped")):
            el = tc.find(tag)
            if el is not None:
                status = st
                msg = (el.get("message") or "") + ("\n" + el.text if el.text else "")
                break
        res.append({"name": tc.get("name"), "status": status, "message": msg.strip(),
                    "duration": float(tc.get("time") or 0)})
    return res


@app.post("/api/packs/{pack}/problems/{pid}/submit")
def submit(pack: str, pid: str, body: Code):
    meta = meta_of(pack, pid)
    d = prob_dir(pack, pid)
    timeout = float(meta.get("timeout_s", 30))
    is_mpi = meta.get("runtime") == "mpi"
    n = int(meta.get("mpi_procs", 2))
    with tempfile.TemporaryDirectory(prefix="pf_sub_") as tmp:
        tmp = Path(tmp)
        shutil.copy(d / "tests.py", tmp / "tests.py")
        if (d / "files").is_dir():
            shutil.copytree(d / "files", tmp / "files")
        (tmp / "solution.py").write_text(body.code)
        pytest = [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests.py"]
        if is_mpi:
            pytest += ["--junitxml=junit_rank$OMPI_COMM_WORLD_RANK.xml"]
            # shell expands rank var per process
            cmd = [MPIRUN, "-n", str(n), "--oversubscribe", "sh", "-c",
                   " ".join(f"'{a}'" if "$" not in a else f'"{a}"' for a in pytest)]
        else:
            cmd = pytest + ["--junitxml=junit.xml"]
        raw = run_proc(cmd, tmp, timeout, child_env())
        if is_mpi:
            per_rank = [parse_junit(tmp / f"junit_rank{r}.xml") for r in range(n)]
            names = []
            for rr in per_rank:
                for t in rr:
                    if t["name"] not in names:
                        names.append(t["name"])
            tests = []
            for nm in names:
                rows = [next((t for t in rr if t["name"] == nm), None) for rr in per_rank]
                bad = [(i, t) for i, t in enumerate(rows) if t is None or t["status"] != "passed"]
                if not bad:
                    tests.append({"name": nm, "status": "passed", "message": "",
                                  "duration": max(t["duration"] for t in rows)})
                else:
                    i, t = bad[0]
                    msg = f"[rank {i}] " + (t["message"] if t else "test did not complete on this rank")
                    tests.append({"name": nm, "status": t["status"] if t else "error", "message": msg,
                                  "duration": max((x["duration"] for x in rows if x), default=0)})
        else:
            tests = parse_junit(tmp / "junit.xml")
    passed = sum(1 for t in tests if t["status"] == "passed")
    result = {"tests": tests, "passed": passed, "total": len(tests),
              "all_passed": bool(tests) and passed == len(tests) and not raw["timed_out"],
              "timed_out": raw["timed_out"], "exit_code": raw["exit_code"],
              "duration": raw["duration"], "stdout": raw["stdout"][-20000:], "stderr": raw["stderr"][-20000:],
              "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
    ad = attempt_dir(pack, pid)
    ad.mkdir(parents=True, exist_ok=True)
    write_snapshot(pack, pid, body.code, f"submit-{passed}of{len(tests)}")
    (ad / "attempt.py").write_text(body.code)
    (ad / "last_result.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PAPERFORGE_RUNNER_PORT", "8765")))
