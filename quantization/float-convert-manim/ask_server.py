"""Serve the browser lecture over http and route "what happened here?" questions to Claude.

    python ask_server.py [--port 5199] [--answerer chat|cli]   # render.py --present starts this
    python ask_server.py wait          # block until a new question arrives, print it (for Claude Code)
    python ask_server.py reply ID      # answer text on stdin → shown in the page, logged to asks.md

The page's Ask panel (Q) POSTs the question, the current frame (PNG) and where you are (scene, beat).
  chat (default): the question waits in asks.jsonl; a Claude Code session running `wait` in the
                  background wakes up, answers in its chat, and sends the answer back with `reply`.
  cli:            a fresh `claude -p` (Read access only) answers on the spot — no session needed.
asks.jsonl holds every question (the page shows earlier answers when you return to a beat);
asks.md is the readable log.
"""
import argparse
import base64
import json
import subprocess
import sys
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLIDES = HERE / "slides"
FRAMES = SLIDES / "asks"
LOG_MD, LOG_JSONL = HERE / "asks.md", HERE / "asks.jsonl"
LOCK = threading.Lock()

PROMPT = """A viewer is watching a Manim lecture (floating point → FP8 → FP4 → NVFP4) in the browser and paused on one slide.

Where they are:
- lesson {lesson} — file {mod}.py, class {cls}
- section `{section}` ({topic}), beat {beat} of {n}. A beat is the animations between two self.beat() calls
  in that method; beat 1 starts at the top of the method. They see the last frame of that beat.
- the frame they are looking at: {frame}

Read the frame first, then the `{section}` method in {mod}.py. Read toy.py when a number matters (every number
on the slides comes from there) and style.py / widgets.py / nvwidgets.py only if a visual needs explaining.

Their question: {question}

Answer for a learner: short, direct, plain English, with the slide's own numbers and $...$ LaTeX for math.
Explain what the animation showed and why. If the slide is wrong, unclear or misleading, say so plainly
and say what it should show instead. Do not edit any files."""


def lesson_of(scene):
    """scene 'L17_Encode_02_clamp' → (module, class, section)."""
    from render import LESSONS
    for mod, cls in LESSONS:
        if scene.startswith(cls + "_"):
            return mod, cls, scene[len(cls) + 1:].split("_", 1)[1]
    raise ValueError(f"unknown scene {scene}")


def load():
    return [json.loads(x) for x in LOG_JSONL.read_text().splitlines() if x.strip()] if LOG_JSONL.exists() else []


def save(rows):
    LOG_JSONL.write_text("".join(json.dumps(r) + "\n" for r in rows))


def log_md(rec):
    with LOG_MD.open("a") as fh:
        fh.write(f"\n## {rec['lesson']} · {rec.get('topic') or rec['section']} · beat {rec['beat']}/{rec['n']}\n"
                 f"<sub>{rec['time']} · `{rec['mod']}.py` → `{rec['section']}` · frame `{rec['frame']}`</sub>\n\n"
                 f"**Q:** {rec['question']}\n\n{rec['answer']}\n")


def ask(q, answerer):
    mod, cls, section = lesson_of(q["scene"])
    stamp = time.strftime("%Y%m%d-%H%M%S")
    frame = "(no frame captured)"
    if q.get("image", "").startswith("data:image/png;base64,"):
        FRAMES.mkdir(parents=True, exist_ok=True)
        f = FRAMES / f"{stamp}_{q['scene']}_b{q['beat']}.png"
        f.write_bytes(base64.b64decode(q["image"].split(",", 1)[1]))
        frame = str(f.relative_to(HERE))
    rec = {"id": stamp + f"-{int(time.time() * 1000) % 1000:03d}", "time": stamp, "scene": q["scene"], "beat": q["beat"],
           "n": q["n"], "lesson": q["lesson"], "topic": q.get("topic"), "mod": mod, "cls": cls, "section": section,
           "question": q["question"], "frame": frame, "answer": None, "seen": False}
    if answerer == "chat":
        with LOCK:
            save(load() + [rec])
        return rec
    prompt = PROMPT.format(lesson=q["lesson"], mod=mod, cls=cls, section=section, topic=q.get("topic") or section,
                           beat=q["beat"], n=q["n"], frame=frame, question=q["question"])
    cmd = ["claude", "-p", prompt, "--output-format", "json", "--allowedTools", "Read"]
    if q.get("session"):
        cmd += ["--resume", q["session"]]
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=600)
    try:
        out = json.loads(r.stdout)
        answer, session = out.get("result", ""), out.get("session_id")
    except json.JSONDecodeError:
        answer, session = f"claude -p failed:\n\n```\n{(r.stderr or r.stdout)[-1500:]}\n```", q.get("session")
    rec.update(answer=answer, session=session, seen=True, by="claude -p")
    with LOCK:
        save(load() + [rec])
        log_md(rec)
    return rec


def wait():
    """Block until an unseen question arrives; mark it seen and print it (Claude Code's wake-up call)."""
    while True:
        with LOCK:
            rows = load()
            new = [r for r in rows if r["answer"] is None and not r["seen"]]
            if new:
                for r in new:
                    r["seen"] = True
                save(rows)
        if new:
            for r in new:
                print(json.dumps({k: r[k] for k in ("id", "lesson", "topic", "mod", "section", "beat", "n", "frame", "question")},
                                 ensure_ascii=False, indent=1))
            return
        time.sleep(1)


def reply(qid, answer):
    rows = load()
    rec = next(r for r in rows if r["id"] == qid)
    rec.update(answer=answer.strip(), by="chat")
    save(rows)
    log_md(rec)
    print(f"answered {qid}")


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):  # keep the terminal for questions, not every mp4 request
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/asks"):
            return self.send_json([{k: r[k] for k in ("scene", "beat", "question", "answer", "time")}
                                   for r in load() if r["answer"] is not None])
        if self.path.startswith("/answer?id="):
            qid = self.path.split("=", 1)[1]
            rec = next((r for r in load() if r["id"] == qid), None)
            return self.send_json({"answer": rec and rec["answer"]})
        return super().do_GET()

    def do_POST(self):
        if self.path != "/ask":
            return self.send_json({"error": "not found"}, 404)
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        print(f"  ? {q['lesson']} · {q.get('topic')} · beat {q['beat']}: {q['question']}", flush=True)
        try:
            rec = ask(q, self.server.answerer)
        except Exception as e:  # noqa: BLE001 — report any failure in the panel
            return self.send_json({"answer": f"error: {e}", "session": q.get("session")})
        if rec["answer"] is None:
            print(f"    queued {rec['id']} for the Claude Code chat", flush=True)
            return self.send_json({"id": rec["id"], "pending": True})
        print(f"    answered ({len(rec['answer'])} chars) → asks.md", flush=True)
        self.send_json({"answer": rec["answer"], "session": rec["session"]})


def serve(port, on_ready=None, answerer="chat"):
    srv = ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(SLIDES)))
    srv.answerer = answerer
    url = f"http://127.0.0.1:{port}/lectures.html"
    print(f"ask server on {url} · Q asks about the current slide · answered by: {answerer} · log: asks.md · Ctrl-C quits",
          flush=True)
    if on_ready:
        on_ready(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", choices=["serve", "wait", "reply"], default="serve")
    ap.add_argument("id", nargs="?")
    ap.add_argument("--port", type=int, default=5199)
    ap.add_argument("--answerer", choices=["chat", "cli"], default="chat")
    a = ap.parse_args()
    if a.cmd == "wait":
        wait()
    elif a.cmd == "reply":
        reply(a.id, sys.stdin.read())
    else:
        serve(a.port, answerer=a.answerer)
