#!/usr/bin/env python3
"""Validate a PaperForge problem pack.

Usage: paperforge/.venv/bin/python paperforge/scripts/validate_pack.py <packs-dir>/<pack-id> [--only <problem-id>]

For every problem, it checks:
  structure    the required files exist, frontmatter parses, and the ids match pack.json
  solution     the reference solution passes all tests (within timeout_s)
  starter      the starter fails at least one test
  mutants      every mutants/*.py fails at least one test
It exits non-zero if anything is wrong.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REQUIRED = ["problem.md", "starter.py", "tests.py", "solution.py"]
RUNTIMES = {"python", "torch", "mpi"}
DIFFICULTIES = {"medium", "hard", "boss"}


def parse_frontmatter(text: str) -> dict:
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.S)
    if not m:
        raise ValueError("problem.md has no YAML frontmatter")
    try:
        import yaml  # type: ignore
        return yaml.safe_load(m.group(1)) or {}
    except ImportError:
        out = {}
        for line in m.group(1).splitlines():
            line = line.split(" #", 1)[0].rstrip()
            if not line.strip() or ":" not in line:
                continue
            k, v = line.split(":", 1)
            v = v.strip()
            try:
                out[k.strip()] = json.loads(v)
            except json.JSONDecodeError:
                out[k.strip()] = v
        return out


def run_tests(pdir: Path, code_file: Path, fm: dict, python: str) -> tuple[bool, float, str]:
    """Returns (all_passed, seconds, tail_of_output)."""
    timeout = float(fm.get("timeout_s", 30))
    with tempfile.TemporaryDirectory(prefix="pf-validate-") as td:
        td = Path(td)
        shutil.copy(pdir / "tests.py", td / "tests.py")
        if (pdir / "files").is_dir():
            shutil.copytree(pdir / "files", td / "files")
        shutil.copy(code_file, td / "solution.py")
        cmd = [python, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests.py"]
        if fm.get("runtime") == "mpi":
            n = str(fm.get("mpi_procs", 2))
            cmd = ["mpirun", "-n", n, "--oversubscribe"] + cmd
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}
        t0 = time.time()
        try:
            p = subprocess.run(cmd, cwd=td, capture_output=True, text=True,
                               timeout=timeout * 2, env=env, start_new_session=True)
        except subprocess.TimeoutExpired:
            return False, time.time() - t0, f"TIMEOUT after {timeout * 2:.0f}s"
        dt = time.time() - t0
        tail = "\n".join((p.stdout + p.stderr).strip().splitlines()[-15:])
        return p.returncode == 0, dt, tail


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("--only", help="validate a single problem id")
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()

    pack = Path(args.pack).resolve()
    errors: list[str] = []
    meta = json.loads((pack / "pack.json").read_text())
    if not (pack / "plan.md").exists():
        errors.append("missing plan.md")
    for key in ("id", "title", "paper", "problems"):
        if key not in meta:
            errors.append(f"pack.json missing '{key}'")
    if meta.get("id") != pack.name:
        errors.append(f"pack.json id '{meta.get('id')}' != folder name '{pack.name}'")

    for entry in meta.get("problems", []):
        pid = entry["id"]
        if args.only and pid != args.only:
            continue
        pdir = pack / "problems" / pid
        print(f"\n== {pid}")
        if not pdir.is_dir():
            errors.append(f"{pid}: folder missing")
            print("  MISSING folder")
            continue
        missing = [f for f in REQUIRED if not (pdir / f).exists()]
        if missing:
            errors.append(f"{pid}: missing {missing}")
            print(f"  MISSING {missing}")
            continue
        try:
            fm = parse_frontmatter((pdir / "problem.md").read_text())
        except Exception as e:  # noqa: BLE001
            errors.append(f"{pid}: {e}")
            continue
        if fm.get("id") != pid:
            errors.append(f"{pid}: frontmatter id is '{fm.get('id')}'")
        if fm.get("runtime") not in RUNTIMES:
            errors.append(f"{pid}: runtime '{fm.get('runtime')}' not in {RUNTIMES}")
        if fm.get("difficulty") not in DIFFICULTIES:
            errors.append(f"{pid}: difficulty '{fm.get('difficulty')}' not in {DIFFICULTIES}")
        if fm.get("runtime") != entry.get("runtime"):
            errors.append(f"{pid}: runtime differs between pack.json and problem.md")

        ok, dt, tail = run_tests(pdir, pdir / "solution.py", fm, args.python)
        limit = float(fm.get("timeout_s", 30))
        print(f"  solution  {'PASS' if ok else 'FAIL'}  ({dt:.1f}s / limit {limit:.0f}s)")
        if not ok:
            errors.append(f"{pid}: reference solution fails\n{tail}")
        elif dt > limit:
            errors.append(f"{pid}: tests take {dt:.1f}s > timeout_s {limit}")

        ok, _, _ = run_tests(pdir, pdir / "starter.py", fm, args.python)
        print(f"  starter   {'passes (BAD)' if ok else 'fails (good)'}")
        if ok:
            errors.append(f"{pid}: starter passes the tests")

        mutants = sorted((pdir / "mutants").glob("*.py")) if (pdir / "mutants").is_dir() else []
        if not mutants:
            errors.append(f"{pid}: no mutants/ (add plausible wrong solutions)")
        for m in mutants:
            ok, _, _ = run_tests(pdir, m, fm, args.python)
            print(f"  mutant    {m.name:<32} {'SURVIVED (tests too weak)' if ok else 'killed'}")
            if ok:
                errors.append(f"{pid}: mutant {m.name} passes all tests")

    print("\n" + ("=" * 60))
    if errors:
        print(f"{len(errors)} problem(s):")
        for e in errors:
            print(" -", e)
        return 1
    print("Pack is valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
