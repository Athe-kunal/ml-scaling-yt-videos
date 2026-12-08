# PaperForge

Local LeetCode-style practice for ML paper implementations. This copy lives in the repo so the drills are
standalone. Packs live next to their lesson in `<topic>/paperforge-packs/` (format: `docs/pack-format.md`).

## Start
From the repo root, one row per pack folder in the Makefile's `DRILLS` table:
```
make nvfp4-drills            # UI on http://127.0.0.1:5175, runner on :8766
make nvfp4-drills-validate   # solution passes, starter and every mutant fail
```
`start.sh` makes `.venv` with `uv sync` (torch, numpy, pytest, fastapi, uvicorn, pyyaml) and runs `npm ci` in
`app/` the first time. Needs uv and Node. For `mpi` problems: `uv sync --extra mpi` and Open MPI.
The Monaco editor loads from the jsDelivr CDN, so the first load needs internet.

## Keys
Cmd+Enter run, Cmd+Shift+Enter submit, Cmd+S save. Attempts autosave to `<pack>/attempts/<problem>/`.

## Runner API
`GET /api/packs`, `GET /api/packs/{pack}`, `GET .../problems/{pid}`, `GET .../solution`,
`PUT .../attempt`, `POST .../run`, `POST .../submit`.
No sandboxing beyond a timeout; bound to 127.0.0.1.
