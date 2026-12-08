#!/usr/bin/env bash
# Starts the PaperForge runner (8765) and the frontend (5173) from this folder.
# Override with PAPERFORGE_RUNNER_PORT / PAPERFORGE_APP_PORT; PAPERFORGE_PACKS picks the pack folder.
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || uv sync --quiet
[ -d app/node_modules ] || (cd app && npm ci)
.venv/bin/python runner/server.py & RUNNER=$!
(cd app && npx vite) & APP=$!
trap 'kill $RUNNER $APP 2>/dev/null; pkill -P $APP 2>/dev/null; exit 0' INT TERM EXIT
sleep 2
echo; echo "PaperForge:  http://127.0.0.1:${PAPERFORGE_APP_PORT:-5173}  (packs: ${PAPERFORGE_PACKS:-packs/})"; echo
wait
