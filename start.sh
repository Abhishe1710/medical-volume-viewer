#!/usr/bin/env bash
# Starts the FastAPI backend, waits until it is healthy, then serves the Next.js frontend.
set -euo pipefail
cd "$(dirname "$0")"

(cd backend && exec uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log) &
backend=$!

for _ in $(seq 1 120); do
  if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=2)" 2>/dev/null; then
    break
  fi
  kill -0 "$backend" 2>/dev/null || { echo "Backend exited during startup." >&2; exit 1; }
  sleep 1
done

(cd frontend && exec node server.js) &
frontend=$!

trap 'kill "$backend" "$frontend" 2>/dev/null || true' TERM INT
wait -n "$backend" "$frontend"
status=$?
kill "$backend" "$frontend" 2>/dev/null || true
exit "$status"
