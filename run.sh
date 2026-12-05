#!/bin/sh
# One-command local run (without Docker): API on :8000, dashboard on :8501.
set -e
cd "$(dirname "$0")"
sh scripts/startup.sh
# one OpenMP thread per request: avoids oversubscription when serving single rows
OMP_NUM_THREADS=1 python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 &
API_PID=$!
trap 'kill $API_PID' EXIT INT TERM
until python -c "import httpx;httpx.get('http://127.0.0.1:8000/api/v1/health').raise_for_status()" 2>/dev/null; do
  kill -0 $API_PID || exit 1
  sleep 1
done
python -m streamlit run frontend/app.py --server.port 8501
