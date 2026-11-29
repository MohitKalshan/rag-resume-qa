#!/usr/bin/env bash
# One-command launcher: venv -> deps -> index -> API + Streamlit.
# Usage (from this folder):  ./run.sh
set -euo pipefail
cd "$(dirname "$0")"

PDF="${PDF:-../Rhea_resume.pdf}"

# 1. Virtual environment + dependencies (only installs on first run / when requirements change)
if [ ! -d .venv ]; then
  echo "→ Creating virtual environment"
  python3 -m venv .venv
fi
source .venv/bin/activate
if [ ! -f .venv/.installed ] || [ requirements.txt -nt .venv/.installed ]; then
  echo "→ Installing dependencies (first run downloads PyTorch, give it a few minutes)"
  pip install -q --upgrade pip
  pip install -q -r requirements.txt
  touch .venv/.installed
fi

# 2. API key
if [ ! -f .env ] || ! grep -q '^COHERE_API_KEY=.\+' .env || grep -q 'your-key-here' .env; then
  cp -n .env.example .env 2>/dev/null || true
  echo "✗ Add your Cohere key to $(pwd)/.env  (COHERE_API_KEY=...), then run ./run.sh again."
  exit 1
fi

# 3. Build the index if it doesn't exist yet
if [ ! -f vector_store/index.faiss ]; then
  echo "→ Indexing $PDF"
  python -m app.ingest "$PDF"
fi

# 4. Start the API in the background; stop it when this script exits
export RAG_API_URL="http://127.0.0.1:8000"   # puts the UI in API mode
echo "→ Starting API on http://127.0.0.1:8000"
uvicorn app.main:app --port 8000 --log-level warning &
API_PID=$!
trap 'kill $API_PID 2>/dev/null' EXIT

for _ in $(seq 1 60); do
  curl -sf http://127.0.0.1:8000/health >/dev/null && break
  kill -0 $API_PID 2>/dev/null || { echo "✗ API failed to start (see errors above)"; exit 1; }
  sleep 1
done

# 5. Streamlit in the foreground (Ctrl+C stops both)
echo "→ Opening the chat UI on http://localhost:8501"
streamlit run frontend/streamlit_app.py
