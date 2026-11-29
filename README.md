# Document Q&A API (FastAPI + FAISS + Cohere)

## Quick start
```bash
cp .env.example .env     # add your COHERE_API_KEY
PDF=path/to/document.pdf ./run.sh
```
`run.sh` creates a venv, installs dependencies, builds the index on first run, then starts the API and the Streamlit UI.

## Manual setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add your COHERE_API_KEY
```

## 1. Build the index (once, or whenever the PDF changes)
```bash
python -m app.ingest Rhea_resume.pdf
```

## 2. Run the API
```bash
uvicorn app.main:app --reload
```
Interactive docs: http://127.0.0.1:8000/docs

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Give education details of Rhea"}'
```

## 3. Run the chat UI (second terminal)
```bash
streamlit run frontend/streamlit_app.py
```
Opens http://localhost:8501. Point it at another API with `RAG_API_URL=https://... streamlit run ...`,
or change the URL in the sidebar.

## Deploy to Streamlit Community Cloud
1. New app → repo `MohitKalshan/rag-resume-qa`, branch `main`,
   **main file path `frontend/streamlit_app.py`**.
2. Deploy. With no `RAG_API_URL` set, the app runs in **embedded mode**: each visitor
   pastes their own Cohere API key and uploads a PDF. Both stay in their browser
   session only (nothing is stored), and the PDF is indexed in memory.
3. Optional: to pay for visitors' usage yourself, add a fallback key under
   Settings → Secrets (`COHERE_API_KEY = "your-key"`, quotes required). A visitor's own
   key always takes priority.

To point the UI at a hosted API instead, add `RAG_API_URL = "https://..."` to the secrets.

## Tests
```bash
pytest -q
```

## Layout
```
app/
  config.py   settings from env / .env
  store.py    save/load FAISS index + chunk metadata
  ingest.py   CLI: PDF -> chunks -> embeddings -> index
  rag.py      retrieval + Cohere generation (loaded once at startup)
  main.py     FastAPI app, schemas, routes
frontend/
  streamlit_app.py   chat UI (talks to the API over HTTP)
  style.css          design layer
.streamlit/config.toml   theme
tests/
```
