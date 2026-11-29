"""Streamlit chat UI for document Q&A.

Two backends, chosen at startup:
  * API mode       RAG_API_URL is set (run.sh sets it) -> calls the FastAPI service.
  * Embedded mode  no RAG_API_URL (e.g. Streamlit Community Cloud) -> the visitor uploads
                   a PDF, it's indexed in memory for their session, and Cohere is called directly.
                   Visitors paste their own Cohere key (kept in their session only);
                   a COHERE_API_KEY secret, if set, is used only when they haven't.

    streamlit run frontend/streamlit_app.py
"""

import html
import io
import os
import sys
from pathlib import Path

import httpx
import streamlit as st

# `streamlit run frontend/...` puts frontend/ on sys.path, not the repo root; `app` lives there.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _load_fresh(*names: str) -> None:
    """Import app modules, reloading any whose source changed since it was loaded.

    Streamlit only re-executes this script on a code change; modules it imports stay
    cached in sys.modules. On Community Cloud a git push updates the files without
    restarting the process, so new UI code would otherwise meet old `app.*` modules.
    Order matters: dependencies first, so `from app.x import y` picks up fresh names.
    """
    import importlib

    for name in names:
        module = sys.modules.get(name)
        if module is None:
            module = importlib.import_module(name)
        elif getattr(module, "_loaded_mtime", None) != os.path.getmtime(module.__file__):
            # Untagged (imported by an older deploy) or edited since: reload it.
            module = importlib.reload(module)
        module._loaded_mtime = os.path.getmtime(module.__file__)


_load_fresh("app.config")
from app.config import CHAT_MODELS  # noqa: E402  (plain dict, no heavy imports)

API_URL = os.getenv("RAG_API_URL", "").rstrip("/")
MODE = "api" if API_URL else "embedded"
MAX_UPLOAD_MB = 10

SUGGESTIONS = [
    ("Education", "Summarise the education details in this document"),
    ("Skills", "What technical skills are listed?"),
    ("Experience", "Summarise the work and project experience"),
    ("Coursework", "Which relevant courses are mentioned?"),
]
NOT_FOUND = "I couldn't find anything relevant to that in the document. Please ask a relevant question."

st.set_page_config(
    page_title="Ask the Résumé",
    page_icon="◐",
    layout="centered",
    initial_sidebar_state="collapsed",
)


# ---------- Styling ----------

def inject_css() -> None:
    css = (Path(__file__).parent / "style.css").read_text()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ---------- API backend ----------

@st.cache_resource
def get_client(base_url: str) -> httpx.Client:
    # Fail fast when the API is down (connect=3s), but give the LLM time to answer.
    return httpx.Client(base_url=base_url, timeout=httpx.Timeout(60.0, connect=3.0))


@st.cache_data(ttl=10, show_spinner=False)
def api_is_up(base_url: str) -> bool:
    try:
        return get_client(base_url).get("/health").status_code == 200
    except httpx.HTTPError:
        return False


def ask_api(question: str, options: dict) -> dict:
    """Returns the API payload, or a dict with an 'error' key that is safe to show the user."""
    try:
        response = get_client(API_URL).post("/query", json={"question": question, **options})
    except httpx.ConnectError:
        return {"error": f"Can't reach the API at {API_URL}. Is `uvicorn app.main:app` running?"}
    except httpx.TimeoutException:
        return {"error": "The API took too long to respond. Try again."}

    if response.status_code == 200:
        return response.json()
    if response.status_code == 502:
        return {"error": "The language model is unavailable right now. Try again in a moment."}
    if response.status_code == 422:
        return {"error": "That question couldn't be processed. Keep it under 1,000 characters."}
    return {"error": f"Unexpected API error ({response.status_code})."}


# ---------- Embedded backend ----------

def _secret_api_key() -> str | None:
    """Find COHERE_API_KEY in st.secrets, at the top level or inside any [section]."""
    try:
        secrets = st.secrets.to_dict()
    except Exception:  # no secrets.toml locally
        return None
    for key, value in secrets.items():
        if key.upper() == "COHERE_API_KEY" and value:
            return str(value)
        if isinstance(value, dict):
            for inner_key, inner in value.items():
                if inner_key.upper() in ("COHERE_API_KEY", "API_KEY") and inner:
                    return str(inner)
    return None


def server_api_key() -> str | None:
    """The app owner's key: env var (.env locally) or Streamlit secrets. Optional."""
    return os.getenv("COHERE_API_KEY") or _secret_api_key()


def load_settings():
    """The visitor's own key wins; the owner's key is only a fallback."""
    from app.config import Settings

    key = st.session_state.get("user_api_key") or server_api_key()
    return Settings(cohere_api_key=key) if key else None


def save_user_key() -> None:
    key = st.session_state.get("api_key_input", "").strip()
    if key:
        st.session_state.user_api_key = key
    st.session_state.api_key_input = ""  # don't keep it in a widget


@st.cache_resource(show_spinner="Loading the embedding model…")
def get_embedder(model_name: str):
    # Shared by every session: ~90 MB, loaded once per server process.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def index_upload(settings, upload) -> None:
    """Build an in-memory index for this visitor's session only."""
    from app.rag import RAGService

    rag = RAGService.from_documents(
        settings,
        get_embedder(settings.embedding_model),
        [(upload.name, io.BytesIO(upload.getvalue()))],
    )
    st.session_state.rag = rag
    st.session_state.doc = {"id": upload.file_id, "name": upload.name, "chunks": len(rag.chunks)}
    st.session_state.messages = []


def ask_embedded(question: str, options: dict) -> dict:
    from app.rag import LLMError, to_payload

    options = dict(options)
    top_k = options.pop("top_k")
    try:
        return to_payload(st.session_state.rag.answer_sync(question, top_k, **options))
    except LLMError as exc:
        text = str(exc).lower()
        if "404" in text or "not found" in text:
            return {"error": "That model isn't available on your key. Pick another one in Advanced settings."}
        if any(s in text for s in ("401", "unauthorized", "invalid api", "invalid token")):
            return {"error": "Cohere rejected that API key. Check it, or remove it in the sidebar and paste a new one."}
        if "429" in text or "rate" in text:
            return {"error": "That key hit Cohere's rate limit (trial keys are limited). Wait a minute and try again."}
        return {"error": "The language model is unavailable right now. Try again in a moment."}


# ---------- Rendering helpers ----------

def hero(ready: bool, status_text: str) -> None:
    css = "status--up" if ready else "status--down"
    st.markdown(
        f"""
        <header class="hero">
          <div class="hero__row"><span class="kicker">Doc / Q&amp;A</span>
            <span class="status {css}"><i></i>{html.escape(status_text)}</span></div>
          <h1>Ask the <mark>résumé</mark></h1>
          <p>Answers come only from the indexed document, with the pages they came from.</p>
        </header>
        """,
        unsafe_allow_html=True,
    )


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    items = []
    for s in sources:
        # Everything here is escaped: excerpts are document text, not trusted HTML.
        items.append(
            f"""<details class="source">
                  <summary>
                    <span class="source__name">{html.escape(s["source"])}</span>
                    <span class="source__meta">p. {int(s["page"])} · {float(s["score"]):.2f}</span>
                  </summary>
                  <p>{html.escape(s["excerpt"])}{"…" if len(s["excerpt"]) >= 200 else ""}</p>
                </details>"""
        )
    st.markdown(
        f'<div class="sources"><div class="sources__label">Sources</div>{"".join(items)}</div>',
        unsafe_allow_html=True,
    )


def render_assistant(message: dict) -> None:
    if message.get("error"):
        st.markdown(
            f'<div class="notice notice--error">{html.escape(message["error"])}</div>',
            unsafe_allow_html=True,
        )
        return
    if not message.get("grounded", True):
        st.markdown(
            f'<div class="notice">{html.escape(message.get("content") or NOT_FOUND)}</div>',
            unsafe_allow_html=True,
        )
        return
    st.markdown(message["content"])  # LLM markdown, rendered WITHOUT unsafe HTML
    render_sources(message.get("sources", []))


THINKING = '<div class="thinking" aria-label="Thinking"><span></span><span></span><span></span></div>'


# ---------- App ----------

inject_css()

st.session_state.setdefault("messages", [])

with st.sidebar:
    st.markdown('<div class="sidebar-title">Settings</div>', unsafe_allow_html=True)
    with st.expander("Advanced settings", icon=":material/tune:"):
        model_label = st.selectbox(
            "Model",
            list(CHAT_MODELS),
            help="Command A: best quality. R7B: fastest and cheapest. Reasoning: thinks before answering (slower).",
        )
        temperature = st.slider(
            "Creativity", 0.0, 1.0, 0.3, 0.05,
            help="Higher gives more varied wording. Keep it low for factual answers from a document.",
        )
        top_k = st.slider(
            "Chunks to retrieve", 1, 8, 3,
            help="How many passages are sent to the model. More context, but more noise and cost.",
        )
        min_similarity = st.slider(
            "Min relevance", 0.0, 1.0, 0.15, 0.05,
            help="Cosine similarity a passage needs to be used. Raise it to drop weak matches; "
            "lower it if reasonable questions come back as 'not found'.",
        )
    options = {
        "top_k": top_k,
        "model": CHAT_MODELS[model_label],
        "temperature": temperature,
        "min_similarity": min_similarity,
    }
    if st.button("New chat", icon=":material/delete:", use_container_width=True, disabled=not st.session_state.messages):
        st.session_state.messages = []
        st.rerun()
    if MODE == "embedded" and st.session_state.get("user_api_key"):
        st.markdown(
            f'<div class="key-chip">Your key ····{html.escape(st.session_state.user_api_key[-4:])}</div>',
            unsafe_allow_html=True,
        )
        if st.button("Remove key", use_container_width=True):
            del st.session_state.user_api_key
            st.rerun()

# Work out whether we can answer questions yet.
settings = None
if MODE == "api":
    ready = api_is_up(API_URL)
    status_text = "Online" if ready else "API offline"
    ask = ask_api
else:
    _load_fresh("app.store", "app.ingest", "app.rag")
    from app.rag import RAGService

    # An index built by an older deploy of the code is a different class: drop it, ask for a re-upload.
    if "rag" in st.session_state and not isinstance(st.session_state.rag, RAGService):
        for stale in ("rag", "doc"):
            st.session_state.pop(stale, None)
        st.session_state.messages = []

    settings = load_settings()
    if settings is not None and "rag" in st.session_state:
        st.session_state.rag.set_api_key(settings.cohere_api_key.get_secret_value())
    ready = settings is not None and "rag" in st.session_state
    if settings is None:
        status_text = "Add API key"
    elif ready:
        status_text = f'{st.session_state.doc["name"]} · {st.session_state.doc["chunks"]} chunks'
    else:
        status_text = "No document"
    ask = ask_embedded

# chat_input is pinned to the bottom wherever it's called; reading it first lets the
# new question render in this same run (so the empty state disappears immediately).
typed = st.chat_input("Ask about education, skills, experience…", disabled=not ready)
prompt = typed or st.session_state.pop("pending", None)

if prompt and ready:
    st.session_state.messages.append({"role": "user", "content": prompt})
else:
    prompt = None

hero(ready, status_text)

# Embedded mode: the document comes from the visitor, and stays in their session.
if MODE == "embedded":
    if settings is None:
        with st.container(key="apikey"):
            st.text_input(
                "Your Cohere API key",
                type="password",
                key="api_key_input",
                on_change=save_user_key,
                placeholder="Paste your key and press Enter",
                help="Free trial keys: dashboard.cohere.com/api-keys. Kept only in this browser "
                "session and sent only to Cohere; never stored or logged.",
            )
            st.markdown(
                '<p class="hint">No key? Get a free trial key at '
                '<a href="https://dashboard.cohere.com/api-keys" target="_blank" rel="noopener">'
                "dashboard.cohere.com</a>. It takes about a minute.</p>",
                unsafe_allow_html=True,
            )
    else:
        with st.container(key="uploader"):
            upload = st.file_uploader(
                "Upload a PDF résumé or document",
                type=["pdf"],
                help=f"Up to {MAX_UPLOAD_MB} MB. It's processed in memory for your session only; "
                "relevant excerpts are sent to Cohere to write the answer.",
            )
        if upload is not None and st.session_state.get("doc", {}).get("id") != upload.file_id:
            if upload.size > MAX_UPLOAD_MB * 1024 * 1024:
                st.markdown(
                    f'<div class="notice notice--error">That file is over {MAX_UPLOAD_MB} MB.</div>',
                    unsafe_allow_html=True,
                )
            else:
                try:
                    with st.spinner("Indexing your document…"):
                        index_upload(settings, upload)
                    st.rerun()
                except ValueError as exc:
                    st.markdown(
                        f'<div class="notice notice--error">{html.escape(str(exc))}</div>',
                        unsafe_allow_html=True,
                    )

if not st.session_state.messages and ready:
    with st.container(key="suggestions"):
        cols = st.columns(2)
        for i, (label, question) in enumerate(SUGGESTIONS):
            if cols[i % 2].button(f"{i + 1:02d} — {label}", key=f"suggest_{i}", use_container_width=True):
                st.session_state.pending = question
                st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            render_assistant(message)

if prompt:
    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown(THINKING, unsafe_allow_html=True)
        result = ask(prompt, options)
        placeholder.empty()

        reply = {
            "role": "assistant",
            "content": result.get("answer") or "",
            "grounded": result.get("grounded", False),
            "sources": result.get("sources", []),
            "error": result.get("error"),
        }
        render_assistant(reply)
    st.session_state.messages.append(reply)
