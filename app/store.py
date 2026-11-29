"""Vector store persistence: a FAISS index + a JSON file of chunk metadata."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss

INDEX_FILE = "index.faiss"
CHUNKS_FILE = "chunks.json"
META_FILE = "meta.json"


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str  # file name the chunk came from
    page: int  # 1-based page number


def save_store(directory: Path, index: faiss.Index, chunks: list[Chunk], embedding_model: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(directory / INDEX_FILE))
    (directory / CHUNKS_FILE).write_text(json.dumps([asdict(c) for c in chunks], ensure_ascii=False))
    (directory / META_FILE).write_text(
        json.dumps({"embedding_model": embedding_model, "dimension": index.d, "count": index.ntotal})
    )


def load_store(directory: Path, expected_model: str) -> tuple[faiss.Index, list[Chunk]]:
    index_path = directory / INDEX_FILE
    if not index_path.exists():
        raise FileNotFoundError(
            f"No vector store at {directory}. Build it first: python -m app.ingest <file.pdf>"
        )

    meta = json.loads((directory / META_FILE).read_text())
    # Querying with a different model than the one used to index silently returns garbage.
    if meta["embedding_model"] != expected_model:
        raise ValueError(
            f"Index was built with '{meta['embedding_model']}' but EMBEDDING_MODEL is "
            f"'{expected_model}'. Re-run ingestion."
        )

    index = faiss.read_index(str(index_path))
    chunks = [Chunk(**c) for c in json.loads((directory / CHUNKS_FILE).read_text())]
    if index.ntotal != len(chunks):
        raise ValueError("Index and chunk metadata are out of sync. Re-run ingestion.")
    return index, chunks
