"""Offline step: PDF(s) -> chunks -> embeddings -> FAISS index on disk.

Usage:
    python -m app.ingest Rhea_resume.pdf [more.pdf ...]
"""

import argparse
import logging
from pathlib import Path
from typing import BinaryIO

import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from app.config import Settings, get_settings
from app.store import Chunk, save_store

logger = logging.getLogger(__name__)


def load_chunks(
    documents: list[tuple[str, Path | BinaryIO]], chunk_size: int, chunk_overlap: int
) -> list[Chunk]:
    """documents: (display name, path or file-like object) pairs."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: list[Chunk] = []
    for name, source in documents:
        reader = PdfReader(source)
        for page_no, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            for piece in splitter.split_text(text):
                chunks.append(Chunk(text=piece, source=name, page=page_no))
    return chunks


def embed_chunks(model: SentenceTransformer, chunks: list[Chunk], progress: bool = False) -> np.ndarray:
    # Batch encode (one call, not one per chunk) and L2-normalise so inner product == cosine.
    return model.encode(
        [c.text for c in chunks],
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=progress,
    ).astype(np.float32)


def build_index(pdf_paths: list[Path], settings: Settings) -> int:
    chunks = load_chunks([(p.name, p) for p in pdf_paths], settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise ValueError("No text extracted. Is the PDF scanned (image-only)? It would need OCR.")

    model = SentenceTransformer(settings.embedding_model)
    embeddings = embed_chunks(model, chunks, progress=True)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    save_store(settings.vector_store_dir, index, chunks, settings.embedding_model)
    return len(chunks)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Build the vector store from PDFs.")
    parser.add_argument("pdfs", nargs="+", type=Path)
    args = parser.parse_args()

    missing = [p for p in args.pdfs if not p.exists()]
    if missing:
        parser.error(f"File(s) not found: {', '.join(map(str, missing))}")

    settings = get_settings()
    count = build_index(args.pdfs, settings)
    logger.info("Indexed %d chunks into %s", count, settings.vector_store_dir)


if __name__ == "__main__":
    main()
