import json
import logging
import os
from pathlib import Path

# Chroma posts a startup ping unless this is set before it is imported.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")

import chromadb
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from kestrel.config import TOP_K

log = logging.getLogger(__name__)

# ONNX copy of all-MiniLM-L6-v2. Same model as sentence-transformers, without
# the PyTorch wheel, which is too large for the host. Top-5 chunk ids on this
# corpus matched the sentence-transformers run.
EMBEDDING = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])


def load_corpus(path: Path) -> list[dict]:
    if not path.is_file():
        raise RuntimeError(
            f"Corpus file not found at {path}. Add corpus.jsonl and start again."
        )

    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Corpus line {line_no} is not valid JSON.") from exc
            text = str(item.get("text") or "").strip()
            chunk_id = str(item.get("chunk_id") or "").strip()
            if not text or not chunk_id:
                continue
            rows.append(item)

    if not rows:
        raise RuntimeError(
            f"Corpus file {path} has no chunks. Refusing to index a placeholder."
        )

    ids = [str(row["chunk_id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Corpus has duplicate chunk_id values.")
    return rows


def build_collection(path: Path):
    rows = load_corpus(path)
    client = chromadb.EphemeralClient()
    collection = client.create_collection(
        name="kestrel_docs",
        embedding_function=EMBEDDING,
    )
    collection.add(
        ids=[str(row["chunk_id"]) for row in rows],
        documents=[str(row["text"]) for row in rows],
        metadatas=[
            {
                "chunk_id": str(row["chunk_id"]),
                "doc_id": str(row.get("doc_id") or ""),
                "title": str(row.get("title") or ""),
                "category": str(row.get("category") or ""),
                "published": str(row.get("published") or ""),
                "version": str(row.get("version") or ""),
            }
            for row in rows
        ],
    )
    count = collection.count()
    if count == 0:
        raise RuntimeError(
            "Chroma index is empty after reading the corpus. Refusing to continue."
        )
    log.info("indexed %s chunks from %s", count, path)
    return collection


def search_docs(collection, query: str, k: int = TOP_K) -> str:
    found = collection.query(query_texts=[query], n_results=k)
    documents = (found.get("documents") or [[]])[0] or []
    metadatas = (found.get("metadatas") or [[]])[0] or []
    blocks = []
    for doc, meta in zip(documents, metadatas):
        meta = meta or {}
        blocks.append(
            "--- CHUNK START ---\n"
            f"Chunk ID: {meta.get('chunk_id')}\n"
            f"Title: {meta.get('title')}\n"
            f"Published: {meta.get('published')}\n"
            f"Content: {doc}\n"
            "--- CHUNK END ---"
        )
    return "\n\n".join(blocks)
