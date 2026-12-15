import json
import logging
from pathlib import Path

import numpy as np

from kestrel.config import TOP_K

log = logging.getLogger(__name__)

_rows: list[dict] | None = None
_vectors: np.ndarray | None = None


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


def corpus_count(path: Path) -> int:
    return len(load_corpus(path))


def _index(path: Path) -> tuple[list[dict], np.ndarray]:
    global _rows, _vectors
    if _rows is not None and _vectors is not None:
        return _rows, _vectors

    # Imported here so opening the page does not load the model.
    from kestrel.embed import embed_texts

    rows = load_corpus(path)
    vectors = embed_texts([str(row["text"]) for row in rows])
    if len(vectors) == 0:
        raise RuntimeError(
            "The search index is empty after reading the corpus. Refusing to continue."
        )
    _rows = rows
    _vectors = vectors
    log.info("indexed %s chunks from %s", len(rows), path)
    return rows, vectors


def _format(row: dict) -> str:
    return (
        "--- CHUNK START ---\n"
        f"Chunk ID: {row.get('chunk_id')}\n"
        f"Title: {row.get('title')}\n"
        f"Published: {row.get('published')}\n"
        f"Content: {row.get('text')}\n"
        "--- CHUNK END ---"
    )


def search_docs(path: Path, query: str, k: int = TOP_K) -> str:
    rows, vectors = _index(path)
    from kestrel.embed import embed_texts

    query_vec = embed_texts([query])[0]
    scores = vectors @ query_vec
    order = np.argsort(-scores)[:k]
    return "\n\n".join(_format(rows[int(i)]) for i in order)
