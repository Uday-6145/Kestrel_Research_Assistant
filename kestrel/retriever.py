import json
import logging
import math
from pathlib import Path

import numpy as np

from kestrel.config import RETRIEVE_K, hybrid_alpha

log = logging.getLogger(__name__)

# Standard BM25 knobs. k1 saturates term frequency. b penalises long chunks.
BM25_K1 = 1.5
BM25_B = 0.75

_rows: list[dict] | None = None
_vectors: np.ndarray | None = None
_doc_tokens: list[list[str]] | None = None
_doc_freq: dict[str, int] | None = None
_avgdl: float = 0.0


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


def tokenize(text: str) -> list[str]:
    words = []
    current = []
    for ch in text.lower():
        if ch.isalnum():
            current.append(ch)
        elif current:
            words.append("".join(current))
            current = []
    if current:
        words.append("".join(current))
    return words


def _index(path: Path):
    global _rows, _vectors, _doc_tokens, _doc_freq, _avgdl
    if _rows is not None and _vectors is not None and _doc_tokens is not None and _doc_freq is not None:
        return _rows, _vectors, _doc_tokens, _doc_freq, _avgdl

    # Imported here so opening the page does not load the model.
    from kestrel.embed import embed_texts

    rows = load_corpus(path)
    vectors = embed_texts([str(row["text"]) for row in rows])
    if len(vectors) == 0:
        raise RuntimeError(
            "The search index is empty after reading the corpus. Refusing to continue."
        )

    doc_tokens = []
    doc_freq: dict[str, int] = {}
    for row in rows:
        tokens = tokenize(str(row["text"]))
        doc_tokens.append(tokens)
        for term in set(tokens):
            doc_freq[term] = doc_freq.get(term, 0) + 1
    total = 0
    for tokens in doc_tokens:
        total += len(tokens)
    avgdl = total / len(doc_tokens)

    _rows = rows
    _vectors = vectors
    _doc_tokens = doc_tokens
    _doc_freq = doc_freq
    _avgdl = avgdl
    log.info("indexed %s chunks from %s", len(rows), path)
    return rows, vectors, doc_tokens, doc_freq, avgdl


def bm25_scores(query: str, doc_tokens: list[list[str]], doc_freq: dict[str, int], avgdl: float) -> np.ndarray:
    n_docs = len(doc_tokens)
    scores = np.zeros(n_docs, dtype=np.float32)
    for term in tokenize(query):
        n_q = doc_freq.get(term, 0)
        if n_q == 0:
            continue
        idf = math.log(1 + (n_docs - n_q + 0.5) / (n_q + 0.5))
        for i, tokens in enumerate(doc_tokens):
            tf = tokens.count(term)
            if tf == 0:
                continue
            dl = len(tokens) or 1
            denom = tf + BM25_K1 * (1 - BM25_B + BM25_B * dl / avgdl)
            scores[i] += idf * (tf * (BM25_K1 + 1)) / denom
    return scores


def stretch(scores: np.ndarray) -> np.ndarray:
    low = float(scores.min())
    high = float(scores.max())
    if high - low < 1e-9:
        return np.zeros_like(scores)
    return (scores - low) / (high - low)


def _format(row: dict) -> str:
    return (
        "--- CHUNK START ---\n"
        f"Chunk ID: {row.get('chunk_id')}\n"
        f"Title: {row.get('title')}\n"
        f"Published: {row.get('published')}\n"
        f"Content: {row.get('text')}\n"
        "--- CHUNK END ---"
    )


def search_hits(path: Path, query: str, k: int = RETRIEVE_K) -> list[dict]:
    rows, vectors, doc_tokens, doc_freq, avgdl = _index(path)
    from kestrel.embed import embed_texts

    query_vec = embed_texts([query])[0]
    # Vectors are already unit length, so the dot product is cosine similarity.
    cosine = vectors @ query_vec
    lexical = bm25_scores(query, doc_tokens, doc_freq, avgdl)
    alpha = hybrid_alpha()
    mixed = alpha * stretch(cosine) + (1 - alpha) * stretch(lexical)
    order = np.argsort(-mixed)[:k]

    hits = []
    for i in order:
        row = rows[int(i)]
        hits.append({
            "chunk_id": str(row.get("chunk_id") or ""),
            "title": str(row.get("title") or ""),
            "published": str(row.get("published") or ""),
            "text": str(row.get("text") or ""),
        })
    return hits


def search_docs(path: Path, query: str, k: int = RETRIEVE_K) -> str:
    return "\n\n".join(_format(hit) for hit in search_hits(path, query, k))
