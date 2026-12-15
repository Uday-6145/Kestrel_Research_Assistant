import hashlib
import logging
import os
import tarfile
from pathlib import Path

import httpx
import numpy as np

log = logging.getLogger(__name__)

# Same ONNX all-MiniLM-L6-v2 build Chroma ships. Cached under /tmp because the
# host filesystem outside /tmp is read-only.
MODEL_URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
MODEL_SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
MODEL_DIR = Path(os.environ.get("KESTREL_MODEL_DIR", "/tmp/kestrel-model"))

_session = None
_tokenizer = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _ensure_model() -> Path:
    folder = MODEL_DIR / "onnx"
    model = folder / "model.onnx"
    tokenizer = folder / "tokenizer.json"
    if model.is_file() and tokenizer.is_file():
        return folder

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    archive = MODEL_DIR / "onnx.tar.gz"
    if not archive.is_file() or _sha256(archive) != MODEL_SHA256:
        log.info("downloading embedding model")
        with httpx.stream("GET", MODEL_URL, follow_redirects=True, timeout=120) as resp:
            resp.raise_for_status()
            with archive.open("wb") as handle:
                for chunk in resp.iter_bytes():
                    handle.write(chunk)
        if _sha256(archive) != MODEL_SHA256:
            archive.unlink(missing_ok=True)
            raise RuntimeError("Embedding model download failed the checksum check.")

    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(path=MODEL_DIR, filter="data")
    if not model.is_file():
        raise RuntimeError("Embedding model archive did not contain model.onnx.")
    return folder


def _runtime():
    global _session, _tokenizer
    if _session is not None and _tokenizer is not None:
        return _session, _tokenizer

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import onnxruntime as ort
    from tokenizers import Tokenizer

    folder = _ensure_model()
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding(pad_id=0, pad_token="[PAD]", length=256)
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    # The host kills a function that spikes past about a gigabyte.
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    session = ort.InferenceSession(
        str(folder / "model.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    _session = session
    _tokenizer = tokenizer
    return session, tokenizer


def embed_texts(texts: list[str]) -> np.ndarray:
    session, tokenizer = _runtime()
    batches = []
    # Small batches keep the activation memory down on the host.
    step = 8
    for start in range(0, len(texts), step):
        chunk = texts[start : start + step]
        encoded = [tokenizer.encode(text) for text in chunk]
        input_ids = np.array([item.ids for item in encoded], dtype=np.int64)
        attention = np.array([item.attention_mask for item in encoded], dtype=np.int64)
        hidden = session.run(
            None,
            {
                "input_ids": input_ids,
                "attention_mask": attention,
                "token_type_ids": np.zeros_like(input_ids),
            },
        )[0]
        mask = np.expand_dims(attention, -1)
        summed = np.sum(hidden * mask, axis=1)
        counts = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
        batches.append(summed / counts)
    vectors = np.vstack(batches)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1e-12
    return (vectors / norms).astype(np.float32)
