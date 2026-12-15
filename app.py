import logging
import os
import sys
import threading
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("kestrel")


def prepare_cache() -> None:
    # The embedding model is cached under the home directory. If that isn't
    # writable (some hosts), keep the download in /tmp instead.
    cache = Path.home() / ".cache"
    try:
        cache.mkdir(parents=True, exist_ok=True)
        probe = cache / ".kestrel_write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError:
        fallback = Path("/tmp/kestrel-home")
        fallback.mkdir(parents=True, exist_ok=True)
        os.environ["HOME"] = str(fallback)


prepare_cache()
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from kestrel.config import (
    CORPUS_PATH,
    GLOBAL_LIMIT,
    MAX_QUESTION_CHARS,
    RATE_LIMIT,
    RATE_WINDOW_SECONDS,
    model_ready,
)
from kestrel.graph import answer_question, configure
from kestrel.retriever import corpus_count, search_hits

# Count the corpus here, but do not load the embedding model. Chroma's import
# checks sqlite and pulls a large native stack, and that crashed the host
# function before the page could render.
try:
    CHUNK_COUNT = corpus_count(CORPUS_PATH)
except RuntimeError as exc:
    print(f"error: {exc}", file=sys.stderr)
    raise SystemExit(1) from exc


def search(query: str) -> list[dict]:
    return search_hits(CORPUS_PATH, query)


configure(search)

app = FastAPI()
PAGE = (Path(__file__).resolve().parent / "templates" / "index.html").read_text(encoding="utf-8")

_ask_lock = threading.Lock()
_ip_hits: dict[str, list[float]] = {}
_global_hits: list[float] = []


class HistoryTurn(BaseModel):
    role: str = ""
    text: str = ""


class ChatIn(BaseModel):
    question: str = Field(max_length=MAX_QUESTION_CHARS)
    history: list[HistoryTurn] = []


def _prune(times: list[float], now: float) -> list[float]:
    return [stamp for stamp in times if now - stamp < RATE_WINDOW_SECONDS]


def allow(ip: str) -> bool:
    global _global_hits
    now = time.time()
    _global_hits = _prune(_global_hits, now)
    bucket = _prune(_ip_hits.get(ip, []), now)
    if len(_global_hits) >= GLOBAL_LIMIT or len(bucket) >= RATE_LIMIT:
        _ip_hits[ip] = bucket
        return False
    bucket.append(now)
    _global_hits.append(now)
    _ip_hits[ip] = bucket
    return True


def client_ip(request: Request) -> str:
    if request.client is None:
        return "unknown"
    return request.client.host or "unknown"


def redacted(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    key = os.environ.get("GROQ_API_KEY", "")
    if key:
        text = text.replace(key, "[redacted]")
    return text[:500]


@app.exception_handler(RequestValidationError)
async def bad_request(request: Request, exc: RequestValidationError):
    return JSONResponse(
        {"error": f"Send a question up to {MAX_QUESTION_CHARS} characters."},
        status_code=400,
    )


@app.get("/")
def home():
    return HTMLResponse(PAGE)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "chunks": CHUNK_COUNT,
        "model_ready": model_ready(),
    }


@app.get("/api/status")
def status():
    return health()


def run_chat(body: ChatIn, request: Request):
    if request.headers.get("x-kestrel") != "1":
        return JSONResponse(
            {"error": "This chat only accepts requests from the page."},
            status_code=400,
        )

    question = body.question.strip()
    if not question:
        return JSONResponse({"error": "Ask a question about the Kestrel docs."}, status_code=400)
    if not model_ready():
        return JSONResponse(
            {"error": "GROQ_API_KEY is not set. Add it in the environment and try again."},
            status_code=503,
        )

    ip = client_ip(request)
    if not allow(ip):
        return JSONResponse(
            {"error": "Too many questions in a short time. Wait a few minutes and try again."},
            status_code=429,
        )

    history = []
    for turn in body.history[-6:]:
        history.append({
            "role": turn.role,
            "text": turn.text[:MAX_QUESTION_CHARS],
        })

    try:
        with _ask_lock:
            result = answer_question(question, history=history)
    except Exception as exc:
        # Log the real error. Never send exception text to the browser.
        log.error("answer failed: %s", redacted(exc))
        return JSONResponse(
            {"error": "Something went wrong while answering. Try again in a moment."},
            status_code=502,
        )

    return {
        "verdict": result.get("verifier_verdict") or "",
        "citations": result.get("citations") or [],
        "answer": result.get("final_answer") or "",
    }


@app.post("/chat")
def chat(body: ChatIn, request: Request):
    return run_chat(body, request)


@app.post("/api/chat")
def api_chat(body: ChatIn, request: Request):
    return run_chat(body, request)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
