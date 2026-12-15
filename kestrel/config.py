import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = Path(os.environ.get("KESTREL_CORPUS", ROOT / "corpus.jsonl"))

GROQ_MODEL = "openai/gpt-oss-120b"
TOP_K = 5

# A public link can call Groq, so a single visitor only gets so many questions.
MAX_QUESTION_CHARS = 800
RATE_LIMIT = 30
RATE_WINDOW_SECONDS = 10 * 60
GLOBAL_LIMIT = 80


def groq_api_key() -> str:
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it in the environment and try again."
        )
    return key


def model_ready() -> bool:
    return bool(os.environ.get("GROQ_API_KEY", "").strip())
