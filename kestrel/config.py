import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent

# Local runs can keep the key in .env. The file is not committed.
load_dotenv(ROOT / ".env")

CORPUS_PATH = Path(os.getenv("KESTREL_CORPUS", str(ROOT / "corpus.jsonl")))

GROQ_MODEL = "openai/gpt-oss-120b"
TOP_K = 5
# Hybrid search looks at every chunk, then keeps this many.
RETRIEVE_K = 5

# A public link can call Groq, so the server counts calls itself.
MAX_QUESTION_CHARS = 800
IP_LIMIT = 5
IP_WINDOW_SECONDS = 60
DAILY_CAP = 300
DAY_SECONDS = 24 * 60 * 60
HISTORY_TURNS = 6
HISTORY_CHARS = 500


def hybrid_alpha() -> float:
    """Weight on the vector score. The rest goes to BM25. 1.0 is vectors only."""
    raw = os.getenv("KESTREL_HYBRID_ALPHA", "0.7")
    try:
        value = float(raw)
    except ValueError:
        return 0.7
    if value < 0 or value > 1:
        return 0.7
    return value


def groq_api_key() -> str:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it in the environment and try again."
        )
    return key


def model_ready() -> bool:
    return bool(os.getenv("GROQ_API_KEY", "").strip())
