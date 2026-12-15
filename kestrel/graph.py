import logging
import time
import uuid
from typing import Callable

from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from kestrel.config import (
    GROQ_MODEL,
    HISTORY_CHARS,
    HISTORY_TURNS,
    MAX_QUESTION_CHARS,
    groq_api_key,
)
from kestrel.nodes import KestrelState, make_nodes

log = logging.getLogger(__name__)

_llm = None
_agent = None
_search: Callable[[str], list] | None = None


def get_llm() -> ChatGroq:
    global _llm
    if _llm is None:
        # max_retries=0 so the SDK does not also retry 400 or 401.
        # nodes.call_model retries 429 and 5xx only.
        _llm = ChatGroq(
            api_key=groq_api_key(),
            model=GROQ_MODEL,
            temperature=0.0,
            max_retries=0,
        )
    return _llm


def configure(search: Callable[[str], list]) -> None:
    global _search, _agent
    _search = search
    _agent = None


def route_name(state: KestrelState) -> str:
    return state["route"]


def build_graph(get_model: Callable, search: Callable[[str], list]):
    nodes = make_nodes(get_model, search)
    builder = StateGraph(KestrelState)
    builder.add_node("router", nodes["router"])
    builder.add_node("direct_reply", nodes["direct_reply"])
    builder.add_node("retriever", nodes["retriever"])
    builder.add_node("verifier", nodes["verifier"])
    builder.add_node("synthesizer", nodes["synthesizer"])

    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        route_name,
        {"direct_reply": "direct_reply", "research": "retriever"},
    )
    builder.add_edge("retriever", "verifier")
    builder.add_edge("verifier", "synthesizer")
    builder.add_edge("synthesizer", END)
    builder.add_edge("direct_reply", END)
    return builder.compile(checkpointer=MemorySaver())


def get_agent():
    global _agent
    if _search is None:
        raise RuntimeError("The document index is not ready.")
    if _agent is None:
        _agent = build_graph(get_llm, _search)
    return _agent


def history_messages(history: list[dict] | None, question: str) -> list[tuple[str, str]]:
    messages = []
    for turn in (history or [])[-HISTORY_TURNS:]:
        role = str(turn.get("role") or "").strip().lower()
        if role not in ("user", "assistant"):
            continue
        text = plain_text(str(turn.get("text") or ""), HISTORY_CHARS)
        if text:
            messages.append((role, text))
    messages.append(("user", plain_text(question, MAX_QUESTION_CHARS)))
    return messages


def plain_text(value: str, limit: int) -> str:
    """Keep the characters a person typed. Drop control characters."""
    kept = []
    for ch in value:
        if ch in ("\n", "\t") or ord(ch) >= 32:
            kept.append(ch)
    return "".join(kept).strip()[:limit]


def answer_question(question: str, history: list[dict] | None = None, thread_id: str | None = None) -> dict:
    state = {
        "question": question,
        "standalone_query": question,
        "route": "",
        "retrieved_chunks": "",
        "hits": [],
        "verifier_verdict": "",
        "verifier_reasoning": "",
        "citations": [],
        "final_answer": "",
        "messages": history_messages(history, question),
    }
    config = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}
    started = time.perf_counter()
    result = get_agent().invoke(state, config)
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    log.info(
        "route=%s verdict=%s citations=%d ms=%d",
        result.get("route"),
        result.get("verifier_verdict"),
        len(result.get("citations") or []),
        elapsed_ms,
    )
    result["latency_ms"] = elapsed_ms
    return result
