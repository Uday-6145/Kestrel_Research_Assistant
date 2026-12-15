import logging
import uuid
from typing import Callable

from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from kestrel.config import GROQ_MODEL, groq_api_key
from kestrel.nodes import KestrelState, make_nodes

log = logging.getLogger(__name__)

_llm = None
_agent = None
_search: Callable[[str], str] | None = None


def get_llm() -> ChatGroq:
    global _llm
    if _llm is None:
        _llm = ChatGroq(
            api_key=groq_api_key(),
            model=GROQ_MODEL,
            temperature=0.0,
            max_retries=5,
        )
    return _llm


def configure(search: Callable[[str], str]) -> None:
    global _search, _agent
    _search = search
    _agent = None


def build_graph(get_model: Callable, search: Callable[[str], str]):
    nodes = make_nodes(get_model, search)
    builder = StateGraph(KestrelState)
    for name, node in nodes.items():
        builder.add_node(name, node)

    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        lambda state: state["route"],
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


def answer_question(question: str, thread_id: str | None = None) -> dict:
    state = {
        "question": question,
        "route": "",
        "retrieved_chunks": "",
        "verifier_verdict": "",
        "verifier_reasoning": "",
        "citations": [],
        "final_answer": "",
        "messages": [],
    }
    config = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}
    result = get_agent().invoke(state, config)
    log.info(
        "route=%s verdict=%s citations=%d",
        result.get("route"),
        result.get("verifier_verdict"),
        len(result.get("citations") or []),
    )
    return result
