import re
import time
from typing import Annotated, Callable, TypedDict

from langgraph.graph.message import add_messages

from kestrel.prompts import (
    DIRECT_REPLY_PROMPT,
    REFUSAL,
    ROUTER_PROMPT,
    SYNTHESIZER_PROMPT,
    VERIFIER_PROMPT,
)

# [chunk_id], [chunk_id (Title)], and the fullwidth forms of both.
CITATION_RE = re.compile(
    r"[\[【]\s*([A-Za-z0-9_\-]+:[0-9]+)(?:\s*\([^\]】]*\))?\s*[\]】]"
)

# Seconds to wait before retrying a 429 or a 5xx. Tests set this to zeros.
RETRY_WAITS = [1, 2, 4, 8]


class KestrelState(TypedDict):
    messages: Annotated[list, add_messages]
    question: str
    standalone_query: str
    route: str
    retrieved_chunks: str
    hits: list
    verifier_verdict: str
    verifier_reasoning: str
    citations: list
    final_answer: str


def message_text(message) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text") or ""))
            else:
                parts.append(str(getattr(block, "text", "") or ""))
        return "".join(parts)
    return str(content or "")


def status_code_of(exc: BaseException) -> int | None:
    code = getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    if isinstance(code, int):
        return code
    return None


def call_model(llm, messages):
    """Call the model. Retry only when Groq is busy (429) or its server fails (5xx)."""
    last_error = None
    attempts = len(RETRY_WAITS) + 1
    for attempt in range(attempts):
        try:
            return llm.invoke(messages)
        except Exception as exc:
            last_error = exc
            code = status_code_of(exc)
            busy = code == 429 or (code is not None and code >= 500)
            if not busy or attempt == attempts - 1:
                raise
            time.sleep(RETRY_WAITS[attempt])
    raise last_error


def parse_router(text: str, original: str) -> tuple[str, str]:
    route = "direct_reply"
    query = original
    saw_route = False
    for line in text.splitlines():
        stripped = line.strip()
        lower = stripped.lower()
        if lower.startswith("route:"):
            saw_route = True
            value = stripped.split(":", 1)[1].strip().lower()
            if "research" in value:
                route = "research"
            else:
                route = "direct_reply"
        elif lower.startswith("query:"):
            value = stripped.split(":", 1)[1].strip()
            if value:
                query = value
    if not saw_route:
        if "research" in text.lower():
            route = "research"
        else:
            route = "direct_reply"
    return route, query


def read_verdict(result: str) -> str:
    if "insufficient_evidence" in result:
        return "insufficient_evidence"
    if "conflicting_evidence" in result:
        return "conflicting_evidence"
    if "partially_supported" in result:
        return "partially_supported"
    return "supported"


def extract_citations(answer: str) -> list[str]:
    found = CITATION_RE.findall(answer)
    unique = []
    for chunk_id in found:
        if chunk_id not in unique:
            unique.append(chunk_id)
    return unique


def format_hits(hits: list[dict]) -> str:
    blocks = []
    for hit in hits:
        blocks.append(
            "--- CHUNK START ---\n"
            f"Chunk ID: {hit.get('chunk_id')}\n"
            f"Title: {hit.get('title')}\n"
            f"Published: {hit.get('published')}\n"
            f"Content: {hit.get('text')}\n"
            "--- CHUNK END ---"
        )
    return "\n\n".join(blocks)


def date_note(hits: list[dict]) -> str:
    """Compare Published dates in code. The model is not the one who picks the newer doc."""
    dated = []
    for hit in hits:
        raw = str(hit.get("published") or "")
        if len(raw) == 8 and raw.isdigit():
            dated.append((raw, hit))
    if len(dated) < 2:
        return "Code check: I could not compare publication dates on the retrieved chunks."
    dated.sort()
    oldest_date, oldest = dated[0]
    newest_date, newest = dated[-1]
    if oldest_date == newest_date:
        return "Code check: the retrieved chunks share the publication date " + oldest_date + "."
    return (
        "Code check: the newest chunk is "
        + str(newest.get("chunk_id"))
        + " published "
        + newest_date
        + ". The oldest is "
        + str(oldest.get("chunk_id"))
        + " published "
        + oldest_date
        + ". Prefer the newer one when they disagree."
    )


def make_nodes(get_llm: Callable, search: Callable[[str], list]) -> dict:
    def router_node(state: KestrelState) -> dict:
        lines = []
        for message in state.get("messages") or []:
            if isinstance(message, tuple):
                role = str(message[0])
                text = str(message[1])
            else:
                role = str(getattr(message, "type", "user"))
                if role == "human":
                    role = "user"
                elif role == "ai":
                    role = "assistant"
                text = message_text(message)
            lines.append(role + ": " + text)
        conversation = "\n".join(lines) if lines else "(no earlier turns)"
        user = "Recent conversation:\n" + conversation + "\n\nLatest message:\n" + state["question"]
        raw = message_text(call_model(get_llm(), [
            ("system", ROUTER_PROMPT),
            ("user", user),
        ]))
        route, query = parse_router(raw, state["question"])
        return {"route": route, "standalone_query": query}

    def direct_reply_node(state: KestrelState) -> dict:
        reply = message_text(call_model(get_llm(), [
            ("system", DIRECT_REPLY_PROMPT),
            ("user", state["question"]),
        ]))
        return {
            "final_answer": reply,
            "verifier_verdict": "supported",
            "verifier_reasoning": "Conversational reply; no documents required.",
            "citations": [],
        }

    def retriever_node(state: KestrelState) -> dict:
        query = state.get("standalone_query") or state["question"]
        hits = search(query)
        return {"retrieved_chunks": format_hits(hits), "hits": hits}

    def verifier_node(state: KestrelState) -> dict:
        prompt = (
            f"Question: {state.get('standalone_query') or state['question']}\n\n"
            f"Retrieved Evidence:\n{state['retrieved_chunks']}\n\n"
            "Evaluate the evidence and provide VERDICT and REASONING:"
        )
        result = message_text(call_model(get_llm(), [
            ("system", VERIFIER_PROMPT),
            ("user", prompt),
        ]))
        return {
            "verifier_verdict": read_verdict(result),
            "verifier_reasoning": result,
        }

    def synthesizer_node(state: KestrelState) -> dict:
        # insufficient_evidence never reaches the model. The refusal is fixed text.
        if state["verifier_verdict"] == "insufficient_evidence":
            return {"final_answer": REFUSAL, "citations": []}

        note = ""
        if state["verifier_verdict"] == "conflicting_evidence":
            note = date_note(state.get("hits") or [])

        prompt = (
            f"User Question: {state.get('standalone_query') or state['question']}\n\n"
            f"Critic Verdict: {state['verifier_verdict']}\n"
            f"Critic Analysis:\n{state['verifier_reasoning']}\n\n"
            f"{note}\n\n"
            f"Retrieved Evidence:\n{state['retrieved_chunks']}\n\n"
            "Write the verified, cited answer:"
        )
        answer = message_text(call_model(get_llm(), [
            ("system", SYNTHESIZER_PROMPT),
            ("user", prompt),
        ]))
        return {"final_answer": answer, "citations": extract_citations(answer)}

    return {
        "router": router_node,
        "direct_reply": direct_reply_node,
        "retriever": retriever_node,
        "verifier": verifier_node,
        "synthesizer": synthesizer_node,
    }
