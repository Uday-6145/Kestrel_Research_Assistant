import re
from typing import Annotated, Callable, TypedDict

from langgraph.graph.message import add_messages

from kestrel.prompts import (
    DIRECT_REPLY_PROMPT,
    REFUSAL,
    ROUTER_PROMPT,
    SYNTHESIZER_PROMPT,
    VERIFIER_PROMPT,
)

# Western brackets, and the fullwidth ones this model sometimes writes.
CITATION_RE = re.compile(r"[\[【]([a-zA-Z0-9_\-]+:[0-9]+)[\]】]")


class KestrelState(TypedDict):
    messages: Annotated[list, add_messages]
    question: str
    route: str
    retrieved_chunks: str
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


def read_verdict(result: str) -> str:
    if "insufficient_evidence" in result:
        return "insufficient_evidence"
    if "conflicting_evidence" in result:
        return "conflicting_evidence"
    if "partially_supported" in result:
        return "partially_supported"
    return "supported"


def extract_citations(answer: str) -> list[str]:
    return list(dict.fromkeys(CITATION_RE.findall(answer)))


def make_nodes(get_llm: Callable, search: Callable[[str], str]) -> dict:
    def router_node(state: KestrelState) -> dict:
        decision = message_text(get_llm().invoke([
            ("system", ROUTER_PROMPT),
            ("user", state["question"]),
        ])).lower().strip()
        route = "research" if "research" in decision else "direct_reply"
        return {"route": route}

    def direct_reply_node(state: KestrelState) -> dict:
        reply = message_text(get_llm().invoke([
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
        return {"retrieved_chunks": search(state["question"])}

    def verifier_node(state: KestrelState) -> dict:
        prompt = (
            f"Question: {state['question']}\n\n"
            f"Retrieved Evidence:\n{state['retrieved_chunks']}\n\n"
            "Evaluate the evidence and provide VERDICT and REASONING:"
        )
        result = message_text(get_llm().invoke([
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

        prompt = (
            f"User Question: {state['question']}\n\n"
            f"Critic Verdict: {state['verifier_verdict']}\n"
            f"Critic Analysis:\n{state['verifier_reasoning']}\n\n"
            f"Retrieved Evidence:\n{state['retrieved_chunks']}\n\n"
            "Write the verified, cited answer:"
        )
        answer = message_text(get_llm().invoke([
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
