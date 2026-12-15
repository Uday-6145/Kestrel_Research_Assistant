from pathlib import Path

from fastapi.testclient import TestClient

import kestrel.nodes as nodes
from kestrel.graph import build_graph
from kestrel.nodes import date_note, extract_citations
from kestrel.prompts import REFUSAL
from kestrel.retriever import search_docs

ROOT = Path(__file__).resolve().parent.parent


class Msg:
    def __init__(self, content):
        self.content = content


class Boom(Exception):
    def __init__(self, code):
        self.status_code = code


class FakeModel:
    def invoke(self, messages):
        system = messages[0][1]
        user = messages[1][1]
        if "front desk router" in system:
            if "them" in user.lower():
                return Msg(
                    "ROUTE: research\n"
                    "QUERY: How many Beacon destinations can be notified at the same time?"
                )
            if "cafeteria" in user.lower() or "lunch" in user.lower():
                return Msg(
                    "ROUTE: research\n"
                    "QUERY: What is the cafeteria lunch menu for Kestrel Labs on Fridays?"
                )
            return Msg("ROUTE: research\nQUERY: What is a Beacon in Kestrel?")
        if "Lead Critic" in system:
            if "cafeteria" in user.lower() or "lunch" in user.lower():
                return Msg("VERDICT: insufficient_evidence\nREASONING: The chunks do not mention a menu.")
            return Msg("VERDICT: supported\nREASONING: The beacon spec answers this.")
        if "Senior Research" in system:
            return Msg("A Beacon can notify four destinations at once [spec-beacons:3].")
        return Msg("Hello.")


def test_search_returns_a_beacon_chunk():
    text = search_docs(ROOT / "corpus.jsonl", "What is a Beacon in Kestrel?")
    assert "Chunk ID: spec-beacons:0" in text


def test_citation_parser_accepts_the_formats_the_model_writes():
    sample = (
        "See [spec-beacons:0] and [spec-beacons:3 (Beacons: Alerting Specification)] "
        "and 【rn-3-5:0】 and 【policy-data-retention:1 (Data Retention Policy)】 "
        "and [spec-beacons:0] again."
    )
    assert extract_citations(sample) == [
        "spec-beacons:0",
        "spec-beacons:3",
        "rn-3-5:0",
        "policy-data-retention:1",
    ]


def test_unsupported_question_is_refused():
    seen = []

    def search(query):
        seen.append(query)
        return [{
            "chunk_id": "policy-hr-handbook:0",
            "title": "Employee Handbook",
            "published": "20260105",
            "text": "Leave accrues monthly.",
        }]

    agent = build_graph(lambda: FakeModel(), search)
    state = {
        "question": "What is the cafeteria lunch menu for Kestrel Labs on Fridays?",
        "standalone_query": "",
        "route": "",
        "retrieved_chunks": "",
        "hits": [],
        "verifier_verdict": "",
        "verifier_reasoning": "",
        "citations": [],
        "final_answer": "",
        "messages": [("user", "What is the cafeteria lunch menu for Kestrel Labs on Fridays?")],
    }
    result = agent.invoke(state, {"configurable": {"thread_id": "refuse"}})
    assert result["verifier_verdict"] == "insufficient_evidence"
    assert result["final_answer"] == REFUSAL
    assert result["citations"] == []


def test_follow_up_is_rewritten_before_search():
    seen = []

    def search(query):
        seen.append(query)
        return [{
            "chunk_id": "spec-beacons:3",
            "title": "Beacons",
            "published": "20260203",
            "text": "A Beacon can notify up to four destinations at once.",
        }]

    agent = build_graph(lambda: FakeModel(), search)
    state = {
        "question": "How many of them can be notified at the same time?",
        "standalone_query": "",
        "route": "",
        "retrieved_chunks": "",
        "hits": [],
        "verifier_verdict": "",
        "verifier_reasoning": "",
        "citations": [],
        "final_answer": "",
        "messages": [
            ("user", "What destinations can a Beacon alert notify?"),
            ("assistant", "Slack, PagerDuty, webhook, and email."),
            ("user", "How many of them can be notified at the same time?"),
        ],
    }
    result = agent.invoke(state, {"configurable": {"thread_id": "follow"}})
    assert seen[0] == "How many Beacon destinations can be notified at the same time?"
    assert "spec-beacons:3" in result["citations"]


def test_date_note_picks_the_newer_chunk():
    note = date_note([
        {"chunk_id": "policy-security-compliance:2", "published": "20240520"},
        {"chunk_id": "policy-data-retention:5", "published": "20250901"},
    ])
    assert "policy-data-retention:5" in note
    assert "20250901" in note
    assert "20240520" in note


def test_retry_skips_400_and_retries_429():
    nodes.RETRY_WAITS = [0, 0, 0, 0]

    class Once:
        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            raise Boom(400)

    bad = Once()
    try:
        nodes.call_model(bad, [("user", "hi")])
        raised = False
    except Boom:
        raised = True
    assert raised
    assert bad.calls == 1

    class ThenOk:
        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                raise Boom(429)
            return Msg("ok")

    good = ThenOk()
    result = nodes.call_model(good, [("user", "hi")])
    assert good.calls == 2
    assert result.content == "ok"


def test_health():
    import app

    client = TestClient(app.app)
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["chunks"] == 154
