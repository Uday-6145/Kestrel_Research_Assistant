# Kestrel — Multi-Agent RAG with Zero-Hallucination Guardrails

**A stateful, multi-agent Retrieval-Augmented Generation pipeline built with LangGraph that answers questions over a research lab's internal documentation — and refuses to answer when the evidence isn't there.**

## Live demo

The public app is the chat page from this repo. Anyone with the link can open it; there is no sign-in. Ask what a Beacon is. The answer should cite a chunk id from the docs. Ask what the Friday cafeteria menu is. That is not in the corpus, so the assistant should refuse.

## Run locally

I start from the repo root.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GROQ_API_KEY=your-key-here
python app.py
```

Then I open http://127.0.0.1:7860. The key is read from the environment. I don't commit it. The first start downloads the embedding model (the ONNX build of all-MiniLM-L6-v2). If `corpus.jsonl` is missing or empty, the app stops instead of indexing a placeholder chunk.

The public page allows 30 questions per 10 minutes from one address.

### The problem
Most RAG systems will confidently answer anything, even when the retrieved context doesn't support a claim. For internal-knowledge tools, that's the failure mode that erodes trust. I set out to build a system where "I don't know" is a first-class, enforced outcome — not an accident.

### Architecture
I orchestrated four specialized agents as a stateful LangGraph, each with a single responsibility:

- **Router** — Classifies intent (casual chat vs. research) and resolves ambiguous pronouns using multi-turn memory, reformulating follow-ups into standalone queries before anything hits retrieval.
- **Retriever** — Runs semantic search against a local ChromaDB vector store using all-MiniLM-L6-v2 embeddings.
- **Verifier** — A dedicated critic node that compares retrieved chunks against the query and issues a strict verdict: `supported`, `partially_supported`, `conflicting_evidence`, or `insufficient_evidence`. It also performs publication-date conflict resolution when sources disagree.
- **Synthesizer** — Generates the final answer with strict inline `[chunk_id]` citations. When the Verifier returns `insufficient_evidence`, the Synthesizer hits a hard-coded bypass and refuses the prompt entirely.

### Zero-hallucination guardrails
The core design decision: hallucination is prevented structurally, not asked for in a prompt. An `insufficient_evidence` verdict is a hard gate that short-circuits generation, giving **100% refusal on unsupported queries**. Every supported answer carries inline chunk-level citations, and date-based conflict resolution keeps the system from treating stale sources as current.

### Evaluation
I built a programmatic LangSmith evaluation over a 15-question dataset with public, inspectable traces:
- **80% verdict accuracy** — the Verifier reliably distinguishes supported from unsupported claims.
- Full runtime traces published for reviewer inspection.
- Citation recall is currently **46.7%** and is my active next milestone (see roadmap).

### Engineering decisions that mattered
- **Latency:** Initial runs on open models exceeded 35s per research query. Migrating generation to Groq's LPU engine with bounded exponential backoff (`max_retries=5` on HTTP 429) brought the full 15-question eval to ~298s end-to-end.
- **Robust citation parsing:** The LLM intermittently emitted non-standard bracket formats (including Unicode `【 】`), breaking strict regex extraction. I upgraded the Synthesizer to handle Western brackets, CJK brackets, and boundary-separated tags.
- **Conversational grounding:** Standalone query reformulation in the Router fixed multi-turn pronoun resolution before it could corrupt retrieval.

### Roadmap
Citation recall is the clear next lever. The path forward: tighten chunk-boundary alignment so cited spans map cleanly to source passages, expand bracket normalization into a dedicated post-processing pass, and grow the eval set beyond 15 questions to stabilize the metric.

### Stack
LangGraph · ChromaDB · all-MiniLM-L6-v2 · Groq (gpt-oss-120b) · LangSmith · Python
