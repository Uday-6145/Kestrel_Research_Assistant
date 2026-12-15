# Kestrel

I built a small research assistant over the lab docs. It searches the corpus, checks whether the chunks actually answer the question, and refuses when they do not.

## Live demo

The page is at https://kestrel-3cfe.apps.grok.bot. Right now it opens only for people who sign in to Grok Bot and have access. I still need to switch it to Public so the placement team can open the link with no account.

Ask what a Beacon is. The answer should cite a chunk id. Ask about the Friday cafeteria menu. That is not in the docs, so it should refuse.

## Run locally

I start from the repo root.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

I put my Groq key in `.env` as `GROQ_API_KEY`. I do not commit that file. Then:

```bash
python app.py
```

I open http://127.0.0.1:7860. The first question downloads the MiniLM embedding model into `/tmp`. If `corpus.jsonl` is missing or empty, the process stops instead of indexing a placeholder.

`KESTREL_HYBRID_ALPHA` is the weight on the vector score. The rest goes to BM25. I left it at 0.7.

## Run with Docker

```bash
docker build -t kestrel .
docker run --env-file .env -p 7860:7860 kestrel
```

## Architecture

The graph is the same four steps as the notebook.

- Router (`router_node` in `kestrel/nodes.py`). It reads the last few chat turns and rewrites a follow-up into a standalone question, then chooses `research` or `direct_reply`.
- Retriever (`search_hits` in `kestrel/retriever.py`). It embeds the question with all-MiniLM-L6-v2 and mixes that cosine score with BM25. I keep the top 5 chunks.
- Verifier (`verifier_node`). It returns `supported`, `partially_supported`, `conflicting_evidence`, or `insufficient_evidence`.
- Synthesizer (`synthesizer_node`). On `insufficient_evidence` it returns a fixed refusal and does not call the model. Otherwise it writes the answer with `[chunk_id]` citations. If the verdict is `conflicting_evidence`, `date_note` compares the `published` dates in code and tells the model which chunk is newer.

The page keeps the chat in `sessionStorage` and sends the last few turns with the next question. The server does not store the session.

I do not use Chroma here. Its import demands sqlite 3.35 or newer and a large native install, and that crashed the hosted function on startup. The embedding model is still all-MiniLM-L6-v2, loaded with onnxruntime, and I rank with cosine similarity myself.

I did not add a cross-encoder re-ranker. That model needs PyTorch, which is too big for this host. Hybrid search is the ranking step.

Groq calls retry only on HTTP 429 and 5xx (`call_model` in `kestrel/nodes.py`). A 400 or 401 is not retried.

## Evaluation

The previous run is in `result/eval_results.jsonl`. Those rows all store `latency_seconds: 1.5`, which was a placeholder, not a measurement. From that file:

- verdict accuracy: 0.80 (12 of 15)
- citation recall: 0.467
- refusal rate on the three unsupported questions (q10, q11, q12): 1.0

I could not re-run the set on this machine. `GROQ_API_KEY` is stored for the hosted app and is not available in this environment, so I do not have new numbers. `python eval_run.py` times each question and writes `result/eval_results_measured.jsonl` when the key is set.

Label fixes in `result/eval_questions.jsonl`:

- q05 asked about incident INC-2025-08 and expected `incident-202508:0` and `rn-3-5:0`. Neither id is a real source for that incident. `incident-202508:0` is not in the corpus, and `rn-3-5:0` is the April 3.5 release notes. I marked the question `insufficient_evidence` with no expected chunks.
- q08 expected `policy-retention:0` and `rn-4-1:2`. `policy-retention:0` does not exist, and `rn-4-1:2` is about the KQL timeout. The real conflict is `policy-data-retention:5` (30-day cold storage, published 20250901) against `policy-security-compliance:2` (90-day cold storage, published 20240520).

## Tests

```bash
python -m pytest
```
