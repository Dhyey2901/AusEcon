# AusEcon

An agentic RAG system over Reserve Bank of Australia (RBA) Monetary Policy Board minutes. Ask
questions about RBA cash rate decisions and policy reasoning and get answers grounded in, and
cited to, the real minutes — with an "I don't know" fallback when nothing relevant is retrieved.

## What it does

- **Ingestion**: 53 RBA minutes PDFs (2021-02-02 to 2026-06-16) parsed, chunked, embedded, and
  indexed into ChromaDB (dense) + BM25 (sparse).
- **Agent**: a LangGraph ReAct agent (Claude Sonnet) with 3 tools - hybrid document search, a
  mortgage rate-impact calculator, and cross-meeting trend retrieval. Verified end-to-end: it
  answers with correct citations, does the arithmetic correctly, and says "I don't know" on
  out-of-scope questions instead of fabricating an answer.
- **Evaluation**: 40 hand-verified Q&A pairs (including multi-hop/trend questions spanning
  several meetings), run through the live agent with an LLM-as-judge scoring correctness. Real
  results below - not tuned to look good.

## Corpus stats

- 53 source PDFs parsed, 53 successfully chunked (0 failures)
- 2,258 chunks, average 631 chars/chunk
- Date range: 2021-02-02 to 2026-06-16
- Embeddings: `BAAI/bge-m3` (1024-dim) - ran fine on a 16GB M-series laptop (~2.5 min for the
  full corpus on MPS), no need to fall back to a smaller model
- Indexed in ChromaDB (persistent, local) + BM25 (`rank-bm25`)

## Eval results (real numbers from `eval/results.json`)

**Contextual chunk headers + query date-hint filtering lifted standalone retrieval hit rate from
36% to 91%**, with answer correctness holding at 100% throughout.

| Metric | Result | n |
|---|---|---|
| Answer correctness (LLM-as-judge vs. hand-verified reference) | **100%** (35/35) | 35 answerable questions |
| Abstention rate on unanswerable questions | **100%** (5/5) | 5 deliberately unanswerable questions |
| Standalone retrieval hit rate (single raw-question query, top-5) | **91%** (32/35) | 35 answerable questions |

The 40-question set includes 10 multi-hop/trend questions (e.g. comparing reasoning across
meetings, aggregating vote splits over a year) that exercise `summarise_policy_trend`, not just
single-meeting lookups. Retrieval hit rate started at 36% on the original 25-question set; many
RBA "hold rate unchanged" decisions are phrased almost identically across meetings, so a naive
top-5 query on raw question text often couldn't disambiguate the exact date from wording alone.
Two fixes closed most of that gap: a `[RBA Minutes - D Month YYYY]` header prepended to each
chunk before embedding and BM25 indexing, and a query-side date-hint parser
(`agent/tools/retrieval.py`'s `_extract_date_hint`) that filters by date when a month/year is
named. The 3 remaining retrieval misses use ambiguous or indirect date phrasing a regex heuristic
can't resolve (e.g. naming two years, or "the December meeting" with no adjacent year) - the
agent still answers them correctly via its own query reformulation. Answer correctness held at
100% because the agent's ReAct loop doesn't rely on a single blind retrieval pass.
Re-run with `python -m eval.run_eval` (uses a separate, cheaper judge model - see
`agent/config.py`'s `JUDGE_MODEL`). Each run also logs real token usage and latency per question
plus totals (`agent_tokens`/`judge_tokens` per question, `total_agent_tokens`/`total_judge_tokens`/
`avg_elapsed_seconds_per_question` in the summary) into `eval/results.json`, so cost and speed are
measured, not estimated.

## Tech stack

| Layer | Choice |
|---|---|
| PDF parsing | pdfplumber |
| Chunking | Custom — 800 char chunks, 150 char overlap, sentence-boundary aware |
| Embeddings | BAAI/bge-m3 |
| Vector store | ChromaDB (persistent, local) |
| Sparse index | BM25 (rank-bm25) — hybrid retrieval (reciprocal rank fusion) |
| Agent framework | LangGraph (`create_react_agent`, ReAct pattern) |
| LLM | Claude Sonnet (Anthropic API) |
| Evaluation | Custom: hit-rate + LLM-as-judge correctness + abstention rate (not RAGAS - see limitations) |
| Testing | pytest (38 tests: chunker, calculator, RRF fusion) |
| CI | GitHub Actions (runs pytest on push, no API key needed) |

## Project structure

```
ausecon/
├── data/
│   ├── raw/minutes/         # 53 RBA board minutes PDFs (2021-2026)
│   ├── processed/chunks.json   # gitignored, generated
│   ├── vectorstore/             # gitignored, generated (ChromaDB)
│   └── bm25_index.pkl            # gitignored, generated
├── scripts/
│   ├── parse_documents.py   # pdfplumber -> sentence-aware chunks
│   └── embed_and_index.py   # embed -> ChromaDB + BM25
├── agent/
│   ├── config.py             # env-driven config
│   ├── graph.py               # LangGraph ReAct agent + system prompt
│   ├── run.py                  # CLI runner
│   └── tools/
│       ├── retrieval.py        # hybrid dense+BM25 search with RRF
│       ├── search.py            # search_rba_documents tool
│       ├── trend.py              # summarise_policy_trend tool
│       └── calculator.py          # calculate_rate_impact tool
├── eval/
│   ├── ground_truth.json    # 40 hand-verified Q&A pairs (35 answerable, incl. 10 multi-hop, + 5 not)
│   ├── run_eval.py             # runs the live agent + LLM-as-judge
│   └── results.json              # real measured results
├── tests/                    # pytest: chunker, calculator, RRF (no API calls)
├── .github/workflows/tests.yml
└── requirements.txt
```

## Agent tools

1. `search_rba_documents` — hybrid retrieval (ChromaDB dense + BM25 sparse, merged with
   reciprocal rank fusion), returns passages with meeting date + source file citations.
2. `calculate_rate_impact` — pure-Python monthly mortgage repayment delta for a given loan
   amount, term, and rate change. Unit tested, no LLM call.
3. `summarise_policy_trend` — retrieves passages across a date range (ChromaDB `$in` date filter
   + BM25 restricted to that window) for the agent to synthesise a trend narrative from, citing
   each meeting date.

A fourth tool (`fetch_live_macro_data`, pulling CPI/unemployment/GDP from the ABS API) is on the
roadmap - see below.

## Setup

```bash
# This project is pinned to Python 3.12 (see .python-version) - torch/chromadb
# don't reliably ship wheels for bleeding-edge Python releases. If you don't
# have 3.12, install it with pyenv: `pyenv install 3.12.8`.
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in ANTHROPIC_API_KEY (get one at console.anthropic.com/settings/keys)
```

**Cost note**: running the agent (`agent.run`) or the eval suite (`eval.run_eval`) makes real calls
to the Anthropic API, billed to whichever key is in *your own* `.env`. No key is committed to this
repo, so cloning or forking it never touches anyone else's credits - each user pays for their own
usage. A full `eval.run_eval` run is ~40 agent calls + ~35 judge calls; `--limit 5` is a cheap smoke
test.

### Run it

```bash
# One-time (or after changing data/raw/minutes): parse + chunk + embed + index
python scripts/parse_documents.py
python scripts/embed_and_index.py

# Talk to the agent
python -m agent.run "What did the RBA decide in June 2023 and why?"
python -m agent.run   # interactive mode, with multi-turn memory

# Run the eval suite (makes real Anthropic API calls - see Cost note above)
python -m eval.run_eval
python -m eval.run_eval --limit 5   # quick smoke test

# Tests (no API calls)
pytest tests/ -v
```

## Roadmap

- **No deployment surface yet**: no FastAPI endpoint, Docker image, Railway deploy, or MLflow
  tracking - the agent is CLI-only.
- **A 4th tool, ABS live macro data** (`fetch_live_macro_data`, pulling CPI/unemployment/GDP from
  the ABS API), hasn't been built.
- **Evaluation is a custom harness, not RAGAS**: retrieval hit-rate + LLM-as-judge correctness +
  abstention rate on 40 hand-written Q&A pairs, run sequentially (a full run is a few minutes and
  a small amount of real API spend). Sufficient to demonstrate the agent works, not as rigorous
  as RAGAS's faithfulness/relevance/precision/recall suite would be.
- **No cross-encoder reranker** on top of the dense+BM25 RRF fusion.
- **System prompt is not leak-proof**: the agent will disclose it if asked directly, and in one
  manual test the "verbatim" text it returned included a hallucinated fragment unrelated to the
  real prompt. Don't rely on this agent to keep its instructions confidential, and don't demo
  prompt-injection-hardening as a feature - it isn't one.
