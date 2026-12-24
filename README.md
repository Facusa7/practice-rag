# Practice RAG: eight architectures on dummy data

An invented cargo-bike rental company, 19 chunks of made-up documents, a small bookings
table and a pretend web. All eight patterns are in `rag.py`.

## Start

    pip install numpy
    python rag.py tour
    python rag.py eval
    python rag.py hybrid "What does E-4415 mean?"

It works offline. A **toy embedder** and **hand-written rules** stand in for the models, so
offline answers are quoted sentences, sometimes with an irrelevant one attached. Read the
`[step]` lines: they show what each architecture did.

## Switch to real models

| Option | Needs | Command |
|---|---|---|
| Real embeddings | `pip install sentence-transformers` | `python rag.py eval --embed minilm` |
| Local LLM, free | Ollama running, `ollama pull llama3.2` | `python rag.py tour --llm ollama --embed minilm` |
| Claude API, paid | `pip install anthropic`, `ANTHROPIC_API_KEY` set | `python rag.py tour --llm claude --embed minilm` |

Use `--model NAME` for another model. With an LLM, GraphRAG makes one call per chunk to build
its graph each time you run it. That is the indexing cost people warn about, in miniature.

## Reading the `eval` table

Each score is the share of the needed facts that the retriever found. The questions were
chosen to expose one weakness each, and the toy embedder ignores codes such as E-2207 on
purpose. So the table shows *which kind* of question breaks *which* method. It is not a
benchmark. Multi-hop fails the first question only because the offline rules always chase
relations. Multi-hop also collects more text than the others.

## Exercises

1. **Chunking.** Set `CHUNK_WORDS` to 15, then 200. Run `eval`. Only one of them hurts here. Why?
2. **Top-k.** Set `K = 1`, then 6. Better recall costs a longer, noisier prompt.
3. **Stale documents.** Ask `naive "What is the refund policy?"`. The archived 2023 rule is
   retrieved too. Filter it out with metadata before searching.
4. **Graph depth.** GraphRAG scores 67% on the "Who leads the team" question. Change `hops=2`
   to 3 in `graph_retrieve`. Then see what extra edges you also picked up.
5. **Thresholds.** In `corrective`, move `high` and `low`, and find a question that flips verdict.
6. **Real embeddings.** Run `eval` with `--embed minilm`. Which rows change? Does hybrid still help?
7. **Refusing.** Ask something the documents can't answer. Which architectures admit it?
8. **Your own data.** Replace `company_docs.md` (keep the `## ` headings), write 20 real
   questions in `EVAL`, and only then choose an architecture.

## What is simplified

- Self-RAG here is prompted. The published method trains the model to emit its own check tokens.
- GraphRAG here is entity search only, without Microsoft's community summaries.
- Vectors sit in a numpy array. A vector database does the same job for large collections.
