# rag-document-assistant

**Bilingual (French / English) document Q&A API that answers only from your documents, cites the exact source, and says "I don't know" when the documents don't cover the question.**

Built for the most common small-business request I see: *"our team keeps asking the same questions about our procedures — can they just ask the documents?"* Upload policies, procedures or contracts (`.md`, `.txt`, `.pdf`, `.docx`), then ask questions over HTTP.

![Architecture](docs/architecture.png)

## What it does

- **Ingests** Markdown, text, PDF (with page numbers) and Word files; keeps each passage's file, section heading and page.
- **Retrieves** with three interchangeable strategies: BM25 (keywords), TF-IDF on character n-grams (robust to French/English word forms), and a **hybrid** of both using Reciprocal Rank Fusion.
- **Refuses** when the retrieved passages don't contain enough of the question's key terms, in the language of the question.
- **Answers with citations** like `[conges_rh_fr.md#3]` that point to the exact passage.
- **Measures itself**: a labelled evaluation set (40 questions) and a regression test that fails if quality drops.
- **Runs without any API key**: the default answer generator is extractive (quotes the supporting sentences), so it is reproducible and cannot invent facts. An optional generator sends the passages to a local LLM through [Ollama](https://ollama.com).

## Quick start

```bash
git clone https://github.com/ChaimaeRouineb/rag-document-assistant.git
cd rag-document-assistant
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

pytest                                                   # 32 tests (also run by GitHub Actions)
uvicorn docqa.api:app --app-dir src --port 8000          # start the API
```

Ask a question:

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Combien de jours de télétravail par semaine sont autorisés ?"}'
```

Real response (captured from the running API, `passages` omitted):

```json
{
  "question": "Combien de jours de télétravail par semaine sont autorisés ?",
  "language": "fr",
  "answered": true,
  "answer": "Le télétravail est autorisé jusqu'à 2 jours par semaine pour les postes administratifs, après une période d'essai validée. [conges_rh_fr.md#3]",
  "coverage": 1.0,
  "citations": [
    {"source": "conges_rh_fr.md", "section": "Télétravail", "page": null, "chunk_id": "conges_rh_fr.md#3"}
  ]
}
```

A question the documents can't answer:

```json
{"question": "Who is the CEO of Atlas Logistique?", "language": "en", "answered": false,
 "answer": "I could not find this information in the provided documents.", "citations": []}
```

Add your own document, then ask about it:

```bash
curl -F "file=@my_procedure.pdf" localhost:8000/documents
```

Command line (no server):

```bash
PYTHONPATH=src python -m docqa ask "How often do passwords expire?"
PYTHONPATH=src python -m docqa eval          # prints the metrics below
```

Docker:

```bash
docker build -t rag-document-assistant .
docker run -p 8000:8000 rag-document-assistant
```

## API

| Method | Path | Body | Returns |
| --- | --- | --- | --- |
| GET | `/health` | – | status, number of indexed passages |
| POST | `/ask` | `{"question": "..."}` | answer, `answered` flag, citations, ranked passages |
| GET | `/documents` | – | indexed files and passage counts |
| POST | `/documents` | multipart `file` (.md .txt .pdf .docx, ≤ 10 MB) | file name and number of passages; index rebuilt |

Configuration through environment variables: `DOCQA_DOCS_DIR` (documents folder), `DOCQA_RETRIEVER` (`bm25` / `tfidf` / `hybrid`), `DOCQA_GENERATOR` (`extractive` / `ollama`), `DOCQA_OLLAMA_MODEL`, `DOCQA_OLLAMA_HOST`.

## Evaluation

The sample corpus is five short **fictional** company documents (returns, leave and remote work, delivery, IT security, onboarding — three in French, two in English), split into 30 passages. The evaluation set has **32 answerable questions**, written as paraphrases rather than copies of the text, and **8 questions the documents cannot answer**. A passage counts as relevant when it comes from the right file *and* contains the expected fact (e.g. "14 jours"), so the labels stay valid if the chunking changes.

![Retrieval results](docs/retrieval_eval.png)

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
| --- | --- | --- | --- | --- |
| BM25 | 0.812 | 0.906 | 1.000 | 0.874 |
| TF-IDF (char n-grams) | **0.906** | 0.938 | 0.969 | **0.924** |
| Hybrid (RRF) | 0.812 | **0.969** | **1.000** | 0.886 |

End-to-end, with the default settings (hybrid retrieval, top 3 passages, extractive answers):

| Metric | Value |
| --- | --- |
| Answer support (answerable questions whose answer cites a relevant passage) | **0.844** (27/32) |
| Refusal recall (unanswerable questions correctly refused) | **0.75** (6/8) |
| Refusal precision | 0.75 |

How to read this honestly:

- **TF-IDF alone ranks the right passage first more often**; the hybrid is chosen as default because the answer step reads the top 3 passages, where the hybrid is best (Hit@3 0.969).
- The refusal threshold (`min_coverage = 0.4`) was chosen on this same set; there is no separate held-out set yet, so these numbers are optimistic for new documents.
- 40 questions on 5 short documents is a small benchmark. It catches regressions; it does not prove performance on your documents. Raw output: [`docs/eval_results.json`](docs/eval_results.json), including every failure.
- Typical failures: a question that shares a strong keyword with the wrong document ("…après la **livraison**" pulled the delivery policy instead of the returns policy), and partially related answers to unanswerable questions ("Do you deliver to Algeria?" returns "we deliver to all cities in Morocco").

## Project structure

```
src/docqa/
  ingest.py      loaders (md/txt/pdf/docx) and section-aware chunking
  text.py        FR/EN normalisation, tokenisation, language detection
  retrieval.py   BM25, TF-IDF char n-grams, hybrid (Reciprocal Rank Fusion)
  answer.py      coverage check, refusal, extractive / Ollama answer generation
  evaluate.py    Hit@k, MRR, answer support, refusal precision/recall
  api.py         HTTP API (Starlette, ASGI, served by uvicorn)
  cli.py         command line: ask / eval
data/sample_docs/  fictional company documents (safe to publish)
data/eval/         labelled questions (JSONL)
tests/             unit tests + end-to-end HTTP tests against a real uvicorn server
```

## Design choices

- **No vector database or embedding model by default.** Lexical + character n-gram retrieval runs on a laptop CPU in milliseconds, has no download, and is a strong baseline for policy-style documents. Dense retrieval is the next step (below), and the evaluation harness is ready to compare it.
- **Extractive by default.** For internal procedures, quoting the source sentence is often more trustworthy than a generated paraphrase. The LLM path is optional.
- **Starlette instead of FastAPI.** Same ASGI stack and server (FastAPI is built on Starlette); it kept the dependency set small. Porting the four routes to FastAPI is straightforward.

## Limitations

- Refusal relies on keyword coverage, not on understanding: a question can share words with a passage that does not actually answer it.
- No OCR: scanned PDFs without a text layer return no text.
- The index lives in memory and is rebuilt on upload; fine for hundreds of documents, not for millions.
- No authentication on the API; put it behind a gateway before exposing it.
- The Ollama generator is included but **not covered by the tests** (it needs a local model).

## Roadmap

- Multilingual dense embeddings (e.g. BGE-M3) with FAISS and a cross-encoder reranker, compared on the same evaluation set — the approach I used in my university RAG assistant (see below).
- Held-out test set and LLM-as-judge scoring of faithfulness.
- Persistent index (pgvector) and OCR for scanned PDFs.

## About this project

Built as a portfolio project with AI-assisted development (Claude as a pair programmer). The sample
documents describe a fictional company and contain no real data.

It is a compact, reproducible version of ideas from my Master's project, a French-language RAG
assistant over a university website, now reconstructed in
[university-rag-assistant](https://github.com/ChaimaeRouineb/university-rag-assistant), where the
original project's historical results are documented separately from new measurements.

**Chaimae Rouineb** — Junior ML Engineer / Data Scientist, Fès, Morocco · [LinkedIn](https://linkedin.com/in/chaimae-rouineb) · [GitHub](https://github.com/ChaimaeRouineb)

## License

MIT — see [LICENSE](LICENSE).
