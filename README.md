# PaperVerse Lite

**Graph-Augmented Academic Paper Q&A** — a hackathon-ready prototype.

Drop 10–20 academic PDFs into `/papers`, run one command to build a knowledge
graph, then ask natural-language questions answered by combining graph context
with an LLM.

---

## Architecture

```
PDFs  →  [ingest.py]  →  text chunks
                       →  [extract.py / LLM]  →  (head, relation, tail) triples
                       →  [graph.py / NetworkX]  →  knowledge_graph.pkl
                                                  →  triples.json

Question  →  [query.py]  →  keywords
                         →  matching graph nodes
                         →  2-hop subgraph
                         →  LLM prompt + context
                         →  Answer
```

---

## Quick Start

### 1. Install dependencies

```bash
cd paperverse
pip install -r requirements.txt
```

### 2. Set your API key

```bash
cp .env.example .env
# Edit .env and paste your OpenAI or Anthropic key
```

Or export directly:

```bash
export OPENAI_API_KEY=sk-...          # macOS/Linux
set OPENAI_API_KEY=sk-...             # Windows CMD
$env:OPENAI_API_KEY="sk-..."          # Windows PowerShell
```

### 3. Add your papers

```bash
# Create the folder if it doesn't exist
mkdir papers
# Copy or move your PDF files into it
cp ~/Downloads/*.pdf papers/
```

### 4. Ingest (build the graph)

```bash
python main.py ingest
```

Sample output:
```
======================================================
  PaperVerse Lite — Ingest Pipeline
======================================================

[ingest] Found 12 PDF(s) in 'papers/'

  Processing: attention_is_all_you_need.pdf
  184,320 chars  →  48 chunks  (using 12)
  → 87 triples extracted
  ...

[ingest] Total unique triples: 634
[graph] Saved → knowledge_graph.pkl  (212 nodes, 634 edges)
[graph] Triples saved → triples.json  (634 triples)

[ingest] Done!  212 entities, 634 relationships.
  Next: python main.py query
```

### 5. Ask questions

```bash
python main.py query
```

---

## All Commands

| Command | Description |
|---------|-------------|
| `python main.py ingest` | Process PDFs → build knowledge graph |
| `python main.py query` | Interactive Q&A |
| `python main.py visualize` | Save `graph.png` (top-60 nodes) |
| `python main.py stats` | Print graph statistics |

---

## Example Questions

```
Question: What datasets are used to evaluate transformer models?

Question: Which methods achieve state-of-the-art results on image classification?

Question: How does BERT use self-attention?

Question: What evaluation metrics are mentioned across the papers?

Question: Which papers discuss few-shot learning?

Question: What are the key findings about model scaling?
```

---

## Output Files

| File | Description |
|------|-------------|
| `knowledge_graph.pkl` | Serialized NetworkX DiGraph |
| `triples.json` | All extracted (head, relation, tail) triples |
| `graph.png` | Visualization (after running `visualize`) |

---

## Configuration

| Env Var | Default | Description |
|---------|---------|-------------|
| `OPENAI_API_KEY` | — | OpenAI key (priority) |
| `ANTHROPIC_API_KEY` | — | Anthropic key (fallback) |
| `OPENAI_MODEL` | `gpt-4o-mini` | Override OpenAI model |
| `ANTHROPIC_MODEL` | `claude-haiku-4-5-20251001` | Override Anthropic model |

### Tuning ingest throughput

In `ingest.py`, adjust:

```python
MAX_CHUNKS_PER_PAPER = 12   # Increase for more thorough extraction
```

In `utils.py`, adjust chunk size:

```python
chunk_text(text, chunk_size=600, overlap=80)
```

---

## Project Structure

```
paperverse/
├── main.py          CLI entry point
├── ingest.py        PDF loading, chunking, pipeline orchestration
├── extract.py       LLM triple extraction (OpenAI / Anthropic)
├── graph.py         NetworkX graph build, persist, query, visualize
├── query.py         Keyword extraction, subgraph retrieval, LLM answering
├── utils.py         Text cleaning, chunking, normalization
├── requirements.txt
├── .env.example
├── README.md
└── papers/          ← Put your PDFs here
```

---

## Limitations & Next Steps

- Entity normalization is simple (lowercase + strip). Adding
  `sentence-transformers` cosine similarity would merge near-duplicate nodes.
- No vector search; node matching is substring-based. A hybrid approach
  (sparse + semantic) would improve recall.
- `MAX_CHUNKS_PER_PAPER = 12` caps API calls; raise it for dense papers.
