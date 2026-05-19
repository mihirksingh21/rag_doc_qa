# RAG Document Q&A (Local)

Production-style RAG pipeline: parent–child chunking, ChromaDB, hybrid BM25 + vector search, FlashRank reranking, grounded LCEL generation, Ragas evaluation, and a Streamlit chat UI.

## Stack

| Component | Default |
|-----------|---------|
| Framework | LangChain 0.3+ (LCEL) |
| Vector DB | ChromaDB (local persist) |
| Embeddings | HuggingFace `BAAI/bge-small-en-v1.5` |
| LLM | Ollama `llama3.1` |
| Reranker | FlashRank |
| UI | Streamlit |

## Quick start

### 1. Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com/) (for local LLM): `ollama pull llama3.1`

### 2. Setup

```powershell
cd e:\codes\rag_doc_qa
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

### 3. Sample documents

Sample `.md` and `.txt` files are in `data/docs/`. Generate the PDF too:

```powershell
python scripts\create_sample_docs.py
```

Add your own PDFs/Markdown under `data/docs/`.

### 4. Ingest & test

```powershell
# Index only (no LLM required)
python scripts\ingest_cli.py --reindex --ingest-only

# Full RAG test (requires Ollama or OpenAI in .env)
python scripts\ingest_cli.py --reindex -q "What is the refund policy?"
```

### 5. Streamlit UI

```powershell
streamlit run src\app.py
```

## OpenAI mode

Edit `.env`:

```env
LLM_PROVIDER=openai
EMBED_PROVIDER=openai
OPENAI_API_KEY=sk-...
```

## Evaluation (Ragas)

```powershell
python -m src.eval_ragas
```

Requires a running LLM (Ollama or OpenAI). First run downloads metric models.

## Project layout

```text
rag_doc_qa/
├── data/docs/          # Your corpus
├── chroma_db/          # Persisted vectors (gitignored)
├── src/
│   ├── config.py       # Settings
│   ├── ingest.py       # Loaders + splitters
│   ├── index.py        # Chroma + ParentDocumentRetriever
│   ├── retriever.py    # Hybrid + FlashRank
│   ├── chain.py        # LCEL RAG chain
│   ├── eval_ragas.py   # Faithfulness / relevancy
│   └── app.py          # Streamlit UI
└── scripts/
    ├── ingest_cli.py
    └── create_sample_docs.py
```

## Troubleshooting

| Issue | Fix |
|-------|-----|
| Ollama connection error | Run `ollama serve` and `ollama pull llama3.1` |
| Slow first run | HuggingFace embeddings download on first ingest |
| Empty answers | Re-ingest: `python scripts\ingest_cli.py --reindex --ingest-only` |
| FlashRank errors | `pip install flashrank` and retry |
