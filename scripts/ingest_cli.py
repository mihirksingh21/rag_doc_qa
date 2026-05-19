"""CLI: ingest documents and run a sample question."""
import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chain import ask, build_rag_chain
from src.index import index_corpus
from src.retriever import build_hybrid_retriever, build_reranked_retriever


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Ingest docs and test RAG chain")
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Clear Chroma and rebuild the vector index",
    )
    parser.add_argument(
        "-q",
        "--question",
        default="What is the refund policy?",
        help="Sample question to run after ingest",
    )
    parser.add_argument(
        "--ingest-only",
        action="store_true",
        help="Index documents only (no LLM call)",
    )
    args = parser.parse_args()

    print("Indexing corpus...")
    parent_retriever, corpus = index_corpus(force_reindex=args.reindex)
    print(f"Loaded {len(corpus)} source document(s).")

    if args.ingest_only:
        print("Ingest complete (--ingest-only).")
        return

    hybrid = build_hybrid_retriever(parent_retriever, corpus)
    retriever = build_reranked_retriever(hybrid)
    chain = build_rag_chain(retriever)

    print(f"\nQuestion: {args.question}\n")
    answer = ask(chain, args.question)
    print(f"Answer:\n{answer}\n")


if __name__ == "__main__":
    main()
