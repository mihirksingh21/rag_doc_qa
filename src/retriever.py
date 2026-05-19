"""Hybrid BM25 + dense retrieval with FlashRank reranking."""
from langchain_classic.retrievers import (
    ContextualCompressionRetriever,
    EnsembleRetriever,
)
from langchain_community.document_compressors import FlashrankRerank
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_classic.retrievers import ParentDocumentRetriever

from src.config import settings


def build_hybrid_retriever(
    parent_retriever: ParentDocumentRetriever,
    corpus_docs: list[Document],
) -> EnsembleRetriever:
    """Combine sparse (BM25) and dense (parent-child vector) retrieval."""
    bm25 = BM25Retriever.from_documents(corpus_docs)
    bm25.k = settings.retrieval_k

    parent_retriever.search_kwargs = {"k": settings.retrieval_k}

    return EnsembleRetriever(
        retrievers=[bm25, parent_retriever],
        weights=[settings.hybrid_bm25_weight, settings.hybrid_vector_weight],
    )


def build_reranked_retriever(base_retriever: EnsembleRetriever):
    """Rerank hybrid results with a local cross-encoder (FlashRank)."""
    compressor = FlashrankRerank(
        model="ms-marco-MiniLM-L-12-v2",
        top_n=settings.rerank_top_n,
    )
    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever,
    )
