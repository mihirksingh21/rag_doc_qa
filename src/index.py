"""Embedding factory, Chroma persistence, and ParentDocumentRetriever indexing."""
import logging
import shutil
from typing import TYPE_CHECKING

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.stores import InMemoryStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_classic.retrievers import ParentDocumentRetriever

from src.config import settings
from src.ingest import build_parent_child_splitters, load_documents

if TYPE_CHECKING:
    from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)

# Module-level docstore survives across calls (required for parent lookup)
_docstore = InMemoryStore()
_parent_retriever: ParentDocumentRetriever | None = None
_corpus_docs: list[Document] | None = None


def get_embeddings() -> "Embeddings":
    if settings.embed_provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when EMBED_PROVIDER=openai")
        return OpenAIEmbeddings(model="text-embedding-3-small")

    if settings.embed_provider == "ollama":
        return OllamaEmbeddings(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
        )

    return HuggingFaceEmbeddings(
        model_name=settings.hf_embed_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vectorstore(embeddings: "Embeddings | None" = None) -> Chroma:
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=embeddings or get_embeddings(),
        persist_directory=str(settings.chroma_dir),
    )


def _collection_is_empty(vectorstore: Chroma) -> bool:
    try:
        return vectorstore._collection.count() == 0  # noqa: SLF001
    except Exception:
        return True


def clear_index() -> None:
    """Remove persisted vectors and reset in-memory parent store."""
    global _parent_retriever, _corpus_docs, _docstore
    if settings.chroma_dir.exists():
        shutil.rmtree(settings.chroma_dir)
    _docstore = InMemoryStore()
    _parent_retriever = None
    _corpus_docs = None
    logger.info("Cleared vector index at %s", settings.chroma_dir)


def index_corpus(
    force_reindex: bool = False,
) -> tuple[ParentDocumentRetriever, list[Document]]:
    """
    Index documents with ParentDocumentRetriever.
    Child chunks -> Chroma; parent chunks -> docstore.
    """
    global _parent_retriever, _corpus_docs, _docstore

    if force_reindex:
        clear_index()

    embeddings = get_embeddings()
    vectorstore = get_vectorstore(embeddings)
    child_splitter, parent_splitter = build_parent_child_splitters()

    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=_docstore,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
        id_key="doc_id",
    )

    raw_docs = load_documents()
    for i, doc in enumerate(raw_docs):
        doc.metadata["doc_id"] = f"doc_{i}"
        doc.metadata.setdefault("department", "general")

    if force_reindex or _collection_is_empty(vectorstore):
        logger.info("Indexing %d source document(s)...", len(raw_docs))
        retriever.add_documents(raw_docs)
    else:
        logger.info("Using existing Chroma collection (skip ingest).")

    _parent_retriever = retriever
    _corpus_docs = raw_docs
    return retriever, raw_docs


def get_indexed_corpus() -> tuple[ParentDocumentRetriever, list[Document]]:
    """Return cached retriever/corpus or run indexing if needed."""
    if _parent_retriever is not None and _corpus_docs is not None:
        return _parent_retriever, _corpus_docs
    return index_corpus()
