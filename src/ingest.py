"""Load heterogeneous documents and configure parent/child splitters."""
import logging
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import settings

logger = logging.getLogger(__name__)


def _load_markdown(path: Path) -> list[Document]:
    """Load Markdown without unstructured OS dependencies."""
    text = path.read_text(encoding="utf-8")
    return [
        Document(
            page_content=text,
            metadata={"source": str(path), "file_type": "md"},
        )
    ]


def load_documents(docs_dir: Path | None = None) -> list[Document]:
    """Load PDF, Markdown, and plain-text files with per-file metadata."""
    docs_dir = docs_dir or settings.docs_dir
    docs: list[Document] = []

    if not docs_dir.exists():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")

    for path in sorted(docs_dir.rglob("*")):
        if not path.is_file():
            continue

        suffix = path.suffix.lower()
        try:
            if suffix == ".pdf":
                loaded = PyPDFLoader(str(path)).load()
            elif suffix in {".md", ".markdown"}:
                loaded = _load_markdown(path)
            elif suffix == ".txt":
                loaded = TextLoader(str(path), encoding="utf-8").load()
            else:
                continue

            for doc in loaded:
                doc.metadata.setdefault("source", str(path))
                doc.metadata["file_type"] = suffix.lstrip(".")
            docs.extend(loaded)
        except Exception as exc:
            logger.warning("Failed to load %s: %s", path, exc)

    if not docs:
        raise ValueError(
            f"No supported documents found under {docs_dir}. "
            "Add .pdf, .md, or .txt files."
        )
    return docs


def build_parent_child_splitters() -> tuple[
    RecursiveCharacterTextSplitter, RecursiveCharacterTextSplitter
]:
    """Child chunks for retrieval; parent chunks for LLM context."""
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.child_chunk_size,
        chunk_overlap=settings.child_chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.parent_chunk_size,
        chunk_overlap=0,
    )
    return child_splitter, parent_splitter
