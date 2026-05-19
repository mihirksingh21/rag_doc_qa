"""Central configuration — swap providers via environment variables."""
from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    docs_dir: Path = PROJECT_ROOT / "data" / "docs"
    chroma_dir: Path = PROJECT_ROOT / "chroma_db"
    collection_name: str = "company_docs"

    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama")
    embed_provider: str = os.getenv("EMBED_PROVIDER", "huggingface")

    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.1")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    hf_embed_model: str = os.getenv("HF_EMBED_MODEL", "BAAI/bge-small-en-v1.5")

    child_chunk_size: int = 400
    child_chunk_overlap: int = 50
    parent_chunk_size: int = 2000

    hybrid_bm25_weight: float = float(os.getenv("HYBRID_BM25_WEIGHT", "0.4"))
    hybrid_vector_weight: float = float(os.getenv("HYBRID_VECTOR_WEIGHT", "0.6"))
    retrieval_k: int = int(os.getenv("RETRIEVAL_K", "12"))
    rerank_top_n: int = int(os.getenv("RERANK_TOP_N", "5"))


settings = Settings()
