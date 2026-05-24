"""Configuration management."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Central configuration for MiMo Knowledge Engine."""

    # MiMo API
    MIMO_API_KEY: str = os.getenv("MIMO_API_KEY", "sk-mimo")
    MIMO_BASE_URL: str = os.getenv("MIMO_BASE_URL", "https://api.xiaomimimo.com/v1")
    MIMO_MODEL: str = os.getenv("MIMO_MODEL", "mimo-v2-pro")

    # Embeddings
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    EMBEDDING_DIM: int = 384  # MiniLM output dimension

    # Chunking
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "64"))

    # Search
    TOP_K: int = int(os.getenv("TOP_K", "5"))

    # Paths
    PROJECT_ROOT: Path = Path(__file__).parent.parent.parent
    DATA_DIR: Path = PROJECT_ROOT / "data"
    DOCS_DIR: Path = DATA_DIR / "docs"
    EMBEDDINGS_DIR: Path = DATA_DIR / "embeddings"
    DB_DIR: Path = DATA_DIR / "db"
    FAISS_INDEX_PATH: Path = DB_DIR / "faiss.index"
    METADATA_PATH: Path = DB_DIR / "metadata.json"

    @classmethod
    def ensure_dirs(cls):
        """Create data directories if not exist."""
        for d in [cls.DOCS_DIR, cls.EMBEDDINGS_DIR, cls.DB_DIR]:
            d.mkdir(parents=True, exist_ok=True)
