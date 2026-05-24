"""Document loader — supports PDF, TXT, Markdown, HTML."""
import hashlib
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime


class Document:
    """Represents a loaded document."""

    def __init__(self, content: str, metadata: Dict[str, Any]):
        self.content = content
        self.metadata = metadata
        self.doc_id = hashlib.md5(
            (metadata.get("source", "") + content[:200]).encode()
        ).hexdigest()[:12]

    def __repr__(self):
        return f"Document(id={self.doc_id}, source={self.metadata.get('source', 'unknown')})"


class DocumentLoader:
    """Load documents from various file formats."""

    SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".html", ".htm", ".pdf"}

    @classmethod
    def load_file(cls, file_path: str) -> Document:
        """Load a single file."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = path.suffix.lower()
        if ext not in cls.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported format: {ext}. Supported: {cls.SUPPORTED_EXTENSIONS}")

        content = cls._read_file(path, ext)
        metadata = {
            "source": str(path.absolute()),
            "filename": path.name,
            "extension": ext,
            "loaded_at": datetime.now().isoformat(),
            "size_bytes": path.stat().st_size,
        }

        return Document(content=content, metadata=metadata)

    @classmethod
    def load_directory(cls, dir_path: str) -> List[Document]:
        """Load all supported files from a directory."""
        path = Path(dir_path)
        if not path.is_dir():
            raise NotADirectoryError(f"Not a directory: {dir_path}")

        documents = []
        for file_path in sorted(path.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in cls.SUPPORTED_EXTENSIONS:
                try:
                    doc = cls.load_file(str(file_path))
                    documents.append(doc)
                    print(f"  ✓ Loaded: {file_path.name}")
                except Exception as e:
                    print(f"  ✗ Failed: {file_path.name} — {e}")

        return documents

    @classmethod
    def _read_file(cls, path: Path, ext: str) -> str:
        """Read file content based on extension."""
        if ext in {".txt", ".md", ".markdown"}:
            return path.read_text(encoding="utf-8", errors="ignore")

        elif ext in {".html", ".htm"}:
            from bs4 import BeautifulSoup
            html = path.read_text(encoding="utf-8", errors="ignore")
            soup = BeautifulSoup(html, "html.parser")
            return soup.get_text(separator="\n", strip=True)

        elif ext == ".pdf":
            return cls._read_pdf(path)

        return ""

    @classmethod
    def _read_pdf(cls, path: Path) -> str:
        """Extract text from PDF."""
        try:
            from PyPDF2 import PdfReader
            reader = PdfReader(str(path))
            text_parts = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    text_parts.append(text)
            return "\n\n".join(text_parts)
        except Exception as e:
            return f"[PDF extraction failed: {e}]"
