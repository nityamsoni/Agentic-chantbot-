"""Per-thread PDF indexes that survive restarts.

Each thread's index is written to ``RAG_DATA_DIR/<hash>/`` as a raw FAISS index
plus JSON chunks. Nothing is pickled, so loading an index never executes code.
A bounded in-process LRU keeps hot retrievers in memory.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import shutil
import threading
from time import perf_counter
from typing import Any, Callable, Optional

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


@dataclass(frozen=True)
class RagSettings:
    data_dir: Path
    top_k: int = 4
    full_document_chars: int = 6000
    max_pdf_bytes: int = 15 * 1024 * 1024
    max_pages: int = 200
    cache_size: int = 32

    @classmethod
    def from_env(cls) -> "RagSettings":
        return cls(
            data_dir=Path(os.getenv("RAG_DATA_DIR", "data/rag")),
            top_k=int(os.getenv("RAG_TOP_K", "4")),
            full_document_chars=int(os.getenv("RAG_FULL_DOCUMENT_CHARS", "6000")),
            max_pdf_bytes=int(float(os.getenv("RAG_MAX_PDF_MB", "15")) * 1024 * 1024),
            max_pages=int(os.getenv("RAG_MAX_PAGES", "200")),
        )


@lru_cache(maxsize=1)
def get_embeddings() -> Any:
    """Load MiniLM once per process, on first use."""
    from langchain_huggingface import HuggingFaceEmbeddings

    started = perf_counter()
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    logger.info("embedding_model_loaded seconds=%.2f", perf_counter() - started)
    return embeddings


def extract_pdf(file_bytes: bytes, settings: RagSettings) -> list[Document]:
    """Parse a PDF in memory into one Document per non-empty page."""
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    if not file_bytes:
        raise ValueError("The uploaded file is empty.")
    if len(file_bytes) > settings.max_pdf_bytes:
        raise ValueError(f"The PDF is larger than {settings.max_pdf_bytes // (1024 * 1024)} MB.")
    if not file_bytes.lstrip()[:5] == b"%PDF-":
        raise ValueError("The file is not a valid PDF.")
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:
                raise ValueError("The PDF is password-protected. Upload an unlocked copy.") from None
        if len(reader.pages) > settings.max_pages:
            raise ValueError(f"The PDF has more than {settings.max_pages} pages.")
        labels = list(getattr(reader, "page_labels", []) or [])
        documents = []
        for index, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:
                label = labels[index] if index < len(labels) else str(index + 1)
                documents.append(Document(page_content=text,
                                          metadata={"page": index, "page_label": label}))
    except ValueError:
        raise
    except (PdfReadError, Exception) as error:  # noqa: BLE001 - malformed PDFs raise many types
        logger.warning("pdf_parse_failed error_type=%s", type(error).__name__)
        raise ValueError("The PDF could not be read. Upload an unencrypted PDF with selectable text.") from None
    if not documents:
        raise ValueError("No readable text found. The PDF may be scanned; upload a text-based PDF.")
    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(documents)


class ThreadIndex:
    """One PDF's chunks and vectors."""

    def __init__(self, chunks: list[Document], index: Any, info: dict[str, Any]) -> None:
        self.chunks = chunks
        self.index = index
        self.info = info

    @property
    def total_chars(self) -> int:
        return sum(len(chunk.page_content) for chunk in self.chunks)

    def search(self, query: str, k: int, embed_query: Callable[[str], list[float]]) -> list[Document]:
        import numpy as np

        vector = np.asarray([embed_query(query)], dtype="float32")
        _, ids = self.index.search(vector, min(k, len(self.chunks)))
        return [self.chunks[i] for i in ids[0] if 0 <= i < len(self.chunks)]


class RagStore:
    """Thread-safe registry of persisted per-thread indexes."""

    def __init__(self, settings: Optional[RagSettings] = None,
                 embeddings_factory: Callable[[], Any] = get_embeddings) -> None:
        self.settings = settings or RagSettings.from_env()
        self._embeddings_factory = embeddings_factory
        self._cache: "OrderedDict[str, ThreadIndex]" = OrderedDict()
        self._lock = threading.RLock()

    def _thread_dir(self, thread_id: str) -> Path:
        digest = hashlib.sha256(str(thread_id).encode()).hexdigest()[:40]
        return self.settings.data_dir / digest

    def _remember(self, thread_id: str, index: ThreadIndex) -> None:
        with self._lock:
            self._cache[thread_id] = index
            self._cache.move_to_end(thread_id)
            while len(self._cache) > self.settings.cache_size:
                self._cache.popitem(last=False)

    def ingest(self, file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict[str, Any]:
        import faiss
        import numpy as np

        started = perf_counter()
        thread_id = str(thread_id)
        digest = hashlib.sha256(file_bytes or b"").hexdigest()
        current = self.get(thread_id)
        if current is not None and current.info.get("digest") == digest:
            return dict(current.info)

        documents = extract_pdf(file_bytes, self.settings)
        chunks = split_documents(documents)
        if not chunks:
            raise ValueError("No readable text found. Upload a text-based PDF.")
        vectors = np.asarray(self._embeddings_factory().embed_documents(
            [chunk.page_content for chunk in chunks]), dtype="float32")
        index = faiss.IndexFlatIP(vectors.shape[1])  # vectors are normalised: inner product = cosine
        index.add(vectors)
        safe_name = os.path.basename(filename or "document.pdf")[:120] or "document.pdf"
        info = {"filename": safe_name, "documents": len(documents), "chunks": len(chunks),
                "digest": digest, "chars": sum(len(c.page_content) for c in chunks)}
        self._persist(thread_id, chunks, index, info)
        self._remember(thread_id, ThreadIndex(chunks, index, info))
        logger.info("ingestion_seconds=%.3f chunks=%d", perf_counter() - started, len(chunks))
        return dict(info)

    def _persist(self, thread_id: str, chunks: list[Document], index: Any, info: dict[str, Any]) -> None:
        import faiss

        target = self._thread_dir(thread_id)
        temp = target.with_name(target.name + ".tmp")
        try:
            if temp.exists():
                shutil.rmtree(temp)
            temp.mkdir(parents=True, exist_ok=True)
            faiss.write_index(index, str(temp / "index.faiss"))
            (temp / "chunks.json").write_text(json.dumps(
                [{"text": c.page_content, "metadata": c.metadata} for c in chunks]), encoding="utf-8")
            (temp / "info.json").write_text(json.dumps({**info, "thread_id": thread_id}), encoding="utf-8")
            if target.exists():
                shutil.rmtree(target)
            temp.rename(target)
        except OSError as error:
            # Persistence is best effort: the in-memory index still serves this process.
            logger.warning("rag_persist_failed error_type=%s", type(error).__name__)

    def _load(self, thread_id: str) -> Optional[ThreadIndex]:
        import faiss

        folder = self._thread_dir(thread_id)
        try:
            info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
            if info.get("thread_id") != thread_id:
                return None
            raw = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
            chunks = [Document(page_content=item["text"], metadata=item.get("metadata", {})) for item in raw]
            index = faiss.read_index(str(folder / "index.faiss"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            logger.warning("rag_load_failed error_type=%s", type(error).__name__)
            return None
        info.pop("thread_id", None)
        return ThreadIndex(chunks, index, info)

    def get(self, thread_id: Optional[str]) -> Optional[ThreadIndex]:
        if not thread_id:
            return None
        thread_id = str(thread_id)
        with self._lock:
            cached = self._cache.get(thread_id)
            if cached is not None:
                self._cache.move_to_end(thread_id)
                return cached
        loaded = self._load(thread_id)
        if loaded is not None:
            self._remember(thread_id, loaded)
        return loaded

    def info(self, thread_id: Optional[str]) -> Optional[dict[str, Any]]:
        index = self.get(thread_id)
        return dict(index.info) if index else None

    def retrieve(self, thread_id: Optional[str], query: str) -> Optional[dict[str, Any]]:
        """Return the whole document when it is small, otherwise the top-k chunks."""
        index = self.get(thread_id)
        if index is None:
            return None
        started = perf_counter()
        try:
            if index.total_chars <= self.settings.full_document_chars:
                docs, mode = list(index.chunks), "full_document"
            else:
                docs = index.search(query, self.settings.top_k,
                                    self._embeddings_factory().embed_query)
                docs.sort(key=lambda d: (d.metadata.get("page", 0), index.chunks.index(d)))
                mode = "top_k"
        finally:
            logger.info("retrieval_seconds=%.3f", perf_counter() - started)
        return {"docs": docs, "mode": mode, "info": dict(index.info)}
