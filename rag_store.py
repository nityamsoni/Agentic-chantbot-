"""Per-thread PDF indexes that survive restarts, with hybrid search.

Each thread's index is written to ``RAG_DATA_DIR/<hash>/`` as a raw FAISS index
plus JSON chunks. Nothing is pickled, so loading an index never executes code.
A bounded in-process LRU keeps hot retrievers in memory.

Retrieval is hybrid: BM25 keyword search (exact names, skills, acronyms, numbers)
and vector search (meaning) each return candidates, Reciprocal Rank Fusion merges
them, and an optional cross-encoder reranks the merged list. Each stage degrades
to the previous one if it fails, so a reranker problem never breaks retrieval.
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import threading
from time import perf_counter
from typing import Any, Callable, Optional

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
RRF_K = 60  # standard Reciprocal Rank Fusion constant


@dataclass(frozen=True)
class RagSettings:
    data_dir: Path
    top_k: int = 4
    full_document_chars: int = 6000
    max_pdf_bytes: int = 15 * 1024 * 1024
    max_pages: int = 200
    cache_size: int = 32
    candidates: int = 20      # per retriever, before fusion
    rerank_pool: int = 12     # fused candidates sent to the reranker
    reranker: str = ""        # cross-encoder model name; "" disables reranking

    @classmethod
    def from_env(cls) -> "RagSettings":
        reranker = os.getenv("RAG_RERANKER", DEFAULT_RERANKER).strip()
        return cls(
            data_dir=Path(os.getenv("RAG_DATA_DIR", "data/rag")),
            top_k=int(os.getenv("RAG_TOP_K", "4")),
            full_document_chars=int(os.getenv("RAG_FULL_DOCUMENT_CHARS", "6000")),
            max_pdf_bytes=int(float(os.getenv("RAG_MAX_PDF_MB", "15")) * 1024 * 1024),
            max_pages=int(os.getenv("RAG_MAX_PAGES", "200")),
            candidates=int(os.getenv("RAG_CANDIDATES", "20")),
            rerank_pool=int(os.getenv("RAG_RERANK_POOL", "12")),
            reranker="" if reranker.lower() in {"", "0", "off", "none", "false"} else reranker,
        )


_reranker_lock = threading.Lock()


def get_reranker(model_name: str) -> Any:
    """Load a cross-encoder once per process (the warm-up thread and a query may race)."""
    with _reranker_lock:
        return _load_reranker(model_name)


@lru_cache(maxsize=2)
def _load_reranker(model_name: str) -> Any:
    from sentence_transformers import CrossEncoder

    started = perf_counter()
    model = CrossEncoder(model_name, device="cpu", max_length=512)
    logger.info("reranker_loaded seconds=%.2f", perf_counter() - started)
    return model


_TOKEN = re.compile(r"[a-z0-9]+(?:[+#.][a-z0-9+#]*)?")
_BM25_STOPWORDS = frozenset(
    "a an and are as at be by do does for from has have how i in is it its me my of on or our so that the "
    "their them there these they this to was what when where which who why will with you your".split())


def keyword_tokens(text: str) -> list[str]:
    """Lowercase word tokens that keep tech terms like c++, c#, node.js and gpt-4 parts."""
    return [t.rstrip(".") for t in _TOKEN.findall((text or "").lower()) if t not in _BM25_STOPWORDS]


class BM25:
    """Okapi BM25 over the chunks of one document (small, so built in memory on load)."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [Counter(keyword_tokens(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        frequency: Counter = Counter()
        for doc in self.docs:
            frequency.update(doc.keys())
        n = len(self.docs)
        self.idf = {term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in frequency.items()}

    def scores(self, query: str) -> list[float]:
        terms = [t for t in dict.fromkeys(keyword_tokens(query)) if t in self.idf]
        out = []
        for doc, length in zip(self.docs, self.lengths):
            score = 0.0
            for term in terms:
                tf = doc.get(term, 0)
                if tf:
                    norm = self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1.0))
                    score += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
            out.append(score)
        return out

    def top(self, query: str, k: int) -> list[int]:
        scores = self.scores(query)
        ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
        return [i for i in ranked[:k] if scores[i] > 0]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Merge ranked id lists: each id scores sum(1 / (k + rank)). Ties keep first-seen order."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda i: -scores[i])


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
        self._bm25: Optional[BM25] = None
        self._bm25_lock = threading.Lock()

    @property
    def total_chars(self) -> int:
        return sum(len(chunk.page_content) for chunk in self.chunks)

    @property
    def bm25(self) -> BM25:
        with self._bm25_lock:
            if self._bm25 is None:
                self._bm25 = BM25([chunk.page_content for chunk in self.chunks])
            return self._bm25

    def vector_ids(self, query: str, k: int, embed_query: Callable[[str], list[float]]) -> list[int]:
        import numpy as np

        vector = np.asarray([embed_query(query)], dtype="float32")
        _, ids = self.index.search(vector, min(k, len(self.chunks)))
        return [int(i) for i in ids[0] if 0 <= i < len(self.chunks)]

    def keyword_ids(self, query: str, k: int) -> list[int]:
        return self.bm25.top(query, k)

    def search(self, query: str, k: int, embed_query: Callable[[str], list[float]]) -> list[Document]:
        """Vector-only search (kept for callers that want plain semantic results)."""
        return [self.chunks[i] for i in self.vector_ids(query, k, embed_query)]


class RagStore:
    """Thread-safe registry of persisted per-thread indexes."""

    def __init__(self, settings: Optional[RagSettings] = None,
                 embeddings_factory: Callable[[], Any] = get_embeddings,
                 reranker_factory: Optional[Callable[[], Any]] = None) -> None:
        self.settings = settings or RagSettings.from_env()
        self._embeddings_factory = embeddings_factory
        if reranker_factory is None and self.settings.reranker:
            name = self.settings.reranker
            reranker_factory = lambda: get_reranker(name)  # noqa: E731
        self._reranker_factory = reranker_factory
        self._reranker_broken = False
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
        if info["chars"] > self.settings.full_document_chars:
            self.warm_reranker()
        return dict(info)

    def warm_reranker(self) -> None:
        """Load the reranker in the background so the first question doesn't wait for it."""
        if self._reranker_factory is None or self._reranker_broken:
            return

        def load() -> None:
            try:
                self._reranker_factory()
            except Exception as error:  # noqa: BLE001 - retrieval will fall back to fused order
                self._reranker_broken = True
                logger.warning("reranker_warmup_failed error_type=%s", type(error).__name__)

        threading.Thread(target=load, name="reranker-warmup", daemon=True).start()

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

    def hybrid_search(self, index: ThreadIndex, query: str) -> tuple[list[int], str]:
        """BM25 + vector candidates, fused with RRF, then cross-encoder reranked.

        Returns chunk ids (best first) and a label of the stages that actually ran.
        """
        s = self.settings
        rankings, stages = [], []
        try:
            rankings.append(index.vector_ids(query, s.candidates, self._embeddings_factory().embed_query))
            stages.append("vector")
        except Exception as error:  # noqa: BLE001 - keyword search still works without embeddings
            logger.warning("vector_search_failed error_type=%s", type(error).__name__)
        keyword = index.keyword_ids(query, s.candidates)
        if keyword:
            rankings.append(keyword)
            stages.append("keyword")
        if not rankings:
            raise RuntimeError("Document search is unavailable right now.")
        fused = reciprocal_rank_fusion(rankings)
        pool = fused[:max(s.rerank_pool, s.top_k)]
        reranked = self._rerank(query, index, pool)
        if reranked is not None:
            stages.append("rerank")
            pool = reranked
        return pool[:s.top_k], "+".join(stages)

    def _rerank(self, query: str, index: ThreadIndex, ids: list[int]) -> Optional[list[int]]:
        if self._reranker_factory is None or self._reranker_broken or len(ids) < 2:
            return None
        started = perf_counter()
        try:
            model = self._reranker_factory()
            scores = model.predict([(query, index.chunks[i].page_content) for i in ids])
        except Exception as error:  # noqa: BLE001 - fall back to the fused order
            # A model that cannot load (offline, low memory) is not retried on every query.
            self._reranker_broken = True
            logger.warning("reranker_failed error_type=%s", type(error).__name__)
            return None
        logger.info("rerank_seconds=%.3f pool=%d", perf_counter() - started, len(ids))
        order = sorted(range(len(ids)), key=lambda j: -float(scores[j]))
        return [ids[j] for j in order]

    def retrieve(self, thread_id: Optional[str], query: str) -> Optional[dict[str, Any]]:
        """Return the whole document when it is small, otherwise the best chunks (hybrid search)."""
        index = self.get(thread_id)
        if index is None:
            return None
        started = perf_counter()
        search = ""
        try:
            if index.total_chars <= self.settings.full_document_chars:
                docs, mode = list(index.chunks), "full_document"
            else:
                ids, search = self.hybrid_search(index, query)
                docs, mode = [index.chunks[i] for i in ids], "top_k"
        finally:
            logger.info("retrieval_seconds=%.3f search=%s", perf_counter() - started, search or "none")
        return {"docs": docs, "mode": mode, "search": search, "info": dict(index.info)}
