"""FAISS Vector Database builder and query store for the FIS Asset Finance RAG system (Step 4).

Implements Step 4 (Vector DB) downstream of:
  - Step 1 (Ingestion): ``scr/1_Ingestion/loader.py``
  - Step 2 (Chunking):  ``scr/2_Chunking/Chunker.py``
                        -> ``scr/2_Chunking/output/chunks_*.jsonl``
  - Step 3 (Embedding): ``scr/3_Embedding/Embedding.py``
                        -> ``scr/3_Embedding/Data/vector_embeddings.jsonl``

Default configuration:
  - Input vectors: ``scr/3_Embedding/Data/vector_embeddings.jsonl``
  - Parent store:  ``scr/2_Chunking/output/chunks_hierarchical_parents.jsonl``
                   (auto-loaded when present for Parent-Child RAG expansion)
  - Vector DB:     FAISS (``IndexIDMap2(IndexFlatIP)`` by default for exact cosine
                   similarity over L2-normalized 1024-dim ``BAAI/bge-large-en-v1.5``
                   embeddings; also supports ``flat_l2``, ``hnsw_ip``, ``ivf_ip``)
  - Output dir:    ``scr/4_VectorDB/VectorDB/``
                   (``C:\\D Drive\\Study Material\\M.Tech\\SEM 4\\RAG_AssetFinance\\scr\\4_VectorDB\\VectorDB``)
                   Persists:
                     * ``faiss_index.bin``       — Serialized FAISS vector index
                     * ``metadata.jsonl``        — Chunk text & metadata (without raw vectors)
                     * ``parent_docstore.jsonl`` — Parent chunks for hierarchical expansion
                     * ``id_map.json``           — Bidirectional ``vector_id <-> chunk_id`` map
                     * ``index_manifest.json``   — Index schema, counts, model & telemetry
  - API key:       Loaded from ``.env`` (``HUGGINGFACEHUB_API_TOKEN``, ``HF_TOKEN``,
                   or ``HUGGINGFACE_API_KEY``) for live query embedding via Step 3's
                   ``TextEmbedder``
  - Logs:          Datetime-stamped log file in ``scr/4_VectorDB/`` recording run config,
                   batch insertion telemetry, round-trip verification, and JSON summary.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

logger = logging.getLogger(__name__)

IndexType = Literal["flat_ip", "flat_l2", "hnsw_ip", "ivf_ip"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_EMBEDDINGS_PATH = PROJECT_ROOT / "scr" / "3_Embedding" / "Data" / "vector_embeddings.jsonl"
DEFAULT_PARENTS_PATH = (
    PROJECT_ROOT / "scr" / "2_Chunking" / "output" / "chunks_hierarchical_parents.jsonl"
)
DEFAULT_EMBEDDING_SCRIPT_PATH = PROJECT_ROOT / "scr" / "3_Embedding" / "Embedding.py"
DEFAULT_LOG_DIR = Path(__file__).resolve().parent
DEFAULT_VECTORDB_DIR = DEFAULT_LOG_DIR / "VectorDB"

INDEX_FILENAME = "faiss_index.bin"
METADATA_FILENAME = "metadata.jsonl"
PARENT_DOCSTORE_FILENAME = "parent_docstore.jsonl"
ID_MAP_FILENAME = "id_map.json"
MANIFEST_FILENAME = "index_manifest.json"

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

ENV_TOKEN_KEYS: tuple[str, ...] = (
    "HUGGINGFACEHUB_API_TOKEN",
    "HF_TOKEN",
    "HUGGINGFACE_API_KEY",
)


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _local_now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _import_faiss() -> Any:
    """Lazy-import FAISS with a clear installation hint if missing."""
    try:
        import faiss  # type: ignore

        return faiss
    except ImportError as exc:
        raise ImportError(
            "FAISS is not installed in the active Python environment. "
            "Install it with: pip install faiss-cpu"
        ) from exc


def load_dotenv(env_path: str | Path = DEFAULT_ENV_PATH) -> dict[str, str]:
    """Parse a ``.env`` file using pure Python stdlib without logging secret values.

    Populates ``os.environ`` only for keys not already set in the environment,
    and returns the parsed key-value mapping.
    """
    path = Path(env_path)
    parsed: dict[str, str] = {}
    if not path.exists():
        return parsed

    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        val = raw_val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            parsed[key] = val
            os.environ.setdefault(key, val)
    return parsed


def resolve_hf_api_token(
    env_path: str | Path = DEFAULT_ENV_PATH,
    explicit_token: str | None = None,
) -> tuple[str | None, str | None]:
    """Return ``(token, source_key_name)`` from explicit arg, env vars, or ``.env``."""
    if explicit_token and explicit_token.strip():
        return explicit_token.strip(), "explicit"

    dotenv_values = load_dotenv(env_path)
    for key in ENV_TOKEN_KEYS:
        val = os.environ.get(key) or dotenv_values.get(key)
        if val and val.strip():
            return val.strip(), key
    return None, None


def _l2_normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a float32 2D matrix in-place-safe fashion."""
    arr = np.ascontiguousarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return np.ascontiguousarray(arr / safe_norms, dtype=np.float32)


def _format_query_for_model(query: str, model_name: str) -> str:
    """Apply model-specific retrieval query instruction when applicable (e.g., BGE v1.5)."""
    cleaned = query.strip()
    if "bge" in model_name.lower() and not cleaned.startswith(BGE_QUERY_INSTRUCTION):
        return f"{BGE_QUERY_INSTRUCTION}{cleaned}"
    return cleaned


def _load_embedding_module() -> Any:
    """Dynamically import ``scr/3_Embedding/Embedding.py`` to reuse ``TextEmbedder``."""
    if not DEFAULT_EMBEDDING_SCRIPT_PATH.exists():
        raise FileNotFoundError(
            f"Embedding script not found at: {DEFAULT_EMBEDDING_SCRIPT_PATH}"
        )
    module_name = "rag_step3_embedding"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, DEFAULT_EMBEDDING_SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Unable to load embedding module from: {DEFAULT_EMBEDDING_SCRIPT_PATH}"
        )
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _sanitize_preview(text: str, max_chars: int = 180) -> str:
    single = " ".join(text.replace("\r\n", "\n").replace("\r", "\n").splitlines()).strip()
    if max_chars > 0 and len(single) > max_chars:
        return single[:max_chars].rstrip() + "..."
    return single


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass
class StoredChunk:
    """Chunk record persisted alongside the FAISS index (without the dense vector)."""

    vector_id: int
    chunk_id: str
    doc_id: str
    content: str
    parent_id: str | None = None
    strategy: str = ""
    level: str = ""
    chunk_index: int = 0
    char_count: int = 0
    token_estimate: int = 0
    embedding_dim: int = 0
    embedding_model: str = ""
    embedded_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vector_id": self.vector_id,
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "parent_id": self.parent_id,
            "strategy": self.strategy,
            "level": self.level,
            "chunk_index": self.chunk_index,
            "content": self.content,
            "char_count": self.char_count,
            "token_estimate": self.token_estimate,
            "embedding_dim": self.embedding_dim,
            "embedding_model": self.embedding_model,
            "embedded_at": self.embedded_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StoredChunk:
        return cls(
            vector_id=int(data["vector_id"]),
            chunk_id=str(data["chunk_id"]),
            doc_id=str(data.get("doc_id") or ""),
            content=str(data.get("content") or ""),
            parent_id=data.get("parent_id"),
            strategy=str(data.get("strategy") or ""),
            level=str(data.get("level") or ""),
            chunk_index=int(data.get("chunk_index") or 0),
            char_count=int(data.get("char_count") or len(str(data.get("content") or ""))),
            token_estimate=int(data.get("token_estimate") or 0),
            embedding_dim=int(data.get("embedding_dim") or 0),
            embedding_model=str(data.get("embedding_model") or ""),
            embedded_at=str(data.get("embedded_at") or ""),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class SearchHit:
    """A single similarity search result returned by ``FAISSVectorStore``."""

    rank: int
    score: float
    vector_id: int
    chunk: StoredChunk
    parent_chunk: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "score": round(float(self.score), 6),
            "vector_id": self.vector_id,
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "parent_id": self.chunk.parent_id,
            "source_system": self.chunk.metadata.get("source_system"),
            "content": self.chunk.content,
            "metadata": self.chunk.metadata,
            "parent_content": self.parent_chunk.get("content") if self.parent_chunk else None,
        }


@dataclass
class SourceIndexStats:
    """Per-source vector insertion telemetry."""

    source: str
    vectors_inserted: int = 0
    vectors_skipped_duplicate: int = 0
    vectors_skipped_invalid: int = 0
    parent_chunks_linked: int = 0


@dataclass
class VerificationReport:
    """Round-trip disk reload and self-retrieval verification summary."""

    reloaded_ok: bool
    expected_ntotal: int
    reloaded_ntotal: int
    reloaded_dimension: int
    samples_tested: int
    self_retrieval_hits: int
    avg_self_score: float
    avg_query_latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VectorStoreBuildSummary:
    """Aggregate summary emitted at the end of a Vector DB build/update run."""

    mode: str  # "rebuild" | "append"
    index_type: str
    metric: str
    faiss_version: str
    embedding_model: str
    dimension: int
    normalized: bool
    input_embeddings_path: str
    input_parents_path: str | None
    output_dir: str
    total_records_read: int = 0
    total_vectors_inserted: int = 0
    total_vectors_in_index: int = 0
    total_duplicates_skipped: int = 0
    total_invalid_skipped: int = 0
    total_parents_loaded: int = 0
    batch_size: int = 512
    load_elapsed_seconds: float = 0.0
    index_build_elapsed_seconds: float = 0.0
    save_elapsed_seconds: float = 0.0
    total_elapsed_seconds: float = 0.0
    artifact_sizes_bytes: dict[str, int] = field(default_factory=dict)
    sources: dict[str, SourceIndexStats] = field(default_factory=dict)
    verification: VerificationReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "index_type": self.index_type,
            "metric": self.metric,
            "faiss_version": self.faiss_version,
            "embedding_model": self.embedding_model,
            "dimension": self.dimension,
            "normalized": self.normalized,
            "input_embeddings_path": self.input_embeddings_path,
            "input_parents_path": self.input_parents_path,
            "output_dir": self.output_dir,
            "total_records_read": self.total_records_read,
            "total_vectors_inserted": self.total_vectors_inserted,
            "total_vectors_in_index": self.total_vectors_in_index,
            "total_duplicates_skipped": self.total_duplicates_skipped,
            "total_invalid_skipped": self.total_invalid_skipped,
            "total_parents_loaded": self.total_parents_loaded,
            "batch_size": self.batch_size,
            "load_elapsed_seconds": round(self.load_elapsed_seconds, 4),
            "index_build_elapsed_seconds": round(self.index_build_elapsed_seconds, 4),
            "save_elapsed_seconds": round(self.save_elapsed_seconds, 4),
            "total_elapsed_seconds": round(self.total_elapsed_seconds, 4),
            "artifact_sizes_bytes": self.artifact_sizes_bytes,
            "sources": {name: asdict(st) for name, st in self.sources.items()},
            "verification": self.verification.to_dict() if self.verification else None,
        }


# ---------------------------------------------------------------------------
# Input Loading Helpers
# ---------------------------------------------------------------------------


def load_embeddings_jsonl(
    embeddings_path: str | Path,
) -> tuple[list[dict[str, Any]], int]:
    """Read embedded chunk records from ``vector_embeddings.jsonl``.

    Returns ``(valid_records, invalid_skipped_count)``.
    """
    path = Path(embeddings_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Vector embeddings file not found: {path}. "
            "Run scr/3_Embedding/Embedding.py first or pass --embeddings."
        )

    records: list[dict[str, Any]] = []
    invalid_count = 0

    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc

            vec = rec.get("embedding")
            chunk_id = str(rec.get("chunk_id") or "").strip()
            if not chunk_id or not isinstance(vec, list) or not vec:
                invalid_count += 1
                logger.warning("Skipping invalid embedding record at line %d (missing chunk_id/embedding)", line_no)
                continue

            records.append(rec)

    return records, invalid_count


def load_parent_chunks_jsonl(parents_path: str | Path) -> dict[str, dict[str, Any]]:
    """Read hierarchical parent chunks into a ``parent_id -> record`` lookup dict."""
    path = Path(parents_path)
    if not path.exists():
        return {}

    parents: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in parents file at {path}:{line_no}: {exc}") from exc
            cid = str(rec.get("chunk_id") or "").strip()
            if cid:
                parents[cid] = rec
    return parents


# ---------------------------------------------------------------------------
# FAISS Index Factory
# ---------------------------------------------------------------------------


def _metric_name_for_index_type(index_type: IndexType) -> str:
    if index_type == "flat_l2":
        return "l2"
    return "cosine_ip"


def _create_faiss_index(
    dimension: int,
    index_type: IndexType = "flat_ip",
    hnsw_m: int = 32,
    hnsw_ef_construction: int = 200,
    ivf_nlist: int | None = None,
    expected_count: int = 0,
) -> Any:
    """Create a configured FAISS index wrapped with explicit int64 vector IDs."""
    faiss = _import_faiss()

    if index_type == "flat_ip":
        base = faiss.IndexFlatIP(dimension)
        return faiss.IndexIDMap2(base)

    if index_type == "flat_l2":
        base = faiss.IndexFlatL2(dimension)
        return faiss.IndexIDMap2(base)

    if index_type == "hnsw_ip":
        base = faiss.IndexHNSWFlat(dimension, hnsw_m, faiss.METRIC_INNER_PRODUCT)
        base.hnsw.efConstruction = hnsw_ef_construction
        base.hnsw.efSearch = 64
        return faiss.IndexIDMap(base)

    if index_type == "ivf_ip":
        nlist = ivf_nlist or max(1, min(128, int(math.sqrt(max(expected_count, 1)))))
        quantizer = faiss.IndexFlatIP(dimension)
        base = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)
        base.nprobe = min(nlist, max(4, nlist // 4))
        return faiss.IndexIDMap2(base)

    raise ValueError(
        f"Unsupported index_type '{index_type}'. "
        "Choose from: flat_ip, flat_l2, hnsw_ip, ivf_ip."
    )


def _matches_filters(chunk: StoredChunk, filters: dict[str, Any] | None) -> bool:
    """Return True if *chunk* satisfies every key-value predicate in *filters*."""
    if not filters:
        return True

    meta = chunk.metadata or {}
    for key, expected in filters.items():
        if key in ("chunk_id", "doc_id", "parent_id", "strategy", "level"):
            actual = getattr(chunk, key, None)
        else:
            actual = meta.get(key)

        if isinstance(expected, (list, tuple, set, frozenset)):
            expected_norm = {str(v).lower() for v in expected}
            if isinstance(actual, list):
                if not any(str(item).lower() in expected_norm for item in actual):
                    return False
            elif actual is None or str(actual).lower() not in expected_norm:
                return False
        else:
            expected_str = str(expected).lower()
            if isinstance(actual, list):
                if not any(str(item).lower() == expected_str for item in actual):
                    return False
            elif actual is None or str(actual).lower() != expected_str:
                return False
    return True


# ---------------------------------------------------------------------------
# Core FAISS Vector Store
# ---------------------------------------------------------------------------


class FAISSVectorStore:
    """Persistent FAISS vector store with chunk metadata, parent docstore, and search API."""

    def __init__(
        self,
        dimension: int,
        index_type: IndexType = "flat_ip",
        embedding_model: str = "BAAI/bge-large-en-v1.5",
        normalize: bool = True,
        index: Any | None = None,
        chunks_by_vector_id: dict[int, StoredChunk] | None = None,
        chunk_id_to_vector_id: dict[str, int] | None = None,
        parents_by_id: dict[str, dict[str, Any]] | None = None,
        created_at: str | None = None,
        updated_at: str | None = None,
        expected_count: int = 0,
    ) -> None:
        if dimension <= 0:
            raise ValueError(f"Embedding dimension must be positive, got {dimension}")

        self.dimension = int(dimension)
        self.index_type: IndexType = index_type
        self.metric = _metric_name_for_index_type(index_type)
        self.embedding_model = embedding_model
        self.normalize = normalize
        self.index = (
            index
            if index is not None
            else _create_faiss_index(
                dimension=self.dimension,
                index_type=index_type,
                expected_count=expected_count,
            )
        )
        self.chunks_by_vector_id: dict[int, StoredChunk] = (
            dict(chunks_by_vector_id) if chunks_by_vector_id else {}
        )
        self.chunk_id_to_vector_id: dict[str, int] = (
            dict(chunk_id_to_vector_id) if chunk_id_to_vector_id else {}
        )
        self.parents_by_id: dict[str, dict[str, Any]] = (
            dict(parents_by_id) if parents_by_id else {}
        )
        self.created_at = created_at or _utc_now_iso()
        self.updated_at = updated_at or self.created_at
        self._next_vector_id: int = (
            (max(self.chunks_by_vector_id.keys()) + 1) if self.chunks_by_vector_id else 0
        )

    @property
    def ntotal(self) -> int:
        return int(self.index.ntotal)

    def get_chunk(self, chunk_id: str) -> StoredChunk | None:
        vid = self.chunk_id_to_vector_id.get(chunk_id)
        if vid is None:
            return None
        return self.chunks_by_vector_id.get(vid)

    def get_parent(self, parent_id: str | None) -> dict[str, Any] | None:
        if not parent_id:
            return None
        return self.parents_by_id.get(parent_id)

    def set_parents(self, parents: dict[str, dict[str, Any]]) -> None:
        self.parents_by_id.update(parents)
        self.updated_at = _utc_now_iso()

    def add_records(
        self,
        records: Sequence[dict[str, Any]],
        batch_size: int = 512,
        log_batches: bool = True,
    ) -> tuple[int, int, int, dict[str, SourceIndexStats]]:
        """Insert embedded chunk records into FAISS in batches.

        Returns ``(inserted_count, duplicate_skipped, invalid_skipped, per_source_stats)``.
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        source_stats: dict[str, SourceIndexStats] = {}

        def _get_stat(rec: dict[str, Any]) -> SourceIndexStats:
            meta = rec.get("metadata") or {}
            src = str(meta.get("source_system") or "Unknown")
            if src not in source_stats:
                source_stats[src] = SourceIndexStats(source=src)
            return source_stats[src]

        prepared_chunks: list[StoredChunk] = []
        prepared_vectors: list[list[float]] = []
        duplicate_skipped = 0
        invalid_skipped = 0

        for rec in records:
            stat = _get_stat(rec)
            chunk_id = str(rec.get("chunk_id") or "").strip()
            if not chunk_id:
                invalid_skipped += 1
                stat.vectors_skipped_invalid += 1
                continue

            existing_vid = self.chunk_id_to_vector_id.get(chunk_id)
            if existing_vid is not None:
                existing_chunk = self.chunks_by_vector_id.get(existing_vid)
                old_hash = (
                    (existing_chunk.metadata or {}).get("content_hash")
                    if existing_chunk is not None
                    else None
                )
                new_hash = (rec.get("metadata") or {}).get("content_hash")
                if (
                    new_hash is not None
                    and old_hash is not None
                    and new_hash != old_hash
                    and self.index_type in ("flat_ip", "flat_l2", "ivf_ip")
                ):
                    self.delete_by_chunk_ids([chunk_id])
                    logger.info("Replacing modified chunk in FAISS index: %s", chunk_id)
                else:
                    duplicate_skipped += 1
                    stat.vectors_skipped_duplicate += 1
                    continue

            raw_vec = rec.get("embedding")
            if not isinstance(raw_vec, list) or len(raw_vec) != self.dimension:
                invalid_skipped += 1
                stat.vectors_skipped_invalid += 1
                logger.warning(
                    "Skipping chunk %s: expected dim=%d, got %s",
                    chunk_id,
                    self.dimension,
                    len(raw_vec) if isinstance(raw_vec, list) else type(raw_vec).__name__,
                )
                continue

            vec_arr = np.asarray(raw_vec, dtype=np.float32)
            if not np.all(np.isfinite(vec_arr)):
                invalid_skipped += 1
                stat.vectors_skipped_invalid += 1
                logger.warning("Skipping chunk %s: embedding contains NaN or Inf", chunk_id)
                continue

            vector_id = self._next_vector_id
            self._next_vector_id += 1

            content = str(rec.get("content") or "")
            meta = dict(rec.get("metadata") or {})
            parent_id = rec.get("parent_id")

            stored = StoredChunk(
                vector_id=vector_id,
                chunk_id=chunk_id,
                doc_id=str(rec.get("doc_id") or ""),
                content=content,
                parent_id=str(parent_id) if parent_id else None,
                strategy=str(rec.get("strategy") or ""),
                level=str(rec.get("level") or ""),
                chunk_index=int(rec.get("chunk_index") or 0),
                char_count=int(rec.get("char_count") or len(content)),
                token_estimate=int(rec.get("token_estimate") or 0),
                embedding_dim=self.dimension,
                embedding_model=str(rec.get("embedding_model") or self.embedding_model),
                embedded_at=str(rec.get("embedded_at") or ""),
                metadata=meta,
            )

            self.chunk_id_to_vector_id[chunk_id] = vector_id
            self.chunks_by_vector_id[vector_id] = stored
            prepared_chunks.append(stored)
            prepared_vectors.append(raw_vec)

            stat.vectors_inserted += 1
            if stored.parent_id and stored.parent_id in self.parents_by_id:
                stat.parent_chunks_linked += 1

        if not prepared_vectors:
            return 0, duplicate_skipped, invalid_skipped, source_stats

        all_matrix = np.asarray(prepared_vectors, dtype=np.float32)
        if self.normalize:
            all_matrix = _l2_normalize_matrix(all_matrix)
        else:
            all_matrix = np.ascontiguousarray(all_matrix, dtype=np.float32)

        all_ids = np.asarray([c.vector_id for c in prepared_chunks], dtype=np.int64)

        # Train IVF index if required before adding vectors
        if not self.index.is_trained:
            t_train = time.perf_counter()
            logger.info(
                "Training FAISS %s index on %d vectors (dim=%d)...",
                self.index_type,
                len(all_matrix),
                self.dimension,
            )
            self.index.train(all_matrix)
            logger.info("FAISS index training completed in %.4fs", time.perf_counter() - t_train)

        total_to_add = len(prepared_chunks)
        total_batches = (total_to_add + batch_size - 1) // batch_size

        for batch_idx, start in enumerate(range(0, total_to_add, batch_size), start=1):
            end = min(start + batch_size, total_to_add)
            t_batch = time.perf_counter()
            self.index.add_with_ids(all_matrix[start:end], all_ids[start:end])
            batch_elapsed = time.perf_counter() - t_batch
            if log_batches:
                logger.info(
                    "Batch %d/%d | Date: %s | Inserted: %d vectors (IDs %d..%d) | Total in FAISS: %d | Time: %.4fs",
                    batch_idx,
                    total_batches,
                    _local_now_str(),
                    end - start,
                    int(all_ids[start]),
                    int(all_ids[end - 1]),
                    int(self.index.ntotal),
                    batch_elapsed,
                )

        self.updated_at = _utc_now_iso()
        return total_to_add, duplicate_skipped, invalid_skipped, source_stats

    def delete_by_chunk_ids(self, chunk_ids: Sequence[str]) -> int:
        """Remove vectors by ``chunk_id`` (supported on ``flat_ip``, ``flat_l2``, ``ivf_ip``)."""
        faiss = _import_faiss()
        ids_to_remove: list[int] = []
        valid_cids: list[str] = []
        for cid in chunk_ids:
            vid = self.chunk_id_to_vector_id.get(cid)
            if vid is not None:
                ids_to_remove.append(vid)
                valid_cids.append(cid)

        if not ids_to_remove:
            return 0

        selector = faiss.IDSelectorBatch(np.asarray(ids_to_remove, dtype=np.int64))
        removed = int(self.index.remove_ids(selector))
        for cid, vid in zip(valid_cids, ids_to_remove):
            self.chunk_id_to_vector_id.pop(cid, None)
            self.chunks_by_vector_id.pop(vid, None)
        self.updated_at = _utc_now_iso()
        return removed

    def reconstruct_vector(self, vector_id: int) -> np.ndarray:
        """Reconstruct the stored vector for *vector_id* (supported on IndexIDMap2)."""
        vec = self.index.reconstruct(int(vector_id))
        return np.asarray(vec, dtype=np.float32)

    def search_vector(
        self,
        query_vector: Sequence[float] | np.ndarray,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        include_parent: bool = True,
    ) -> list[SearchHit]:
        """Search FAISS by dense vector with optional metadata filtering & parent lookup."""
        if top_k <= 0 or self.ntotal == 0:
            return []

        q = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        if q.shape[1] != self.dimension:
            raise ValueError(
                f"Query vector dimension mismatch: expected {self.dimension}, got {q.shape[1]}"
            )
        if self.normalize:
            q = _l2_normalize_matrix(q)
        else:
            q = np.ascontiguousarray(q, dtype=np.float32)

        k_eff = min(top_k, self.ntotal)

        if filters:
            matching_ids = [
                vid
                for vid, chunk in self.chunks_by_vector_id.items()
                if _matches_filters(chunk, filters)
            ]
            if not matching_ids:
                return []

            # Prefer FAISS pre-filtering via SearchParameters + IDSelectorBatch when supported
            scores: np.ndarray | None = None
            indices: np.ndarray | None = None
            if self.index_type in ("flat_ip", "flat_l2"):
                try:
                    faiss = _import_faiss()
                    sel = faiss.IDSelectorBatch(np.asarray(matching_ids, dtype=np.int64))
                    params = faiss.SearchParameters(sel=sel)
                    scores, indices = self.index.search(
                        q, min(top_k, len(matching_ids)), params=params
                    )
                except Exception:
                    scores = None
                    indices = None

            if scores is None or indices is None:
                # Fallback: over-fetch and post-filter
                fetch_k = min(self.ntotal, max(top_k * 10, len(matching_ids)))
                scores, indices = self.index.search(q, fetch_k)
        else:
            scores, indices = self.index.search(q, k_eff)

        hits: list[SearchHit] = []
        for score, vid in zip(scores[0].tolist(), indices[0].tolist()):
            if vid < 0:
                continue
            chunk = self.chunks_by_vector_id.get(int(vid))
            if chunk is None:
                continue
            if filters and not _matches_filters(chunk, filters):
                continue
            parent = self.get_parent(chunk.parent_id) if include_parent else None
            hits.append(
                SearchHit(
                    rank=len(hits) + 1,
                    score=float(score),
                    vector_id=int(vid),
                    chunk=chunk,
                    parent_chunk=parent,
                )
            )
            if len(hits) >= top_k:
                break
        return hits

    def search_text(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        include_parent: bool = True,
        embedder: Any | None = None,
        env_path: str | Path = DEFAULT_ENV_PATH,
        backend: str = "local_onnx",
    ) -> list[SearchHit]:
        """Embed a natural-language query using Step 3's ``TextEmbedder`` and search FAISS."""
        if not query or not query.strip():
            return []

        if embedder is None:
            emb_mod = _load_embedding_module()
            token, _ = resolve_hf_api_token(env_path=env_path)
            embedder = emb_mod.TextEmbedder(
                model=self.embedding_model,
                backend=backend,
                api_token=token,
                normalize=self.normalize,
            )

        formatted_query = _format_query_for_model(query, self.embedding_model)
        query_vec = embedder.embed_batch([formatted_query])[0]
        return self.search_vector(
            query_vector=query_vec,
            top_k=top_k,
            filters=filters,
            include_parent=include_parent,
        )

    def source_distribution(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for chunk in self.chunks_by_vector_id.values():
            src = str((chunk.metadata or {}).get("source_system") or "Unknown")
            counts[src] = counts.get(src, 0) + 1
        return dict(sorted(counts.items()))

    def save(self, output_dir: str | Path = DEFAULT_VECTORDB_DIR) -> dict[str, int]:
        """Persist FAISS index, metadata JSONL, parent docstore, ID map, and manifest.

        Returns a dict mapping each saved filename to its byte size.
        """
        faiss = _import_faiss()
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        index_path = out / INDEX_FILENAME
        metadata_path = out / METADATA_FILENAME
        parents_path = out / PARENT_DOCSTORE_FILENAME
        id_map_path = out / ID_MAP_FILENAME
        manifest_path = out / MANIFEST_FILENAME

        # 1. Write binary FAISS index
        faiss.write_index(self.index, str(index_path))

        # 2. Write ordered chunk metadata JSONL (excluding raw embedding vectors)
        with metadata_path.open("w", encoding="utf-8") as fh:
            for vid in sorted(self.chunks_by_vector_id.keys()):
                fh.write(
                    json.dumps(self.chunks_by_vector_id[vid].to_dict(), ensure_ascii=False) + "\n"
                )

        # 3. Write parent docstore JSONL (if parents are loaded)
        saved_files = [index_path, metadata_path, id_map_path, manifest_path]
        if self.parents_by_id:
            with parents_path.open("w", encoding="utf-8") as fh:
                for pid in sorted(self.parents_by_id.keys()):
                    fh.write(json.dumps(self.parents_by_id[pid], ensure_ascii=False) + "\n")
            saved_files.append(parents_path)

        # 4. Write ID map
        id_map_payload = {
            "vector_id_to_chunk_id": {
                str(vid): self.chunks_by_vector_id[vid].chunk_id
                for vid in sorted(self.chunks_by_vector_id.keys())
            },
            "chunk_id_to_vector_id": self.chunk_id_to_vector_id,
        }
        id_map_path.write_text(
            json.dumps(id_map_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        # 5. Write index manifest
        manifest = {
            "vector_db": "FAISS",
            "faiss_version": getattr(faiss, "__version__", "unknown"),
            "index_type": self.index_type,
            "metric": self.metric,
            "dimension": self.dimension,
            "normalized": self.normalize,
            "embedding_model": self.embedding_model,
            "total_vectors": self.ntotal,
            "total_metadata_records": len(self.chunks_by_vector_id),
            "total_parent_chunks": len(self.parents_by_id),
            "source_distribution": self.source_distribution(),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "files": {
                "index": INDEX_FILENAME,
                "metadata": METADATA_FILENAME,
                "id_map": ID_MAP_FILENAME,
                "parent_docstore": PARENT_DOCSTORE_FILENAME if self.parents_by_id else None,
            },
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        sizes: dict[str, int] = {}
        for fpath in saved_files:
            if fpath.exists():
                sizes[fpath.name] = fpath.stat().st_size
        return sizes

    @classmethod
    def load(cls, vector_db_dir: str | Path = DEFAULT_VECTORDB_DIR) -> FAISSVectorStore:
        """Reload a persisted FAISS Vector DB from disk."""
        faiss = _import_faiss()
        base = Path(vector_db_dir)
        manifest_path = base / MANIFEST_FILENAME
        index_path = base / INDEX_FILENAME
        metadata_path = base / METADATA_FILENAME

        if not manifest_path.exists() or not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                f"Incomplete or missing FAISS Vector DB in {base}. "
                f"Expected {INDEX_FILENAME}, {METADATA_FILENAME}, and {MANIFEST_FILENAME}."
            )

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        index = faiss.read_index(str(index_path))

        chunks_by_vid: dict[int, StoredChunk] = {}
        cid_to_vid: dict[str, int] = {}
        with metadata_path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                stored = StoredChunk.from_dict(rec)
                chunks_by_vid[stored.vector_id] = stored
                cid_to_vid[stored.chunk_id] = stored.vector_id

        parents_by_id: dict[str, dict[str, Any]] = {}
        parents_file = (manifest.get("files") or {}).get("parent_docstore")
        if parents_file:
            parents_path = base / parents_file
            if parents_path.exists():
                parents_by_id = load_parent_chunks_jsonl(parents_path)

        return cls(
            dimension=int(manifest["dimension"]),
            index_type=manifest["index_type"],
            embedding_model=str(manifest.get("embedding_model") or "BAAI/bge-large-en-v1.5"),
            normalize=bool(manifest.get("normalized", True)),
            index=index,
            chunks_by_vector_id=chunks_by_vid,
            chunk_id_to_vector_id=cid_to_vid,
            parents_by_id=parents_by_id,
            created_at=manifest.get("created_at"),
            updated_at=manifest.get("updated_at"),
        )


# ---------------------------------------------------------------------------
# Pipeline Runner & Verification
# ---------------------------------------------------------------------------


def verify_persisted_vector_store(
    output_dir: Path,
    expected_ntotal: int,
    sample_records: Sequence[dict[str, Any]],
    sample_count: int = 5,
) -> VerificationReport:
    """Reload the saved FAISS Vector DB from disk and verify exact self-retrieval."""
    reloaded = FAISSVectorStore.load(output_dir)

    if sample_count <= 0 or not sample_records or reloaded.ntotal == 0:
        return VerificationReport(
            reloaded_ok=(reloaded.ntotal == expected_ntotal),
            expected_ntotal=expected_ntotal,
            reloaded_ntotal=reloaded.ntotal,
            reloaded_dimension=reloaded.dimension,
            samples_tested=0,
            self_retrieval_hits=0,
            avg_self_score=0.0,
            avg_query_latency_ms=0.0,
        )

    # Pick evenly spaced records across all sources for verification
    n = len(sample_records)
    count = min(sample_count, n)
    step = max(1, n // count)
    chosen = [sample_records[min(i * step, n - 1)] for i in range(count)]

    hits_ok = 0
    scores: list[float] = []
    latencies_ms: list[float] = []

    for rec in chosen:
        expected_cid = str(rec["chunk_id"])
        vec = rec["embedding"]
        t0 = time.perf_counter()
        results = reloaded.search_vector(vec, top_k=1, include_parent=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        if results:
            top = results[0]
            scores.append(top.score)
            matched = top.chunk.chunk_id == expected_cid
            if matched:
                hits_ok += 1
            logger.info(
                "Verify sample | expected=%s | top1=%s | match=%s | score=%.6f | parent_linked=%s | latency=%.3fms",
                expected_cid,
                top.chunk.chunk_id,
                matched,
                top.score,
                top.parent_chunk is not None,
                elapsed_ms,
            )

    reloaded_ok = (reloaded.ntotal == expected_ntotal) and (hits_ok == len(chosen))
    return VerificationReport(
        reloaded_ok=reloaded_ok,
        expected_ntotal=expected_ntotal,
        reloaded_ntotal=reloaded.ntotal,
        reloaded_dimension=reloaded.dimension,
        samples_tested=len(chosen),
        self_retrieval_hits=hits_ok,
        avg_self_score=round(sum(scores) / len(scores), 6) if scores else 0.0,
        avg_query_latency_ms=round(sum(latencies_ms) / len(latencies_ms), 4) if latencies_ms else 0.0,
    )


def build_vector_store_pipeline(
    embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
    output_dir: Path = DEFAULT_VECTORDB_DIR,
    parents_path: Path | None = DEFAULT_PARENTS_PATH,
    index_type: IndexType = "flat_ip",
    batch_size: int = 512,
    normalize: bool = True,
    append: bool = True,
    verify_samples: int = 5,
) -> tuple[FAISSVectorStore, VectorStoreBuildSummary]:
    """Load embeddings from Step 3, insert into FAISS, persist to ``output_dir``, and verify."""
    faiss = _import_faiss()
    faiss_version = getattr(faiss, "__version__", "unknown")
    overall_start = time.perf_counter()

    # 1. Load embeddings JSONL
    t_load = time.perf_counter()
    records, invalid_on_read = load_embeddings_jsonl(embeddings_path)
    if not records:
        raise ValueError(f"No valid embedding records found in {embeddings_path}")

    first_vec = records[0]["embedding"]
    dimension = len(first_vec)
    embedding_model = str(records[0].get("embedding_model") or "BAAI/bge-large-en-v1.5")

    parents: dict[str, dict[str, Any]] = {}
    resolved_parents_path: str | None = None
    if parents_path is not None and parents_path.exists():
        parents = load_parent_chunks_jsonl(parents_path)
        resolved_parents_path = str(parents_path)
    load_elapsed = time.perf_counter() - t_load

    logger.info(
        "Loaded %d embedding records (dim=%d, model=%s, invalid=%d) and %d parent chunks in %.3fs",
        len(records),
        dimension,
        embedding_model,
        invalid_on_read,
        len(parents),
        load_elapsed,
    )

    # 2. Initialize or reload FAISS store
    mode = "rebuild"
    if append and (output_dir / MANIFEST_FILENAME).exists():
        mode = "append"
        store = FAISSVectorStore.load(output_dir)
        if store.dimension != dimension:
            raise ValueError(
                f"Cannot append dim={dimension} vectors to existing FAISS index with dim={store.dimension}"
            )
        if parents:
            store.set_parents(parents)
        logger.info(
            "Append mode enabled: loaded existing FAISS index (%d vectors, type=%s) from %s",
            store.ntotal,
            store.index_type,
            output_dir,
        )
    else:
        store = FAISSVectorStore(
            dimension=dimension,
            index_type=index_type,
            embedding_model=embedding_model,
            normalize=normalize,
            parents_by_id=parents,
            expected_count=len(records),
        )
        logger.info(
            "Initialized new FAISS index | type=%s | metric=%s | dim=%d | normalize=%s | faiss=%s",
            store.index_type,
            store.metric,
            store.dimension,
            store.normalize,
            faiss_version,
        )

    # 3. Insert vectors in batches
    t_build = time.perf_counter()
    inserted, duplicates, invalid_in_add, source_stats = store.add_records(
        records=records,
        batch_size=batch_size,
        log_batches=True,
    )
    build_elapsed = time.perf_counter() - t_build
    logger.info(
        "FAISS insertion finished: inserted=%d | duplicates_skipped=%d | invalid_skipped=%d | total_in_index=%d | elapsed=%.4fs",
        inserted,
        duplicates,
        invalid_on_read + invalid_in_add,
        store.ntotal,
        build_elapsed,
    )

    # 4. Persist Vector DB to disk
    t_save = time.perf_counter()
    artifact_sizes = store.save(output_dir)
    save_elapsed = time.perf_counter() - t_save
    for fname, size_bytes in artifact_sizes.items():
        logger.info(
            "Saved artifact: %s (%.2f MB / %d bytes)",
            output_dir / fname,
            size_bytes / (1024 * 1024),
            size_bytes,
        )

    # 5. Round-trip verification
    verification = verify_persisted_vector_store(
        output_dir=output_dir,
        expected_ntotal=store.ntotal,
        sample_records=records,
        sample_count=verify_samples,
    )
    logger.info(
        "Round-trip verification: reloaded_ok=%s | ntotal=%d/%d | self_retrieval=%d/%d | avg_score=%.6f | avg_latency=%.4fms",
        verification.reloaded_ok,
        verification.reloaded_ntotal,
        verification.expected_ntotal,
        verification.self_retrieval_hits,
        verification.samples_tested,
        verification.avg_self_score,
        verification.avg_query_latency_ms,
    )

    total_elapsed = time.perf_counter() - overall_start
    summary = VectorStoreBuildSummary(
        mode=mode,
        index_type=store.index_type,
        metric=store.metric,
        faiss_version=faiss_version,
        embedding_model=store.embedding_model,
        dimension=store.dimension,
        normalized=store.normalize,
        input_embeddings_path=str(embeddings_path),
        input_parents_path=resolved_parents_path,
        output_dir=str(output_dir),
        total_records_read=len(records) + invalid_on_read,
        total_vectors_inserted=inserted,
        total_vectors_in_index=store.ntotal,
        total_duplicates_skipped=duplicates,
        total_invalid_skipped=invalid_on_read + invalid_in_add,
        total_parents_loaded=len(store.parents_by_id),
        batch_size=batch_size,
        load_elapsed_seconds=load_elapsed,
        index_build_elapsed_seconds=build_elapsed,
        save_elapsed_seconds=save_elapsed,
        total_elapsed_seconds=total_elapsed,
        artifact_sizes_bytes=artifact_sizes,
        sources=source_stats,
        verification=verification,
    )
    return store, summary


# ---------------------------------------------------------------------------
# Logging & CLI
# ---------------------------------------------------------------------------


def _create_run_log_path(log_dir: Path) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    base_name = f"vector_store_{now.strftime('%Y-%m-%d_%H-%M-%S')}"
    candidate = log_dir / f"{base_name}.log"
    if not candidate.exists():
        return candidate
    micro_candidate = log_dir / f"{base_name}_{now.strftime('%f')}.log"
    counter = 1
    while micro_candidate.exists():
        micro_candidate = log_dir / f"{base_name}_{now.strftime('%f')}_{counter}.log"
        counter += 1
    return micro_candidate


def _configure_logging(
    log_level: str,
    log_dir: Path,
) -> tuple[Path, logging.FileHandler]:
    log_path = _create_run_log_path(log_dir)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_path, mode="x", encoding="utf-8")
    file_handler.setFormatter(formatter)

    logging.basicConfig(
        level=getattr(logging, log_level),
        handlers=[console_handler, file_handler],
        force=True,
    )
    for noisy_logger in ("httpx", "httpx2", "httpcore", "httpcore2", "huggingface_hub"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    return log_path, file_handler


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build, persist, verify, and query the FAISS Vector Database for the "
            "FIS Asset Finance RAG pipeline (Step 4)."
        )
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=DEFAULT_EMBEDDINGS_PATH,
        help=f"Input embeddings JSONL from Step 3 (default: {DEFAULT_EMBEDDINGS_PATH}).",
    )
    parser.add_argument(
        "--parents",
        type=Path,
        default=DEFAULT_PARENTS_PATH,
        help=(
            "Optional hierarchical parent chunks JSONL from Step 2 for Parent-Child lookup "
            f"(default: {DEFAULT_PARENTS_PATH})."
        ),
    )
    parser.add_argument(
        "--no-parents",
        action="store_true",
        help="Do not load/save the hierarchical parent docstore.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_VECTORDB_DIR,
        help=f"Target directory where FAISS Vector DB files are saved (default: {DEFAULT_VECTORDB_DIR}).",
    )
    parser.add_argument(
        "--index-type",
        choices=["flat_ip", "flat_l2", "hnsw_ip", "ivf_ip"],
        default="flat_ip",
        help=(
            "FAISS index type: 'flat_ip' (exact cosine similarity via inner product on "
            "L2-normalized vectors, default), 'flat_l2' (exact L2 distance), 'hnsw_ip' "
            "(approximate graph), or 'ivf_ip' (inverted file)."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Number of vectors inserted per FAISS batch (default: 512).",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Disable L2 normalization before indexing and searching.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        default=True,
        help="Append new chunk_ids to an existing FAISS Vector DB in --output-dir (enabled by default).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild the FAISS Vector DB from scratch instead of incrementally appending new vectors.",
    )
    parser.add_argument(
        "--verify-samples",
        type=int,
        default=5,
        help="Number of sample vectors to verify via disk reload self-retrieval (default: 5; 0 to skip).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=DEFAULT_ENV_PATH,
        help=f"Path to .env file containing Hugging Face API key (default: {DEFAULT_ENV_PATH}).",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Optional natural-language query to run against the saved FAISS Vector DB.",
    )
    parser.add_argument(
        "--query-only",
        action="store_true",
        help="Skip building and only load/query the existing FAISS Vector DB in --output-dir.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of results to return for --query (default: 5).",
    )
    parser.add_argument(
        "--filter-source",
        type=str,
        default=None,
        help="Optional source_system filter for --query (e.g., Confluence, JIRA, SNOW, Sharepoint, TeamSupport).",
    )
    parser.add_argument(
        "--query-backend",
        choices=["local_onnx", "hf_router", "hf_inference", "openai_compatible", "local"],
        default="local_onnx",
        help="Embedding backend used when running --query (default: local_onnx).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help=f"Directory where datetime-stamped log files are written (default: {DEFAULT_LOG_DIR}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    log_path, file_handler = _configure_logging(args.log_level, args.log_dir)

    try:
        logger.info("Log file: %s", log_path)
        token, token_source = resolve_hf_api_token(env_path=args.env_file)
        if token_source:
            logger.info("Loaded Hugging Face API key from %s (.env: %s)", token_source, args.env_file)
        else:
            logger.warning("No Hugging Face API key found in environment or %s", args.env_file)

        summary_payload: dict[str, Any] = {}

        if args.query_only:
            if not args.query:
                raise ValueError("--query is required when using --query-only.")
            store = FAISSVectorStore.load(args.output_dir)
            logger.info(
                "Loaded existing FAISS Vector DB from %s (%d vectors, dim=%d, type=%s)",
                args.output_dir,
                store.ntotal,
                store.dimension,
                store.index_type,
            )
            summary_payload["mode"] = "query_only"
            summary_payload["output_dir"] = str(args.output_dir)
            summary_payload["total_vectors_in_index"] = store.ntotal
        else:
            parents_path = None if args.no_parents else args.parents
            store, summary = build_vector_store_pipeline(
                embeddings_path=args.embeddings,
                output_dir=args.output_dir,
                parents_path=parents_path,
                index_type=args.index_type,
                batch_size=args.batch_size,
                normalize=not args.no_normalize,
                append=not args.rebuild,
                verify_samples=args.verify_samples,
            )
            summary_payload = summary.to_dict()

        if args.query:
            filters = {"source_system": args.filter_source} if args.filter_source else None
            logger.info(
                "Running semantic query (top_k=%d, filters=%s, backend=%s): %s",
                args.top_k,
                filters,
                args.query_backend,
                args.query,
            )
            t_q = time.perf_counter()
            hits = store.search_text(
                query=args.query,
                top_k=args.top_k,
                filters=filters,
                include_parent=True,
                env_path=args.env_file,
                backend=args.query_backend,
            )
            query_ms = (time.perf_counter() - t_q) * 1000.0
            logger.info("Query returned %d hit(s) in %.2fms", len(hits), query_ms)
            for hit in hits:
                src = (hit.chunk.metadata or {}).get("source_system", "Unknown")
                logger.info(
                    "  #%d | score=%.4f | source=%s | chunk_id=%s | preview=%s",
                    hit.rank,
                    hit.score,
                    src,
                    hit.chunk.chunk_id,
                    _sanitize_preview(hit.chunk.content),
                )
            summary_payload["query_results"] = {
                "query": args.query,
                "filters": filters,
                "elapsed_ms": round(query_ms, 2),
                "hits": [
                    {
                        "rank": h.rank,
                        "score": round(h.score, 6),
                        "chunk_id": h.chunk.chunk_id,
                        "doc_id": h.chunk.doc_id,
                        "parent_id": h.chunk.parent_id,
                        "source_system": (h.chunk.metadata or {}).get("source_system"),
                        "preview": _sanitize_preview(h.chunk.content, max_chars=240),
                    }
                    for h in hits
                ],
            }

        summary_block = (
            "\n=== Vector Store Summary ===\n"
            + json.dumps(summary_payload, indent=2, ensure_ascii=False)
            + "\n"
        )
        for handler in logging.getLogger().handlers:
            handler.flush()
        sys.stdout.write(summary_block)
        sys.stdout.flush()
        if file_handler.stream is not None:
            file_handler.stream.write(summary_block)
            file_handler.stream.flush()

        return 0
    except Exception as exc:
        logger.error("Vector store pipeline failed: %s", exc)
        return 1
    finally:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
