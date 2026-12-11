"""Cross-Encoder Re-ranker (BAAI/bge-reranker) for the FIS Asset Finance RAG system (Step 6).

Implements Step 6 (Re-ranker) per ``Learning/Architecture.md``, downstream of:
  - Step 1 (Ingestion):  ``scr/1_Ingestion/loader.py``
  - Step 2 (Chunking):   ``scr/2_Chunking/Chunker.py``
  - Step 3 (Embedding):  ``scr/3_Embedding/Embedding.py`` (``BAAI/bge-large-en-v1.5``)
  - Step 4 (Vector DB):  ``scr/4_VectorDB/Vector_Store.py``
  - Step 5 (Retrieval):  ``scr/5_Retrieval/hybrid_retriever.py``
                         (Dense FAISS + Sparse BM25 + RRF -> Top-20 child passages
                          paired with expanded parent context & structured citations)

And feeds directly into:
  - Step 7 (Generation): ``scr/7_Generation/llm_service.py``
                         (strict grounded prompts using reranked Top-5 ``parent_content``
                          and renumbered ``[1]..[N]`` citations)
  - Step 8 (Pipeline):   ``scr/8_Pipeline/rag_pipeline.py``

Why Cross-Encoder Re-ranking?
  Step 5's bi-encoder (FAISS) and lexical (BM25) retrievers encode the query and
  each chunk independently for fast recall over thousands of chunks, returning a
  broad candidate pool (e.g., Top-20). Step 6 concatenates each ``(query, passage)``
  pair through full cross-attention in ``BAAI/bge-reranker``, scoring fine-grained
  token-to-token relevance to select the highest-precision Top-5 passages.

Capabilities:
  1. **Zero-New-Dependency Local ONNX Cross-Encoder (Default)**:
     Runs ``BAAI/bge-reranker-base`` (default), ``BAAI/bge-reranker-large``, or
     ``BAAI/bge-reranker-v2-m3`` locally via ``onnxruntime`` + ``tokenizers`` +
     ``huggingface_hub`` + ``numpy`` (already installed in ``.venv``). Because
     official ``BAAI/bge-reranker-*`` repos host PyTorch weights only, the
     ``local_onnx`` backend automatically resolves them to verified ONNX Hub
     mirrors (e.g., ``Xenova/bge-reranker-base``) and selects INT8-quantized
     weights on CPU by default for fast local latency.
  2. **Multi-Backend Support**:
     - ``local_onnx`` (default): Local ONNX Runtime inference on CPU or CUDA.
     - ``hf_inference``: Hugging Face Serverless Text-Classification endpoint.
     - ``cohere_compatible``: Any Cohere/Jina/TEI/vLLM ``/rerank`` HTTP endpoint.
     - ``local``: Local ``sentence_transformers.CrossEncoder`` (lazy import).
  3. **Parent-Child Aware Pipeline**:
     - Scores compact **child** ``content`` (~300 tokens, safely within the
       512-token cross-encoder window) by default.
     - Preserves expanded **parent** ``parent_content`` (~700-1,000 tokens) for
       Step 7 LLM grounding.
     - Performs **post-rerank parent deduplication** (``deduplicate_parents=True``
       by default) so multiple high-scoring sibling children from the same page
       or ticket collapse into one unique parent context while keeping the best
       child score and recording all ``matched_child_ids``.
  4. **Renumbered Citations & Rank-Movement Telemetry**:
     Clones and renumbers Step 5 ``Citation`` objects to contiguous ``[1]..[N]``
     matching the post-rerank order, tracks ``original_rank`` and ``rank_delta``
     (e.g., ``+11`` when promoted from #12 to #1), and reports per-stage latency
     (tokenization, ONNX inference, post-processing).
  5. **Framework Interop & Flexible Inputs**:
     Accepts Step 5 ``RetrievalResponse``, ``list[RetrievedPassage]``, JSON dicts,
     LangChain ``Document`` objects, or plain strings, and exposes a lazy
     LangChain ``BaseDocumentCompressor`` adapter.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import logging
import math
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

logger = logging.getLogger(__name__)

RerankerBackend = Literal["local_onnx", "hf_inference", "cohere_compatible", "local"]
OnnxPrecision = Literal["auto", "int8", "fp32", "fp16"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_VECTORDB_DIR = PROJECT_ROOT / "scr" / "4_VectorDB" / "VectorDB"
DEFAULT_EMBEDDING_SCRIPT_PATH = PROJECT_ROOT / "scr" / "3_Embedding" / "Embedding.py"
DEFAULT_RETRIEVER_SCRIPT_PATH = PROJECT_ROOT / "scr" / "5_Retrieval" / "hybrid_retriever.py"
DEFAULT_LOG_DIR = Path(__file__).resolve().parent

DEFAULT_MODEL = "BAAI/bge-reranker-base"
DEFAULT_TOP_N = 5
DEFAULT_RETRIEVE_TOP_K = 20
DEFAULT_MAX_LENGTH = 512
DEFAULT_BATCH_SIZE = 16

HF_INFERENCE_CLASSIFICATION_URL_TEMPLATE = (
    "https://router.huggingface.co/hf-inference/models/{model}"
)

ENV_TOKEN_KEYS: tuple[str, ...] = (
    "HUGGINGFACEHUB_API_TOKEN",
    "HF_TOKEN",
    "HUGGINGFACE_API_KEY",
)

RETRYABLE_HTTP_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})

# Official BAAI/bge-reranker-* repos only publish PyTorch weights; map them to
# verified ONNX Hugging Face repos (in priority order) for zero-PyTorch local inference.
ONNX_REPO_ALIASES: dict[str, tuple[str, ...]] = {
    "baai/bge-reranker-base": (
        "Xenova/bge-reranker-base",
        "onnx-community/bge-reranker-base-ONNX",
    ),
    "baai/bge-reranker-large": (
        "Xenova/bge-reranker-large",
    ),
    "baai/bge-reranker-v2-m3": (
        "onnx-community/bge-reranker-v2-m3-ONNX",
    ),
    "cross-encoder/ms-marco-minilm-l-6-v2": (
        "Xenova/ms-marco-MiniLM-L-6-v2",
    ),
    "cross-encoder/ms-marco-minilm-l-12-v2": (
        "Xenova/ms-marco-MiniLM-L-12-v2",
    ),
}

# Candidate ONNX graph filenames in preference order per precision mode
_ONNX_FILE_CANDIDATES: dict[str, tuple[str, ...]] = {
    "int8": (
        "onnx/model_quantized.onnx",
        "onnx/model_int8.onnx",
        "onnx/model_uint8.onnx",
        "onnx/model.onnx",
        "model_quantized.onnx",
        "model_int8.onnx",
        "model.onnx",
    ),
    "fp16": (
        "onnx/model_fp16.onnx",
        "onnx/model.onnx",
        "model_fp16.onnx",
        "model.onnx",
    ),
    "fp32": (
        "onnx/model.onnx",
        "model.onnx",
        "onnx/model_fp16.onnx",
        "onnx/model_quantized.onnx",
    ),
}


# ---------------------------------------------------------------------------
# Utility & Dynamic Module Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid mapping raw logit -> probability in (0, 1)."""
    if x >= 0.0:
        z = math.exp(-min(x, 700.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -700.0))
    return z / (1.0 + z)


def _logit_from_prob(prob: float) -> float:
    """Inverse sigmoid for backends that return probabilities instead of logits."""
    p = min(max(float(prob), 1e-7), 1.0 - 1e-7)
    return math.log(p / (1.0 - p))


def _sanitize_preview(text: str, max_chars: int = 180) -> str:
    single = " ".join(text.replace("\r\n", "\n").replace("\r", "\n").splitlines()).strip()
    if max_chars > 0 and len(single) > max_chars:
        return single[:max_chars].rstrip() + "..."
    return single


def _load_python_module(module_name: str, script_path: Path) -> Any:
    """Dynamically import a pipeline script whose parent folder starts with a digit."""
    if module_name in sys.modules:
        return sys.modules[module_name]
    if not script_path.exists():
        raise FileNotFoundError(f"Required pipeline script not found at: {script_path}")
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module '{module_name}' from: {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_retriever_module() -> Any:
    return _load_python_module("rag_step5_hybrid_retriever", DEFAULT_RETRIEVER_SCRIPT_PATH)


def load_dotenv(env_path: str | Path = DEFAULT_ENV_PATH) -> dict[str, str]:
    """Parse a ``.env`` file using stdlib without logging secret values."""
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


class RerankerAPIError(RuntimeError):
    """Raised when an HTTP reranker backend returns a non-retryable error."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


# ---------------------------------------------------------------------------
# Reranking Data Models
# ---------------------------------------------------------------------------


@dataclass
class RerankLatency:
    """Per-stage latency telemetry in milliseconds."""

    tokenize_ms: float = 0.0
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0
    total_ms: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "tokenize_ms": round(self.tokenize_ms, 3),
            "inference_ms": round(self.inference_ms, 3),
            "postprocess_ms": round(self.postprocess_ms, 3),
            "total_ms": round(self.total_ms, 3),
        }


@dataclass
class _NormalizedCandidate:
    """Internal uniform representation of any passage input before cross-encoder scoring."""

    original_rank: int
    retrieval_score: float | None
    vector_id: int | None
    chunk_id: str
    doc_id: str
    parent_id: str | None
    content: str
    parent_content: str | None
    metadata: dict[str, Any]
    parent_metadata: dict[str, Any] | None
    retrieval_sources: list[str]
    dense_rank: int | None
    dense_score: float | None
    sparse_rank: int | None
    sparse_score: float | None
    matched_terms: list[str]
    matched_child_ids: list[str]
    citation: Any | None


@dataclass
class RerankedPassage:
    """A cross-encoder reranked passage ready for Step 7 grounded LLM generation."""

    rank: int
    rerank_score: float
    rerank_logit: float
    rerank_probability: float
    original_rank: int
    rank_delta: int
    retrieval_score: float | None
    vector_id: int | None
    chunk_id: str
    doc_id: str
    parent_id: str | None
    content: str
    parent_content: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    parent_metadata: dict[str, Any] | None = None
    retrieval_sources: list[str] = field(default_factory=list)
    dense_rank: int | None = None
    dense_score: float | None = None
    sparse_rank: int | None = None
    sparse_score: float | None = None
    matched_terms: list[str] = field(default_factory=list)
    matched_child_ids: list[str] = field(default_factory=list)
    citation: Any | None = None

    def context_text(self, use_parent: bool = True) -> str:
        """Return expanded parent text for LLM grounding when available, else child text."""
        if use_parent and self.parent_content:
            return self.parent_content
        return self.content

    def citation_id(self) -> str:
        if self.citation is None:
            return f"[{self.rank}]"
        if isinstance(self.citation, dict):
            return str(self.citation.get("citation_id") or f"[{self.rank}]")
        return str(getattr(self.citation, "citation_id", f"[{self.rank}]"))

    def citation_label(self) -> str:
        if self.citation is None:
            return self.chunk_id
        if isinstance(self.citation, dict):
            return str(self.citation.get("display_label") or self.chunk_id)
        return str(getattr(self.citation, "display_label", self.chunk_id))

    def _citation_to_dict(self) -> dict[str, Any] | None:
        if self.citation is None:
            return None
        if isinstance(self.citation, dict):
            return dict(self.citation)
        if hasattr(self.citation, "to_dict"):
            return self.citation.to_dict()
        return asdict(self.citation)

    def to_dict(self, include_parent_content: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "rank": self.rank,
            "rerank_score": round(float(self.rerank_score), 6),
            "rerank_logit": round(float(self.rerank_logit), 6),
            "rerank_probability": round(float(self.rerank_probability), 6),
            "original_rank": self.original_rank,
            "rank_delta": self.rank_delta,
            "retrieval_score": round(float(self.retrieval_score), 6) if self.retrieval_score is not None else None,
            "vector_id": self.vector_id,
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "parent_id": self.parent_id,
            "source_system": self.metadata.get("source_system"),
            "retrieval_sources": self.retrieval_sources,
            "dense_rank": self.dense_rank,
            "dense_score": round(float(self.dense_score), 6) if self.dense_score is not None else None,
            "sparse_rank": self.sparse_rank,
            "sparse_score": round(float(self.sparse_score), 6) if self.sparse_score is not None else None,
            "matched_terms": self.matched_terms,
            "matched_child_ids": self.matched_child_ids,
            "content": self.content,
            "has_parent": self.parent_content is not None,
            "citation": self._citation_to_dict(),
            "metadata": self.metadata,
        }
        if include_parent_content:
            payload["parent_content"] = self.parent_content
        return payload

    def to_langchain_document(self, use_parent: bool = True) -> Any:
        """Convert to ``langchain_core.documents.Document`` (lazy import).

        Defaults to ``use_parent=True`` because post-rerank passages feed directly
        into Step 7 LLM generation where expanded parent context improves accuracy.
        """
        try:
            from langchain_core.documents import Document as LCDocument
        except ImportError as exc:
            raise ImportError(
                "langchain-core is not installed. Install it with: pip install langchain-core"
            ) from exc

        doc_meta = {
            **self.metadata,
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "parent_id": self.parent_id,
            "vector_id": self.vector_id,
            "rerank_rank": self.rank,
            "rerank_score": round(float(self.rerank_score), 6),
            "rerank_logit": round(float(self.rerank_logit), 6),
            "rerank_probability": round(float(self.rerank_probability), 6),
            "original_rank": self.original_rank,
            "rank_delta": self.rank_delta,
            "retrieval_score": self.retrieval_score,
            "retrieval_sources": self.retrieval_sources,
            "dense_rank": self.dense_rank,
            "dense_score": self.dense_score,
            "sparse_rank": self.sparse_rank,
            "sparse_score": self.sparse_score,
            "matched_terms": self.matched_terms,
            "matched_child_ids": self.matched_child_ids,
            "citation_id": self.citation_id(),
            "citation_label": self.citation_label(),
            "parent_content": self.parent_content,
        }
        return LCDocument(page_content=self.context_text(use_parent=use_parent), metadata=doc_meta)


@dataclass
class RerankResponse:
    """Complete output of a ``CrossEncoderReranker.rerank()`` call."""

    query: str
    model: str
    resolved_model: str
    backend: RerankerBackend
    top_n: int
    input_count: int
    deduplicate_parents: bool
    score_threshold: float | None
    use_parent_for_scoring: bool
    retrieval_blend_weight: float
    passages: list[RerankedPassage]
    latency: RerankLatency
    reranked_at: str = field(default_factory=_utc_now_iso)

    def citations(self) -> list[Any]:
        return [p.citation for p in self.passages if p.citation is not None]

    def format_context_for_llm(
        self,
        use_parent: bool = True,
        max_chars_per_passage: int | None = None,
    ) -> str:
        """Format reranked passages with renumbered ``[1]..[N]`` citation tags for Step 7 prompts."""
        blocks: list[str] = []
        for passage in self.passages:
            cid_tag = passage.citation_id()
            label = passage.citation_label()
            text = passage.context_text(use_parent=use_parent).strip()
            if max_chars_per_passage and len(text) > max_chars_per_passage:
                text = text[:max_chars_per_passage].rstrip() + "..."
            blocks.append(
                f"{cid_tag} {label}\n"
                f"(chunk_id: {passage.chunk_id} | relevance: {passage.rerank_probability:.4f})\n"
                f"{text}"
            )
        return "\n\n---\n\n".join(blocks)

    def to_langchain_documents(self, use_parent: bool = True) -> list[Any]:
        return [p.to_langchain_document(use_parent=use_parent) for p in self.passages]

    def to_dict(self, include_parent_content: bool = True) -> dict[str, Any]:
        return {
            "query": self.query,
            "model": self.model,
            "resolved_model": self.resolved_model,
            "backend": self.backend,
            "top_n": self.top_n,
            "input_count": self.input_count,
            "returned_count": len(self.passages),
            "deduplicate_parents": self.deduplicate_parents,
            "score_threshold": self.score_threshold,
            "use_parent_for_scoring": self.use_parent_for_scoring,
            "retrieval_blend_weight": self.retrieval_blend_weight,
            "reranked_at": self.reranked_at,
            "latency_ms": self.latency.to_dict(),
            "passages": [
                p.to_dict(include_parent_content=include_parent_content)
                for p in self.passages
            ],
        }


# ---------------------------------------------------------------------------
# Candidate Normalization & Citation Cloning Helpers
# ---------------------------------------------------------------------------


def _clone_and_renumber_citation(citation: Any | None, new_rank: int) -> Any | None:
    """Return a cloned citation with ``citation_id`` updated to ``[new_rank]``."""
    if citation is None:
        return None
    cloned = copy.deepcopy(citation)
    new_tag = f"[{new_rank}]"
    if isinstance(cloned, dict):
        cloned["citation_id"] = new_tag
    elif hasattr(cloned, "citation_id"):
        cloned.citation_id = new_tag
    return cloned


def _normalize_passage_inputs(candidates: Any) -> list[_NormalizedCandidate]:
    """Normalize Step 5 ``RetrievalResponse``, ``RetrievedPassage``, dict, LangChain Document, or str."""
    if candidates is None:
        return []

    # Accept Step 5 RetrievalResponse directly
    if hasattr(candidates, "passages") and not isinstance(candidates, (list, tuple, dict, str)):
        raw_items = list(candidates.passages)
    elif isinstance(candidates, dict) and "passages" in candidates:
        raw_items = list(candidates["passages"])
    elif isinstance(candidates, str):
        raw_items = [candidates]
    else:
        raw_items = list(candidates)

    normalized: list[_NormalizedCandidate] = []
    for idx, item in enumerate(raw_items, start=1):
        if isinstance(item, str):
            normalized.append(
                _NormalizedCandidate(
                    original_rank=idx,
                    retrieval_score=None,
                    vector_id=None,
                    chunk_id=f"text:{idx}",
                    doc_id=f"text:{idx}",
                    parent_id=None,
                    content=item,
                    parent_content=None,
                    metadata={},
                    parent_metadata=None,
                    retrieval_sources=[],
                    dense_rank=None,
                    dense_score=None,
                    sparse_rank=None,
                    sparse_score=None,
                    matched_terms=[],
                    matched_child_ids=[f"text:{idx}"],
                    citation=None,
                )
            )
            continue

        if isinstance(item, dict):
            meta = dict(item.get("metadata") or {})
            chunk_id = str(item.get("chunk_id") or meta.get("chunk_id") or f"doc:{idx}")
            doc_id = str(item.get("doc_id") or meta.get("doc_id") or chunk_id)
            parent_id = item.get("parent_id") if "parent_id" in item else meta.get("parent_id")
            content = str(item.get("content") or item.get("page_content") or item.get("text") or "")
            parent_content = item.get("parent_content")
            if parent_content is None and isinstance(meta.get("parent_content"), str):
                parent_content = meta.get("parent_content")
            raw_score = item.get("score")
            if raw_score is None:
                raw_score = item.get("retrieval_score")
            matched_child_ids = list(item.get("matched_child_ids") or [chunk_id])
            normalized.append(
                _NormalizedCandidate(
                    original_rank=int(item.get("rank") or item.get("original_rank") or idx),
                    retrieval_score=float(raw_score) if raw_score is not None else None,
                    vector_id=int(item["vector_id"]) if item.get("vector_id") is not None else None,
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    parent_id=str(parent_id) if parent_id else None,
                    content=content,
                    parent_content=str(parent_content) if parent_content is not None else None,
                    metadata=meta,
                    parent_metadata=dict(item["parent_metadata"]) if isinstance(item.get("parent_metadata"), dict) else None,
                    retrieval_sources=list(item.get("retrieval_sources") or []),
                    dense_rank=int(item["dense_rank"]) if item.get("dense_rank") is not None else None,
                    dense_score=float(item["dense_score"]) if item.get("dense_score") is not None else None,
                    sparse_rank=int(item["sparse_rank"]) if item.get("sparse_rank") is not None else None,
                    sparse_score=float(item["sparse_score"]) if item.get("sparse_score") is not None else None,
                    matched_terms=list(item.get("matched_terms") or []),
                    matched_child_ids=matched_child_ids,
                    citation=item.get("citation"),
                )
            )
            continue

        # LangChain Document duck-typing (page_content + metadata)
        if hasattr(item, "page_content") and not hasattr(item, "content"):
            meta = dict(getattr(item, "metadata", None) or {})
            chunk_id = str(meta.get("chunk_id") or f"lc:{idx}")
            doc_id = str(meta.get("doc_id") or chunk_id)
            parent_id = meta.get("parent_id")
            parent_content = meta.get("parent_content")
            raw_score = meta.get("retrieval_score")
            citation = None
            if meta.get("citation_label") or meta.get("citation_id"):
                citation = {
                    "citation_id": str(meta.get("citation_id") or f"[{idx}]"),
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "parent_id": parent_id,
                    "source_system": str(meta.get("source_system") or "Unknown"),
                    "display_label": str(meta.get("citation_label") or chunk_id),
                }
            normalized.append(
                _NormalizedCandidate(
                    original_rank=int(meta.get("retrieval_rank") or idx),
                    retrieval_score=float(raw_score) if raw_score is not None else None,
                    vector_id=int(meta["vector_id"]) if meta.get("vector_id") is not None else None,
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    parent_id=str(parent_id) if parent_id else None,
                    content=str(getattr(item, "page_content", "") or ""),
                    parent_content=str(parent_content) if parent_content is not None else None,
                    metadata=meta,
                    parent_metadata=None,
                    retrieval_sources=list(meta.get("retrieval_sources") or []),
                    dense_rank=meta.get("dense_rank"),
                    dense_score=meta.get("dense_score"),
                    sparse_rank=meta.get("sparse_rank"),
                    sparse_score=meta.get("sparse_score"),
                    matched_terms=list(meta.get("matched_terms") or []),
                    matched_child_ids=[chunk_id],
                    citation=citation,
                )
            )
            continue

        # Step 5 RetrievedPassage or compatible dataclass/object
        chunk_id = str(getattr(item, "chunk_id", f"passage:{idx}"))
        doc_id = str(getattr(item, "doc_id", chunk_id))
        parent_id = getattr(item, "parent_id", None)
        raw_score = getattr(item, "score", getattr(item, "retrieval_score", None))
        raw_vid = getattr(item, "vector_id", None)
        raw_matched_children = list(getattr(item, "matched_child_ids", None) or [chunk_id])
        normalized.append(
            _NormalizedCandidate(
                original_rank=int(getattr(item, "rank", idx)),
                retrieval_score=float(raw_score) if raw_score is not None else None,
                vector_id=int(raw_vid) if raw_vid is not None else None,
                chunk_id=chunk_id,
                doc_id=doc_id,
                parent_id=str(parent_id) if parent_id else None,
                content=str(getattr(item, "content", "") or ""),
                parent_content=getattr(item, "parent_content", None),
                metadata=dict(getattr(item, "metadata", None) or {}),
                parent_metadata=(
                    dict(getattr(item, "parent_metadata"))
                    if isinstance(getattr(item, "parent_metadata", None), dict)
                    else None
                ),
                retrieval_sources=list(getattr(item, "retrieval_sources", None) or []),
                dense_rank=getattr(item, "dense_rank", None),
                dense_score=getattr(item, "dense_score", None),
                sparse_rank=getattr(item, "sparse_rank", None),
                sparse_score=getattr(item, "sparse_score", None),
                matched_terms=list(getattr(item, "matched_terms", None) or []),
                matched_child_ids=raw_matched_children,
                citation=getattr(item, "citation", None),
            )
        )

    return normalized


# ---------------------------------------------------------------------------
# Core Cross-Encoder Reranker
# ---------------------------------------------------------------------------


class CrossEncoderReranker:
    """Multi-backend Cross-Encoder Re-ranker tailored for ``BAAI/bge-reranker`` and FIS Asset Finance RAG."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        backend: RerankerBackend = "local_onnx",
        api_token: str | None = None,
        env_path: str | Path = DEFAULT_ENV_PATH,
        base_url: str | None = None,
        onnx_precision: OnnxPrecision = "auto",
        onnx_file: str | None = None,
        max_length: int = DEFAULT_MAX_LENGTH,
        batch_size: int = DEFAULT_BATCH_SIZE,
        normalize_scores: bool = True,
        intra_op_num_threads: int | None = None,
        timeout_sec: float = 120.0,
        max_retries: int = 3,
        retry_backoff_sec: float = 2.0,
    ) -> None:
        if max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        self.model = model
        self.backend: RerankerBackend = backend
        self.env_path = Path(env_path)
        self.onnx_precision: OnnxPrecision = onnx_precision
        self.onnx_file = onnx_file
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        self.normalize_scores = bool(normalize_scores)
        self.intra_op_num_threads = intra_op_num_threads
        self.timeout_sec = float(timeout_sec)
        self.max_retries = int(max_retries)
        self.retry_backoff_sec = float(retry_backoff_sec)

        resolved_token, _ = resolve_hf_api_token(env_path=self.env_path, explicit_token=api_token)
        self.api_token = resolved_token

        self.resolved_model: str = model
        self._onnx_session: Any | None = None
        self._onnx_tokenizer: Any | None = None
        self._onnx_input_names: set[str] = set()
        self._onnx_max_length: int = self.max_length
        self._local_cross_encoder: Any | None = None

        if backend == "local_onnx":
            self.endpoint = f"local-onnx://{model}"
        elif backend == "hf_inference":
            self.endpoint = base_url or HF_INFERENCE_CLASSIFICATION_URL_TEMPLATE.format(model=model)
            if not self.api_token:
                raise ValueError(
                    "Hugging Face API token is required for backend='hf_inference'. "
                    "Set HUGGINGFACEHUB_API_TOKEN (or HF_TOKEN) in .env."
                )
        elif backend == "cohere_compatible":
            if not base_url:
                raise ValueError(
                    "--base-url is required when using backend='cohere_compatible' "
                    "(e.g., http://localhost:8080/rerank or https://api.jina.ai/v1/rerank)."
                )
            self.endpoint = base_url
        elif backend == "local":
            self.endpoint = f"local://{model}"
        else:
            raise ValueError(f"Unsupported reranker backend: {backend}")

    def warmup(self) -> None:
        """Pre-load local model weights so one-time initialization does not skew query latency."""
        if self.backend == "local_onnx":
            self._init_local_onnx()
        elif self.backend == "local":
            self._init_local_cross_encoder()

    # ------------------------------------------------------------------
    # Local ONNX Backend (Zero New Dependencies)
    # ------------------------------------------------------------------

    def _resolve_onnx_local_dir(self, local_dir: Path, effective_precision: str) -> tuple[Path, Path, str]:
        """Resolve ONNX model and tokenizer paths from an existing local directory."""
        candidates = (self.onnx_file,) if self.onnx_file else _ONNX_FILE_CANDIDATES[effective_precision]
        model_path: Path | None = None
        chosen_rel = ""
        for rel in candidates:
            p = local_dir / rel
            if p.exists():
                model_path = p
                chosen_rel = rel
                break
        if model_path is None:
            onnx_files = sorted(local_dir.rglob("*.onnx"))
            if not onnx_files:
                raise FileNotFoundError(f"No .onnx model file found under local directory: {local_dir}")
            model_path = onnx_files[0]
            chosen_rel = str(model_path.relative_to(local_dir))

        tokenizer_path = local_dir / "tokenizer.json"
        if not tokenizer_path.exists():
            raise FileNotFoundError(f"tokenizer.json not found in local directory: {local_dir}")
        return model_path, tokenizer_path, chosen_rel

    def _download_onnx_from_hub(
        self,
        effective_precision: str,
    ) -> tuple[str, str, str, int]:
        """Resolve & download ONNX weights and tokenizer from Hugging Face Hub.

        Returns ``(model_path, tokenizer_path, resolved_label, detected_max_length)``.
        """
        from huggingface_hub import HfApi, hf_hub_download  # type: ignore

        alias_repos = ONNX_REPO_ALIASES.get(self.model.lower(), ())
        # Check mapped ONNX repos first for known PyTorch-only BAAI repos to avoid wasted 404s,
        # while always allowing a direct repo if the user passed an ONNX repo explicitly.
        if alias_repos:
            candidate_repos = list(alias_repos) + [self.model]
        else:
            candidate_repos = [self.model]

        file_candidates = (
            (self.onnx_file,)
            if self.onnx_file
            else _ONNX_FILE_CANDIDATES[effective_precision]
        )

        api = HfApi(token=self.api_token)
        selected_repo: str | None = None
        selected_onnx_file: str | None = None
        repo_files_set: set[str] = set()
        last_err: Exception | None = None

        for repo_id in candidate_repos:
            try:
                files = api.list_repo_files(repo_id=repo_id)
                file_set = set(files)
            except Exception as exc:
                # Offline/cached fallback: try hf_hub_download directly from local HF cache
                last_err = exc
                logger.debug("Unable to list remote files for %s (%s); trying direct cache/download.", repo_id, exc)
                for candidate_file in file_candidates:
                    try:
                        m_path = hf_hub_download(
                            repo_id=repo_id,
                            filename=candidate_file,
                            token=self.api_token,
                        )
                        t_path = hf_hub_download(
                            repo_id=repo_id,
                            filename="tokenizer.json",
                            token=self.api_token,
                        )
                        # Attempt external weight sidecar if cached/available
                        try:
                            hf_hub_download(
                                repo_id=repo_id,
                                filename=f"{candidate_file}_data",
                                token=self.api_token,
                            )
                        except Exception:
                            pass
                        return m_path, t_path, f"{repo_id} ({candidate_file})", self.max_length
                    except Exception as inner_exc:
                        last_err = inner_exc
                continue

            if "tokenizer.json" not in file_set:
                continue

            for candidate_file in file_candidates:
                if candidate_file in file_set:
                    selected_repo = repo_id
                    selected_onnx_file = candidate_file
                    repo_files_set = file_set
                    break
            if selected_repo is not None:
                break

            # Fallback: pick any .onnx file in the repository
            any_onnx = sorted(f for f in file_set if f.endswith(".onnx"))
            if any_onnx:
                selected_repo = repo_id
                selected_onnx_file = any_onnx[0]
                repo_files_set = file_set
                break

        if selected_repo is None or selected_onnx_file is None:
            raise FileNotFoundError(
                f"Could not find an ONNX model + tokenizer.json for '{self.model}' "
                f"(checked repos: {candidate_repos}; precision={effective_precision}). "
                f"Pass an ONNX-enabled repo such as 'Xenova/bge-reranker-base' or "
                f"'onnx-community/bge-reranker-v2-m3-ONNX', or use --backend local / hf_inference. "
                f"Last error: {last_err}"
            )

        if selected_repo.lower() != self.model.lower():
            logger.info(
                "Resolved ONNX reranker weights for '%s' -> '%s' (%s)",
                self.model,
                selected_repo,
                selected_onnx_file,
            )

        model_path = hf_hub_download(
            repo_id=selected_repo,
            filename=selected_onnx_file,
            token=self.api_token,
        )

        # Download external tensor sidecar file (e.g. onnx/model.onnx_data) if present in the repo
        external_data_file = f"{selected_onnx_file}_data"
        if external_data_file in repo_files_set:
            logger.info("Downloading external ONNX tensor data: %s/%s", selected_repo, external_data_file)
            hf_hub_download(
                repo_id=selected_repo,
                filename=external_data_file,
                token=self.api_token,
            )

        tokenizer_path = hf_hub_download(
            repo_id=selected_repo,
            filename="tokenizer.json",
            token=self.api_token,
        )

        # Respect model's max_position_embeddings if smaller than requested self.max_length
        detected_max_len = self.max_length
        if "config.json" in repo_files_set:
            try:
                cfg_path = hf_hub_download(
                    repo_id=selected_repo,
                    filename="config.json",
                    token=self.api_token,
                )
                cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
                # XLM-RoBERTa models have max_position_embeddings=514 (2 reserved positions -> 512 tokens)
                max_pos = cfg.get("max_position_embeddings")
                model_type = str(cfg.get("model_type") or "").lower()
                if isinstance(max_pos, int) and max_pos > 0:
                    effective_model_cap = max_pos - 2 if "roberta" in model_type else max_pos
                    if effective_model_cap > 0:
                        detected_max_len = min(self.max_length, effective_model_cap)
            except Exception:
                pass

        return model_path, tokenizer_path, f"{selected_repo} ({selected_onnx_file})", detected_max_len

    def _init_local_onnx(self) -> None:
        if self._onnx_session is not None and self._onnx_tokenizer is not None:
            return
        try:
            import numpy as np  # type: ignore  # noqa: F401
            import onnxruntime as ort  # type: ignore
            from huggingface_hub import hf_hub_download  # type: ignore  # noqa: F401
            from tokenizers import Tokenizer  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "local_onnx backend requires onnxruntime, numpy, tokenizers, and huggingface_hub. "
                "Install with: pip install onnxruntime numpy tokenizers huggingface_hub"
            ) from exc

        t_load = time.perf_counter()
        available_providers = ort.get_available_providers()
        has_cuda = "CUDAExecutionProvider" in available_providers
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if has_cuda else ["CPUExecutionProvider"]

        if self.onnx_precision == "auto":
            # INT8 quantized ONNX is ~3-4x faster on CPU with virtually identical NDCG/MRR
            effective_precision = "fp16" if has_cuda else "int8"
        else:
            effective_precision = self.onnx_precision

        logger.info(
            "Preparing local ONNX reranker: %s (precision=%s, providers=%s)",
            self.model,
            effective_precision,
            providers,
        )

        local_path = Path(self.model)
        if local_path.exists() and local_path.is_dir():
            m_path_obj, t_path_obj, chosen_rel = self._resolve_onnx_local_dir(local_path, effective_precision)
            model_path = str(m_path_obj)
            tokenizer_path = str(t_path_obj)
            resolved_label = f"{local_path} ({chosen_rel})"
            detected_max_len = self.max_length
        else:
            model_path, tokenizer_path, resolved_label, detected_max_len = self._download_onnx_from_hub(
                effective_precision=effective_precision
            )

        tokenizer = Tokenizer.from_file(tokenizer_path)
        tokenizer.enable_truncation(max_length=detected_max_len, strategy="longest_first")
        pad_id = tokenizer.token_to_id("<pad>")
        if pad_id is None:
            pad_id = tokenizer.token_to_id("[PAD]")
        if pad_id is None:
            pad_id = 0
        pad_token = tokenizer.id_to_token(pad_id) or "<pad>"
        tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_token)

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if self.intra_op_num_threads is not None and self.intra_op_num_threads > 0:
            sess_options.intra_op_num_threads = self.intra_op_num_threads

        session = ort.InferenceSession(model_path, sess_options=sess_options, providers=providers)

        self._onnx_session = session
        self._onnx_tokenizer = tokenizer
        self._onnx_input_names = {inp.name for inp in session.get_inputs()}
        self._onnx_max_length = detected_max_len
        self.resolved_model = resolved_label

        logger.info(
            "Loaded ONNX reranker %s in %.2fs (providers=%s, inputs=%s, max_seq_length=%d)",
            resolved_label,
            time.perf_counter() - t_load,
            session.get_providers(),
            sorted(self._onnx_input_names),
            detected_max_len,
        )

    def _score_pairs_local_onnx(
        self,
        query: str,
        texts: list[str],
    ) -> tuple[list[float], float, float]:
        """Run batched cross-encoder scoring with ONNX Runtime.

        Returns ``(raw_logits, tokenize_ms, inference_ms)``.
        """
        import numpy as np  # type: ignore

        self._init_local_onnx()
        assert self._onnx_session is not None and self._onnx_tokenizer is not None

        all_logits: list[float] = []
        total_tok_ms = 0.0
        total_inf_ms = 0.0

        for start in range(0, len(texts), self.batch_size):
            batch_texts = texts[start : start + self.batch_size]
            pairs = [(query, text) for text in batch_texts]

            t_tok = time.perf_counter()
            encodings = self._onnx_tokenizer.encode_batch(pairs)
            input_ids = np.array([enc.ids for enc in encodings], dtype=np.int64)
            attention_mask = np.array([enc.attention_mask for enc in encodings], dtype=np.int64)

            feed_dict: dict[str, Any] = {}
            if "input_ids" in self._onnx_input_names:
                feed_dict["input_ids"] = input_ids
            if "attention_mask" in self._onnx_input_names:
                feed_dict["attention_mask"] = attention_mask
            if "token_type_ids" in self._onnx_input_names:
                feed_dict["token_type_ids"] = np.array([enc.type_ids for enc in encodings], dtype=np.int64)
            total_tok_ms += (time.perf_counter() - t_tok) * 1000.0

            t_inf = time.perf_counter()
            outputs = self._onnx_session.run(None, feed_dict)
            raw = np.asarray(outputs[0], dtype=np.float32)

            if raw.ndim == 1:
                batch_logits = raw.tolist()
            elif raw.ndim == 2 and raw.shape[1] == 1:
                batch_logits = raw[:, 0].tolist()
            elif raw.ndim == 2 and raw.shape[1] == 2:
                # Binary classifier head (negative, positive) -> log-odds difference
                batch_logits = (raw[:, 1] - raw[:, 0]).tolist()
            else:
                batch_logits = raw.reshape(len(batch_texts), -1)[:, -1].tolist()

            total_inf_ms += (time.perf_counter() - t_inf) * 1000.0
            all_logits.extend(float(v) for v in batch_logits)

        return all_logits, total_tok_ms, total_inf_ms

    # ------------------------------------------------------------------
    # HTTP & Local SentenceTransformers Backends
    # ------------------------------------------------------------------

    def _post_json_with_retry(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> Any:
        body = json.dumps(payload).encode("utf-8")
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 2):
            req = urllib.request.Request(url=url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                status = exc.code
                try:
                    err_body = exc.read().decode("utf-8", errors="replace").strip()
                except Exception:
                    err_body = ""
                if status in RETRYABLE_HTTP_STATUS_CODES and attempt <= self.max_retries:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    sleep_s = (
                        float(retry_after)
                        if retry_after and retry_after.isdigit()
                        else self.retry_backoff_sec * (2 ** (attempt - 1))
                    )
                    logger.warning(
                        "HTTP %d from %s (attempt %d/%d). Retrying in %.1fs...",
                        status,
                        url,
                        attempt,
                        self.max_retries + 1,
                        sleep_s,
                    )
                    time.sleep(sleep_s)
                    last_error = exc
                    continue
                raise RerankerAPIError(
                    f"Reranker HTTP {status} from {url}: {err_body or exc.reason}",
                    status_code=status,
                ) from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt <= self.max_retries:
                    sleep_s = self.retry_backoff_sec * (2 ** (attempt - 1))
                    logger.warning(
                        "Network error calling %s (attempt %d/%d): %s. Retrying in %.1fs...",
                        url,
                        attempt,
                        self.max_retries + 1,
                        exc,
                        sleep_s,
                    )
                    time.sleep(sleep_s)
                    last_error = exc
                    continue
                raise RerankerAPIError(f"Network error calling {url}: {exc}") from exc

        raise RerankerAPIError(f"Reranker request failed: {last_error}")

    def _score_pairs_hf_inference(self, query: str, texts: list[str]) -> tuple[list[float], float, float]:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_token}",
        }
        t_inf = time.perf_counter()
        logits: list[float] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            payload = {
                "inputs": [{"text": query, "text_pair": doc} for doc in batch],
                "options": {"wait_for_model": True},
            }
            resp = self._post_json_with_retry(self.endpoint, payload, headers)
            if not isinstance(resp, list) or len(resp) != len(batch):
                raise RerankerAPIError(f"Unexpected HF inference response length: {type(resp).__name__}")
            for entry in resp:
                # HF text-classification returns list of {label, score} dicts (or a single dict)
                items = entry if isinstance(entry, list) else [entry]
                if len(items) == 1:
                    prob = float(items[0].get("score", 0.0))
                else:
                    # Prefer LABEL_1 / positive label when 2 classes exist
                    pos = next(
                        (it for it in items if str(it.get("label", "")).upper() in ("LABEL_1", "1", "POSITIVE", "RELEVANT")),
                        items[0],
                    )
                    prob = float(pos.get("score", 0.0))
                logits.append(_logit_from_prob(prob))
        inf_ms = (time.perf_counter() - t_inf) * 1000.0
        self.resolved_model = f"hf-inference:{self.model}"
        return logits, 0.0, inf_ms

    def _score_pairs_cohere_compatible(self, query: str, texts: list[str]) -> tuple[list[float], float, float]:
        headers = {"Content-Type": "application/json"}
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        payload = {
            "model": self.model,
            "query": query,
            "documents": texts,
            "top_n": len(texts),
        }
        t_inf = time.perf_counter()
        resp = self._post_json_with_retry(self.endpoint, payload, headers)
        results = resp.get("results") if isinstance(resp, dict) else resp
        if not isinstance(results, list):
            raise RerankerAPIError(f"Unexpected /rerank response payload from {self.endpoint}")

        scores_by_idx: dict[int, float] = {}
        for item in results:
            idx = int(item["index"])
            val = float(item.get("relevance_score", item.get("score", 0.0)))
            scores_by_idx[idx] = val

        logits: list[float] = []
        for idx in range(len(texts)):
            val = scores_by_idx.get(idx, 0.0)
            # Cohere/Jina/TEI return probabilities in [0, 1]; convert to logit for uniform telemetry
            if 0.0 <= val <= 1.0:
                logits.append(_logit_from_prob(val))
            else:
                logits.append(val)

        inf_ms = (time.perf_counter() - t_inf) * 1000.0
        self.resolved_model = f"http-rerank:{self.model}"
        return logits, 0.0, inf_ms

    def _init_local_cross_encoder(self) -> None:
        if self._local_cross_encoder is not None:
            return
        try:
            from sentence_transformers import CrossEncoder  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for --backend local. "
                "Install it with: pip install sentence-transformers torch"
            ) from exc

        logger.info("Loading local SentenceTransformers CrossEncoder: %s", self.model)
        self._local_cross_encoder = CrossEncoder(self.model, max_length=self.max_length)
        self.resolved_model = f"sentence-transformers:{self.model}"

    def _score_pairs_local(self, query: str, texts: list[str]) -> tuple[list[float], float, float]:
        self._init_local_cross_encoder()
        assert self._local_cross_encoder is not None
        t_inf = time.perf_counter()
        pairs = [(query, t) for t in texts]
        raw_scores = self._local_cross_encoder.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        logits = [float(x) for x in raw_scores]
        inf_ms = (time.perf_counter() - t_inf) * 1000.0
        return logits, 0.0, inf_ms

    # ------------------------------------------------------------------
    # Public Scoring & Reranking API
    # ------------------------------------------------------------------

    def score_pairs(self, query: str, texts: Sequence[str]) -> list[float]:
        """Score a sequence of ``(query, text)`` pairs, returning probabilities or raw logits."""
        text_list = [str(t or "") for t in texts]
        if not text_list:
            return []
        logits, _, _ = self._score_raw_logits(query, text_list)
        if self.normalize_scores:
            return [_sigmoid(v) for v in logits]
        return logits

    def _score_raw_logits(self, query: str, texts: list[str]) -> tuple[list[float], float, float]:
        if self.backend == "local_onnx":
            return self._score_pairs_local_onnx(query, texts)
        if self.backend == "hf_inference":
            return self._score_pairs_hf_inference(query, texts)
        if self.backend == "cohere_compatible":
            return self._score_pairs_cohere_compatible(query, texts)
        if self.backend == "local":
            return self._score_pairs_local(query, texts)
        raise ValueError(f"Unsupported reranker backend: {self.backend}")

    def rerank(
        self,
        query: str,
        candidates: Any,
        top_n: int = DEFAULT_TOP_N,
        deduplicate_parents: bool = True,
        score_threshold: float | None = None,
        use_parent_for_scoring: bool = False,
        retrieval_blend_weight: float = 0.0,
        min_results_fallback: int = 0,
    ) -> RerankResponse:
        """Re-rank retrieved passages using full cross-encoder attention.

        Args:
            query: User's natural-language or keyword query.
            candidates: Step 5 ``RetrievalResponse``, ``list[RetrievedPassage]``,
                list of passage dicts, LangChain ``Document`` list, or list of strings.
            top_n: Number of top reranked passages to return (default 5 for Step 7 LLM).
            deduplicate_parents: If True (default), collapse multiple reranked child
                chunks belonging to the same ``parent_id`` into one passage (keeping
                the highest-scoring child and merging ``matched_child_ids``), preventing
                duplicate parent pages in the LLM context window.
            score_threshold: Optional minimum ``rerank_score`` filter (e.g., ``0.15``
                when using normalized sigmoid probabilities).
            use_parent_for_scoring: If False (default), score the compact child
                ``content`` (~300 tokens, fits cleanly inside the 512-token window).
                Set True only for ablations where parent text is short.
            retrieval_blend_weight: Optional weight in ``[0.0, 1.0]`` to blend
                min-max normalized Step 5 retrieval score with cross-encoder probability
                (default ``0.0`` = pure cross-encoder ranking).
            min_results_fallback: When ``score_threshold`` filters out every passage,
                optionally retain up to this many top-scored passages instead of
                returning an empty list (default ``0`` = honor threshold strictly).
        """
        t_total = time.perf_counter()
        latency = RerankLatency()

        if not (0.0 <= retrieval_blend_weight <= 1.0):
            raise ValueError(f"retrieval_blend_weight must be in [0.0, 1.0], got {retrieval_blend_weight}")

        cleaned_query = (query or "").strip()
        norm_candidates = _normalize_passage_inputs(candidates)

        if not cleaned_query or not norm_candidates or top_n <= 0:
            latency.total_ms = (time.perf_counter() - t_total) * 1000.0
            return RerankResponse(
                query=cleaned_query,
                model=self.model,
                resolved_model=self.resolved_model,
                backend=self.backend,
                top_n=top_n,
                input_count=len(norm_candidates),
                deduplicate_parents=deduplicate_parents,
                score_threshold=score_threshold,
                use_parent_for_scoring=use_parent_for_scoring,
                retrieval_blend_weight=retrieval_blend_weight,
                passages=[],
                latency=latency,
            )

        texts_to_score = [
            (cand.parent_content if (use_parent_for_scoring and cand.parent_content) else cand.content)
            for cand in norm_candidates
        ]

        logits, tok_ms, inf_ms = self._score_raw_logits(cleaned_query, texts_to_score)
        latency.tokenize_ms = tok_ms
        latency.inference_ms = inf_ms

        t_post = time.perf_counter()
        probs = [_sigmoid(v) for v in logits]

        # Optional min-max normalization of Step 5 retrieval scores for blending
        norm_retrieval_scores: list[float] | None = None
        if retrieval_blend_weight > 0.0:
            raw_r = [c.retrieval_score for c in norm_candidates]
            valid_r = [s for s in raw_r if s is not None]
            if valid_r:
                lo, hi = min(valid_r), max(valid_r)
                span = hi - lo
                norm_retrieval_scores = [
                    ((s - lo) / span if span > 1e-12 else 1.0) if s is not None else 0.0
                    for s in raw_r
                ]

        scored_entries: list[tuple[float, float, float, _NormalizedCandidate]] = []
        for idx, cand in enumerate(norm_candidates):
            logit = float(logits[idx])
            prob = float(probs[idx])
            base_score = prob if self.normalize_scores else logit
            if retrieval_blend_weight > 0.0 and norm_retrieval_scores is not None:
                # Blend in probability space for consistent scaling
                final_score = (1.0 - retrieval_blend_weight) * prob + retrieval_blend_weight * norm_retrieval_scores[idx]
            else:
                final_score = base_score
            scored_entries.append((final_score, logit, prob, cand))

        # Sort by (final_score desc, raw logit desc, original_rank asc)
        scored_entries.sort(key=lambda entry: (-entry[0], -entry[1], entry[3].original_rank))

        # Build deduplicated / thresholded final passage list
        passages: list[RerankedPassage] = []
        seen_parent_to_idx: dict[str, int] = {}
        fallback_entries: list[tuple[float, float, float, _NormalizedCandidate]] = []

        for final_score, logit, prob, cand in scored_entries:
            if score_threshold is not None and final_score < score_threshold:
                if len(fallback_entries) < min_results_fallback:
                    fallback_entries.append((final_score, logit, prob, cand))
                continue

            if deduplicate_parents and cand.parent_id:
                existing_idx = seen_parent_to_idx.get(cand.parent_id)
                if existing_idx is not None:
                    existing = passages[existing_idx]
                    for cid in cand.matched_child_ids:
                        if cid not in existing.matched_child_ids:
                            existing.matched_child_ids.append(cid)
                    for src in cand.retrieval_sources:
                        if src not in existing.retrieval_sources:
                            existing.retrieval_sources.append(src)
                    if cand.matched_terms:
                        existing.matched_terms = sorted(set(existing.matched_terms) | set(cand.matched_terms))
                    continue

            if len(passages) >= top_n:
                break

            new_rank = len(passages) + 1
            reranked = RerankedPassage(
                rank=new_rank,
                rerank_score=final_score,
                rerank_logit=logit,
                rerank_probability=prob,
                original_rank=cand.original_rank,
                rank_delta=cand.original_rank - new_rank,
                retrieval_score=cand.retrieval_score,
                vector_id=cand.vector_id,
                chunk_id=cand.chunk_id,
                doc_id=cand.doc_id,
                parent_id=cand.parent_id,
                content=cand.content,
                parent_content=cand.parent_content,
                metadata=dict(cand.metadata),
                parent_metadata=dict(cand.parent_metadata) if cand.parent_metadata is not None else None,
                retrieval_sources=list(cand.retrieval_sources),
                dense_rank=cand.dense_rank,
                dense_score=cand.dense_score,
                sparse_rank=cand.sparse_rank,
                sparse_score=cand.sparse_score,
                matched_terms=list(cand.matched_terms),
                matched_child_ids=list(cand.matched_child_ids),
                citation=_clone_and_renumber_citation(cand.citation, new_rank=new_rank),
            )
            if deduplicate_parents and cand.parent_id:
                seen_parent_to_idx[cand.parent_id] = len(passages)
            passages.append(reranked)

        # Optional fallback when score_threshold filtered out everything
        if not passages and fallback_entries:
            seen_fb_parents: set[str] = set()
            for final_score, logit, prob, cand in fallback_entries:
                if deduplicate_parents and cand.parent_id:
                    if cand.parent_id in seen_fb_parents:
                        continue
                    seen_fb_parents.add(cand.parent_id)
                if len(passages) >= min(top_n, min_results_fallback):
                    break
                new_rank = len(passages) + 1
                passages.append(
                    RerankedPassage(
                        rank=new_rank,
                        rerank_score=final_score,
                        rerank_logit=logit,
                        rerank_probability=prob,
                        original_rank=cand.original_rank,
                        rank_delta=cand.original_rank - new_rank,
                        retrieval_score=cand.retrieval_score,
                        vector_id=cand.vector_id,
                        chunk_id=cand.chunk_id,
                        doc_id=cand.doc_id,
                        parent_id=cand.parent_id,
                        content=cand.content,
                        parent_content=cand.parent_content,
                        metadata=dict(cand.metadata),
                        parent_metadata=dict(cand.parent_metadata) if cand.parent_metadata is not None else None,
                        retrieval_sources=list(cand.retrieval_sources),
                        dense_rank=cand.dense_rank,
                        dense_score=cand.dense_score,
                        sparse_rank=cand.sparse_rank,
                        sparse_score=cand.sparse_score,
                        matched_terms=list(cand.matched_terms),
                        matched_child_ids=list(cand.matched_child_ids),
                        citation=_clone_and_renumber_citation(cand.citation, new_rank=new_rank),
                    )
                )

        latency.postprocess_ms = (time.perf_counter() - t_post) * 1000.0
        latency.total_ms = (time.perf_counter() - t_total) * 1000.0

        return RerankResponse(
            query=cleaned_query,
            model=self.model,
            resolved_model=self.resolved_model,
            backend=self.backend,
            top_n=top_n,
            input_count=len(norm_candidates),
            deduplicate_parents=deduplicate_parents,
            score_threshold=score_threshold,
            use_parent_for_scoring=use_parent_for_scoring,
            retrieval_blend_weight=retrieval_blend_weight,
            passages=passages,
            latency=latency,
        )

    def retrieve_and_rerank(
        self,
        retriever: Any,
        query: str,
        retrieve_top_k: int = DEFAULT_RETRIEVE_TOP_K,
        rerank_top_n: int = DEFAULT_TOP_N,
        mode: str = "hybrid",
        fusion_method: str = "rrf",
        filters: dict[str, Any] | None = None,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
        rrf_k: int | None = None,
        deduplicate_parents: bool = True,
        score_threshold: float | None = None,
        use_parent_for_scoring: bool = False,
        retrieval_blend_weight: float = 0.0,
    ) -> tuple[Any, RerankResponse]:
        """Run Step 5 ``HybridRetriever.retrieve()`` (Top-K) followed by Step 6 ``rerank()`` (Top-N).

        Retrieves child chunks with ``deduplicate_parents=False`` so the cross-encoder
        evaluates every candidate child individually, then applies parent deduplication
        after reranking.
        """
        retrieval_resp = retriever.retrieve(
            query=query,
            top_k=retrieve_top_k,
            mode=mode,
            fusion_method=fusion_method,
            filters=filters,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
            rrf_k=rrf_k,
            include_parent=True,
            deduplicate_parents=False,
        )
        rerank_resp = self.rerank(
            query=query,
            candidates=retrieval_resp,
            top_n=rerank_top_n,
            deduplicate_parents=deduplicate_parents,
            score_threshold=score_threshold,
            use_parent_for_scoring=use_parent_for_scoring,
            retrieval_blend_weight=retrieval_blend_weight,
        )
        return retrieval_resp, rerank_resp

    def as_langchain_compressor(
        self,
        top_n: int = DEFAULT_TOP_N,
        deduplicate_parents: bool = True,
        score_threshold: float | None = None,
        use_parent_output: bool = True,
    ) -> Any:
        """Wrap this reranker as a ``langchain_core.documents.BaseDocumentCompressor`` (lazy import)."""
        try:
            from langchain_core.callbacks import Callbacks
            from langchain_core.documents import BaseDocumentCompressor, Document as LCDocument
        except ImportError as exc:
            raise ImportError(
                "langchain-core is not installed. Install it with: pip install langchain-core"
            ) from exc

        reranker_ref = self

        class _LangChainCrossEncoderCompressor(BaseDocumentCompressor):
            def compress_documents(
                self,
                documents: Sequence[LCDocument],
                query: str,
                callbacks: Callbacks | None = None,
            ) -> Sequence[LCDocument]:
                resp = reranker_ref.rerank(
                    query=query,
                    candidates=documents,
                    top_n=top_n,
                    deduplicate_parents=deduplicate_parents,
                    score_threshold=score_threshold,
                )
                return resp.to_langchain_documents(use_parent=use_parent_output)

        return _LangChainCrossEncoderCompressor()


# ---------------------------------------------------------------------------
# Logging & CLI
# ---------------------------------------------------------------------------


def _create_run_log_path(log_dir: Path) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    base_name = f"reranker_{now.strftime('%Y-%m-%d_%H-%M-%S')}"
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
    enable_log_file: bool = True,
) -> tuple[Path | None, logging.FileHandler | None]:
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    handlers: list[logging.Handler] = [console_handler]
    log_path: Path | None = None
    file_handler: logging.FileHandler | None = None

    if enable_log_file:
        log_path = _create_run_log_path(log_dir)
        file_handler = logging.FileHandler(log_path, mode="x", encoding="utf-8")
        file_handler.setFormatter(formatter)
        handlers.append(file_handler)

    logging.basicConfig(
        level=getattr(logging, log_level),
        handlers=handlers,
        force=True,
    )
    for noisy_logger in ("httpx", "httpx2", "httpcore", "httpcore2", "huggingface_hub"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    return log_path, file_handler


def _format_rank_delta(delta: int) -> str:
    if delta > 0:
        return f"+{delta}"
    if delta < 0:
        return str(delta)
    return " 0"


def _log_rerank_response(
    response: RerankResponse,
    retrieval_response: Any | None = None,
    show_parent_preview: bool = False,
) -> None:
    ret_ms_str = (
        f" | retrieval={retrieval_response.latency.total_ms:.2f}ms"
        if retrieval_response is not None and hasattr(retrieval_response, "latency")
        else ""
    )
    logger.info(
        "Query: %r | model=%s | backend=%s | input=%d -> returned=%d | dedup_parents=%s | threshold=%s",
        response.query,
        response.resolved_model,
        response.backend,
        response.input_count,
        len(response.passages),
        response.deduplicate_parents,
        response.score_threshold,
    )
    logger.info(
        "Rerank Latency: total=%.2fms (tokenize=%.2fms, inference=%.2fms, post=%.2fms)%s",
        response.latency.total_ms,
        response.latency.tokenize_ms,
        response.latency.inference_ms,
        response.latency.postprocess_ms,
        ret_ms_str,
    )
    for p in response.passages:
        sources_tag = "+".join(p.retrieval_sources) if p.retrieval_sources else "input"
        ret_score_str = f"ret={p.retrieval_score:.6f}" if p.retrieval_score is not None else "ret=-"
        parent_str = f"parent={len(p.parent_content)}c" if p.parent_content else "parent=None"
        merged_str = (
            f" | merged_children={len(p.matched_child_ids)}"
            if len(p.matched_child_ids) > 1
            else ""
        )
        logger.info(
            "  #%02d (was #%02d, %s) | prob=%.4f (logit=%+.2f) | %s | [%s] | %s | %s%s | preview=%s",
            p.rank,
            p.original_rank,
            _format_rank_delta(p.rank_delta),
            p.rerank_probability,
            p.rerank_logit,
            ret_score_str,
            sources_tag,
            p.citation_label(),
            parent_str,
            merged_str,
            _sanitize_preview(p.content, max_chars=150),
        )
        if show_parent_preview and p.parent_content:
            logger.info(
                "       parent_preview=%s",
                _sanitize_preview(p.parent_content, max_chars=200),
            )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Step 6 Cross-Encoder Re-ranker (BAAI/bge-reranker) for the FIS Asset Finance RAG pipeline. "
            "Can run end-to-end on top of Step 5 HybridRetriever or rerank an exported Step 5 JSON file."
        )
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Single natural-language or keyword query (runs Step 5 retrieve -> Step 6 rerank).",
    )
    parser.add_argument(
        "--queries-file",
        type=Path,
        default=None,
        help="Path to a UTF-8 text file with one query per line for batch retrieve+rerank.",
    )
    parser.add_argument(
        "--input-json",
        type=Path,
        default=None,
        help=(
            "Path to a Step 5 retrieval JSON file (from hybrid_retriever.py --output-json). "
            "Reranks those passages offline without loading FAISS/BM25."
        ),
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Launch an interactive retrieve+rerank REPL (keeps FAISS, BM25, embedder, and reranker warm).",
    )

    # Step 6 Reranker options
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=(
            f"Cross-encoder model ID or local ONNX directory (default: {DEFAULT_MODEL}; "
            "also supports BAAI/bge-reranker-large, BAAI/bge-reranker-v2-m3, Xenova/bge-reranker-base)."
        ),
    )
    parser.add_argument(
        "--backend",
        choices=["local_onnx", "hf_inference", "cohere_compatible", "local"],
        default="local_onnx",
        help="Reranker inference backend (default: local_onnx — zero new dependencies).",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Optional endpoint URL for cohere_compatible (e.g., http://localhost:8080/rerank) or hf_inference.",
    )
    parser.add_argument(
        "--onnx-precision",
        choices=["auto", "int8", "fp32", "fp16"],
        default="auto",
        help="ONNX graph precision for local_onnx backend (auto picks int8 on CPU, fp16 on CUDA).",
    )
    parser.add_argument(
        "--onnx-file",
        type=str,
        default=None,
        help="Explicit ONNX file path inside the HF repo or local dir (e.g., onnx/model_quantized.onnx).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=DEFAULT_TOP_N,
        help=f"Number of top reranked passages to return (default: {DEFAULT_TOP_N}, feeds Step 7 LLM).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=DEFAULT_MAX_LENGTH,
        help=f"Maximum query+passage token sequence length for cross-encoder (default: {DEFAULT_MAX_LENGTH}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Batch size for cross-encoder inference (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=None,
        help="Optional minimum rerank score (probability in [0, 1], or logit with --raw-logits) to keep.",
    )
    parser.add_argument(
        "--raw-logits",
        action="store_true",
        help="Use raw cross-encoder logits as rerank_score instead of sigmoid probabilities.",
    )
    parser.add_argument(
        "--no-deduplicate-parents",
        action="store_true",
        help="Keep multiple child chunks sharing the same parent_id instead of collapsing after reranking.",
    )
    parser.add_argument(
        "--score-parent",
        action="store_true",
        help="Score parent_content instead of compact child content (not recommended if parents exceed 512 tokens).",
    )
    parser.add_argument(
        "--blend-retrieval-weight",
        type=float,
        default=0.0,
        help="Optional weight in [0.0, 1.0] blending normalized Step 5 retrieval score with reranker probability.",
    )

    # Step 5 Retrieval pass-through options (when not using --input-json)
    parser.add_argument(
        "--retrieve-top-k",
        type=int,
        default=DEFAULT_RETRIEVE_TOP_K,
        help=f"Candidate pool fetched from Step 5 HybridRetriever before reranking (default: {DEFAULT_RETRIEVE_TOP_K}).",
    )
    parser.add_argument(
        "--vector-db-dir",
        type=Path,
        default=DEFAULT_VECTORDB_DIR,
        help=f"Persisted FAISS Vector DB directory from Step 4 (default: {DEFAULT_VECTORDB_DIR}).",
    )
    parser.add_argument(
        "--mode",
        choices=["hybrid", "dense", "sparse"],
        default="hybrid",
        help="Step 5 retrieval channel mode (default: hybrid).",
    )
    parser.add_argument(
        "--fusion",
        choices=["rrf", "weighted_sum"],
        default="rrf",
        help="Step 5 score fusion method (default: rrf).",
    )
    parser.add_argument(
        "--filter-source",
        action="append",
        default=None,
        help="Filter by source_system (Confluence, JIRA, SNOW, Sharepoint, TeamSupport). Repeatable or comma-separated.",
    )
    parser.add_argument(
        "--filter",
        dest="filters",
        action="append",
        default=None,
        help="Generic metadata filter in key=value or key=v1,v2 format (repeatable).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=DEFAULT_ENV_PATH,
        help=f"Path to .env file containing Hugging Face API token (default: {DEFAULT_ENV_PATH}).",
    )

    # Output & logging options
    parser.add_argument(
        "--show-parent-preview",
        action="store_true",
        help="Print a preview of the expanded parent_content in console/log output.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write full reranked JSON output (including parent_content and citations).",
    )
    parser.add_argument(
        "--include-parent-in-summary",
        action="store_true",
        help="Include full parent_content strings in stdout JSON summary (omitted by default for readability).",
    )
    parser.add_argument(
        "--no-log-file",
        action="store_true",
        help="Disable writing a datetime-stamped log file in --log-dir.",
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
    log_path, file_handler = _configure_logging(
        log_level=args.log_level,
        log_dir=args.log_dir,
        enable_log_file=not args.no_log_file,
    )

    try:
        if log_path is not None:
            logger.info("Log file: %s", log_path)

        interactive_mode = args.interactive
        if not interactive_mode and not args.query and not args.queries_file and not args.input_json:
            if sys.stdin is not None and sys.stdin.isatty():
                interactive_mode = True
                logger.info(
                    "No --query, --queries-file, or --input-json provided; defaulting to interactive mode "
                    "(type a question at 'Query>', or 'exit' to quit)."
                )
            else:
                raise ValueError(
                    "Provide --query \"...\", --queries-file <path>, --input-json <path>, or --interactive."
                )

        reranker = CrossEncoderReranker(
            model=args.model,
            backend=args.backend,
            env_path=args.env_file,
            base_url=args.base_url,
            onnx_precision=args.onnx_precision,
            onnx_file=args.onnx_file,
            max_length=args.max_length,
            batch_size=args.batch_size,
            normalize_scores=not args.raw_logits,
        )
        reranker.warmup()

        dedup_parents = not args.no_deduplicate_parents
        responses: list[RerankResponse] = []

        if args.input_json is not None:
            if not args.input_json.exists():
                raise FileNotFoundError(f"Input JSON file not found: {args.input_json}")
            raw_payload = json.loads(args.input_json.read_text(encoding="utf-8"))
            records = raw_payload if isinstance(raw_payload, list) else [raw_payload]
            for rec in records:
                q = args.query or str(rec.get("query") or "")
                if not q.strip():
                    raise ValueError(
                        f"Missing 'query' in {args.input_json}. Pass --query \"...\" explicitly."
                    )
                resp = reranker.rerank(
                    query=q,
                    candidates=rec,
                    top_n=args.top_n,
                    deduplicate_parents=dedup_parents,
                    score_threshold=args.score_threshold,
                    use_parent_for_scoring=args.score_parent,
                    retrieval_blend_weight=args.blend_retrieval_weight,
                )
                _log_rerank_response(resp, show_parent_preview=args.show_parent_preview)
                responses.append(resp)
        else:
            hr_mod = _load_retriever_module()
            filters = hr_mod.parse_filter_args(args.filter_source, args.filters)
            retriever = hr_mod.HybridRetriever.from_vector_db(
                vector_db_dir=args.vector_db_dir,
                env_path=args.env_file,
                warmup_embedder=(args.mode in ("hybrid", "dense")),
            )

            def _run_query(q: str) -> RerankResponse:
                ret_resp, rr_resp = reranker.retrieve_and_rerank(
                    retriever=retriever,
                    query=q,
                    retrieve_top_k=args.retrieve_top_k,
                    rerank_top_n=args.top_n,
                    mode=args.mode,
                    fusion_method=args.fusion,
                    filters=filters,
                    deduplicate_parents=dedup_parents,
                    score_threshold=args.score_threshold,
                    use_parent_for_scoring=args.score_parent,
                    retrieval_blend_weight=args.blend_retrieval_weight,
                )
                _log_rerank_response(
                    rr_resp,
                    retrieval_response=ret_resp,
                    show_parent_preview=args.show_parent_preview,
                )
                return rr_resp

            if interactive_mode:
                logger.info("Entering interactive Retrieve + Rerank mode (type 'exit' or 'quit' to stop).")
                while True:
                    try:
                        user_query = input("\nQuery> ").strip()
                    except (EOFError, KeyboardInterrupt):
                        break
                    if not user_query or user_query.lower() in ("exit", "quit", ":q"):
                        break
                    responses.append(_run_query(user_query))
            else:
                queries: list[str] = []
                if args.query:
                    queries.append(args.query)
                if args.queries_file:
                    if not args.queries_file.exists():
                        raise FileNotFoundError(f"Queries file not found: {args.queries_file}")
                    for line in args.queries_file.read_text(encoding="utf-8").splitlines():
                        q = line.strip()
                        if q and not q.startswith("#"):
                            queries.append(q)
                if not queries:
                    raise ValueError(
                        "Provide --query \"...\", --queries-file <path>, --input-json <path>, or --interactive."
                    )
                for q in queries:
                    responses.append(_run_query(q))

        if args.output_json and responses:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            json_payload: Any = (
                responses[0].to_dict(include_parent_content=True)
                if len(responses) == 1
                else [r.to_dict(include_parent_content=True) for r in responses]
            )
            args.output_json.write_text(
                json.dumps(json_payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            logger.info("Saved full reranked JSON results to: %s", args.output_json)

        if responses and not interactive_mode:
            summary_payload: Any = (
                responses[0].to_dict(include_parent_content=args.include_parent_in_summary)
                if len(responses) == 1
                else {
                    "total_queries": len(responses),
                    "results": [
                        r.to_dict(include_parent_content=args.include_parent_in_summary)
                        for r in responses
                    ],
                }
            )
            summary_block = (
                "\n=== Cross-Encoder Rerank Summary ===\n"
                + json.dumps(summary_payload, indent=2, ensure_ascii=False)
                + "\n"
            )
            for handler in logging.getLogger().handlers:
                handler.flush()
            sys.stdout.write(summary_block)
            sys.stdout.flush()
            if file_handler is not None and file_handler.stream is not None:
                file_handler.stream.write(summary_block)
                file_handler.stream.flush()

        return 0
    except Exception as exc:
        logger.error("Reranker failed: %s", exc)
        return 1
    finally:
        if file_handler is not None:
            logging.getLogger().removeHandler(file_handler)
            file_handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
