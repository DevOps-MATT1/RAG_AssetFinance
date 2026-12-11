"""Hybrid Retriever (Dense FAISS + Sparse BM25 + RRF + Parent Expansion) for the FIS Asset Finance RAG system (Step 5).

Implements Step 5 (Hybrid Retriever & Citations) per ``Learning/Architecture.md``,
downstream of:
  - Step 1 (Ingestion):  ``scr/1_Ingestion/loader.py``
  - Step 2 (Chunking):   ``scr/2_Chunking/Chunker.py``
  - Step 3 (Embedding):  ``scr/3_Embedding/Embedding.py`` (``BAAI/bge-large-en-v1.5``)
  - Step 4 (Vector DB):  ``scr/4_VectorDB/Vector_Store.py``
                         -> ``scr/4_VectorDB/VectorDB/``
                            (``faiss_index.bin``, ``metadata.jsonl``,
                             ``parent_docstore.jsonl``, ``index_manifest.json``)

And feeds directly into:
  - Step 6 (Re-ranker):  ``scr/6_Reranker/reranker.py`` (scores compact child chunks, e.g. top-20 -> top-5)
  - Step 7 (Generation): ``scr/7_Generation/llm_service.py`` (uses expanded parent context & structured citations)
  - Step 8 (Pipeline):   ``scr/8_Pipeline/rag_pipeline.py``

Capabilities:
  1. **Dense Semantic Search (FAISS)**:
     Loads the persisted ``FAISSVectorStore`` and embeds queries with Step 3's
     ``TextEmbedder`` (applying the BGE v1.5 retrieval query instruction).
  2. **Sparse Lexical Search (Okapi BM25)**:
     Pure-Python inverted-index Okapi BM25 with Lucene-style non-negative IDF
     and a domain-aware tokenizer tailored to FIS Asset Finance identifiers
     (JIRA keys like ``AFEP-1001``, SNOW IDs like ``RITM00000044``, TeamSupport
     tickets like ``AF-TST-000001``, contract refs like ``CNH-282256``, config
     files like ``appsettings.xml``, HTTP headers, API routes, and version numbers).
  3. **Score Fusion**:
     - Reciprocal Rank Fusion (``rrf``, default):
       ``score(d) = w_dense / (rrf_k + rank_dense) + w_sparse / (rrf_k + rank_sparse)``
     - Weighted Min-Max Score Fusion (``weighted_sum``) for ablation experiments.
     - Single-channel ablation modes (``dense`` only, ``sparse`` only).
  4. **Hierarchical Parent-Child Expansion & Deduplication**:
     Expands each retrieved child chunk using ``parent_docstore.jsonl`` while
     keeping both ``content`` (child text for 512-token cross-encoder reranking)
     and ``parent_content`` (richer parent text for LLM grounding), with optional
     parent-level deduplication.
  5. **Structured Citations & Framework Interop**:
     Builds source-specific ``Citation`` objects for Confluence, SharePoint,
     JIRA, SNOW, and TeamSupport, plus LLM context formatting and lazy LangChain
     ``Document`` / ``BaseRetriever`` adapters.
  6. **Zero New Dependencies**:
     Runs directly on the existing workspace environment (``faiss-cpu``,
     ``numpy``, ``onnxruntime``, ``tokenizers``, ``huggingface_hub``).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import os
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

logger = logging.getLogger(__name__)

RetrievalMode = Literal["hybrid", "dense", "sparse"]
FusionMethod = Literal["rrf", "weighted_sum"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_EMBEDDING_SCRIPT_PATH = PROJECT_ROOT / "scr" / "3_Embedding" / "Embedding.py"
DEFAULT_VECTOR_STORE_SCRIPT_PATH = PROJECT_ROOT / "scr" / "4_VectorDB" / "Vector_Store.py"
DEFAULT_VECTORDB_DIR = PROJECT_ROOT / "scr" / "4_VectorDB" / "VectorDB"
DEFAULT_LOG_DIR = Path(__file__).resolve().parent

DEFAULT_TOP_K = 20
DEFAULT_RRF_K = 60
DEFAULT_DENSE_WEIGHT = 0.5
DEFAULT_SPARSE_WEIGHT = 0.5
DEFAULT_BM25_K1 = 1.5
DEFAULT_BM25_B = 0.75

# Compact English stopword set (keeps domain/negation/technical terms intact)
BM25_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "she",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)

# Captures compound enterprise tokens:
#   - Ticket / contract IDs: AFEP-1001, AF-TST-000001, RITM00000044, CNH-282256
#   - Versions / filenames: 2026.10.0, appsettings.xml, Web.config, .NET
#   - Symbols / headers / routes: __RequestVerificationToken, X-Frame-Options, /SecurityApi/LogOn
_TOKEN_COMPOUND_RE = re.compile(r"[A-Za-z0-9_]+(?:[-./][A-Za-z0-9_]+)*")
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SUBTOKEN_SPLIT_RE = re.compile(r"[-_./]+")

# Metadata fields whose values should be searchable by BM25 even if omitted from chunk text
_BM25_METADATA_FIELDS: tuple[str, ...] = (
    "document_title",
    "file_name",
    "product_version",
    "issue_key",
    "record_number",
    "ticket_number",
    "contract_reference",
    "client_name",
    "component",
    "code_file_path",
    "linked_jira",
    "linked_snow",
    "linked_team_support",
)


# ---------------------------------------------------------------------------
# Dynamic Module Loading & Utility Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sanitize_preview(text: str, max_chars: int = 200) -> str:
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


def _load_vector_store_module() -> Any:
    return _load_python_module("rag_step4_vector_store", DEFAULT_VECTOR_STORE_SCRIPT_PATH)


def _load_embedding_module() -> Any:
    return _load_python_module("rag_step3_embedding", DEFAULT_EMBEDDING_SCRIPT_PATH)


def _matches_filters(chunk: Any, filters: dict[str, Any] | None) -> bool:
    """Return True if *chunk* satisfies every key-value predicate in *filters*.

    Mirrors ``Vector_Store._matches_filters`` so dense and sparse channels apply
    identical metadata filtering semantics.
    """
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


def parse_filter_args(
    filter_sources: Sequence[str] | None = None,
    raw_filters: Sequence[str] | None = None,
) -> dict[str, Any] | None:
    """Parse CLI ``--filter-source`` and ``--filter key=value`` flags into a filter dict."""
    filters: dict[str, Any] = {}

    if filter_sources:
        sources: list[str] = []
        for entry in filter_sources:
            for item in entry.split(","):
                cleaned = item.strip()
                if cleaned:
                    sources.append(cleaned)
        if len(sources) == 1:
            filters["source_system"] = sources[0]
        elif len(sources) > 1:
            filters["source_system"] = sources

    if raw_filters:
        for expr in raw_filters:
            if "=" not in expr:
                raise ValueError(
                    f"Invalid --filter '{expr}'. Expected format: key=value (or key=val1,val2)."
                )
            key, raw_val = expr.split("=", 1)
            key = key.strip()
            vals = [v.strip() for v in raw_val.split(",") if v.strip()]
            if not key or not vals:
                raise ValueError(f"Invalid --filter '{expr}': empty key or value.")
            if key in filters:
                existing = filters[key]
                merged = existing if isinstance(existing, list) else [existing]
                merged.extend(vals)
                filters[key] = merged
            else:
                filters[key] = vals[0] if len(vals) == 1 else vals

    return filters or None


# ---------------------------------------------------------------------------
# Domain-Aware BM25 Tokenizer & Sparse Index
# ---------------------------------------------------------------------------


def tokenize_for_bm25(
    text: str,
    remove_stopwords: bool = True,
    expand_compounds: bool = True,
) -> list[str]:
    """Tokenize technical enterprise text for BM25 lexical matching.

    Preserves exact compound identifiers (``AFEP-1001``, ``AF-TST-000001``,
    ``RITM00000044``, ``2026.10.0``, ``appsettings.xml``,
    ``__RequestVerificationToken``) while also indexing their normalized
    sub-tokens and CamelCase parts so partial and exact queries both match.
    """
    if not text:
        return []

    raw_tokens: list[str] = []
    for match in _TOKEN_COMPOUND_RE.finditer(text):
        raw = match.group(0)
        lower = raw.lower()
        stripped_lower = lower.strip("_.-/")
        if not stripped_lower:
            continue

        emitted_for_match: set[str] = set()
        raw_tokens.append(lower)
        emitted_for_match.add(lower)

        if stripped_lower != lower:
            raw_tokens.append(stripped_lower)
            emitted_for_match.add(stripped_lower)

        if expand_compounds:
            # Split compound identifiers on '-', '_', '.', '/'
            parts = _SUBTOKEN_SPLIT_RE.split(raw)
            if len(parts) > 1:
                for part in parts:
                    if not part:
                        continue
                    part_lower = part.lower()
                    if (len(part_lower) >= 2 or part_lower.isdigit()) and part_lower not in emitted_for_match:
                        raw_tokens.append(part_lower)
                        emitted_for_match.add(part_lower)
                    # Split CamelCase inside compound parts (e.g., SecurityApi -> security, api)
                    camel_parts = _CAMEL_BOUNDARY_RE.split(part)
                    if len(camel_parts) > 1:
                        for cp in camel_parts:
                            cp_lower = cp.lower()
                            if len(cp_lower) >= 2 and cp_lower not in emitted_for_match:
                                raw_tokens.append(cp_lower)
                                emitted_for_match.add(cp_lower)
            else:
                # Split standalone CamelCase / PascalCase (e.g., PrintJobLimit -> print, job, limit)
                camel_parts = _CAMEL_BOUNDARY_RE.split(raw)
                if len(camel_parts) > 1:
                    for cp in camel_parts:
                        cp_lower = cp.lower()
                        if len(cp_lower) >= 2 and cp_lower not in emitted_for_match:
                            raw_tokens.append(cp_lower)
                            emitted_for_match.add(cp_lower)

    if not remove_stopwords:
        return raw_tokens

    filtered = [tok for tok in raw_tokens if tok not in BM25_STOPWORDS]
    # Fallback so queries composed solely of stopwords still yield tokens
    return filtered if filtered else raw_tokens


def _build_bm25_document_text(chunk: Any) -> str:
    """Combine chunk content with key structured metadata identifiers for BM25 indexing."""
    base_text = str(getattr(chunk, "content", "") or "")
    meta = getattr(chunk, "metadata", None) or {}
    if not meta:
        return base_text

    base_lower = base_text.lower()
    extras: list[str] = []
    for field_name in _BM25_METADATA_FIELDS:
        val = meta.get(field_name)
        if not val:
            continue
        values = val if isinstance(val, list) else [val]
        for item in values:
            s = str(item).strip()
            if s and s.lower() not in base_lower:
                extras.append(s)

    if not extras:
        return base_text
    return base_text + "\n" + " ".join(extras)


@dataclass
class BM25Hit:
    """A single sparse BM25 keyword search result."""

    rank: int
    score: float
    vector_id: int
    chunk: Any
    matched_terms: list[str] = field(default_factory=list)


class BM25Index:
    """Pure-Python inverted-index Okapi BM25 retriever with metadata filtering.

    Uses Lucene-style non-negative IDF: ``ln(1 + (N - df + 0.5) / (df + 0.5))``
    so ubiquitous domain terms (e.g., ``FIS``, ``Asset``, ``Finance``) remain
    positively weighted instead of inverting to negative scores.
    """

    def __init__(
        self,
        k1: float = DEFAULT_BM25_K1,
        b: float = DEFAULT_BM25_B,
        remove_stopwords: bool = True,
        expand_compounds: bool = True,
    ) -> None:
        if k1 < 0.0:
            raise ValueError(f"BM25 k1 must be non-negative, got {k1}")
        if not (0.0 <= b <= 1.0):
            raise ValueError(f"BM25 b must be in [0.0, 1.0], got {b}")

        self.k1 = float(k1)
        self.b = float(b)
        self.remove_stopwords = remove_stopwords
        self.expand_compounds = expand_compounds

        self._chunks_by_vid: dict[int, Any] = {}
        self._doc_lengths: dict[int, int] = {}
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._idf: dict[str, float] = {}
        self._avgdl: float = 0.0
        self._num_docs: int = 0
        self.build_elapsed_ms: float = 0.0

    @property
    def num_docs(self) -> int:
        return self._num_docs

    @property
    def vocab_size(self) -> int:
        return len(self._postings)

    @property
    def avg_doc_length(self) -> float:
        return self._avgdl

    def build_from_chunks(self, chunks_by_vector_id: dict[int, Any]) -> None:
        """Build the inverted BM25 index in memory from ``FAISSVectorStore.chunks_by_vector_id``."""
        t0 = time.perf_counter()
        self._chunks_by_vid = chunks_by_vector_id
        self._doc_lengths.clear()
        self._postings.clear()
        self._idf.clear()

        total_len = 0
        for vid, chunk in chunks_by_vector_id.items():
            doc_text = _build_bm25_document_text(chunk)
            tokens = tokenize_for_bm25(
                doc_text,
                remove_stopwords=self.remove_stopwords,
                expand_compounds=self.expand_compounds,
            )
            doc_len = len(tokens)
            self._doc_lengths[vid] = doc_len
            total_len += doc_len

            if not tokens:
                continue

            tf_counts = Counter(tokens)
            for term, tf in tf_counts.items():
                posting_list = self._postings.get(term)
                if posting_list is None:
                    self._postings[term] = [(vid, tf)]
                else:
                    posting_list.append((vid, tf))

        n_docs = len(chunks_by_vector_id)
        self._num_docs = n_docs
        self._avgdl = (total_len / n_docs) if n_docs > 0 else 0.0

        for term, posting_list in self._postings.items():
            df = len(posting_list)
            self._idf[term] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

        self.build_elapsed_ms = (time.perf_counter() - t0) * 1000.0

    def _tokenize_query(self, query: str) -> list[str]:
        """Vocabulary-aware query tokenization for high-precision BM25 matching.

        When a compound/CamelCase query token (e.g., ``AF-TST-000001``,
        ``appsettings.xml``, ``PrintJobLimit``) already exists verbatim in the
        inverted index, keep the exact token without expanding it into generic
        sub-tokens (like ``af``, ``tst``, ``xml``) that would dilute precision
        across unrelated records. If the exact token is absent from the index,
        fall back to compound/CamelCase sub-token expansion for recall.
        """
        if not query:
            return []

        tokens: list[str] = []
        raw_fallback: list[str] = []

        for match in _TOKEN_COMPOUND_RE.finditer(query):
            raw = match.group(0)
            lower = raw.lower()
            stripped = lower.strip("_.-/")
            if not stripped:
                continue

            if lower in self._postings:
                raw_fallback.append(lower)
                if not self.remove_stopwords or lower not in BM25_STOPWORDS:
                    tokens.append(lower)
                continue

            if stripped != lower and stripped in self._postings:
                raw_fallback.append(stripped)
                if not self.remove_stopwords or stripped not in BM25_STOPWORDS:
                    tokens.append(stripped)
                continue

            # Exact compound not in index -> fall back to full expansion
            expanded = tokenize_for_bm25(
                raw,
                remove_stopwords=False,
                expand_compounds=self.expand_compounds,
            )
            raw_fallback.extend(expanded)
            for tok in expanded:
                if not self.remove_stopwords or tok not in BM25_STOPWORDS:
                    tokens.append(tok)

        return tokens if tokens else raw_fallback

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        filters: dict[str, Any] | None = None,
    ) -> list[BM25Hit]:
        """Run sparse Okapi BM25 search with optional metadata filtering."""
        if top_k <= 0 or self._num_docs == 0 or not query or not query.strip():
            return []

        query_tokens = self._tokenize_query(query)
        if not query_tokens:
            return []

        # Deduplicate query terms while weighting repeated query terms naturally
        query_term_counts = Counter(query_tokens)
        avgdl = self._avgdl if self._avgdl > 0.0 else 1.0
        k1 = self.k1
        b = self.b

        allowed_vids: set[int] | None = None
        if filters:
            allowed_vids = {
                vid
                for vid, chunk in self._chunks_by_vid.items()
                if _matches_filters(chunk, filters)
            }
            if not allowed_vids:
                return []

        scores: dict[int, float] = {}
        matched_terms_by_vid: dict[int, list[str]] = {}

        for term, q_tf in query_term_counts.items():
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf[term]
            # Mild sublinear weight if a term is repeated in the query
            q_weight = 1.0 + math.log(q_tf) if q_tf > 1 else 1.0

            for vid, tf in postings:
                if allowed_vids is not None and vid not in allowed_vids:
                    continue
                dl = self._doc_lengths.get(vid, 0)
                denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                term_score = q_weight * idf * ((tf * (k1 + 1.0)) / denom)
                scores[vid] = scores.get(vid, 0.0) + term_score
                terms = matched_terms_by_vid.get(vid)
                if terms is None:
                    matched_terms_by_vid[vid] = [term]
                else:
                    terms.append(term)

        if not scores:
            return []

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]

        hits: list[BM25Hit] = []
        for rank_idx, (vid, score) in enumerate(ranked, start=1):
            chunk = self._chunks_by_vid[vid]
            hits.append(
                BM25Hit(
                    rank=rank_idx,
                    score=float(score),
                    vector_id=vid,
                    chunk=chunk,
                    matched_terms=sorted(set(matched_terms_by_vid.get(vid, []))),
                )
            )
        return hits

    def save(self, output_path: str | Path) -> int:
        """Optionally persist the BM25 inverted index to JSON (returns file size in bytes)."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "remove_stopwords": self.remove_stopwords,
            "expand_compounds": self.expand_compounds,
            "num_docs": self._num_docs,
            "avgdl": self._avgdl,
            "doc_lengths": {str(k): v for k, v in self._doc_lengths.items()},
            "postings": self._postings,
            "idf": self._idf,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path.stat().st_size

    @classmethod
    def load(
        cls,
        index_path: str | Path,
        chunks_by_vector_id: dict[int, Any],
    ) -> BM25Index:
        """Reload a persisted BM25 JSON index and attach chunk objects."""
        path = Path(index_path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        bm25 = cls(
            k1=float(payload.get("k1", DEFAULT_BM25_K1)),
            b=float(payload.get("b", DEFAULT_BM25_B)),
            remove_stopwords=bool(payload.get("remove_stopwords", True)),
            expand_compounds=bool(payload.get("expand_compounds", True)),
        )
        bm25._chunks_by_vid = chunks_by_vector_id
        bm25._num_docs = int(payload["num_docs"])
        bm25._avgdl = float(payload["avgdl"])
        bm25._doc_lengths = {int(k): int(v) for k, v in payload["doc_lengths"].items()}
        bm25._postings = {
            term: [(int(vid), int(tf)) for vid, tf in plist]
            for term, plist in payload["postings"].items()
        }
        bm25._idf = {term: float(val) for term, val in payload["idf"].items()}
        return bm25


# ---------------------------------------------------------------------------
# Citations & Retrieval Result Data Models
# ---------------------------------------------------------------------------


@dataclass
class Citation:
    """Structured citation metadata attached to each retrieved passage.

    Consumed by Step 7 (``llm_service.py``) and Step 10 (``chat_ui.py``) to
    render verifiable inline citations (e.g., ``[1]``) and expandable source cards.
    """

    citation_id: str
    chunk_id: str
    doc_id: str
    parent_id: str | None
    source_system: str
    source_type: str
    title: str
    reference_id: str | None = None
    page_number: int | None = None
    total_pages: int | None = None
    section_name: str | None = None
    client_name: str | None = None
    environment: str | None = None
    product_version: str | None = None
    file_name: str | None = None
    file_path: str | None = None
    display_label: str = ""
    excerpt: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_citation(
    rank: int,
    chunk: Any,
    excerpt_max_chars: int = 240,
) -> Citation:
    """Construct a source-aware ``Citation`` from a ``StoredChunk`` record."""
    meta = getattr(chunk, "metadata", None) or {}
    source_system = str(meta.get("source_system") or "Unknown")
    source_type = str(meta.get("source_type") or "")
    section_name = meta.get("section_name")
    client_name = meta.get("client_name")
    environment = meta.get("normalized_environment") or meta.get("environment")
    product_version = meta.get("product_version") or meta.get("fix_version")
    file_name = meta.get("file_name")
    file_path = meta.get("file_path")
    page_number = meta.get("page_number")
    total_pages = meta.get("total_pages")

    reference_id: str | None = None
    title: str = ""
    display_label: str = ""

    if source_type == "jira_issue" or source_system.upper() == "JIRA":
        issue_key = str(meta.get("issue_key") or getattr(chunk, "doc_id", ""))
        issue_type = meta.get("issue_type")
        status = meta.get("status")
        component = meta.get("component")
        reference_id = issue_key
        title = f"JIRA {issue_key}"
        details = [p for p in (issue_type, status, component) if p]
        if client_name:
            details.append(f"Client: {client_name}")
        if environment:
            details.append(f"Env: {environment}")
        detail_str = f" ({' | '.join(details)})" if details else ""
        display_label = f"JIRA | {issue_key}{detail_str}"

    elif source_type == "snow_record" or source_system.upper() == "SNOW":
        record_number = str(meta.get("record_number") or getattr(chunk, "doc_id", ""))
        record_type = meta.get("record_type")
        status = meta.get("status")
        severity = meta.get("severity")
        reference_id = record_number
        title = f"ServiceNow {record_number}"
        details = [p for p in (record_type, status, severity) if p]
        if client_name:
            details.append(f"Client: {client_name}")
        if environment:
            details.append(f"Env: {environment}")
        detail_str = f" ({' | '.join(details)})" if details else ""
        display_label = f"SNOW | {record_number}{detail_str}"

    elif source_type == "team_support_ticket" or source_system.lower() in ("teamsupport", "team support"):
        ticket_number = str(meta.get("ticket_number") or getattr(chunk, "doc_id", ""))
        status = meta.get("status")
        severity = meta.get("severity")
        component = meta.get("component")
        reference_id = ticket_number
        title = f"TeamSupport {ticket_number}"
        details = [p for p in (status, severity, component) if p]
        if client_name:
            details.append(f"Client: {client_name}")
        if environment:
            details.append(f"Env: {environment}")
        detail_str = f" ({' | '.join(details)})" if details else ""
        display_label = f"TeamSupport | {ticket_number}{detail_str}"

    else:
        # Confluence, SharePoint, or other PDF/text documentation
        doc_title = str(meta.get("document_title") or file_name or getattr(chunk, "doc_id", ""))
        title = doc_title
        page_str = ""
        if page_number is not None:
            page_str = f"p. {page_number}/{total_pages}" if total_pages else f"p. {page_number}"
            reference_id = page_str
        parts = [source_system, doc_title]
        if page_str:
            parts.append(page_str)
        if product_version and str(product_version) not in doc_title:
            parts.append(f"v{product_version}")
        display_label = " | ".join(parts)

    return Citation(
        citation_id=f"[{rank}]",
        chunk_id=str(getattr(chunk, "chunk_id", "")),
        doc_id=str(getattr(chunk, "doc_id", "")),
        parent_id=getattr(chunk, "parent_id", None),
        source_system=source_system,
        source_type=source_type,
        title=title,
        reference_id=reference_id,
        page_number=int(page_number) if page_number is not None else None,
        total_pages=int(total_pages) if total_pages is not None else None,
        section_name=str(section_name) if section_name else None,
        client_name=str(client_name) if client_name else None,
        environment=str(environment) if environment else None,
        product_version=str(product_version) if product_version else None,
        file_name=str(file_name) if file_name else None,
        file_path=str(file_path) if file_path else None,
        display_label=display_label,
        excerpt=_sanitize_preview(str(getattr(chunk, "content", "")), max_chars=excerpt_max_chars),
    )


@dataclass
class RetrievedPassage:
    """Unified passage returned by ``HybridRetriever`` for downstream reranking and LLM generation."""

    rank: int
    score: float
    vector_id: int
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
    citation: Citation | None = None

    def context_text(self, use_parent: bool = True) -> str:
        """Return parent text when available and requested, otherwise child chunk text."""
        if use_parent and self.parent_content:
            return self.parent_content
        return self.content

    def to_dict(self, include_parent_content: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "rank": self.rank,
            "score": round(float(self.score), 6),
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
            "citation": self.citation.to_dict() if self.citation else None,
            "metadata": self.metadata,
        }
        if include_parent_content:
            payload["parent_content"] = self.parent_content
        return payload

    def to_langchain_document(self, use_parent: bool = False) -> Any:
        """Convert to ``langchain_core.documents.Document`` (lazy import).

        Set ``use_parent=False`` when passing to a 512-token cross-encoder reranker,
        or ``use_parent=True`` when passing expanded context directly to an LLM.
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
            "retrieval_rank": self.rank,
            "retrieval_score": round(float(self.score), 6),
            "retrieval_sources": self.retrieval_sources,
            "dense_rank": self.dense_rank,
            "dense_score": self.dense_score,
            "sparse_rank": self.sparse_rank,
            "sparse_score": self.sparse_score,
            "matched_terms": self.matched_terms,
            "citation_id": self.citation.citation_id if self.citation else None,
            "citation_label": self.citation.display_label if self.citation else None,
            "parent_content": self.parent_content,
        }
        return LCDocument(page_content=self.context_text(use_parent=use_parent), metadata=doc_meta)


@dataclass
class RetrievalLatency:
    """Per-stage latency telemetry (milliseconds)."""

    query_embed_ms: float = 0.0
    dense_search_ms: float = 0.0
    sparse_search_ms: float = 0.0
    fusion_ms: float = 0.0
    parent_expand_ms: float = 0.0
    total_ms: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "query_embed_ms": round(self.query_embed_ms, 3),
            "dense_search_ms": round(self.dense_search_ms, 3),
            "sparse_search_ms": round(self.sparse_search_ms, 3),
            "fusion_ms": round(self.fusion_ms, 3),
            "parent_expand_ms": round(self.parent_expand_ms, 3),
            "total_ms": round(self.total_ms, 3),
        }


@dataclass
class RetrievalResponse:
    """Complete output of a ``HybridRetriever.retrieve()`` call."""

    query: str
    mode: RetrievalMode
    fusion_method: FusionMethod
    top_k: int
    filters: dict[str, Any] | None
    deduplicate_parents: bool
    dense_candidates: int
    sparse_candidates: int
    overlap_count: int
    passages: list[RetrievedPassage]
    latency: RetrievalLatency
    retrieved_at: str = field(default_factory=_utc_now_iso)

    def citations(self) -> list[Citation]:
        return [p.citation for p in self.passages if p.citation is not None]

    def format_context_for_llm(
        self,
        use_parent: bool = True,
        max_chars_per_passage: int | None = None,
    ) -> str:
        """Format retrieved passages with citation tags ready for Step 7 grounded prompts."""
        blocks: list[str] = []
        for passage in self.passages:
            cid_tag = passage.citation.citation_id if passage.citation else f"[{passage.rank}]"
            label = passage.citation.display_label if passage.citation else passage.chunk_id
            text = passage.context_text(use_parent=use_parent).strip()
            if max_chars_per_passage and len(text) > max_chars_per_passage:
                text = text[:max_chars_per_passage].rstrip() + "..."
            blocks.append(f"{cid_tag} {label}\n(chunk_id: {passage.chunk_id})\n{text}")
        return "\n\n---\n\n".join(blocks)

    def to_langchain_documents(self, use_parent: bool = False) -> list[Any]:
        return [p.to_langchain_document(use_parent=use_parent) for p in self.passages]

    def to_dict(self, include_parent_content: bool = True) -> dict[str, Any]:
        return {
            "query": self.query,
            "mode": self.mode,
            "fusion_method": self.fusion_method,
            "top_k": self.top_k,
            "filters": self.filters,
            "deduplicate_parents": self.deduplicate_parents,
            "dense_candidates": self.dense_candidates,
            "sparse_candidates": self.sparse_candidates,
            "overlap_count": self.overlap_count,
            "returned_count": len(self.passages),
            "retrieved_at": self.retrieved_at,
            "latency_ms": self.latency.to_dict(),
            "passages": [p.to_dict(include_parent_content=include_parent_content) for p in self.passages],
        }


# ---------------------------------------------------------------------------
# Score Fusion Algorithms (RRF & Weighted Min-Max)
# ---------------------------------------------------------------------------


@dataclass
class _FusedCandidate:
    vector_id: int
    chunk: Any
    fused_score: float
    retrieval_sources: list[str]
    dense_rank: int | None = None
    dense_score: float | None = None
    sparse_rank: int | None = None
    sparse_score: float | None = None
    matched_terms: list[str] = field(default_factory=list)


def reciprocal_rank_fusion(
    dense_hits: Sequence[Any],
    sparse_hits: Sequence[BM25Hit],
    rrf_k: int = DEFAULT_RRF_K,
    dense_weight: float = DEFAULT_DENSE_WEIGHT,
    sparse_weight: float = DEFAULT_SPARSE_WEIGHT,
) -> tuple[list[_FusedCandidate], int]:
    """Merge dense and sparse rankings via weighted Reciprocal Rank Fusion (RRF).

    Returns ``(sorted_candidates, overlap_count)``.
    """
    if rrf_k <= 0:
        raise ValueError(f"rrf_k must be positive, got {rrf_k}")

    candidates: dict[int, _FusedCandidate] = {}

    for hit in dense_hits:
        vid = int(hit.vector_id)
        rrf_part = dense_weight / (rrf_k + int(hit.rank))
        candidates[vid] = _FusedCandidate(
            vector_id=vid,
            chunk=hit.chunk,
            fused_score=rrf_part,
            retrieval_sources=["dense"],
            dense_rank=int(hit.rank),
            dense_score=float(hit.score),
        )

    overlap_count = 0
    for hit in sparse_hits:
        vid = int(hit.vector_id)
        rrf_part = sparse_weight / (rrf_k + int(hit.rank))
        existing = candidates.get(vid)
        if existing is not None:
            overlap_count += 1
            existing.fused_score += rrf_part
            existing.retrieval_sources.append("sparse")
            existing.sparse_rank = int(hit.rank)
            existing.sparse_score = float(hit.score)
            existing.matched_terms = list(hit.matched_terms)
        else:
            candidates[vid] = _FusedCandidate(
                vector_id=vid,
                chunk=hit.chunk,
                fused_score=rrf_part,
                retrieval_sources=["sparse"],
                sparse_rank=int(hit.rank),
                sparse_score=float(hit.score),
                matched_terms=list(hit.matched_terms),
            )

    sorted_candidates = sorted(
        candidates.values(),
        key=lambda c: (
            -c.fused_score,
            -len(c.retrieval_sources),
            -(c.dense_score if c.dense_score is not None else -1e9),
            -(c.sparse_score if c.sparse_score is not None else -1e9),
            c.vector_id,
        ),
    )
    return sorted_candidates, overlap_count


def _min_max_normalize_scores(raw_scores: dict[int, float]) -> dict[int, float]:
    if not raw_scores:
        return {}
    vals = list(raw_scores.values())
    lo, hi = min(vals), max(vals)
    span = hi - lo
    if span <= 1e-12:
        return {vid: 1.0 for vid in raw_scores}
    return {vid: (score - lo) / span for vid, score in raw_scores.items()}


def weighted_score_fusion(
    dense_hits: Sequence[Any],
    sparse_hits: Sequence[BM25Hit],
    dense_weight: float = DEFAULT_DENSE_WEIGHT,
    sparse_weight: float = DEFAULT_SPARSE_WEIGHT,
) -> tuple[list[_FusedCandidate], int]:
    """Merge dense and sparse hits via min-max normalized weighted score summation."""
    dense_norm = _min_max_normalize_scores({int(h.vector_id): float(h.score) for h in dense_hits})
    sparse_norm = _min_max_normalize_scores({int(h.vector_id): float(h.score) for h in sparse_hits})

    weight_sum = dense_weight + sparse_weight
    w_d = (dense_weight / weight_sum) if weight_sum > 0 else 0.5
    w_s = (sparse_weight / weight_sum) if weight_sum > 0 else 0.5

    candidates: dict[int, _FusedCandidate] = {}
    for hit in dense_hits:
        vid = int(hit.vector_id)
        candidates[vid] = _FusedCandidate(
            vector_id=vid,
            chunk=hit.chunk,
            fused_score=w_d * dense_norm.get(vid, 0.0),
            retrieval_sources=["dense"],
            dense_rank=int(hit.rank),
            dense_score=float(hit.score),
        )

    overlap_count = 0
    for hit in sparse_hits:
        vid = int(hit.vector_id)
        s_contrib = w_s * sparse_norm.get(vid, 0.0)
        existing = candidates.get(vid)
        if existing is not None:
            overlap_count += 1
            existing.fused_score += s_contrib
            existing.retrieval_sources.append("sparse")
            existing.sparse_rank = int(hit.rank)
            existing.sparse_score = float(hit.score)
            existing.matched_terms = list(hit.matched_terms)
        else:
            candidates[vid] = _FusedCandidate(
                vector_id=vid,
                chunk=hit.chunk,
                fused_score=s_contrib,
                retrieval_sources=["sparse"],
                sparse_rank=int(hit.rank),
                sparse_score=float(hit.score),
                matched_terms=list(hit.matched_terms),
            )

    sorted_candidates = sorted(
        candidates.values(),
        key=lambda c: (
            -c.fused_score,
            -len(c.retrieval_sources),
            -(c.dense_score if c.dense_score is not None else -1e9),
            -(c.sparse_score if c.sparse_score is not None else -1e9),
            c.vector_id,
        ),
    )
    return sorted_candidates, overlap_count


# ---------------------------------------------------------------------------
# Core Hybrid Retriever
# ---------------------------------------------------------------------------


class HybridRetriever:
    """Enterprise Hybrid Retriever combining FAISS dense search, BM25 sparse search, RRF, and Parent-Child expansion."""

    def __init__(
        self,
        vector_store: Any,
        bm25_index: BM25Index | None = None,
        embedder: Any | None = None,
        env_path: str | Path = DEFAULT_ENV_PATH,
        query_backend: str = "local_onnx",
        bm25_k1: float = DEFAULT_BM25_K1,
        bm25_b: float = DEFAULT_BM25_B,
        default_rrf_k: int = DEFAULT_RRF_K,
        default_dense_weight: float = DEFAULT_DENSE_WEIGHT,
        default_sparse_weight: float = DEFAULT_SPARSE_WEIGHT,
    ) -> None:
        self.vector_store = vector_store
        self.env_path = Path(env_path)
        self.query_backend = query_backend
        self.default_rrf_k = default_rrf_k
        self.default_dense_weight = default_dense_weight
        self.default_sparse_weight = default_sparse_weight
        self._embedder = embedder

        if bm25_index is not None:
            self.bm25 = bm25_index
        else:
            self.bm25 = BM25Index(k1=bm25_k1, b=bm25_b)
            self.bm25.build_from_chunks(self.vector_store.chunks_by_vector_id)

        self._vs_module = _load_vector_store_module()

    @classmethod
    def from_vector_db(
        cls,
        vector_db_dir: str | Path = DEFAULT_VECTORDB_DIR,
        env_path: str | Path = DEFAULT_ENV_PATH,
        query_backend: str = "local_onnx",
        bm25_cache_path: str | Path | None = None,
        bm25_k1: float = DEFAULT_BM25_K1,
        bm25_b: float = DEFAULT_BM25_B,
        default_rrf_k: int = DEFAULT_RRF_K,
        default_dense_weight: float = DEFAULT_DENSE_WEIGHT,
        default_sparse_weight: float = DEFAULT_SPARSE_WEIGHT,
        warmup_embedder: bool = False,
    ) -> HybridRetriever:
        """Load persisted FAISS Vector DB (Step 4) and build/load the companion BM25 index."""
        t0 = time.perf_counter()
        vs_mod = _load_vector_store_module()
        store = vs_mod.FAISSVectorStore.load(vector_db_dir)

        bm25: BM25Index | None = None
        if bm25_cache_path is not None and Path(bm25_cache_path).exists():
            cached = BM25Index.load(bm25_cache_path, store.chunks_by_vector_id)
            if cached.num_docs == len(store.chunks_by_vector_id):
                bm25 = cached
                logger.info(
                    "Loaded cached BM25 index from %s (%d docs, vocab=%d)",
                    bm25_cache_path,
                    bm25.num_docs,
                    bm25.vocab_size,
                )
            else:
                logger.info(
                    "BM25 cache doc count (%d) differs from FAISS (%d); rebuilding in memory.",
                    cached.num_docs,
                    len(store.chunks_by_vector_id),
                )

        retriever = cls(
            vector_store=store,
            bm25_index=bm25,
            env_path=env_path,
            query_backend=query_backend,
            bm25_k1=bm25_k1,
            bm25_b=bm25_b,
            default_rrf_k=default_rrf_k,
            default_dense_weight=default_dense_weight,
            default_sparse_weight=default_sparse_weight,
        )

        if bm25_cache_path is not None and bm25 is None:
            size_bytes = retriever.bm25.save(bm25_cache_path)
            logger.info("Saved BM25 index cache to %s (%.2f MB)", bm25_cache_path, size_bytes / (1024 * 1024))

        if warmup_embedder:
            retriever.warmup()

        logger.info(
            "HybridRetriever ready in %.1fms | FAISS vectors=%d (dim=%d, model=%s) | "
            "Parents=%d | BM25 vocab=%d (avgdl=%.1f, build=%.1fms)",
            (time.perf_counter() - t0) * 1000.0,
            store.ntotal,
            store.dimension,
            store.embedding_model,
            len(store.parents_by_id),
            retriever.bm25.vocab_size,
            retriever.bm25.avg_doc_length,
            retriever.bm25.build_elapsed_ms,
        )
        return retriever

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            emb_mod = _load_embedding_module()
            token, _ = self._vs_module.resolve_hf_api_token(env_path=self.env_path)
            self._embedder = emb_mod.TextEmbedder(
                model=self.vector_store.embedding_model,
                backend=self.query_backend,
                api_token=token,
                normalize=self.vector_store.normalize,
            )
        return self._embedder

    def warmup(self) -> None:
        """Pre-load local ONNX/SentenceTransformers query embedder so first query latency is clean."""
        embedder = self._get_embedder()
        if hasattr(embedder, "warmup"):
            embedder.warmup()

    def _embed_query(self, query: str) -> list[float]:
        embedder = self._get_embedder()
        formatted = self._vs_module._format_query_for_model(query, self.vector_store.embedding_model)
        return embedder.embed_batch([formatted])[0]

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        mode: RetrievalMode = "hybrid",
        fusion_method: FusionMethod = "rrf",
        filters: dict[str, Any] | None = None,
        dense_top_k: int | None = None,
        sparse_top_k: int | None = None,
        rrf_k: int | None = None,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
        include_parent: bool = True,
        deduplicate_parents: bool = False,
        min_score: float | None = None,
    ) -> RetrievalResponse:
        """Execute hybrid (FAISS + BM25), dense-only, or sparse-only retrieval.

        Args:
            query: User's natural-language or keyword query.
            top_k: Final number of passages returned (default 20, ready for Step 6 reranker).
            mode: ``"hybrid"`` (default), ``"dense"`` (FAISS only), or ``"sparse"`` (BM25 only).
            fusion_method: ``"rrf"`` (Reciprocal Rank Fusion, default) or ``"weighted_sum"``.
            filters: Optional metadata equality/membership filters (e.g., ``{"source_system": "JIRA"}``).
            dense_top_k: Candidate pool depth for FAISS search (defaults to ``max(top_k * 2, 30)``).
            sparse_top_k: Candidate pool depth for BM25 search (defaults to ``max(top_k * 2, 30)``).
            rrf_k: RRF smoothing constant (default 60).
            dense_weight: Weight applied to dense channel in fusion (default 0.5).
            sparse_weight: Weight applied to sparse channel in fusion (default 0.5).
            include_parent: If True, attach parent text & metadata from ``parent_docstore.jsonl``.
            deduplicate_parents: If True, collapse multiple child hits sharing the same ``parent_id``
                into a single entry (keeping the highest-ranked child and recording all matched child IDs).
            min_score: Optional minimum final score threshold.
        """
        t_total = time.perf_counter()
        latency = RetrievalLatency()

        cleaned_query = (query or "").strip()
        if not cleaned_query or top_k <= 0 or self.vector_store.ntotal == 0:
            latency.total_ms = (time.perf_counter() - t_total) * 1000.0
            return RetrievalResponse(
                query=cleaned_query,
                mode=mode,
                fusion_method=fusion_method,
                top_k=top_k,
                filters=filters,
                deduplicate_parents=deduplicate_parents,
                dense_candidates=0,
                sparse_candidates=0,
                overlap_count=0,
                passages=[],
                latency=latency,
            )

        # Over-fetch candidate pools for fusion and/or parent deduplication
        pool_multiplier = 3 if deduplicate_parents else 2
        eff_dense_k = dense_top_k if dense_top_k is not None else max(top_k * pool_multiplier, 30)
        eff_sparse_k = sparse_top_k if sparse_top_k is not None else max(top_k * pool_multiplier, 30)
        eff_rrf_k = rrf_k if rrf_k is not None else self.default_rrf_k
        eff_dense_w = dense_weight if dense_weight is not None else self.default_dense_weight
        eff_sparse_w = sparse_weight if sparse_weight is not None else self.default_sparse_weight

        # 1. Dense FAISS search
        dense_hits: list[Any] = []
        if mode in ("hybrid", "dense"):
            t_emb = time.perf_counter()
            query_vec = self._embed_query(cleaned_query)
            latency.query_embed_ms = (time.perf_counter() - t_emb) * 1000.0

            t_dense = time.perf_counter()
            dense_hits = self.vector_store.search_vector(
                query_vector=query_vec,
                top_k=eff_dense_k,
                filters=filters,
                include_parent=False,
            )
            latency.dense_search_ms = (time.perf_counter() - t_dense) * 1000.0

        # 2. Sparse BM25 search
        sparse_hits: list[BM25Hit] = []
        if mode in ("hybrid", "sparse"):
            t_sparse = time.perf_counter()
            sparse_hits = self.bm25.search(
                query=cleaned_query,
                top_k=eff_sparse_k,
                filters=filters,
            )
            latency.sparse_search_ms = (time.perf_counter() - t_sparse) * 1000.0

        # 3. Fusion or single-channel normalization
        t_fuse = time.perf_counter()
        overlap_count = 0
        if mode == "dense":
            fused_candidates = [
                _FusedCandidate(
                    vector_id=int(h.vector_id),
                    chunk=h.chunk,
                    fused_score=float(h.score),
                    retrieval_sources=["dense"],
                    dense_rank=int(h.rank),
                    dense_score=float(h.score),
                )
                for h in dense_hits
            ]
        elif mode == "sparse":
            fused_candidates = [
                _FusedCandidate(
                    vector_id=int(h.vector_id),
                    chunk=h.chunk,
                    fused_score=float(h.score),
                    retrieval_sources=["sparse"],
                    sparse_rank=int(h.rank),
                    sparse_score=float(h.score),
                    matched_terms=list(h.matched_terms),
                )
                for h in sparse_hits
            ]
        else:
            if fusion_method == "rrf":
                fused_candidates, overlap_count = reciprocal_rank_fusion(
                    dense_hits=dense_hits,
                    sparse_hits=sparse_hits,
                    rrf_k=eff_rrf_k,
                    dense_weight=eff_dense_w,
                    sparse_weight=eff_sparse_w,
                )
            elif fusion_method == "weighted_sum":
                fused_candidates, overlap_count = weighted_score_fusion(
                    dense_hits=dense_hits,
                    sparse_hits=sparse_hits,
                    dense_weight=eff_dense_w,
                    sparse_weight=eff_sparse_w,
                )
            else:
                raise ValueError(f"Unsupported fusion_method '{fusion_method}'. Use 'rrf' or 'weighted_sum'.")

        if min_score is not None:
            fused_candidates = [c for c in fused_candidates if c.fused_score >= min_score]
        latency.fusion_ms = (time.perf_counter() - t_fuse) * 1000.0

        # 4. Parent-Child Expansion (+ optional Parent Deduplication) & Citation Construction
        t_expand = time.perf_counter()
        passages: list[RetrievedPassage] = []
        seen_parent_to_idx: dict[str, int] = {}

        for cand in fused_candidates:
            chunk = cand.chunk
            parent_id = getattr(chunk, "parent_id", None)

            if deduplicate_parents and parent_id:
                existing_idx = seen_parent_to_idx.get(parent_id)
                if existing_idx is not None:
                    existing_passage = passages[existing_idx]
                    if chunk.chunk_id not in existing_passage.matched_child_ids:
                        existing_passage.matched_child_ids.append(chunk.chunk_id)
                    for src in cand.retrieval_sources:
                        if src not in existing_passage.retrieval_sources:
                            existing_passage.retrieval_sources.append(src)
                    if cand.matched_terms:
                        existing_passage.matched_terms = sorted(
                            set(existing_passage.matched_terms) | set(cand.matched_terms)
                        )
                    continue

            if len(passages) >= top_k:
                break

            parent_rec = self.vector_store.get_parent(parent_id) if include_parent else None
            parent_content = parent_rec.get("content") if isinstance(parent_rec, dict) else None
            parent_metadata = parent_rec.get("metadata") if isinstance(parent_rec, dict) else None

            rank = len(passages) + 1
            citation = build_citation(rank=rank, chunk=chunk)

            passage = RetrievedPassage(
                rank=rank,
                score=float(cand.fused_score),
                vector_id=cand.vector_id,
                chunk_id=str(chunk.chunk_id),
                doc_id=str(chunk.doc_id),
                parent_id=parent_id,
                content=str(chunk.content),
                parent_content=str(parent_content) if parent_content is not None else None,
                metadata=dict(chunk.metadata or {}),
                parent_metadata=dict(parent_metadata) if isinstance(parent_metadata, dict) else None,
                retrieval_sources=list(cand.retrieval_sources),
                dense_rank=cand.dense_rank,
                dense_score=cand.dense_score,
                sparse_rank=cand.sparse_rank,
                sparse_score=cand.sparse_score,
                matched_terms=list(cand.matched_terms),
                matched_child_ids=[str(chunk.chunk_id)],
                citation=citation,
            )

            if deduplicate_parents and parent_id:
                seen_parent_to_idx[parent_id] = len(passages)
            passages.append(passage)

        latency.parent_expand_ms = (time.perf_counter() - t_expand) * 1000.0
        latency.total_ms = (time.perf_counter() - t_total) * 1000.0

        return RetrievalResponse(
            query=cleaned_query,
            mode=mode,
            fusion_method=fusion_method,
            top_k=top_k,
            filters=filters,
            deduplicate_parents=deduplicate_parents,
            dense_candidates=len(dense_hits),
            sparse_candidates=len(sparse_hits),
            overlap_count=overlap_count,
            passages=passages,
            latency=latency,
        )

    def retrieve_batch(
        self,
        queries: Sequence[str],
        **retrieve_kwargs: Any,
    ) -> list[RetrievalResponse]:
        """Run ``retrieve()`` across multiple queries reusing the loaded FAISS, BM25, and ONNX state."""
        return [self.retrieve(query=q, **retrieve_kwargs) for q in queries]

    def as_langchain_retriever(
        self,
        top_k: int = DEFAULT_TOP_K,
        mode: RetrievalMode = "hybrid",
        fusion_method: FusionMethod = "rrf",
        filters: dict[str, Any] | None = None,
        use_parent: bool = False,
        deduplicate_parents: bool = False,
    ) -> Any:
        """Wrap this ``HybridRetriever`` as a ``langchain_core.retrievers.BaseRetriever`` (lazy import)."""
        try:
            from langchain_core.callbacks import CallbackManagerForRetrieverRun
            from langchain_core.documents import Document as LCDocument
            from langchain_core.retrievers import BaseRetriever
        except ImportError as exc:
            raise ImportError(
                "langchain-core is not installed. Install it with: pip install langchain-core"
            ) from exc

        parent_retriever = self

        class _LangChainHybridRetriever(BaseRetriever):
            def _get_relevant_documents(
                self,
                query: str,
                *,
                run_manager: CallbackManagerForRetrieverRun | None = None,
            ) -> list[LCDocument]:
                resp = parent_retriever.retrieve(
                    query=query,
                    top_k=top_k,
                    mode=mode,
                    fusion_method=fusion_method,
                    filters=filters,
                    include_parent=True,
                    deduplicate_parents=deduplicate_parents,
                )
                return resp.to_langchain_documents(use_parent=use_parent)

        return _LangChainHybridRetriever()


# ---------------------------------------------------------------------------
# Logging & CLI
# ---------------------------------------------------------------------------


def _create_run_log_path(log_dir: Path) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    base_name = f"hybrid_retriever_{now.strftime('%Y-%m-%d_%H-%M-%S')}"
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


def _log_retrieval_response(response: RetrievalResponse, show_parent_preview: bool = False) -> None:
    logger.info(
        "Query: %r | mode=%s | fusion=%s | filters=%s | dedup_parents=%s",
        response.query,
        response.mode,
        response.fusion_method,
        response.filters,
        response.deduplicate_parents,
    )
    logger.info(
        "Candidates: dense=%d | sparse=%d | overlap=%d | returned=%d | "
        "Latency: total=%.2fms (embed=%.2fms, dense=%.2fms, sparse=%.2fms, fusion=%.2fms, expand=%.2fms)",
        response.dense_candidates,
        response.sparse_candidates,
        response.overlap_count,
        len(response.passages),
        response.latency.total_ms,
        response.latency.query_embed_ms,
        response.latency.dense_search_ms,
        response.latency.sparse_search_ms,
        response.latency.fusion_ms,
        response.latency.parent_expand_ms,
    )
    for p in response.passages:
        sources_tag = "+".join(p.retrieval_sources)
        d_info = f"D#{p.dense_rank}({p.dense_score:.4f})" if p.dense_rank is not None and p.dense_score is not None else "D:-"
        s_info = f"S#{p.sparse_rank}({p.sparse_score:.2f})" if p.sparse_rank is not None and p.sparse_score is not None else "S:-"
        label = p.citation.display_label if p.citation else p.chunk_id
        terms_str = f" | terms={','.join(p.matched_terms[:6])}" if p.matched_terms else ""
        parent_str = f" | parent={len(p.parent_content)}c" if p.parent_content else " | parent=None"
        logger.info(
            "  #%02d | score=%.6f | [%s] %s %s | %s%s%s | preview=%s",
            p.rank,
            p.score,
            sources_tag,
            d_info,
            s_info,
            label,
            parent_str,
            terms_str,
            _sanitize_preview(p.content, max_chars=160),
        )
        if show_parent_preview and p.parent_content:
            logger.info(
                "       parent_preview=%s",
                _sanitize_preview(p.parent_content, max_chars=200),
            )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Step 5 Hybrid Retriever (Dense FAISS + Sparse BM25 + RRF + Parent Expansion) "
            "for the FIS Asset Finance RAG pipeline."
        )
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Single natural-language or keyword query to retrieve passages for.",
    )
    parser.add_argument(
        "--queries-file",
        type=Path,
        default=None,
        help="Path to a UTF-8 text file with one query per line for batch evaluation.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Launch an interactive query REPL (keeps FAISS, BM25, and ONNX loaded in memory).",
    )
    parser.add_argument(
        "--vector-db-dir",
        type=Path,
        default=DEFAULT_VECTORDB_DIR,
        help=f"Persisted FAISS Vector DB directory from Step 4 (default: {DEFAULT_VECTORDB_DIR}).",
    )
    parser.add_argument(
        "--bm25-cache",
        type=Path,
        default=None,
        help="Optional path to load/save a cached BM25 JSON index.",
    )
    parser.add_argument(
        "--mode",
        choices=["hybrid", "dense", "sparse"],
        default="hybrid",
        help="Retrieval channel mode: hybrid (FAISS + BM25, default), dense (FAISS only), or sparse (BM25 only).",
    )
    parser.add_argument(
        "--fusion",
        choices=["rrf", "weighted_sum"],
        default="rrf",
        help="Fusion algorithm for hybrid mode: rrf (Reciprocal Rank Fusion, default) or weighted_sum.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of final passages to return (default: {DEFAULT_TOP_K}, feeds Step 6 reranker).",
    )
    parser.add_argument(
        "--dense-top-k",
        type=int,
        default=None,
        help="Candidate depth for FAISS dense search (default: max(top_k * 2, 30)).",
    )
    parser.add_argument(
        "--sparse-top-k",
        type=int,
        default=None,
        help="Candidate depth for BM25 sparse search (default: max(top_k * 2, 30)).",
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=DEFAULT_RRF_K,
        help=f"RRF smoothing constant k (default: {DEFAULT_RRF_K}).",
    )
    parser.add_argument(
        "--dense-weight",
        type=float,
        default=DEFAULT_DENSE_WEIGHT,
        help=f"Weight for dense FAISS ranking/score in fusion (default: {DEFAULT_DENSE_WEIGHT}).",
    )
    parser.add_argument(
        "--sparse-weight",
        type=float,
        default=DEFAULT_SPARSE_WEIGHT,
        help=f"Weight for sparse BM25 ranking/score in fusion (default: {DEFAULT_SPARSE_WEIGHT}).",
    )
    parser.add_argument(
        "--bm25-k1",
        type=float,
        default=DEFAULT_BM25_K1,
        help=f"Okapi BM25 term-frequency saturation parameter k1 (default: {DEFAULT_BM25_K1}).",
    )
    parser.add_argument(
        "--bm25-b",
        type=float,
        default=DEFAULT_BM25_B,
        help=f"Okapi BM25 length normalization parameter b (default: {DEFAULT_BM25_B}).",
    )
    parser.add_argument(
        "--filter-source",
        action="append",
        default=None,
        help=(
            "Filter by source_system (e.g., Confluence, JIRA, SNOW, Sharepoint, TeamSupport). "
            "Repeatable or comma-separated."
        ),
    )
    parser.add_argument(
        "--filter",
        dest="filters",
        action="append",
        default=None,
        help=(
            "Generic metadata filter in key=value or key=v1,v2 format (repeatable), "
            "e.g. --filter client_name=ANZ --filter normalized_environment=Production."
        ),
    )
    parser.add_argument(
        "--deduplicate-parents",
        action="store_true",
        help="Collapse multiple child hits belonging to the same parent_id into one passage.",
    )
    parser.add_argument(
        "--no-parent",
        action="store_true",
        help="Skip attaching parent_content from parent_docstore.jsonl.",
    )
    parser.add_argument(
        "--show-parent-preview",
        action="store_true",
        help="Print a preview of the expanded parent text in console/log output.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=DEFAULT_ENV_PATH,
        help=f"Path to .env file containing Hugging Face API key (default: {DEFAULT_ENV_PATH}).",
    )
    parser.add_argument(
        "--query-backend",
        choices=["local_onnx", "hf_router", "hf_inference", "openai_compatible", "local"],
        default="local_onnx",
        help="Embedding backend for dense query encoding (default: local_onnx).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write full retrieval JSON results (including parent_content and citations).",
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
        if not interactive_mode and not args.query and not args.queries_file:
            if sys.stdin is not None and sys.stdin.isatty():
                interactive_mode = True
                logger.info(
                    "No --query or --queries-file provided; defaulting to interactive mode "
                    "(type a question at 'Query>', or 'exit' to quit)."
                )
            else:
                raise ValueError(
                    "Provide --query \"...\", --queries-file <path>, or --interactive."
                )

        filters = parse_filter_args(args.filter_source, args.filters)
        retriever = HybridRetriever.from_vector_db(
            vector_db_dir=args.vector_db_dir,
            env_path=args.env_file,
            query_backend=args.query_backend,
            bm25_cache_path=args.bm25_cache,
            bm25_k1=args.bm25_k1,
            bm25_b=args.bm25_b,
            default_rrf_k=args.rrf_k,
            default_dense_weight=args.dense_weight,
            default_sparse_weight=args.sparse_weight,
            warmup_embedder=(args.mode in ("hybrid", "dense")),
        )

        retrieve_kwargs: dict[str, Any] = {
            "top_k": args.top_k,
            "mode": args.mode,
            "fusion_method": args.fusion,
            "filters": filters,
            "dense_top_k": args.dense_top_k,
            "sparse_top_k": args.sparse_top_k,
            "rrf_k": args.rrf_k,
            "dense_weight": args.dense_weight,
            "sparse_weight": args.sparse_weight,
            "include_parent": not args.no_parent,
            "deduplicate_parents": args.deduplicate_parents,
        }

        responses: list[RetrievalResponse] = []

        if interactive_mode:
            logger.info("Entering interactive mode (type 'exit' or 'quit' to stop).")
            while True:
                try:
                    user_query = input("\nQuery> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not user_query or user_query.lower() in ("exit", "quit", ":q"):
                    break
                resp = retriever.retrieve(query=user_query, **retrieve_kwargs)
                _log_retrieval_response(resp, show_parent_preview=args.show_parent_preview)
                responses.append(resp)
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
                    "Provide --query \"...\", --queries-file <path>, or --interactive."
                )

            for q in queries:
                resp = retriever.retrieve(query=q, **retrieve_kwargs)
                _log_retrieval_response(resp, show_parent_preview=args.show_parent_preview)
                responses.append(resp)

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
            logger.info("Saved full retrieval JSON results to: %s", args.output_json)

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
                "\n=== Hybrid Retrieval Summary ===\n"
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
        logger.error("Hybrid retriever failed: %s", exc)
        return 1
    finally:
        if file_handler is not None:
            logging.getLogger().removeHandler(file_handler)
            file_handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
