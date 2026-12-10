"""Multi-strategy text chunking pipeline for the FIS Asset Finance RAG system.

Implements Step 2 (Chunking) downstream of ``scr/1_Ingestion/loader.py`` with
two selectable strategies tailored to the 5 enterprise knowledge sources
(Confluence, JIRA, SNOW, SharePoint, Team Support) and the architecture's
``BAAI/bge-large-en-v1.5`` + ``BAAI/bge-reranker`` 512-token input ceiling:

  1. ``recursive``    - Deterministic recursive text splitter with configurable
                        chunk size, overlap, and optional contextual headers
                        (strong baseline strategy).
  2. ``hierarchical`` - Source-aware Parent-Child chunking:
                        * SNOW records & short docs stay atomic (parent = child).
                        * JIRA issues & Team Support tickets preserve logical
                          section boundaries (Description, Solution, Comments,
                          Suggested Code Changes, Status & Investigation History)
                          at the parent level and recursively split into small,
                          context-prefixed child chunks for precise hybrid
                          (Vector + BM25) retrieval and reranking.
                        * Confluence & SharePoint PDF pages keep full pages
                          (or large parent windows) for LLM grounding while
                          indexing compact overlapping child chunks.

Zero mandatory third-party dependencies (pure Python stdlib, matching
``loader.py``). Lazy converters are provided for LangChain and LlamaIndex, and
``tiktoken`` is used automatically when installed in ``--unit tokens`` mode.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import math
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Sequence

logger = logging.getLogger(__name__)

StrategyType = Literal["recursive", "hierarchical"]
UnitType = Literal["chars", "tokens"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOCS_ROOT = PROJECT_ROOT / "Documentation"
DEFAULT_CHUNKING_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = DEFAULT_CHUNKING_DIR / "output"
LOADER_SCRIPT_PATH = PROJECT_ROOT / "scr" / "1_Ingestion" / "loader.py"
DEFAULT_INGEST_INPUT_PATH = (
    PROJECT_ROOT / "scr" / "1_Ingestion" / "output" / "ingested_documents.jsonl"
)

# Defaults tuned for BAAI/bge-large-en-v1.5 & BAAI/bge-reranker (512-token max)
DEFAULT_CHAR_CHUNK_SIZE = 1200         # ~300 tokens (safe with query + reranker)
DEFAULT_CHAR_CHUNK_OVERLAP = 200       # ~50 tokens (~17% overlap)
DEFAULT_CHAR_PARENT_SIZE = 4000        # ~1000 tokens (fits full pages / most tickets)
DEFAULT_CHAR_PARENT_OVERLAP = 400      # ~100 tokens

DEFAULT_TOKEN_CHUNK_SIZE = 300
DEFAULT_TOKEN_CHUNK_OVERLAP = 50
DEFAULT_TOKEN_PARENT_SIZE = 1000
DEFAULT_TOKEN_PARENT_OVERLAP = 100

DEFAULT_SEPARATORS: tuple[str, ...] = (
    "\n\n",
    "\n",
    ". ",
    "? ",
    "! ",
    "; ",
    ", ",
    " ",
    "",
)

# Logical section headers emitted by scr/1_Ingestion/loader.py for JIRA & TeamSupport
TICKET_SECTION_HEADER_RE = re.compile(
    r"(?m)^(?="
    r"Summary:|"
    r"Description:|"
    r"Comments:|"
    r"Suggested Code Changes:|"
    r"Solution:|"
    r"Status & Investigation History:"
    r")"
)

ATOMIC_SOURCE_TYPES: frozenset[str] = frozenset({"snow_record", "text_file"})
TICKET_SOURCE_TYPES: frozenset[str] = frozenset({"jira_issue", "team_support_ticket"})

# Regex fallback for token estimation when tiktoken is not installed
_TOKEN_FALLBACK_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")

# PDF formatting noise (e.g., Table-of-Contents dot leaders & wide ASCII borders)
_TOC_DOT_LEADER_RE = re.compile(r"\.{5,}")
_LONG_RULE_RE = re.compile(r"([-=_])\1{5,}")


def _clean_text_for_chunking(text: str) -> str:
    """Remove repetitive PDF leader/border noise that inflates token counts."""
    cleaned = _TOC_DOT_LEADER_RE.sub("...", text)
    cleaned = _LONG_RULE_RE.sub(lambda m: m.group(1) * 3, cleaned)
    return cleaned.strip()


# ---------------------------------------------------------------------------
# Token / Length Utilities
# ---------------------------------------------------------------------------


def _load_tiktoken_encoder() -> Any | None:
    try:
        import tiktoken  # type: ignore

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


_TIKTOKEN_ENC = _load_tiktoken_encoder()


def estimate_tokens(text: str) -> int:
    """Estimate token count using ``tiktoken`` if available, else a fast heuristic.

    The fallback splits words and punctuation and applies a small subword factor
    (1.15x) so code identifiers, XML tags, and hyphenated ticket IDs do not
    under-estimate BPE / WordPiece token counts.
    """
    if not text:
        return 0
    if _TIKTOKEN_ENC is not None:
        return len(_TIKTOKEN_ENC.encode(text, disallowed_special=()))
    raw_pieces = len(_TOKEN_FALLBACK_RE.findall(text))
    return max(1, int(math.ceil(raw_pieces * 1.15)))


def _make_length_fn(unit: UnitType) -> Callable[[str], int]:
    if unit == "tokens":
        return estimate_tokens
    if unit == "chars":
        return len
    raise ValueError(f"Unsupported length unit '{unit}'. Expected 'chars' or 'tokens'.")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_short(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _percentile(sorted_values: list[int], pct: float) -> int:
    if not sorted_values:
        return 0
    idx = min(len(sorted_values) - 1, int(len(sorted_values) * pct))
    return sorted_values[idx]


# ---------------------------------------------------------------------------
# Core Data Models
# ---------------------------------------------------------------------------


@dataclass
class Chunk:
    """A single chunk emitted by the chunking pipeline."""

    chunk_id: str
    doc_id: str
    content: str
    strategy: str
    level: str  # "chunk" (recursive) | "parent" | "child" (hierarchical)
    chunk_index: int
    parent_id: str | None = None
    child_ids: list[str] = field(default_factory=list)
    char_count: int = 0
    token_estimate: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.char_count == 0 and self.content:
            self.char_count = len(self.content)
        if self.token_estimate == 0 and self.content:
            self.token_estimate = estimate_tokens(self.content)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "content": self.content,
            "strategy": self.strategy,
            "level": self.level,
            "chunk_index": self.chunk_index,
            "parent_id": self.parent_id,
            "child_ids": self.child_ids,
            "char_count": self.char_count,
            "token_estimate": self.token_estimate,
            "metadata": self.metadata,
        }

    def to_langchain_document(self) -> Any:
        """Convert to ``langchain_core.documents.Document`` (lazy import)."""
        try:
            from langchain_core.documents import Document as LCDocument
        except ImportError as exc:
            raise ImportError(
                "langchain-core is not installed. Install it with: pip install langchain-core"
            ) from exc

        return LCDocument(
            page_content=self.content,
            metadata={
                "chunk_id": self.chunk_id,
                "doc_id": self.doc_id,
                "strategy": self.strategy,
                "level": self.level,
                "chunk_index": self.chunk_index,
                "parent_id": self.parent_id,
                **self.metadata,
            },
        )

    def to_llamaindex_document(self) -> Any:
        """Convert to ``llama_index.core.schema.TextNode`` (lazy import)."""
        try:
            from llama_index.core.schema import TextNode  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "llama-index-core is not installed. Install it with: pip install llama-index-core"
            ) from exc

        return TextNode(
            id_=self.chunk_id,
            text=self.content,
            metadata={
                "doc_id": self.doc_id,
                "strategy": self.strategy,
                "level": self.level,
                "chunk_index": self.chunk_index,
                "parent_id": self.parent_id,
                **self.metadata,
            },
        )


@dataclass
class SourceChunkStats:
    """Per-source chunking telemetry."""

    source: str
    documents_in: int = 0
    documents_atomic: int = 0
    chunks_out: int = 0
    parent_chunks: int = 0
    child_chunks: int = 0
    min_chars: int = 0
    avg_chars: float = 0.0
    p90_chars: int = 0
    max_chars: int = 0
    avg_tokens: float = 0.0
    p90_tokens: int = 0
    max_tokens: int = 0
    over_512_tokens: int = 0
    elapsed_seconds: float = 0.0


@dataclass
class ChunkResult:
    """Aggregate result returned by ``DocumentChunker``."""

    strategy: str
    unit: str
    config: dict[str, Any] = field(default_factory=dict)
    chunks: list[Chunk] = field(default_factory=list)
    stats: dict[str, SourceChunkStats] = field(default_factory=dict)
    total_documents_in: int = 0
    total_elapsed_seconds: float = 0.0

    @property
    def total_chunks(self) -> int:
        return len(self.chunks)

    @property
    def parent_chunks(self) -> list[Chunk]:
        return [c for c in self.chunks if c.level == "parent"]

    @property
    def child_chunks(self) -> list[Chunk]:
        return [c for c in self.chunks if c.level == "child"]

    @property
    def indexable_chunks(self) -> list[Chunk]:
        """Chunks intended for vector/BM25 indexing (children in hierarchical, all in recursive)."""
        if self.strategy == "hierarchical":
            return self.child_chunks
        return self.chunks

    def to_langchain_documents(self, indexable_only: bool = True) -> list[Any]:
        target = self.indexable_chunks if indexable_only else self.chunks
        return [c.to_langchain_document() for c in target]

    def to_llamaindex_nodes(self, indexable_only: bool = True) -> list[Any]:
        target = self.indexable_chunks if indexable_only else self.chunks
        return [c.to_llamaindex_document() for c in target]

    @staticmethod
    def _write_jsonl(chunks: Sequence[Chunk], output_path: str | Path) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for chunk in chunks:
                fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
        return path

    @staticmethod
    def _merge_or_append_jsonl(
        chunks: Sequence[Chunk],
        output_path: str | Path,
        append: bool = True,
        replaced_doc_ids: set[str] | None = None,
    ) -> tuple[Path, dict[str, Any]]:
        """Write or incrementally amend *chunks* into a UTF-8 JSONL file."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        replaced = replaced_doc_ids or set()

        if not append or not path.exists():
            with path.open("w", encoding="utf-8") as fh:
                for chunk in chunks:
                    fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
            return path, {
                "path": str(path),
                "mode": "overwrite" if not append else "create",
                "added": len(chunks),
                "replaced_chunks": 0,
                "skipped_existing": 0,
                "total_in_file": len(chunks),
            }

        existing_records: list[dict[str, Any]] = []
        existing_chunk_ids: set[str] = set()
        removed_count = 0

        with path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rec_doc_id = str(rec.get("doc_id") or "")
                if replaced and rec_doc_id in replaced:
                    removed_count += 1
                    continue
                existing_records.append(rec)
                cid = str(rec.get("chunk_id") or "")
                if cid:
                    existing_chunk_ids.add(cid)

        if not chunks and removed_count == 0:
            return path, {
                "path": str(path),
                "mode": "append",
                "added": 0,
                "replaced_chunks": 0,
                "skipped_existing": 0,
                "total_in_file": len(existing_records),
            }

        to_append: list[dict[str, Any]] = []
        skipped_existing = 0
        for chunk in chunks:
            if chunk.chunk_id in existing_chunk_ids:
                skipped_existing += 1
                continue
            existing_chunk_ids.add(chunk.chunk_id)
            to_append.append(chunk.to_dict())

        if removed_count > 0:
            all_records = existing_records + to_append
            with path.open("w", encoding="utf-8") as fh:
                for rec in all_records:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            total_in_file = len(all_records)
        elif to_append:
            needs_leading_newline = False
            if path.stat().st_size > 0:
                with path.open("rb") as rfh:
                    rfh.seek(-1, os.SEEK_END)
                    needs_leading_newline = rfh.read(1) != b"\n"
            with path.open("a", encoding="utf-8") as fh:
                if needs_leading_newline:
                    fh.write("\n")
                for rec in to_append:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            total_in_file = len(existing_records) + len(to_append)
        else:
            total_in_file = len(existing_records)

        return path, {
            "path": str(path),
            "mode": "append",
            "added": len(to_append),
            "replaced_chunks": removed_count,
            "skipped_existing": skipped_existing,
            "total_in_file": total_in_file,
        }

    def save_jsonl(
        self,
        output_path: str | Path,
        append: bool = True,
        replaced_doc_ids: set[str] | None = None,
    ) -> Path:
        """Persist or incrementally amend all emitted chunks as UTF-8 JSONL."""
        path, _ = self._merge_or_append_jsonl(
            self.chunks,
            output_path,
            append=append,
            replaced_doc_ids=replaced_doc_ids,
        )
        return path

    def save_jsonl_with_stats(
        self,
        output_path: str | Path,
        append: bool = True,
        replaced_doc_ids: set[str] | None = None,
    ) -> tuple[Path, dict[str, Any]]:
        """Persist or amend chunks and return per-file write statistics."""
        return self._merge_or_append_jsonl(
            self.chunks,
            output_path,
            append=append,
            replaced_doc_ids=replaced_doc_ids,
        )

    def save_hierarchical_split(
        self,
        parents_path: str | Path,
        children_path: str | Path,
        append: bool = True,
        replaced_doc_ids: set[str] | None = None,
    ) -> tuple[Path, Path]:
        """Persist or amend parent and child chunks to separate JSONL files."""
        p_path, _ = self._merge_or_append_jsonl(
            self.parent_chunks,
            parents_path,
            append=append,
            replaced_doc_ids=replaced_doc_ids,
        )
        c_path, _ = self._merge_or_append_jsonl(
            self.child_chunks,
            children_path,
            append=append,
            replaced_doc_ids=replaced_doc_ids,
        )
        return p_path, c_path

    def save_hierarchical_split_with_stats(
        self,
        parents_path: str | Path,
        children_path: str | Path,
        append: bool = True,
        replaced_doc_ids: set[str] | None = None,
    ) -> tuple[Path, dict[str, Any], Path, dict[str, Any]]:
        """Persist or amend parent and child chunks and return write stats for both."""
        p_path, p_stats = self._merge_or_append_jsonl(
            self.parent_chunks,
            parents_path,
            append=append,
            replaced_doc_ids=replaced_doc_ids,
        )
        c_path, c_stats = self._merge_or_append_jsonl(
            self.child_chunks,
            children_path,
            append=append,
            replaced_doc_ids=replaced_doc_ids,
        )
        return p_path, p_stats, c_path, c_stats

    def summary_dict(self) -> dict[str, Any]:
        indexable = self.indexable_chunks
        idx_tokens = sorted(c.token_estimate for c in indexable)
        idx_chars = sorted(c.char_count for c in indexable)
        return {
            "strategy": self.strategy,
            "unit": self.unit,
            "tokenizer": "tiktoken:cl100k_base" if _TIKTOKEN_ENC is not None else "heuristic",
            "config": self.config,
            "total_documents_in": self.total_documents_in,
            "total_chunks_out": self.total_chunks,
            "total_parent_chunks": len(self.parent_chunks),
            "total_child_chunks": len(self.child_chunks),
            "indexable_chunks": len(indexable),
            "indexable_char_stats": {
                "min": idx_chars[0] if idx_chars else 0,
                "avg": round(sum(idx_chars) / len(idx_chars), 1) if idx_chars else 0.0,
                "p90": _percentile(idx_chars, 0.90),
                "max": idx_chars[-1] if idx_chars else 0,
            },
            "indexable_token_stats": {
                "min": idx_tokens[0] if idx_tokens else 0,
                "avg": round(sum(idx_tokens) / len(idx_tokens), 1) if idx_tokens else 0.0,
                "p90": _percentile(idx_tokens, 0.90),
                "max": idx_tokens[-1] if idx_tokens else 0,
                "over_512_tokens": sum(1 for t in idx_tokens if t > 512),
            },
            "total_elapsed_seconds": round(self.total_elapsed_seconds, 3),
            "sources": {name: asdict(st) for name, st in self.stats.items()},
        }


# ---------------------------------------------------------------------------
# Recursive Text Splitter
# ---------------------------------------------------------------------------


class RecursiveTextSplitter:
    """Recursive text splitter with configurable separator hierarchy and overlap.

    Splits text along progressively finer boundaries (paragraphs -> lines ->
    sentences -> clauses -> words -> characters) and re-merges pieces up to
    ``chunk_size`` while preserving ``chunk_overlap`` between adjacent chunks.
    """

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHAR_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHAR_CHUNK_OVERLAP,
        separators: Sequence[str] = DEFAULT_SEPARATORS,
        length_function: Callable[[str], int] = len,
        keep_separator: bool = True,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if chunk_overlap < 0:
            raise ValueError(f"chunk_overlap must be >= 0, got {chunk_overlap}")
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be strictly smaller than chunk_size ({chunk_size})"
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = list(separators) if separators else [""]
        self.length_function = length_function
        self.keep_separator = keep_separator

    def split_text(self, text: str) -> list[str]:
        """Split *text* into overlapping chunks bounded by ``chunk_size``."""
        cleaned = text.strip()
        if not cleaned:
            return []
        if self.length_function(cleaned) <= self.chunk_size:
            return [cleaned]
        return self._split_recursive(cleaned, self.separators)

    def _split_with_separator(self, text: str, separator: str) -> list[str]:
        if separator == "":
            return list(text)
        parts = text.split(separator)
        if not self.keep_separator:
            return [p for p in parts if p]

        # Attach sentence-ending punctuation back to the left segment;
        # keep whitespace separators as joiner during merging.
        if separator in (". ", "? ", "! ", "; ", ", "):
            punct = separator[0]
            result: list[str] = []
            for idx, part in enumerate(parts):
                if idx < len(parts) - 1:
                    result.append(part + punct)
                elif part:
                    result.append(part)
            return [r for r in result if r]

        return [p for p in parts if p]

    def _joiner_for(self, separator: str) -> str:
        if separator in ("\n\n", "\n", " "):
            return separator
        if separator in (". ", "? ", "! ", "; ", ", "):
            return " "
        return ""

    def _hard_slice(self, text: str) -> list[str]:
        """Fallback splitter when a single unbroken token exceeds ``chunk_size``."""
        chunks: list[str] = []
        n = len(text)
        start = 0

        while start < n:
            # Binary search for the longest prefix starting at `start` within chunk_size
            lo = start + 1
            hi = n
            best = lo
            while lo <= hi:
                mid = (lo + hi) // 2
                if self.length_function(text[start:mid]) <= self.chunk_size:
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1

            piece = text[start:best].strip()
            if piece:
                chunks.append(piece)
            if best >= n:
                break

            # Advance with overlap while guaranteeing strict forward progress
            if self.chunk_overlap > 0:
                back = best
                while back > start + 1 and self.length_function(text[back:best]) < self.chunk_overlap:
                    back -= 1
                next_start = max(start + 1, back)
            else:
                next_start = best
            start = next_start

        return chunks

    def _merge_splits(self, splits: list[str], joiner: str) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []

        def _joined_len(items: list[str]) -> int:
            if not items:
                return 0
            return self.length_function(joiner.join(items))

        for piece in splits:
            piece = piece.strip()
            if not piece:
                continue

            candidate = current + [piece]
            if current and _joined_len(candidate) > self.chunk_size:
                chunk_text = joiner.join(current).strip()
                if chunk_text:
                    chunks.append(chunk_text)

                # Retain trailing segments up to chunk_overlap
                while current and (
                    _joined_len(current) > self.chunk_overlap
                    or _joined_len(current + [piece]) > self.chunk_size
                ):
                    current.pop(0)

            current.append(piece)

        if current:
            chunk_text = joiner.join(current).strip()
            if chunk_text:
                chunks.append(chunk_text)

        return chunks

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        if self.length_function(text) <= self.chunk_size:
            return [text.strip()] if text.strip() else []

        # Pick the coarsest separator present in `text`
        separator = separators[-1]
        remaining_separators: list[str] = []
        for idx, sep in enumerate(separators):
            if sep == "" or sep in text:
                separator = sep
                remaining_separators = separators[idx + 1 :]
                break

        if separator == "":
            return self._hard_slice(text)

        raw_splits = self._split_with_separator(text, separator)
        joiner = self._joiner_for(separator)

        final_chunks: list[str] = []
        good_splits: list[str] = []

        for piece in raw_splits:
            if self.length_function(piece) <= self.chunk_size:
                good_splits.append(piece)
            else:
                if good_splits:
                    final_chunks.extend(self._merge_splits(good_splits, joiner))
                    good_splits = []
                if not remaining_separators:
                    final_chunks.extend(self._hard_slice(piece))
                else:
                    final_chunks.extend(self._split_recursive(piece, remaining_separators))

        if good_splits:
            final_chunks.extend(self._merge_splits(good_splits, joiner))

        return final_chunks


# ---------------------------------------------------------------------------
# Source-Aware Context & Section Helpers
# ---------------------------------------------------------------------------


def _build_context_header(doc_id: str, metadata: dict[str, Any]) -> str:
    """Build a compact 1-line context prefix so split chunks keep entity & correlation context."""
    source = str(metadata.get("source_system") or "Unknown")
    source_type = str(metadata.get("source_type") or "")

    parts: list[str] = [f"Source: {source}"]

    if source_type == "jira_issue":
        if metadata.get("issue_key"):
            parts.append(str(metadata["issue_key"]))
        if metadata.get("issue_type"):
            parts.append(str(metadata["issue_type"]))
        if metadata.get("component"):
            parts.append(str(metadata["component"]))
        if metadata.get("client_name"):
            parts.append(f"Client: {metadata['client_name']}")
        if metadata.get("normalized_environment"):
            parts.append(f"Env: {metadata['normalized_environment']}")
        if metadata.get("linked_snow"):
            snow_ids = ", ".join(str(x) for x in metadata["linked_snow"][:3])
            parts.append(f"SNOW: {snow_ids}")
    elif source_type == "team_support_ticket":
        if metadata.get("ticket_number"):
            parts.append(str(metadata["ticket_number"]))
        if metadata.get("component"):
            parts.append(str(metadata["component"]))
        if metadata.get("client_name"):
            parts.append(f"Client: {metadata['client_name']}")
        if metadata.get("normalized_environment"):
            parts.append(f"Env: {metadata['normalized_environment']}")
        if metadata.get("linked_jira"):
            parts.append(f"JIRA: {metadata['linked_jira']}")
    elif source_type == "snow_record":
        if metadata.get("record_number"):
            parts.append(str(metadata["record_number"]))
        if metadata.get("client_name"):
            parts.append(f"Client: {metadata['client_name']}")
        if metadata.get("normalized_environment"):
            parts.append(f"Env: {metadata['normalized_environment']}")
    elif source_type == "pdf_page":
        title = metadata.get("document_title") or metadata.get("file_name") or doc_id
        parts.append(str(title))
        page_num = metadata.get("page_number")
        total_pages = metadata.get("total_pages")
        if page_num is not None and total_pages is not None:
            parts.append(f"Page {page_num}/{total_pages}")
        elif page_num is not None:
            parts.append(f"Page {page_num}")
    else:
        title = metadata.get("document_title") or metadata.get("file_name") or doc_id
        parts.append(str(title))

    return "[" + " | ".join(parts) + "]"


def _extract_section_name(text: str) -> str | None:
    first_line = text.strip().splitlines()[0].strip() if text.strip() else ""
    for candidate in (
        "Summary",
        "Description",
        "Comments",
        "Suggested Code Changes",
        "Solution",
        "Status & Investigation History",
    ):
        if first_line.startswith(f"{candidate}:"):
            return candidate
    return None


def _split_ticket_into_parent_sections(
    content: str,
    header_prefix: str,
    parent_splitter: RecursiveTextSplitter,
    length_fn: Callable[[str], int],
    max_parent_size: int,
) -> list[tuple[str, str | None]]:
    """Split a long JIRA / TeamSupport ticket into logical parent sections.

    Keeps the ticket's header block attached to the first section, packs small
    consecutive sections together up to ``max_parent_size``, and falls back to
    ``parent_splitter`` if any single section still exceeds ``max_parent_size``.
    Returns ``[(section_text, section_name), ...]``.
    """
    raw_sections = [s.strip() for s in TICKET_SECTION_HEADER_RE.split(content) if s.strip()]
    if len(raw_sections) <= 1:
        return [(piece, _extract_section_name(piece)) for piece in parent_splitter.split_text(content)]

    grouped: list[tuple[str, str | None]] = []
    buffer_parts: list[str] = []
    buffer_names: list[str] = []

    def _flush() -> None:
        if not buffer_parts:
            return
        body = "\n\n".join(buffer_parts).strip()
        label = " + ".join(dict.fromkeys(buffer_names)) if buffer_names else "Header"
        # Prepend compact context header for continuation parents
        if grouped and header_prefix and not body.startswith(header_prefix):
            body = f"{header_prefix}\n{body}"
        grouped.append((body, label))
        buffer_parts.clear()
        buffer_names.clear()

    prefix_budget = length_fn(header_prefix) + 2 if header_prefix else 0

    for sec in raw_sections:
        sec_name = _extract_section_name(sec) or "Header"
        # Account for prefix budget on continuation parents
        effective_limit = max(1, max_parent_size - (prefix_budget if grouped else 0))

        if length_fn(sec) > effective_limit:
            _flush()
            sub_splitter = RecursiveTextSplitter(
                chunk_size=max(1, max_parent_size - prefix_budget),
                chunk_overlap=min(
                    parent_splitter.chunk_overlap,
                    max(0, max_parent_size - prefix_budget - 1),
                ),
                separators=parent_splitter.separators,
                length_function=length_fn,
            )
            for sub in sub_splitter.split_text(sec):
                text_out = (
                    f"{header_prefix}\n{sub}"
                    if (grouped and header_prefix and not sub.startswith(header_prefix))
                    else sub
                )
                grouped.append((text_out, sec_name))
            continue

        candidate = "\n\n".join(buffer_parts + [sec])
        if buffer_parts and length_fn(candidate) > effective_limit:
            _flush()

        buffer_parts.append(sec)
        buffer_names.append(sec_name)

    _flush()
    return grouped


# ---------------------------------------------------------------------------
# Document Normalization (Loader Integration)
# ---------------------------------------------------------------------------


def _normalize_doc_input(doc: Any) -> tuple[str, str, dict[str, Any]]:
    """Accept ``LoadedDocument``, LangChain/LlamaIndex docs, or plain dicts."""
    if isinstance(doc, dict):
        doc_id = str(doc.get("doc_id") or "")
        content = str(doc.get("content") or doc.get("page_content") or doc.get("text") or "")
        metadata = dict(doc.get("metadata") or {})
        return doc_id, content, metadata

    doc_id = str(getattr(doc, "doc_id", "") or getattr(doc, "id_", ""))
    content = str(
        getattr(doc, "content", None)
        or getattr(doc, "page_content", None)
        or getattr(doc, "text", None)
        or ""
    )
    metadata = dict(getattr(doc, "metadata", None) or {})
    if not doc_id:
        doc_id = str(metadata.get("doc_id") or _sha256_short(content))
    return doc_id, content, metadata


def load_existing_chunk_doc_hashes(jsonl_path: str | Path) -> dict[str, str | None]:
    """Read ``doc_id -> content_hash`` already present in an existing chunk JSONL file."""
    path = Path(jsonl_path)
    doc_hashes: dict[str, str | None] = {}
    if not path.exists():
        return doc_hashes

    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            did = str(rec.get("doc_id") or "")
            if did:
                meta = rec.get("metadata") or {}
                doc_hashes[did] = meta.get("content_hash")
    return doc_hashes


def filter_documents_for_incremental_chunking(
    documents: Sequence[Any],
    target_paths: Sequence[Path],
) -> tuple[list[Any], set[str], int]:
    """Return ``(docs_to_chunk, updated_doc_ids, skipped_unchanged_count)``.

    A document is skipped only if its ``doc_id`` is already present in *every*
    file in *target_paths* with an unchanged ``content_hash``.
    """
    if not target_paths or not all(p.exists() for p in target_paths):
        return list(documents), set(), 0

    per_file_hashes = [load_existing_chunk_doc_hashes(p) for p in target_paths]
    common_doc_ids = set(per_file_hashes[0].keys())
    for mapping in per_file_hashes[1:]:
        common_doc_ids &= set(mapping.keys())

    docs_to_chunk: list[Any] = []
    updated_doc_ids: set[str] = set()
    skipped_unchanged = 0

    for doc in documents:
        doc_id, _content, metadata = _normalize_doc_input(doc)
        new_hash = metadata.get("content_hash")
        if doc_id in common_doc_ids:
            old_hashes = {m.get(doc_id) for m in per_file_hashes}
            if len(old_hashes) == 1:
                old_hash = next(iter(old_hashes))
                if new_hash is None or old_hash == new_hash:
                    skipped_unchanged += 1
                    continue
            updated_doc_ids.add(doc_id)
            docs_to_chunk.append(doc)
        else:
            # If present in some files with a different hash, mark for replacement
            for mapping in per_file_hashes:
                if doc_id in mapping and new_hash is not None and mapping[doc_id] != new_hash:
                    updated_doc_ids.add(doc_id)
                    break
            docs_to_chunk.append(doc)

    return docs_to_chunk, updated_doc_ids, skipped_unchanged


def load_documents_from_jsonl(jsonl_path: str | Path) -> list[dict[str, Any]]:
    """Read ``LoadedDocument`` JSONL records produced by ``scr/1_Ingestion/loader.py``."""
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Input JSONL file not found: {path}")

    docs: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            docs.append(record)
    return docs


def load_documents_via_ingestion_loader(
    docs_root: str | Path | None = None,
    sources: Iterable[str] | None = None,
    latest_snapshot_only: bool = True,
    max_pdf_pages: int | None = None,
) -> list[Any]:
    """Dynamically load ``scr/1_Ingestion/loader.py`` and run ``DataIngestionLoader``."""
    if not LOADER_SCRIPT_PATH.exists():
        raise FileNotFoundError(f"Ingestion loader not found at: {LOADER_SCRIPT_PATH}")

    spec = importlib.util.spec_from_file_location("rag_ingestion_loader", LOADER_SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import ingestion loader from: {LOADER_SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    loader_cls = getattr(module, "DataIngestionLoader")
    loader = loader_cls(
        docs_root=docs_root or DEFAULT_DOCS_ROOT,
        latest_snapshot_only=latest_snapshot_only,
        max_pdf_pages=max_pdf_pages,
    )
    result = loader.load_all(sources=sources)
    return result.documents


# ---------------------------------------------------------------------------
# Main Document Chunker (Recursive & Hierarchical)
# ---------------------------------------------------------------------------


class DocumentChunker:
    """Chunks ingested documents using either ``recursive`` or ``hierarchical`` strategy."""

    def __init__(
        self,
        strategy: StrategyType = "hierarchical",
        unit: UnitType = "chars",
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        parent_chunk_size: int | None = None,
        parent_chunk_overlap: int | None = None,
        separators: Sequence[str] = DEFAULT_SEPARATORS,
        prepend_context_header: bool = True,
        section_aware_tickets: bool = True,
        clean_text: bool = True,
    ) -> None:
        if strategy not in ("recursive", "hierarchical"):
            raise ValueError(
                f"Unsupported strategy '{strategy}'. Choose 'recursive' or 'hierarchical'."
            )
        if unit not in ("chars", "tokens"):
            raise ValueError(f"Unsupported unit '{unit}'. Choose 'chars' or 'tokens'.")

        self.strategy: StrategyType = strategy
        self.unit: UnitType = unit
        self.length_fn = _make_length_fn(unit)
        self.separators = tuple(separators)
        self.prepend_context_header = prepend_context_header
        self.section_aware_tickets = section_aware_tickets
        self.clean_text = clean_text

        if unit == "tokens":
            self.chunk_size = chunk_size if chunk_size is not None else DEFAULT_TOKEN_CHUNK_SIZE
            self.chunk_overlap = (
                chunk_overlap if chunk_overlap is not None else DEFAULT_TOKEN_CHUNK_OVERLAP
            )
            self.parent_chunk_size = (
                parent_chunk_size if parent_chunk_size is not None else DEFAULT_TOKEN_PARENT_SIZE
            )
            self.parent_chunk_overlap = (
                parent_chunk_overlap
                if parent_chunk_overlap is not None
                else DEFAULT_TOKEN_PARENT_OVERLAP
            )
        else:
            self.chunk_size = chunk_size if chunk_size is not None else DEFAULT_CHAR_CHUNK_SIZE
            self.chunk_overlap = (
                chunk_overlap if chunk_overlap is not None else DEFAULT_CHAR_CHUNK_OVERLAP
            )
            self.parent_chunk_size = (
                parent_chunk_size if parent_chunk_size is not None else DEFAULT_CHAR_PARENT_SIZE
            )
            self.parent_chunk_overlap = (
                parent_chunk_overlap
                if parent_chunk_overlap is not None
                else DEFAULT_CHAR_PARENT_OVERLAP
            )

        if self.strategy == "hierarchical" and self.parent_chunk_size < self.chunk_size:
            raise ValueError(
                f"parent_chunk_size ({self.parent_chunk_size}) must be >= chunk_size ({self.chunk_size})"
            )

        self.child_splitter = RecursiveTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=self.length_fn,
        )
        self.parent_splitter = RecursiveTextSplitter(
            chunk_size=self.parent_chunk_size,
            chunk_overlap=self.parent_chunk_overlap,
            separators=self.separators,
            length_function=self.length_fn,
        )

    def _split_with_optional_header(
        self,
        text: str,
        context_header: str | None,
    ) -> list[str]:
        """Split *text* into child-sized pieces while keeping header + body within ``chunk_size``."""
        if not context_header or not self.prepend_context_header:
            return self.child_splitter.split_text(text)

        header_cost = self.length_fn(context_header + "\n")
        # If the header itself is disproportionately large, skip header budgeting
        if header_cost >= self.chunk_size // 2:
            return self.child_splitter.split_text(text)

        effective_size = self.chunk_size - header_cost
        effective_overlap = min(self.chunk_overlap, max(0, effective_size - 1))

        splitter = RecursiveTextSplitter(
            chunk_size=effective_size,
            chunk_overlap=effective_overlap,
            separators=self.separators,
            length_function=self.length_fn,
        )
        pieces = splitter.split_text(text)
        output: list[str] = []
        for piece in pieces:
            if piece.startswith(context_header):
                output.append(piece)
            else:
                output.append(f"{context_header}\n{piece}")
        return output

    def _chunk_document_recursive(
        self,
        doc_id: str,
        content: str,
        metadata: dict[str, Any],
        chunked_at: str,
    ) -> tuple[list[Chunk], bool]:
        source_type = str(metadata.get("source_type") or "")
        header = _build_context_header(doc_id, metadata) if self.prepend_context_header else None

        is_atomic = (
            source_type in ATOMIC_SOURCE_TYPES
            and self.length_fn(content) <= self.chunk_size
        ) or (self.length_fn(content) <= self.chunk_size)

        if is_atomic:
            pieces = [content.strip()]
        else:
            pieces = self._split_with_optional_header(content, header)

        total = len(pieces)
        chunks: list[Chunk] = []
        for idx, text in enumerate(pieces):
            chunk_id = f"{doc_id}::rec::c{idx:04d}"
            chunk_meta = {
                **metadata,
                "chunk_strategy": "recursive",
                "chunk_level": "chunk",
                "chunk_index": idx,
                "total_chunks_in_doc": total,
                "is_atomic": is_atomic,
                "content_hash": _sha256_short(text),
                "chunked_at": chunked_at,
            }
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    content=text,
                    strategy="recursive",
                    level="chunk",
                    chunk_index=idx,
                    parent_id=None,
                    child_ids=[],
                    metadata=chunk_meta,
                )
            )
        return chunks, is_atomic

    def _chunk_document_hierarchical(
        self,
        doc_id: str,
        content: str,
        metadata: dict[str, Any],
        chunked_at: str,
    ) -> tuple[list[Chunk], bool]:
        source_type = str(metadata.get("source_type") or "")
        header = _build_context_header(doc_id, metadata) if self.prepend_context_header else None

        # Atomic documents (e.g., short SNOW records, SharePoint Links.txt, short PDF pages):
        # Emit 1 parent + 1 identical child so vector indexing (children) and parent lookup
        # stay 100% uniform across all 5 sources.
        is_atomic = self.length_fn(content) <= self.chunk_size and (
            source_type in ATOMIC_SOURCE_TYPES or self.length_fn(content) <= self.chunk_size
        )
        if is_atomic:
            clean_text = content.strip()
            parent_id = f"{doc_id}::p0000"
            child_id = f"{doc_id}::p0000::c0000"

            parent_meta = {
                **metadata,
                "chunk_strategy": "hierarchical",
                "chunk_level": "parent",
                "parent_index": 0,
                "total_parents_in_doc": 1,
                "is_atomic": True,
                "content_hash": _sha256_short(clean_text),
                "chunked_at": chunked_at,
            }
            child_meta = {
                **metadata,
                "chunk_strategy": "hierarchical",
                "chunk_level": "child",
                "parent_index": 0,
                "child_index_in_parent": 0,
                "total_children_in_parent": 1,
                "is_atomic": True,
                "content_hash": _sha256_short(clean_text),
                "chunked_at": chunked_at,
            }
            parent_chunk = Chunk(
                chunk_id=parent_id,
                doc_id=doc_id,
                content=clean_text,
                strategy="hierarchical",
                level="parent",
                chunk_index=0,
                parent_id=None,
                child_ids=[child_id],
                metadata=parent_meta,
            )
            child_chunk = Chunk(
                chunk_id=child_id,
                doc_id=doc_id,
                content=clean_text,
                strategy="hierarchical",
                level="child",
                chunk_index=0,
                parent_id=parent_id,
                child_ids=[],
                metadata=child_meta,
            )
            return [parent_chunk, child_chunk], True

        # Step A: Build parent chunks
        if self.length_fn(content) <= self.parent_chunk_size:
            parent_segments: list[tuple[str, str | None]] = [(content.strip(), "Full Document")]
        elif self.section_aware_tickets and source_type in TICKET_SOURCE_TYPES:
            parent_segments = _split_ticket_into_parent_sections(
                content=content,
                header_prefix=header or "",
                parent_splitter=self.parent_splitter,
                length_fn=self.length_fn,
                max_parent_size=self.parent_chunk_size,
            )
        else:
            parent_segments = [
                (seg, None) for seg in self.parent_splitter.split_text(content)
            ]

        total_parents = len(parent_segments)
        emitted: list[Chunk] = []

        # Step B: Build child chunks under each parent
        for p_idx, (p_text, section_name) in enumerate(parent_segments):
            parent_id = f"{doc_id}::p{p_idx:04d}"

            # If parent already fits in child budget, keep 1 child; else recursively split
            if self.length_fn(p_text) <= self.chunk_size:
                child_texts = [p_text]
            else:
                child_texts = self._split_with_optional_header(p_text, header)

            child_chunks: list[Chunk] = []
            child_ids: list[str] = []
            total_children = len(child_texts)

            for c_idx, c_text in enumerate(child_texts):
                child_id = f"{parent_id}::c{c_idx:04d}"
                child_ids.append(child_id)
                child_meta: dict[str, Any] = {
                    **metadata,
                    "chunk_strategy": "hierarchical",
                    "chunk_level": "child",
                    "parent_index": p_idx,
                    "child_index_in_parent": c_idx,
                    "total_children_in_parent": total_children,
                    "is_atomic": False,
                    "content_hash": _sha256_short(c_text),
                    "chunked_at": chunked_at,
                }
                if section_name:
                    child_meta["section_name"] = section_name

                child_chunks.append(
                    Chunk(
                        chunk_id=child_id,
                        doc_id=doc_id,
                        content=c_text,
                        strategy="hierarchical",
                        level="child",
                        chunk_index=c_idx,
                        parent_id=parent_id,
                        child_ids=[],
                        metadata=child_meta,
                    )
                )

            parent_meta: dict[str, Any] = {
                **metadata,
                "chunk_strategy": "hierarchical",
                "chunk_level": "parent",
                "parent_index": p_idx,
                "total_parents_in_doc": total_parents,
                "child_count": total_children,
                "is_atomic": False,
                "content_hash": _sha256_short(p_text),
                "chunked_at": chunked_at,
            }
            if section_name:
                parent_meta["section_name"] = section_name

            parent_chunk = Chunk(
                chunk_id=parent_id,
                doc_id=doc_id,
                content=p_text,
                strategy="hierarchical",
                level="parent",
                chunk_index=p_idx,
                parent_id=None,
                child_ids=child_ids,
                metadata=parent_meta,
            )

            emitted.append(parent_chunk)
            emitted.extend(child_chunks)

        return emitted, False

    def chunk_document(self, doc: Any, chunked_at: str | None = None) -> tuple[list[Chunk], bool]:
        """Chunk a single document into ``(chunks, is_atomic)``."""
        doc_id, content, metadata = _normalize_doc_input(doc)
        if self.clean_text:
            content = _clean_text_for_chunking(content)
        if not content.strip():
            return [], False
        ts = chunked_at or _utc_now_iso()
        if self.strategy == "recursive":
            return self._chunk_document_recursive(doc_id, content, metadata, ts)
        return self._chunk_document_hierarchical(doc_id, content, metadata, ts)

    def chunk_documents(self, documents: Iterable[Any]) -> ChunkResult:
        """Chunk a collection of documents and compute per-source telemetry."""
        t0 = time.perf_counter()
        chunked_at = _utc_now_iso()

        config: dict[str, Any] = {
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "prepend_context_header": self.prepend_context_header,
            "clean_text": self.clean_text,
        }
        if self.strategy == "hierarchical":
            config["parent_chunk_size"] = self.parent_chunk_size
            config["parent_chunk_overlap"] = self.parent_chunk_overlap
            config["section_aware_tickets"] = self.section_aware_tickets

        result = ChunkResult(
            strategy=self.strategy,
            unit=self.unit,
            config=config,
        )

        # Group incoming docs by source_system for clean per-source telemetry
        docs_by_source: dict[str, list[Any]] = {}
        for doc in documents:
            _, _, meta = _normalize_doc_input(doc)
            src = str(meta.get("source_system") or "Unknown")
            docs_by_source.setdefault(src, []).append(doc)

        for src, src_docs in docs_by_source.items():
            src_t0 = time.perf_counter()
            stats = SourceChunkStats(source=src, documents_in=len(src_docs))
            src_indexable: list[Chunk] = []

            for doc in src_docs:
                emitted, is_atomic = self.chunk_document(doc, chunked_at=chunked_at)
                if is_atomic:
                    stats.documents_atomic += 1
                result.chunks.extend(emitted)
                stats.chunks_out += len(emitted)

                for ch in emitted:
                    if ch.level == "parent":
                        stats.parent_chunks += 1
                    elif ch.level == "child":
                        stats.child_chunks += 1
                        src_indexable.append(ch)
                    else:
                        src_indexable.append(ch)

            if src_indexable:
                chars = sorted(c.char_count for c in src_indexable)
                tokens = sorted(c.token_estimate for c in src_indexable)
                stats.min_chars = chars[0]
                stats.avg_chars = round(sum(chars) / len(chars), 1)
                stats.p90_chars = _percentile(chars, 0.90)
                stats.max_chars = chars[-1]
                stats.avg_tokens = round(sum(tokens) / len(tokens), 1)
                stats.p90_tokens = _percentile(tokens, 0.90)
                stats.max_tokens = tokens[-1]
                stats.over_512_tokens = sum(1 for t in tokens if t > 512)

            stats.elapsed_seconds = round(time.perf_counter() - src_t0, 4)
            result.stats[src] = stats
            result.total_documents_in += len(src_docs)

            if self.strategy == "hierarchical":
                logger.info(
                    "%s: %d docs -> %d parents, %d children (atomic: %d, avg %s tokens, max %d tokens)",
                    src,
                    stats.documents_in,
                    stats.parent_chunks,
                    stats.child_chunks,
                    stats.documents_atomic,
                    stats.avg_tokens,
                    stats.max_tokens,
                )
            else:
                logger.info(
                    "%s: %d docs -> %d chunks (atomic: %d, avg %s tokens, max %d tokens)",
                    src,
                    stats.documents_in,
                    stats.chunks_out,
                    stats.documents_atomic,
                    stats.avg_tokens,
                    stats.max_tokens,
                )

        result.total_elapsed_seconds = time.perf_counter() - t0
        return result


# ---------------------------------------------------------------------------
# Logging & CLI Entrypoint (Mirrors scr/1_Ingestion/loader.py)
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Chunk ingested FIS Asset Finance documents using Recursive or "
            "Hierarchical (Parent-Child) chunking and export to JSONL."
        )
    )
    parser.add_argument(
        "--strategy",
        choices=["recursive", "hierarchical"],
        default="hierarchical",
        help="Chunking strategy to execute (default: hierarchical).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help=(
            "Optional input JSONL produced by scr/1_Ingestion/loader.py. "
            f"Defaults to {DEFAULT_INGEST_INPUT_PATH} when present; otherwise loader.py is invoked."
        ),
    )
    parser.add_argument(
        "--from-loader",
        action="store_true",
        help="Force invoking scr/1_Ingestion/loader.py directly instead of reading the persisted ingest JSONL.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output JSONL path for chunks "
            "(default: scr/2_Chunking/output/chunks_<strategy>.jsonl; new chunks are appended/amended by default)."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing chunk JSONL files from scratch instead of incrementally amending/appending.",
    )
    parser.add_argument(
        "--split-hierarchical",
        action="store_true",
        default=True,
        help=(
            "In hierarchical mode, also write/amend separate *_parents.jsonl and "
            "*_children.jsonl files alongside --output (enabled by default)."
        ),
    )
    parser.add_argument(
        "--no-split-hierarchical",
        action="store_true",
        help="Disable writing separate *_parents.jsonl and *_children.jsonl files in hierarchical mode.",
    )
    parser.add_argument(
        "--unit",
        choices=["chars", "tokens"],
        default="chars",
        help="Unit for chunk sizes and overlaps (default: chars).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help=(
            "Target chunk size for recursive mode / child chunks in hierarchical mode "
            "(defaults: 1200 chars or 300 tokens)."
        ),
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=None,
        help=(
            "Overlap between adjacent recursive / child chunks "
            "(defaults: 200 chars or 50 tokens)."
        ),
    )
    parser.add_argument(
        "--parent-chunk-size",
        type=int,
        default=None,
        help=(
            "Target parent chunk size in hierarchical mode "
            "(defaults: 4000 chars or 1000 tokens)."
        ),
    )
    parser.add_argument(
        "--parent-chunk-overlap",
        type=int,
        default=None,
        help=(
            "Overlap between adjacent parent chunks in hierarchical mode "
            "(defaults: 400 chars or 100 tokens)."
        ),
    )
    parser.add_argument(
        "--no-context-header",
        action="store_true",
        help="Disable prepending compact [Source | Entity | Page] headers to split chunks.",
    )
    parser.add_argument(
        "--no-section-aware",
        action="store_true",
        help="Disable logical section-aware parent splitting for JIRA & TeamSupport tickets.",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Disable pre-chunk cleanup of PDF dot leaders and long ASCII border rules.",
    )
    # Ingestion pass-through options when --input is not provided
    parser.add_argument(
        "--docs-root",
        type=Path,
        default=DEFAULT_DOCS_ROOT,
        help="Root Documentation directory (used when --input is omitted).",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["all"],
        help="Sources to load when --input is omitted: all, confluence, jira, snow, sharepoint, team_support.",
    )
    parser.add_argument(
        "--all-snapshots",
        action="store_true",
        help="Load all timestamped snapshots instead of only the latest (used when --input is omitted).",
    )
    parser.add_argument(
        "--max-pdf-pages",
        type=int,
        default=None,
        help="Optional cap on PDF pages read per file for quick smoke tests.",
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
        default=DEFAULT_CHUNKING_DIR,
        help="Directory where datetime-stamped log files are written (default: scr/2_Chunking).",
    )
    return parser


def _create_run_log_path(log_dir: Path, strategy: str) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    base_name = f"chunker_{strategy}_{now.strftime('%Y-%m-%d_%H-%M-%S')}"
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
    strategy: str,
) -> tuple[Path, logging.FileHandler]:
    log_path = _create_run_log_path(log_dir, strategy)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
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
    return log_path, file_handler


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    log_path, file_handler = _configure_logging(args.log_level, args.log_dir, args.strategy)

    try:
        logger.info("Log file: %s", log_path)
        if args.input:
            logger.info("Loading documents from JSONL: %s", args.input)
            documents = load_documents_from_jsonl(args.input)
        elif not args.from_loader and DEFAULT_INGEST_INPUT_PATH.exists():
            logger.info("Loading documents from default ingest JSONL: %s", DEFAULT_INGEST_INPUT_PATH)
            documents = load_documents_from_jsonl(DEFAULT_INGEST_INPUT_PATH)
        else:
            sources = None if ("all" in [s.lower() for s in args.sources]) else args.sources
            logger.info("Loading documents via scr/1_Ingestion/loader.py from %s", args.docs_root)
            documents = load_documents_via_ingestion_loader(
                docs_root=args.docs_root,
                sources=sources,
                latest_snapshot_only=not args.all_snapshots,
                max_pdf_pages=args.max_pdf_pages,
            )

        output_path = args.output or (DEFAULT_OUTPUT_DIR / f"chunks_{args.strategy}.jsonl")
        split_hierarchical = (
            args.strategy == "hierarchical"
            and args.split_hierarchical
            and not args.no_split_hierarchical
        )
        parents_path = output_path.with_name(f"{output_path.stem}_parents{output_path.suffix}")
        children_path = output_path.with_name(f"{output_path.stem}_children{output_path.suffix}")

        append_mode = not args.overwrite
        total_input_docs = len(documents)
        updated_doc_ids: set[str] = set()
        skipped_existing_docs = 0

        if append_mode:
            target_paths = [output_path]
            if split_hierarchical:
                target_paths.extend([parents_path, children_path])
            documents, updated_doc_ids, skipped_existing_docs = (
                filter_documents_for_incremental_chunking(documents, target_paths)
            )
            logger.info(
                "Incremental chunking: %d total doc(s) -> %d to chunk (%d new, %d updated), %d unchanged skipped",
                total_input_docs,
                len(documents),
                len(documents) - len(updated_doc_ids),
                len(updated_doc_ids),
                skipped_existing_docs,
            )

        logger.info(
            "Starting chunking (%s, unit=%s) on %d documents",
            args.strategy,
            args.unit,
            len(documents),
        )

        chunker = DocumentChunker(
            strategy=args.strategy,
            unit=args.unit,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            parent_chunk_size=args.parent_chunk_size,
            parent_chunk_overlap=args.parent_chunk_overlap,
            prepend_context_header=not args.no_context_header,
            section_aware_tickets=not args.no_section_aware,
            clean_text=not args.no_clean,
        )
        result = chunker.chunk_documents(documents)

        saved, main_file_stats = result.save_jsonl_with_stats(
            output_path,
            append=append_mode,
            replaced_doc_ids=updated_doc_ids,
        )
        logger.info(
            "Chunk file (%s): added=%d | replaced=%d | skipped=%d | total=%d -> %s",
            main_file_stats["mode"],
            main_file_stats["added"],
            main_file_stats["replaced_chunks"],
            main_file_stats["skipped_existing"],
            main_file_stats["total_in_file"],
            saved,
        )

        output_files_summary: dict[str, Any] = {"main": main_file_stats}
        if split_hierarchical:
            p_saved, p_stats, c_saved, c_stats = result.save_hierarchical_split_with_stats(
                parents_path,
                children_path,
                append=append_mode,
                replaced_doc_ids=updated_doc_ids,
            )
            output_files_summary["parents"] = p_stats
            output_files_summary["children"] = c_stats
            logger.info(
                "Hierarchical split (%s): parents +%d (total %d -> %s) | children +%d (total %d -> %s)",
                p_stats["mode"],
                p_stats["added"],
                p_stats["total_in_file"],
                p_saved,
                c_stats["added"],
                c_stats["total_in_file"],
                c_saved,
            )

        summary_payload = result.summary_dict()
        summary_payload["incremental"] = {
            "append_mode": append_mode,
            "total_input_documents": total_input_docs,
            "documents_skipped_existing": skipped_existing_docs,
            "documents_updated": len(updated_doc_ids),
            "output_files": output_files_summary,
        }

        summary_block = (
            "\n=== Chunking Summary ===\n"
            + json.dumps(summary_payload, indent=2)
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
    finally:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
