"""Grounded LLM Answer Generation & Citation Verification Service for FIS Asset Finance RAG (Step 7).

Implements Step 7 (LLM Grounded Answer Generation + Citations) per ``Learning/Architecture.md``,
downstream of:
  - Step 1 (Ingestion):  ``scr/1_Ingestion/loader.py``
  - Step 2 (Chunking):   ``scr/2_Chunking/Chunker.py``
  - Step 3 (Embedding):  ``scr/3_Embedding/Embedding.py`` (``BAAI/bge-large-en-v1.5``)
  - Step 4 (Vector DB):  ``scr/4_VectorDB/Vector_Store.py``
  - Step 5 (Retrieval):  ``scr/5_Retrieval/hybrid_retriever.py`` (FAISS + BM25 + RRF)
  - Step 6 (Re-ranker):  ``scr/6_ReRanker/reranker.py`` (``BAAI/bge-reranker``, Top-20 -> Top-5)

And feeds directly into:
  - Step 8 (Pipeline):   ``scr/8_Pipeline/rag_pipeline.py`` (end-to-end orchestration & chat loop)
  - Step 9 (API):        ``scr/9_API/api.py`` (FastAPI ``/query`` & SSE streaming endpoints)
  - Step 10 (Chat UI):   ``scr/10_UI/chat_ui.py`` (streamed answers + expandable citation cards)

Capabilities:
  1. **Zero New Dependencies (Pure Stdlib HTTP + SSE Streaming)**:
     Communicates with all enterprise LLM endpoints over stdlib ``urllib.request``
     with exponential backoff retry and incremental Server-Sent Events (SSE) token
     streaming — no extra SDKs required in ``.venv``.
  2. **Multi-Backend LLM Support (Llama 3 70B / Azure OpenAI / OpenAI / Ollama)**:
     - ``auto`` (default): Detects configured credentials in ``.env`` in priority
       order: ``azure_openai`` -> ``openai_compatible`` (``OPENAI_API_KEY``) ->
       ``hf_router`` (``HUGGINGFACEHUB_API_TOKEN`` / ``HF_TOKEN``).
     - ``hf_router``: Hugging Face Inference Router OpenAI-compatible chat endpoint
       (``https://router.huggingface.co/v1/chat/completions``) defaulting to
       ``meta-llama/Llama-3.3-70B-Instruct``.
     - ``azure_openai``: Enterprise Azure OpenAI deployment endpoint
       (``{AZURE_OPENAI_ENDPOINT}/openai/deployments/{deployment}/chat/completions``).
     - ``openai_compatible``: OpenAI, Groq, Together, DeepInfra, vLLM, LM Studio,
       or any ``/v1/chat/completions`` server.
     - ``ollama``: Local Ollama server (``http://localhost:11434/v1/chat/completions``).
     - ``extractive``: Deterministic zero-network extractive grounded fallback for
       offline testing, CI checks, or zero-credit environments.
  3. **Strict Grounded Prompting & Context Budgeting**:
     Builds numbered ``[1]..[N]`` context blocks using expanded ``parent_content``
     from Step 6, preserves exact XML/SQL/API/ticket identifiers, enforces inline
     citations after every factual claim, and abstains cleanly when evidence is
     missing or below ``min_rerank_probability``.
  4. **Post-Generation Citation Verification & Grounding Audit**:
     Parses inline citations (``[1]``, ``[1, 2]``, ``[1][3]``), verifies every
     reference against the supplied context passages, flags hallucinated or
     missing citations, and returns structured ``VerifiedCitation`` metadata ready
     for UI citation cards.
  5. **Follow-Up Query Rewriting & Multi-Turn History**:
     Includes ``rewrite_followup_query()`` and bounded ``chat_history`` support
     for Step 8 conversational orchestration.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal, Sequence

logger = logging.getLogger(__name__)

LLMBackend = Literal["auto", "hf_router", "azure_openai", "openai_compatible", "ollama", "extractive"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_VECTORDB_DIR = PROJECT_ROOT / "scr" / "4_VectorDB" / "VectorDB"
DEFAULT_RETRIEVER_SCRIPT_PATH = PROJECT_ROOT / "scr" / "5_Retrieval" / "hybrid_retriever.py"
DEFAULT_RERANKER_SCRIPT_PATH = PROJECT_ROOT / "scr" / "6_ReRanker" / "reranker.py"
DEFAULT_LOG_DIR = Path(__file__).resolve().parent

DEFAULT_HF_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"
DEFAULT_OPENAI_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_OLLAMA_URL = "http://localhost:11434/v1/chat/completions"

DEFAULT_HF_MODEL = "meta-llama/Llama-3.3-70B-Instruct"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OLLAMA_MODEL = "llama3.1:8b"
DEFAULT_AZURE_API_VERSION = "2024-10-21"

DEFAULT_TEMPERATURE = 0.1
DEFAULT_MAX_TOKENS = 1024
DEFAULT_MAX_CONTEXT_CHARS = 16000
DEFAULT_MAX_CHARS_PER_PASSAGE = 3600
DEFAULT_MAX_HISTORY_TURNS = 6
DEFAULT_RETRIEVE_TOP_K = 20
DEFAULT_RERANK_TOP_N = 5

HF_TOKEN_KEYS: tuple[str, ...] = (
    "HUGGINGFACEHUB_API_TOKEN",
    "HF_TOKEN",
    "HUGGINGFACE_API_KEY",
)
OPENAI_TOKEN_KEYS: tuple[str, ...] = (
    "OPENAI_API_KEY",
    "LLM_API_KEY",
    "GROQ_API_KEY",
)
AZURE_KEY_KEYS: tuple[str, ...] = (
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_KEY",
)
AZURE_ENDPOINT_KEYS: tuple[str, ...] = (
    "AZURE_OPENAI_ENDPOINT",
)
AZURE_DEPLOYMENT_KEYS: tuple[str, ...] = (
    "AZURE_OPENAI_DEPLOYMENT",
    "AZURE_OPENAI_CHAT_DEPLOYMENT",
    "AZURE_OPENAI_MODEL",
)

RETRYABLE_HTTP_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})

# Matches inline citations like [1], [2], [1, 2], [1, 3-4], [1; 2]
_CITATION_BRACKET_RE = re.compile(r"\[(\d+(?:\s*[,;\-]\s*\d+)*)\]")

# Phrases indicating the model explicitly abstained due to insufficient context
_ABSTENTION_MARKERS: tuple[str, ...] = (
    "i do not have enough information",
    "i don't have enough information",
    "insufficient information",
    "not enough verified information",
    "could not find sufficient",
    "cannot find sufficient",
    "not mentioned in the provided",
    "not present in the provided",
    "does not contain enough information",
    "provided context does not",
)

DEFAULT_SYSTEM_PROMPT = """You are an enterprise technical assistant for FIS Asset Finance.
Your job is to answer the user's question accurately, concisely, and strictly grounded in the numbered Context Passages provided below.

Mandatory Grounding & Citation Rules:
1. Use ONLY facts, configuration syntax, API paths, SQL/code names, and ticket/record details explicitly present in the Context Passages. Do NOT invent settings, version behavior, endpoints, root causes, or external facts.
2. Cite sources inline immediately after every factual statement or code/config detail using the exact bracketed citation number from the context, e.g., [1] or [1][3].
3. Only use citation numbers that exist in the provided Context Passages. Never fabricate citation numbers.
4. Preserve exact technical identifiers verbatim: XML elements/attributes (e.g., <cors>, <jwtSettings>), filenames (e.g., appsettings.xml), API routes, JIRA keys (AFEP-*, AFDEV-*), ServiceNow records (RITM*, INC*), TeamSupport tickets (AF-TST-*), client names, and environments (Production, SIT, UAT).
5. If multiple passages provide complementary details (for example, Confluence documentation plus a linked JIRA/TeamSupport/SNOW ticket), synthesize them clearly and attribute each part to its respective citation.
6. If the Context Passages do not contain enough evidence to answer the question (or a specific part of it), explicitly state what is missing instead of guessing.
7. Structure technical answers cleanly with short paragraphs, bullet points, or code blocks where helpful. Do not append a duplicate References section at the bottom — the application renders verified source cards separately from your inline citations."""

DEFAULT_QUERY_REWRITE_PROMPT = """You rewrite follow-up questions in an FIS Asset Finance RAG chat into standalone search queries.
Given the recent conversation history and the latest user follow-up question:
- Resolve pronouns and implicit references ("it", "that ticket", "in Production", "same config") using the conversation history.
- Preserve exact identifiers (JIRA keys, SNOW IDs, TeamSupport tickets, XML tags, filenames, versions, client names).
- Output ONLY the rewritten standalone query as a single plain line with no explanations, quotes, or prefixes.
- If the latest question is already completely standalone, return it unchanged."""


# ---------------------------------------------------------------------------
# Utility, Env & Dynamic Module Helpers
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


def _load_retriever_module() -> Any:
    return _load_python_module("rag_step5_hybrid_retriever", DEFAULT_RETRIEVER_SCRIPT_PATH)


def _load_reranker_module() -> Any:
    return _load_python_module("rag_step6_reranker", DEFAULT_RERANKER_SCRIPT_PATH)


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


def _resolve_env_value(
    keys: Sequence[str],
    dotenv_values: dict[str, str],
    explicit: str | None = None,
) -> tuple[str | None, str | None]:
    if explicit and explicit.strip():
        return explicit.strip(), "explicit"
    for key in keys:
        val = os.environ.get(key) or dotenv_values.get(key)
        if val and val.strip():
            return val.strip(), key
    return None, None


class LLMAPIError(RuntimeError):
    """Raised when an LLM backend returns a non-retryable HTTP or protocol error."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


# ---------------------------------------------------------------------------
# Data Models (Citations, Telemetry, Generation Response, Stream Events)
# ---------------------------------------------------------------------------


@dataclass
class TokenUsage:
    """Token consumption reported by the LLM API (or estimated for extractive fallback)."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class GenerationLatency:
    """Per-stage latency telemetry in milliseconds."""

    prompt_build_ms: float = 0.0
    llm_ttft_ms: float = 0.0
    llm_total_ms: float = 0.0
    citation_verify_ms: float = 0.0
    total_ms: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "prompt_build_ms": round(self.prompt_build_ms, 3),
            "llm_ttft_ms": round(self.llm_ttft_ms, 3),
            "llm_total_ms": round(self.llm_total_ms, 3),
            "citation_verify_ms": round(self.citation_verify_ms, 3),
            "total_ms": round(self.total_ms, 3),
        }


@dataclass
class ContextSource:
    """Uniform normalized context passage supplied to the LLM prompt."""

    citation_num: int
    citation_id: str
    chunk_id: str
    doc_id: str
    parent_id: str | None
    source_system: str
    source_type: str
    title: str
    display_label: str
    text: str
    child_content: str
    parent_content: str | None = None
    reference_id: str | None = None
    page_number: int | None = None
    total_pages: int | None = None
    section_name: str | None = None
    client_name: str | None = None
    environment: str | None = None
    product_version: str | None = None
    file_name: str | None = None
    file_path: str | None = None
    excerpt: str = ""
    rerank_score: float | None = None
    rerank_probability: float | None = None
    retrieval_score: float | None = None
    retrieval_sources: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class VerifiedCitation:
    """Structured citation card returned to Step 8 / Step 9 API / Step 10 Chat UI."""

    citation_id: str
    citation_num: int
    chunk_id: str
    doc_id: str
    parent_id: str | None
    source_system: str
    source_type: str
    title: str
    display_label: str
    reference_id: str | None = None
    page_number: int | None = None
    total_pages: int | None = None
    section_name: str | None = None
    client_name: str | None = None
    environment: str | None = None
    product_version: str | None = None
    file_name: str | None = None
    file_path: str | None = None
    excerpt: str = ""
    rerank_probability: float | None = None
    retrieval_score: float | None = None
    cited_in_answer: bool = False
    mention_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CitationVerification:
    """Post-generation grounding and citation audit report."""

    cited_ids: list[str]
    invalid_citation_ids: list[str]
    uncited_context_ids: list[str]
    total_context_sources: int
    valid_cited_count: int
    citation_coverage_ratio: float
    is_grounded: bool
    grounding_warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GenerationResponse:
    """Complete structured output of ``GroundedLLMService.generate()``."""

    query: str
    answer: str
    abstained: bool
    model: str
    backend: str
    endpoint: str
    verified_citations: list[VerifiedCitation]
    all_citations: list[VerifiedCitation]
    verification: CitationVerification
    usage: TokenUsage
    latency: GenerationLatency
    finish_reason: str | None = None
    is_extractive_fallback: bool = False
    fallback_reason: str | None = None
    prompt_messages: list[dict[str, str]] | None = None
    generated_at: str = field(default_factory=_utc_now_iso)

    def format_markdown(self, include_sources: bool = True) -> str:
        """Render the answer plus verified source list as clean Markdown for CLI or UI."""
        lines = [self.answer.strip()]
        if include_sources:
            sources_to_show = self.verified_citations or self.all_citations
            if sources_to_show:
                heading = "### Verified Citations" if self.verified_citations else "### Retrieved Context Sources"
                lines.append("")
                lines.append(heading)
                for cit in sources_to_show:
                    prob_str = (
                        f" (relevance: {cit.rerank_probability:.2%})"
                        if cit.rerank_probability is not None
                        else ""
                    )
                    lines.append(f"- **{cit.citation_id}** {cit.display_label}{prob_str}")
        return "\n".join(lines)

    def to_dict(self, include_prompt: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": self.query,
            "answer": self.answer,
            "abstained": self.abstained,
            "model": self.model,
            "backend": self.backend,
            "endpoint": self.endpoint,
            "finish_reason": self.finish_reason,
            "is_extractive_fallback": self.is_extractive_fallback,
            "fallback_reason": self.fallback_reason,
            "generated_at": self.generated_at,
            "usage": self.usage.to_dict(),
            "latency_ms": self.latency.to_dict(),
            "verification": self.verification.to_dict(),
            "verified_citations": [c.to_dict() for c in self.verified_citations],
            "all_citations": [c.to_dict() for c in self.all_citations],
        }
        if include_prompt:
            payload["prompt_messages"] = self.prompt_messages
        return payload


@dataclass
class StreamEvent:
    """Event emitted by ``GroundedLLMService.generate_stream()`` for FastAPI SSE / Chat UI."""

    type: Literal["token", "final"]
    delta: str = ""
    response: GenerationResponse | None = None


# ---------------------------------------------------------------------------
# Context Normalization, Prompt Builder & Citation Verifier
# ---------------------------------------------------------------------------


def _extract_citation_field(citation: Any, key: str, default: Any = None) -> Any:
    if citation is None:
        return default
    if isinstance(citation, dict):
        return citation.get(key, default)
    return getattr(citation, key, default)


def normalize_context_sources(
    passages_input: Any,
    use_parent: bool = True,
    max_passages: int | None = None,
) -> list[ContextSource]:
    """Normalize Step 6 ``RerankResponse``, Step 5 ``RetrievalResponse``, dicts, or LangChain Docs."""
    if passages_input is None:
        return []

    if hasattr(passages_input, "passages") and not isinstance(passages_input, (list, tuple, dict, str)):
        raw_items = list(passages_input.passages)
    elif isinstance(passages_input, dict) and "passages" in passages_input:
        raw_items = list(passages_input["passages"])
    elif isinstance(passages_input, str):
        raw_items = [passages_input]
    else:
        raw_items = list(passages_input)

    if max_passages is not None and max_passages > 0:
        raw_items = raw_items[:max_passages]

    sources: list[ContextSource] = []
    for idx, item in enumerate(raw_items, start=1):
        if isinstance(item, str):
            text = item.strip()
            sources.append(
                ContextSource(
                    citation_num=idx,
                    citation_id=f"[{idx}]",
                    chunk_id=f"text:{idx}",
                    doc_id=f"text:{idx}",
                    parent_id=None,
                    source_system="Unknown",
                    source_type="text",
                    title=f"Context Passage {idx}",
                    display_label=f"Passage {idx}",
                    text=text,
                    child_content=text,
                    excerpt=_sanitize_preview(text, max_chars=240),
                )
            )
            continue

        if isinstance(item, dict):
            meta = dict(item.get("metadata") or {})
            cit = item.get("citation")
            chunk_id = str(item.get("chunk_id") or meta.get("chunk_id") or f"doc:{idx}")
            doc_id = str(item.get("doc_id") or meta.get("doc_id") or chunk_id)
            parent_id = item.get("parent_id") if "parent_id" in item else meta.get("parent_id")
            child_content = str(item.get("content") or item.get("page_content") or item.get("text") or "")
            parent_content = item.get("parent_content")
            if parent_content is None and isinstance(meta.get("parent_content"), str):
                parent_content = meta.get("parent_content")
            chosen_text = str(parent_content) if (use_parent and parent_content) else child_content

            source_system = str(
                _extract_citation_field(cit, "source_system")
                or item.get("source_system")
                or meta.get("source_system")
                or "Unknown"
            )
            source_type = str(_extract_citation_field(cit, "source_type") or meta.get("source_type") or "")
            title = str(
                _extract_citation_field(cit, "title")
                or meta.get("document_title")
                or meta.get("file_name")
                or doc_id
            )
            display_label = str(_extract_citation_field(cit, "display_label") or f"{source_system} | {title}")
            excerpt = str(
                _extract_citation_field(cit, "excerpt") or _sanitize_preview(child_content or chosen_text, 240)
            )

            sources.append(
                ContextSource(
                    citation_num=idx,
                    citation_id=f"[{idx}]",
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    parent_id=str(parent_id) if parent_id else None,
                    source_system=source_system,
                    source_type=source_type,
                    title=title,
                    display_label=display_label,
                    text=chosen_text.strip(),
                    child_content=child_content.strip(),
                    parent_content=str(parent_content).strip() if parent_content else None,
                    reference_id=_extract_citation_field(cit, "reference_id"),
                    page_number=_extract_citation_field(cit, "page_number", meta.get("page_number")),
                    total_pages=_extract_citation_field(cit, "total_pages", meta.get("total_pages")),
                    section_name=_extract_citation_field(cit, "section_name", meta.get("section_name")),
                    client_name=_extract_citation_field(cit, "client_name", meta.get("client_name")),
                    environment=_extract_citation_field(
                        cit, "environment", meta.get("normalized_environment") or meta.get("environment")
                    ),
                    product_version=_extract_citation_field(
                        cit, "product_version", meta.get("product_version") or meta.get("fix_version")
                    ),
                    file_name=_extract_citation_field(cit, "file_name", meta.get("file_name")),
                    file_path=_extract_citation_field(cit, "file_path", meta.get("file_path")),
                    excerpt=excerpt,
                    rerank_score=float(item["rerank_score"]) if item.get("rerank_score") is not None else None,
                    rerank_probability=(
                        float(item["rerank_probability"]) if item.get("rerank_probability") is not None else None
                    ),
                    retrieval_score=(
                        float(item["retrieval_score"])
                        if item.get("retrieval_score") is not None
                        else (float(item["score"]) if item.get("score") is not None else None)
                    ),
                    retrieval_sources=list(item.get("retrieval_sources") or []),
                    metadata=meta,
                )
            )
            continue

        # LangChain Document duck-typing
        if hasattr(item, "page_content") and not hasattr(item, "content"):
            meta = dict(getattr(item, "metadata", None) or {})
            page_content = str(getattr(item, "page_content", "") or "")
            parent_content = meta.get("parent_content")
            chosen_text = str(parent_content) if (use_parent and parent_content) else page_content
            chunk_id = str(meta.get("chunk_id") or f"lc:{idx}")
            doc_id = str(meta.get("doc_id") or chunk_id)
            source_system = str(meta.get("source_system") or "Unknown")
            title = str(meta.get("document_title") or meta.get("file_name") or doc_id)
            display_label = str(meta.get("citation_label") or f"{source_system} | {title}")
            sources.append(
                ContextSource(
                    citation_num=idx,
                    citation_id=f"[{idx}]",
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    parent_id=str(meta["parent_id"]) if meta.get("parent_id") else None,
                    source_system=source_system,
                    source_type=str(meta.get("source_type") or ""),
                    title=title,
                    display_label=display_label,
                    text=chosen_text.strip(),
                    child_content=page_content.strip(),
                    parent_content=str(parent_content).strip() if parent_content else None,
                    page_number=meta.get("page_number"),
                    total_pages=meta.get("total_pages"),
                    section_name=meta.get("section_name"),
                    client_name=meta.get("client_name"),
                    environment=meta.get("normalized_environment") or meta.get("environment"),
                    product_version=meta.get("product_version") or meta.get("fix_version"),
                    file_name=meta.get("file_name"),
                    file_path=meta.get("file_path"),
                    excerpt=_sanitize_preview(page_content, 240),
                    rerank_score=meta.get("rerank_score"),
                    rerank_probability=meta.get("rerank_probability"),
                    retrieval_score=meta.get("retrieval_score"),
                    retrieval_sources=list(meta.get("retrieval_sources") or []),
                    metadata=meta,
                )
            )
            continue

        # Step 6 RerankedPassage or Step 5 RetrievedPassage object
        meta = dict(getattr(item, "metadata", None) or {})
        cit = getattr(item, "citation", None)
        chunk_id = str(getattr(item, "chunk_id", f"passage:{idx}"))
        doc_id = str(getattr(item, "doc_id", chunk_id))
        parent_id = getattr(item, "parent_id", None)
        child_content = str(getattr(item, "content", "") or "")
        parent_content = getattr(item, "parent_content", None)
        chosen_text = str(parent_content) if (use_parent and parent_content) else child_content

        source_system = str(
            _extract_citation_field(cit, "source_system") or meta.get("source_system") or "Unknown"
        )
        source_type = str(_extract_citation_field(cit, "source_type") or meta.get("source_type") or "")
        title = str(
            _extract_citation_field(cit, "title")
            or meta.get("document_title")
            or meta.get("file_name")
            or doc_id
        )
        display_label = str(_extract_citation_field(cit, "display_label") or f"{source_system} | {title}")
        excerpt = str(_extract_citation_field(cit, "excerpt") or _sanitize_preview(child_content or chosen_text, 240))

        raw_rr_score = getattr(item, "rerank_score", None)
        raw_rr_prob = getattr(item, "rerank_probability", None)
        raw_ret_score = getattr(item, "retrieval_score", getattr(item, "score", None))

        sources.append(
            ContextSource(
                citation_num=idx,
                citation_id=f"[{idx}]",
                chunk_id=chunk_id,
                doc_id=doc_id,
                parent_id=str(parent_id) if parent_id else None,
                source_system=source_system,
                source_type=source_type,
                title=title,
                display_label=display_label,
                text=chosen_text.strip(),
                child_content=child_content.strip(),
                parent_content=str(parent_content).strip() if parent_content else None,
                reference_id=_extract_citation_field(cit, "reference_id"),
                page_number=_extract_citation_field(cit, "page_number", meta.get("page_number")),
                total_pages=_extract_citation_field(cit, "total_pages", meta.get("total_pages")),
                section_name=_extract_citation_field(cit, "section_name", meta.get("section_name")),
                client_name=_extract_citation_field(cit, "client_name", meta.get("client_name")),
                environment=_extract_citation_field(
                    cit, "environment", meta.get("normalized_environment") or meta.get("environment")
                ),
                product_version=_extract_citation_field(
                    cit, "product_version", meta.get("product_version") or meta.get("fix_version")
                ),
                file_name=_extract_citation_field(cit, "file_name", meta.get("file_name")),
                file_path=_extract_citation_field(cit, "file_path", meta.get("file_path")),
                excerpt=excerpt,
                rerank_score=float(raw_rr_score) if raw_rr_score is not None else None,
                rerank_probability=float(raw_rr_prob) if raw_rr_prob is not None else None,
                retrieval_score=float(raw_ret_score) if raw_ret_score is not None else None,
                retrieval_sources=list(getattr(item, "retrieval_sources", None) or []),
                metadata=meta,
            )
        )

    return sources


def format_grounded_context_block(
    sources: Sequence[ContextSource],
    max_chars_per_passage: int = DEFAULT_MAX_CHARS_PER_PASSAGE,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> tuple[str, list[ContextSource]]:
    """Build budgeted numbered ``[1]..[N]`` context blocks for the LLM user message.

    Returns ``(formatted_context, included_sources)``.
    """
    blocks: list[str] = []
    included: list[ContextSource] = []
    used_chars = 0

    for src in sources:
        header_parts = [f"chunk_id: {src.chunk_id}", f"source: {src.source_system}"]
        if src.rerank_probability is not None:
            header_parts.append(f"relevance: {src.rerank_probability:.4f}")
        if src.client_name:
            header_parts.append(f"client: {src.client_name}")
        if src.environment:
            header_parts.append(f"env: {src.environment}")
        if src.product_version:
            header_parts.append(f"version: {src.product_version}")

        # Surface cross-linked enterprise ticket IDs when present in metadata
        meta = src.metadata or {}
        for link_key, label in (
            ("linked_jira", "linked_jira"),
            ("linked_snow", "linked_snow"),
            ("linked_team_support", "linked_ts"),
        ):
            val = meta.get(link_key)
            if val:
                joined = ", ".join(str(v) for v in val) if isinstance(val, list) else str(val)
                if joined.strip():
                    header_parts.append(f"{label}: {joined.strip()}")

        body = src.text.strip()
        if max_chars_per_passage > 0 and len(body) > max_chars_per_passage:
            body = body[:max_chars_per_passage].rstrip() + "\n[...truncated]"

        block = f"### {src.citation_id} {src.display_label}\n({' | '.join(header_parts)})\n{body}"

        if blocks and max_context_chars > 0 and (used_chars + len(block) + 7) > max_context_chars:
            remaining = max_context_chars - used_chars - 240
            if remaining < 300:
                break
            trimmed_body = body[:remaining].rstrip() + "\n[...truncated for context budget]"
            block = f"### {src.citation_id} {src.display_label}\n({' | '.join(header_parts)})\n{trimmed_body}"
            blocks.append(block)
            included.append(src)
            break

        blocks.append(block)
        included.append(src)
        used_chars += len(block) + 7

    return "\n\n---\n\n".join(blocks), included


def build_grounded_messages(
    query: str,
    sources: Sequence[ContextSource],
    chat_history: Sequence[dict[str, str]] | None = None,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    max_chars_per_passage: int = DEFAULT_MAX_CHARS_PER_PASSAGE,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    max_history_turns: int = DEFAULT_MAX_HISTORY_TURNS,
) -> tuple[list[dict[str, str]], list[ContextSource]]:
    """Construct OpenAI-format ``messages`` list with system rules, bounded history, and cited context."""
    context_text, included_sources = format_grounded_context_block(
        sources=sources,
        max_chars_per_passage=max_chars_per_passage,
        max_context_chars=max_context_chars,
    )

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt.strip()}]

    if chat_history and max_history_turns > 0:
        max_msgs = max_history_turns * 2
        recent = [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in chat_history[-max_msgs:]
            if isinstance(m, dict) and m.get("role") in ("user", "assistant") and str(m.get("content", "")).strip()
        ]
        messages.extend(recent)

    valid_tag_range = f"[1] through [{len(included_sources)}]" if included_sources else "none"
    user_content = (
        f"Context Passages (valid citation tags: {valid_tag_range}):\n\n"
        f"{context_text}\n\n"
        f"---\n\n"
        f"User Question:\n{query.strip()}\n\n"
        f"Answer strictly from the Context Passages above and cite sources inline (e.g., [1], [2])."
    )
    messages.append({"role": "user", "content": user_content})
    return messages, included_sources


def extract_cited_numbers(answer_text: str) -> list[int]:
    """Extract all inline numeric citation references in order of appearance.

    Supports ``[1]``, ``[1][2]``, ``[1, 2]``, ``[1; 3]``, and ranges like ``[1-3]``.
    """
    cited: list[int] = []
    for match in _CITATION_BRACKET_RE.finditer(answer_text or ""):
        inner = match.group(1)
        for token in re.split(r"[,;]", inner):
            part = token.strip()
            if not part:
                continue
            if "-" in part:
                bounds = [b.strip() for b in part.split("-", 1)]
                if len(bounds) == 2 and bounds[0].isdigit() and bounds[1].isdigit():
                    lo, hi = int(bounds[0]), int(bounds[1])
                    if 0 < lo <= hi and (hi - lo) <= 20:
                        cited.extend(range(lo, hi + 1))
            elif part.isdigit():
                num = int(part)
                if num > 0:
                    cited.append(num)
    return cited


def _detect_abstention(answer_text: str) -> bool:
    lower = (answer_text or "").lower()
    return any(marker in lower for marker in _ABSTENTION_MARKERS)


def verify_citations(
    answer_text: str,
    sources: Sequence[ContextSource],
    abstained: bool | None = None,
) -> tuple[list[VerifiedCitation], list[VerifiedCitation], CitationVerification]:
    """Verify inline citations in *answer_text* against the provided *sources*."""
    raw_nums = extract_cited_numbers(answer_text)
    source_by_num = {src.citation_num: src for src in sources}

    mention_counts: dict[int, int] = {}
    ordered_valid_nums: list[int] = []
    invalid_nums: list[int] = []

    for num in raw_nums:
        if num in source_by_num:
            mention_counts[num] = mention_counts.get(num, 0) + 1
            if num not in ordered_valid_nums:
                ordered_valid_nums.append(num)
        else:
            if num not in invalid_nums:
                invalid_nums.append(num)

    all_citations: list[VerifiedCitation] = []
    verified_by_num: dict[int, VerifiedCitation] = {}

    for src in sources:
        count = mention_counts.get(src.citation_num, 0)
        vc = VerifiedCitation(
            citation_id=src.citation_id,
            citation_num=src.citation_num,
            chunk_id=src.chunk_id,
            doc_id=src.doc_id,
            parent_id=src.parent_id,
            source_system=src.source_system,
            source_type=src.source_type,
            title=src.title,
            display_label=src.display_label,
            reference_id=src.reference_id,
            page_number=src.page_number,
            total_pages=src.total_pages,
            section_name=src.section_name,
            client_name=src.client_name,
            environment=src.environment,
            product_version=src.product_version,
            file_name=src.file_name,
            file_path=src.file_path,
            excerpt=src.excerpt,
            rerank_probability=src.rerank_probability,
            retrieval_score=src.retrieval_score,
            cited_in_answer=(count > 0),
            mention_count=count,
        )
        all_citations.append(vc)
        verified_by_num[src.citation_num] = vc

    verified_citations = [verified_by_num[n] for n in ordered_valid_nums]
    cited_ids = [f"[{n}]" for n in ordered_valid_nums]
    invalid_ids = [f"[{n}]" for n in invalid_nums]
    uncited_ids = [src.citation_id for src in sources if src.citation_num not in mention_counts]

    is_abstained = abstained if abstained is not None else _detect_abstention(answer_text)
    warnings: list[str] = []
    if invalid_ids:
        warnings.append(
            f"Answer referenced non-existent citation tag(s): {', '.join(invalid_ids)} "
            f"(only [1]..[{len(sources)}] were provided)."
        )
    if not ordered_valid_nums and not is_abstained and sources:
        warnings.append(
            "Answer did not include any inline citation tags ([1]..[N]) despite having retrieved context."
        )

    is_grounded = (not invalid_ids) and (bool(ordered_valid_nums) or is_abstained)
    coverage = (len(ordered_valid_nums) / len(sources)) if sources else 0.0

    verification = CitationVerification(
        cited_ids=cited_ids,
        invalid_citation_ids=invalid_ids,
        uncited_context_ids=uncited_ids,
        total_context_sources=len(sources),
        valid_cited_count=len(ordered_valid_nums),
        citation_coverage_ratio=round(coverage, 4),
        is_grounded=is_grounded,
        grounding_warnings=warnings,
    )
    return verified_citations, all_citations, verification


# ---------------------------------------------------------------------------
# Core Grounded LLM Service
# ---------------------------------------------------------------------------


class GroundedLLMService:
    """Enterprise Grounded Answer Generation & Citation Verification Service (Step 7)."""

    def __init__(
        self,
        backend: LLMBackend = "auto",
        model: str | None = None,
        api_key: str | None = None,
        env_path: str | Path = DEFAULT_ENV_PATH,
        base_url: str | None = None,
        provider: str | None = None,
        azure_endpoint: str | None = None,
        azure_deployment: str | None = None,
        azure_api_version: str | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        max_chars_per_passage: int = DEFAULT_MAX_CHARS_PER_PASSAGE,
        max_history_turns: int = DEFAULT_MAX_HISTORY_TURNS,
        min_rerank_probability: float | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        fallback_to_extractive: bool = False,
        timeout_sec: float = 120.0,
        max_retries: int = 3,
        retry_backoff_sec: float = 2.0,
    ) -> None:
        self.env_path = Path(env_path)
        dotenv_values = load_dotenv(self.env_path)

        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.max_context_chars = int(max_context_chars)
        self.max_chars_per_passage = int(max_chars_per_passage)
        self.max_history_turns = int(max_history_turns)
        self.min_rerank_probability = min_rerank_probability
        self.system_prompt = system_prompt
        self.fallback_to_extractive = bool(fallback_to_extractive)
        self.timeout_sec = float(timeout_sec)
        self.max_retries = int(max_retries)
        self.retry_backoff_sec = float(retry_backoff_sec)
        self.provider = provider

        az_ep, _ = _resolve_env_value(AZURE_ENDPOINT_KEYS, dotenv_values, azure_endpoint)
        az_key, _ = _resolve_env_value(AZURE_KEY_KEYS, dotenv_values, api_key if backend == "azure_openai" else None)
        az_dep, _ = _resolve_env_value(AZURE_DEPLOYMENT_KEYS, dotenv_values, azure_deployment or model)
        az_ver, _ = _resolve_env_value(("AZURE_OPENAI_API_VERSION",), dotenv_values, azure_api_version)
        oai_key, _ = _resolve_env_value(OPENAI_TOKEN_KEYS, dotenv_values, api_key if backend == "openai_compatible" else None)
        hf_key, _ = _resolve_env_value(HF_TOKEN_KEYS, dotenv_values, api_key if backend == "hf_router" else None)

        resolved_backend: str = backend
        if backend == "auto":
            if az_ep and az_key and az_dep:
                resolved_backend = "azure_openai"
            elif oai_key:
                resolved_backend = "openai_compatible"
            elif hf_key:
                resolved_backend = "hf_router"
            elif self.fallback_to_extractive:
                resolved_backend = "extractive"
            else:
                raise ValueError(
                    "No LLM credentials detected for --backend auto. Configure one of:\n"
                    "  1. Azure OpenAI: AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT in .env\n"
                    "  2. Hugging Face Router (Llama 3 70B): HUGGINGFACEHUB_API_TOKEN in .env\n"
                    "  3. OpenAI / Groq / vLLM: OPENAI_API_KEY (and optional --base-url)\n"
                    "  4. Local Ollama: --backend ollama --model llama3.1:8b\n"
                    "  5. Offline test mode: --backend extractive"
                )

        self.backend: str = resolved_backend
        self.api_key: str | None = None
        self.azure_api_version: str = az_ver or DEFAULT_AZURE_API_VERSION

        if resolved_backend == "hf_router":
            self.api_key = api_key or hf_key
            if not self.api_key:
                raise ValueError(
                    "Hugging Face token is required for backend='hf_router'. "
                    "Set HUGGINGFACEHUB_API_TOKEN (or HF_TOKEN) in .env."
                )
            self.model = model or os.environ.get("HF_LLM_MODEL") or dotenv_values.get("HF_LLM_MODEL") or DEFAULT_HF_MODEL
            self.endpoint = base_url or DEFAULT_HF_ROUTER_URL

        elif resolved_backend == "azure_openai":
            self.api_key = api_key or az_key
            if not az_ep or not self.api_key or not az_dep:
                raise ValueError(
                    "Azure OpenAI requires AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, and "
                    "AZURE_OPENAI_DEPLOYMENT (or --azure-endpoint / --azure-deployment)."
                )
            self.model = az_dep
            clean_ep = az_ep.rstrip("/")
            if "/chat/completions" in clean_ep:
                self.endpoint = clean_ep
            else:
                quoted_dep = urllib.parse.quote(az_dep, safe="")
                self.endpoint = (
                    f"{clean_ep}/openai/deployments/{quoted_dep}/chat/completions"
                    f"?api-version={urllib.parse.quote(self.azure_api_version, safe='')}"
                )

        elif resolved_backend == "openai_compatible":
            self.api_key = api_key or oai_key
            self.model = model or os.environ.get("OPENAI_MODEL") or dotenv_values.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
            env_base = os.environ.get("OPENAI_BASE_URL") or dotenv_values.get("OPENAI_BASE_URL")
            resolved_url = base_url or env_base or DEFAULT_OPENAI_URL
            if not resolved_url.rstrip("/").endswith("/chat/completions"):
                resolved_url = resolved_url.rstrip("/") + "/chat/completions"
            self.endpoint = resolved_url

        elif resolved_backend == "ollama":
            self.api_key = api_key
            self.model = model or os.environ.get("OLLAMA_MODEL") or dotenv_values.get("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL
            env_ollama = os.environ.get("OLLAMA_BASE_URL") or dotenv_values.get("OLLAMA_BASE_URL")
            resolved_url = base_url or env_ollama or DEFAULT_OLLAMA_URL
            if not resolved_url.rstrip("/").endswith("/chat/completions"):
                resolved_url = resolved_url.rstrip("/") + "/v1/chat/completions"
            self.endpoint = resolved_url

        elif resolved_backend == "extractive":
            self.model = model or "extractive-grounded-v1"
            self.endpoint = "local://extractive"
        else:
            raise ValueError(f"Unsupported LLM backend: {resolved_backend}")

    def _effective_model_name(self) -> str:
        if self.backend == "hf_router" and self.provider and ":" not in self.model:
            return f"{self.model}:{self.provider}"
        return self.model

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.backend == "azure_openai":
            assert self.api_key is not None
            headers["api-key"] = self.api_key
        elif self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _build_chat_payload(
        self,
        messages: list[dict[str, str]],
        stream: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "messages": messages,
            "temperature": self.temperature if temperature is None else float(temperature),
            "max_tokens": self.max_tokens if max_tokens is None else int(max_tokens),
            "stream": stream,
        }
        if self.backend != "azure_openai":
            payload["model"] = self._effective_model_name()
        return payload

    def _format_http_error_hint(self, status: int) -> str:
        if status == 401:
            return " Verify your API key/token in .env."
        if status == 402:
            return (
                " Hugging Face Inference Provider credits are exhausted for this account. "
                "Add HF credits, switch to --backend azure_openai / ollama / openai_compatible, "
                "or pass --fallback-extractive for offline grounded testing."
            )
        if status == 403:
            return " Ensure your token has inference/chat-completion permissions for this model."
        if status in (400, 404):
            return " Check --model, --provider, or Azure deployment/api-version settings."
        return ""

    def _call_chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> tuple[str, TokenUsage, str | None]:
        headers = self._build_headers()
        payload = self._build_chat_payload(
            messages=messages,
            stream=False,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        body = json.dumps(payload).encode("utf-8")
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 2):
            req = urllib.request.Request(url=self.endpoint, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                choices = raw.get("choices") or []
                if not choices:
                    raise LLMAPIError(f"Empty 'choices' returned from {self.endpoint}")
                choice0 = choices[0]
                msg = choice0.get("message") or {}
                content = str(msg.get("content") or "").strip()
                finish_reason = choice0.get("finish_reason")
                usage_raw = raw.get("usage") or {}
                usage = TokenUsage(
                    prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
                    completion_tokens=int(usage_raw.get("completion_tokens") or 0),
                    total_tokens=int(usage_raw.get("total_tokens") or 0),
                )
                return content, usage, str(finish_reason) if finish_reason is not None else None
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
                        "LLM HTTP %d from %s (attempt %d/%d). Retrying in %.1fs...",
                        status,
                        self.endpoint,
                        attempt,
                        self.max_retries + 1,
                        sleep_s,
                    )
                    time.sleep(sleep_s)
                    last_error = exc
                    continue
                raise LLMAPIError(
                    f"LLM API HTTP {status} from {self.endpoint}: {err_body or exc.reason}."
                    f"{self._format_http_error_hint(status)}",
                    status_code=status,
                ) from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt <= self.max_retries:
                    sleep_s = self.retry_backoff_sec * (2 ** (attempt - 1))
                    logger.warning(
                        "Network error calling %s (attempt %d/%d): %s. Retrying in %.1fs...",
                        self.endpoint,
                        attempt,
                        self.max_retries + 1,
                        exc,
                        sleep_s,
                    )
                    time.sleep(sleep_s)
                    last_error = exc
                    continue
                raise LLMAPIError(f"Network error calling {self.endpoint}: {exc}") from exc

        raise LLMAPIError(f"LLM completion failed: {last_error}")

    def _stream_chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[tuple[str, TokenUsage | None, str | None]]:
        """Stream SSE token deltas from OpenAI/HF/Azure/Ollama ``/chat/completions``."""
        headers = self._build_headers()
        headers["Accept"] = "text/event-stream"
        payload = self._build_chat_payload(
            messages=messages,
            stream=True,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url=self.endpoint, data=body, headers=headers, method="POST")

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[len("data:") :].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    usage_obj: TokenUsage | None = None
                    if isinstance(chunk.get("usage"), dict):
                        u = chunk["usage"]
                        usage_obj = TokenUsage(
                            prompt_tokens=int(u.get("prompt_tokens") or 0),
                            completion_tokens=int(u.get("completion_tokens") or 0),
                            total_tokens=int(u.get("total_tokens") or 0),
                        )

                    choices = chunk.get("choices") or []
                    if not choices:
                        if usage_obj is not None:
                            yield "", usage_obj, None
                        continue
                    choice0 = choices[0]
                    delta_text = str((choice0.get("delta") or {}).get("content") or "")
                    finish_reason = choice0.get("finish_reason")
                    yield delta_text, usage_obj, str(finish_reason) if finish_reason is not None else None
        except urllib.error.HTTPError as exc:
            status = exc.code
            try:
                err_body = exc.read().decode("utf-8", errors="replace").strip()
            except Exception:
                err_body = ""
            raise LLMAPIError(
                f"LLM Streaming HTTP {status} from {self.endpoint}: {err_body or exc.reason}."
                f"{self._format_http_error_hint(status)}",
                status_code=status,
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LLMAPIError(f"Network error streaming from {self.endpoint}: {exc}") from exc

    # ------------------------------------------------------------------
    # Deterministic Extractive Fallback & Abstention Builder
    # ------------------------------------------------------------------

    @staticmethod
    def _build_extractive_answer(query: str, sources: Sequence[ContextSource]) -> str:
        """Synthesize a clean, strictly grounded extractive summary with inline citations."""
        if not sources:
            return (
                "I do not have enough verified information in the FIS Asset Finance knowledge base "
                f"to answer: \"{query}\"."
            )
        lines = [
            f"Based on the top retrieved FIS Asset Finance sources for \"{query}\":"
        ]
        for src in sources[:3]:
            snippet_source = src.child_content or src.text
            # Remove redundant leading [Source: ...] header lines if present in child chunk
            cleaned_lines = [
                ln.strip()
                for ln in snippet_source.splitlines()
                if ln.strip() and not ln.strip().startswith("[Source:")
            ]
            excerpt = _sanitize_preview(" ".join(cleaned_lines), max_chars=360)
            lines.append(f"- **{src.title}** ({src.source_system}): {excerpt} {src.citation_id}")
        return "\n".join(lines)

    def _build_abstention_response(
        self,
        query: str,
        sources: Sequence[ContextSource],
        reason: str,
        t_total: float,
    ) -> GenerationResponse:
        answer = (
            "I do not have enough verified information in the FIS Asset Finance knowledge base "
            f"to answer this question reliably ({reason}). "
            "Please refine your query, check metadata filters, or verify that the relevant document/ticket is indexed."
        )
        t_ver = time.perf_counter()
        verified, all_cits, verification = verify_citations(answer, sources, abstained=True)
        ver_ms = (time.perf_counter() - t_ver) * 1000.0
        latency = GenerationLatency(
            citation_verify_ms=ver_ms,
            total_ms=(time.perf_counter() - t_total) * 1000.0,
        )
        return GenerationResponse(
            query=query,
            answer=answer,
            abstained=True,
            model=self.model,
            backend=self.backend,
            endpoint=self.endpoint,
            verified_citations=verified,
            all_citations=all_cits,
            verification=verification,
            usage=TokenUsage(),
            latency=latency,
            finish_reason="abstained",
        )

    # ------------------------------------------------------------------
    # Public Generation, Streaming & Query Rewrite APIs
    # ------------------------------------------------------------------

    def rewrite_followup_query(
        self,
        query: str,
        chat_history: Sequence[dict[str, str]] | None,
    ) -> str:
        """Rewrite a conversational follow-up question into a standalone query for Step 5 retrieval."""
        cleaned = (query or "").strip()
        if not cleaned or not chat_history or self.backend == "extractive":
            return cleaned

        recent = [
            f"{m['role'].capitalize()}: {str(m['content']).strip()}"
            for m in chat_history[-(self.max_history_turns * 2) :]
            if isinstance(m, dict) and m.get("role") in ("user", "assistant") and str(m.get("content", "")).strip()
        ]
        if not recent:
            return cleaned

        messages = [
            {"role": "system", "content": DEFAULT_QUERY_REWRITE_PROMPT},
            {
                "role": "user",
                "content": (
                    "Conversation History:\n"
                    + "\n".join(recent)
                    + f"\n\nLatest Follow-up Question:\n{cleaned}\n\nStandalone Query:"
                ),
            },
        ]
        try:
            rewritten, _, _ = self._call_chat_completion(messages, temperature=0.0, max_tokens=128)
            first_line = rewritten.splitlines()[0].strip().strip('"').strip("'")
            return first_line or cleaned
        except Exception as exc:
            logger.warning("Query rewrite failed (%s); falling back to original query.", exc)
            return cleaned

    def generate(
        self,
        query: str,
        passages: Any,
        chat_history: Sequence[dict[str, str]] | None = None,
        use_parent: bool = True,
        max_passages: int | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        min_rerank_probability: float | None = None,
        include_prompt_in_response: bool = False,
    ) -> GenerationResponse:
        """Generate a strictly grounded answer with verified inline citations from Step 6 passages."""
        t_total = time.perf_counter()
        cleaned_query = (query or "").strip()

        t_prompt = time.perf_counter()
        sources = normalize_context_sources(
            passages_input=passages,
            use_parent=use_parent,
            max_passages=max_passages,
        )
        eff_min_prob = (
            min_rerank_probability if min_rerank_probability is not None else self.min_rerank_probability
        )
        if not sources:
            return self._build_abstention_response(
                query=cleaned_query,
                sources=[],
                reason="no matching context passages were retrieved",
                t_total=t_total,
            )

        if eff_min_prob is not None:
            scored_probs = [s.rerank_probability for s in sources if s.rerank_probability is not None]
            if scored_probs and max(scored_probs) < eff_min_prob:
                return self._build_abstention_response(
                    query=cleaned_query,
                    sources=sources,
                    reason=(
                        f"top passage relevance ({max(scored_probs):.4f}) was below "
                        f"confidence threshold ({eff_min_prob:.4f})"
                    ),
                    t_total=t_total,
                )

        messages, included_sources = build_grounded_messages(
            query=cleaned_query,
            sources=sources,
            chat_history=chat_history,
            system_prompt=self.system_prompt,
            max_chars_per_passage=self.max_chars_per_passage,
            max_context_chars=self.max_context_chars,
            max_history_turns=self.max_history_turns,
        )
        prompt_build_ms = (time.perf_counter() - t_prompt) * 1000.0

        t_llm = time.perf_counter()
        is_extractive = False
        fallback_reason: str | None = None
        eff_backend = self.backend
        eff_model = self._effective_model_name()

        if self.backend == "extractive":
            answer_text = self._build_extractive_answer(cleaned_query, included_sources)
            usage = TokenUsage(
                prompt_tokens=sum(len(m["content"]) // 4 for m in messages),
                completion_tokens=len(answer_text) // 4,
                total_tokens=(sum(len(m["content"]) // 4 for m in messages) + len(answer_text) // 4),
            )
            finish_reason = "extractive"
            is_extractive = True
        else:
            try:
                answer_text, usage, finish_reason = self._call_chat_completion(
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except LLMAPIError as exc:
                if not self.fallback_to_extractive:
                    raise
                logger.warning("LLM API call failed (%s); falling back to grounded extractive summary.", exc)
                answer_text = self._build_extractive_answer(cleaned_query, included_sources)
                usage = TokenUsage()
                finish_reason = "extractive_fallback"
                is_extractive = True
                fallback_reason = str(exc)
                eff_backend = f"{self.backend}->extractive"

        llm_total_ms = (time.perf_counter() - t_llm) * 1000.0

        t_ver = time.perf_counter()
        abstained = _detect_abstention(answer_text)
        verified_cits, all_cits, verification = verify_citations(
            answer_text=answer_text,
            sources=included_sources,
            abstained=abstained,
        )
        verify_ms = (time.perf_counter() - t_ver) * 1000.0

        latency = GenerationLatency(
            prompt_build_ms=prompt_build_ms,
            llm_ttft_ms=llm_total_ms,
            llm_total_ms=llm_total_ms,
            citation_verify_ms=verify_ms,
            total_ms=(time.perf_counter() - t_total) * 1000.0,
        )

        return GenerationResponse(
            query=cleaned_query,
            answer=answer_text,
            abstained=abstained,
            model=eff_model,
            backend=eff_backend,
            endpoint=self.endpoint,
            verified_citations=verified_cits,
            all_citations=all_cits,
            verification=verification,
            usage=usage,
            latency=latency,
            finish_reason=finish_reason,
            is_extractive_fallback=is_extractive,
            fallback_reason=fallback_reason,
            prompt_messages=messages if include_prompt_in_response else None,
        )

    def generate_stream(
        self,
        query: str,
        passages: Any,
        chat_history: Sequence[dict[str, str]] | None = None,
        use_parent: bool = True,
        max_passages: int | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        min_rerank_probability: float | None = None,
        include_prompt_in_response: bool = False,
    ) -> Iterator[StreamEvent]:
        """Stream token deltas via ``StreamEvent(type='token')`` and end with ``StreamEvent(type='final')``."""
        t_total = time.perf_counter()
        cleaned_query = (query or "").strip()

        t_prompt = time.perf_counter()
        sources = normalize_context_sources(
            passages_input=passages,
            use_parent=use_parent,
            max_passages=max_passages,
        )
        eff_min_prob = (
            min_rerank_probability if min_rerank_probability is not None else self.min_rerank_probability
        )
        if not sources:
            resp = self._build_abstention_response(
                query=cleaned_query,
                sources=[],
                reason="no matching context passages were retrieved",
                t_total=t_total,
            )
            yield StreamEvent(type="token", delta=resp.answer)
            yield StreamEvent(type="final", response=resp)
            return

        if eff_min_prob is not None:
            scored_probs = [s.rerank_probability for s in sources if s.rerank_probability is not None]
            if scored_probs and max(scored_probs) < eff_min_prob:
                resp = self._build_abstention_response(
                    query=cleaned_query,
                    sources=sources,
                    reason=(
                        f"top passage relevance ({max(scored_probs):.4f}) was below "
                        f"confidence threshold ({eff_min_prob:.4f})"
                    ),
                    t_total=t_total,
                )
                yield StreamEvent(type="token", delta=resp.answer)
                yield StreamEvent(type="final", response=resp)
                return

        messages, included_sources = build_grounded_messages(
            query=cleaned_query,
            sources=sources,
            chat_history=chat_history,
            system_prompt=self.system_prompt,
            max_chars_per_passage=self.max_chars_per_passage,
            max_context_chars=self.max_context_chars,
            max_history_turns=self.max_history_turns,
        )
        prompt_build_ms = (time.perf_counter() - t_prompt) * 1000.0

        t_llm = time.perf_counter()
        ttft_ms: float | None = None
        chunks: list[str] = []
        usage = TokenUsage()
        finish_reason: str | None = None
        is_extractive = False
        fallback_reason: str | None = None
        eff_backend = self.backend
        eff_model = self._effective_model_name()

        if self.backend == "extractive":
            answer_text = self._build_extractive_answer(cleaned_query, included_sources)
            ttft_ms = (time.perf_counter() - t_llm) * 1000.0
            yield StreamEvent(type="token", delta=answer_text)
            chunks.append(answer_text)
            finish_reason = "extractive"
            is_extractive = True
        else:
            try:
                for delta, chunk_usage, chunk_finish in self._stream_chat_completion(
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                ):
                    if delta:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t_llm) * 1000.0
                        chunks.append(delta)
                        yield StreamEvent(type="token", delta=delta)
                    if chunk_usage is not None:
                        usage = chunk_usage
                    if chunk_finish is not None:
                        finish_reason = chunk_finish
            except LLMAPIError as exc:
                if not self.fallback_to_extractive:
                    raise
                logger.warning("LLM streaming failed (%s); falling back to grounded extractive summary.", exc)
                fallback_text = self._build_extractive_answer(cleaned_query, included_sources)
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t_llm) * 1000.0
                chunks = [fallback_text]
                yield StreamEvent(type="token", delta=fallback_text)
                finish_reason = "extractive_fallback"
                is_extractive = True
                fallback_reason = str(exc)
                eff_backend = f"{self.backend}->extractive"

        llm_total_ms = (time.perf_counter() - t_llm) * 1000.0
        answer_text = "".join(chunks).strip()

        t_ver = time.perf_counter()
        abstained = _detect_abstention(answer_text)
        verified_cits, all_cits, verification = verify_citations(
            answer_text=answer_text,
            sources=included_sources,
            abstained=abstained,
        )
        verify_ms = (time.perf_counter() - t_ver) * 1000.0

        latency = GenerationLatency(
            prompt_build_ms=prompt_build_ms,
            llm_ttft_ms=ttft_ms if ttft_ms is not None else llm_total_ms,
            llm_total_ms=llm_total_ms,
            citation_verify_ms=verify_ms,
            total_ms=(time.perf_counter() - t_total) * 1000.0,
        )

        final_resp = GenerationResponse(
            query=cleaned_query,
            answer=answer_text,
            abstained=abstained,
            model=eff_model,
            backend=eff_backend,
            endpoint=self.endpoint,
            verified_citations=verified_cits,
            all_citations=all_cits,
            verification=verification,
            usage=usage,
            latency=latency,
            finish_reason=finish_reason,
            is_extractive_fallback=is_extractive,
            fallback_reason=fallback_reason,
            prompt_messages=messages if include_prompt_in_response else None,
        )
        yield StreamEvent(type="final", response=final_resp)

    def answer_question(
        self,
        query: str,
        retriever: Any,
        reranker: Any,
        retrieve_top_k: int = DEFAULT_RETRIEVE_TOP_K,
        rerank_top_n: int = DEFAULT_RERANK_TOP_N,
        mode: str = "hybrid",
        fusion_method: str = "rrf",
        filters: dict[str, Any] | None = None,
        chat_history: Sequence[dict[str, str]] | None = None,
        rewrite_followup: bool = False,
        use_parent: bool = True,
        stream: bool = False,
    ) -> tuple[Any, Any, GenerationResponse]:
        """Run full Step 5 (Retrieve) -> Step 6 (Rerank) -> Step 7 (Generate) pipeline."""
        search_query = (
            self.rewrite_followup_query(query, chat_history)
            if (rewrite_followup and chat_history)
            else query
        )
        retrieval_resp, rerank_resp = reranker.retrieve_and_rerank(
            retriever=retriever,
            query=search_query,
            retrieve_top_k=retrieve_top_k,
            rerank_top_n=rerank_top_n,
            mode=mode,
            fusion_method=fusion_method,
            filters=filters,
            deduplicate_parents=True,
        )
        if stream:
            final_gen: GenerationResponse | None = None
            for ev in self.generate_stream(
                query=query,
                passages=rerank_resp,
                chat_history=chat_history,
                use_parent=use_parent,
            ):
                if ev.type == "token":
                    sys.stdout.write(ev.delta)
                    sys.stdout.flush()
                elif ev.type == "final":
                    final_gen = ev.response
            sys.stdout.write("\n")
            sys.stdout.flush()
            assert final_gen is not None
            return retrieval_resp, rerank_resp, final_gen

        gen_resp = self.generate(
            query=query,
            passages=rerank_resp,
            chat_history=chat_history,
            use_parent=use_parent,
        )
        return retrieval_resp, rerank_resp, gen_resp


# ---------------------------------------------------------------------------
# Logging & CLI
# ---------------------------------------------------------------------------


def _create_run_log_path(log_dir: Path) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    base_name = f"llm_service_{now.strftime('%Y-%m-%d_%H-%M-%S')}"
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


def _log_generation_response(
    response: GenerationResponse,
    retrieval_resp: Any | None = None,
    rerank_resp: Any | None = None,
    already_streamed: bool = False,
) -> None:
    stage_parts: list[str] = []
    if retrieval_resp is not None and hasattr(retrieval_resp, "latency"):
        stage_parts.append(f"retrieve={retrieval_resp.latency.total_ms:.1f}ms")
    if rerank_resp is not None and hasattr(rerank_resp, "latency"):
        stage_parts.append(f"rerank={rerank_resp.latency.total_ms:.1f}ms")
    stage_parts.append(
        f"llm={response.latency.llm_total_ms:.1f}ms (ttft={response.latency.llm_ttft_ms:.1f}ms)"
    )

    logger.info(
        "Query: %r | backend=%s | model=%s | grounded=%s | abstained=%s | citations=%d/%d | tokens=%d (%d+%d)",
        response.query,
        response.backend,
        response.model,
        response.verification.is_grounded,
        response.abstained,
        response.verification.valid_cited_count,
        response.verification.total_context_sources,
        response.usage.total_tokens,
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
    )
    logger.info("Latency: %s", " | ".join(stage_parts))

    if response.verification.grounding_warnings:
        for warn in response.verification.grounding_warnings:
            logger.warning("Grounding warning: %s", warn)

    if not already_streamed:
        logger.info("\n--- Grounded Answer ---\n%s", response.answer)

    cits_to_log = response.verified_citations or response.all_citations
    if cits_to_log:
        heading = "Verified Citations" if response.verified_citations else "Context Sources (Uncited)"
        logger.info("%s:", heading)
        for cit in cits_to_log:
            prob_str = f"prob={cit.rerank_probability:.4f}" if cit.rerank_probability is not None else "prob=-"
            logger.info(
                "  %s | %s | mentions=%d | %s",
                cit.citation_id,
                prob_str,
                cit.mention_count,
                cit.display_label,
            )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Step 7 Grounded LLM Answer Generation & Citation Verification Service "
            "(Llama 3 70B / Azure OpenAI / OpenAI / Ollama / Extractive) for FIS Asset Finance RAG."
        )
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Single question to answer (runs Step 5 retrieve -> Step 6 rerank -> Step 7 generate).",
    )
    parser.add_argument(
        "--queries-file",
        type=Path,
        default=None,
        help="Path to a UTF-8 text file with one question per line for batch generation.",
    )
    parser.add_argument(
        "--input-json",
        type=Path,
        default=None,
        help=(
            "Path to a Step 6 reranker JSON file (or Step 5 retriever JSON file). "
            "Generates a grounded answer offline from those passages without loading FAISS/ONNX."
        ),
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Launch an interactive multi-turn grounded Q&A REPL (keeps Step 5 + Step 6 loaded).",
    )

    # Step 7 LLM options
    parser.add_argument(
        "--backend",
        choices=["auto", "hf_router", "azure_openai", "openai_compatible", "ollama", "extractive"],
        default="auto",
        help="LLM backend (default: auto-detect from .env: azure_openai -> openai -> hf_router).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            f"LLM model ID or Azure deployment name (defaults: {DEFAULT_HF_MODEL} for hf_router, "
            f"{DEFAULT_OPENAI_MODEL} for openai_compatible, {DEFAULT_OLLAMA_MODEL} for ollama)."
        ),
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="Optional Hugging Face Router provider suffix (e.g., together, novita, groq, cerebras).",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Optional custom OpenAI-compatible chat completions URL (e.g., http://localhost:11434/v1/chat/completions).",
    )
    parser.add_argument(
        "--azure-endpoint",
        type=str,
        default=None,
        help="Azure OpenAI resource endpoint (or set AZURE_OPENAI_ENDPOINT in .env).",
    )
    parser.add_argument(
        "--azure-deployment",
        type=str,
        default=None,
        help="Azure OpenAI deployment name (or set AZURE_OPENAI_DEPLOYMENT in .env).",
    )
    parser.add_argument(
        "--azure-api-version",
        type=str,
        default=None,
        help=f"Azure OpenAI API version (default: {DEFAULT_AZURE_API_VERSION}).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"Sampling temperature (default: {DEFAULT_TEMPERATURE} for high factual faithfulness).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Maximum completion tokens (default: {DEFAULT_MAX_TOKENS}).",
    )
    parser.add_argument(
        "--max-context-chars",
        type=int,
        default=DEFAULT_MAX_CONTEXT_CHARS,
        help=f"Total character budget for numbered context passages (default: {DEFAULT_MAX_CONTEXT_CHARS}).",
    )
    parser.add_argument(
        "--max-chars-per-passage",
        type=int,
        default=DEFAULT_MAX_CHARS_PER_PASSAGE,
        help=f"Per-passage character cap before truncation (default: {DEFAULT_MAX_CHARS_PER_PASSAGE}).",
    )
    parser.add_argument(
        "--min-rerank-prob",
        type=float,
        default=None,
        help="Optional minimum top reranker probability to attempt generation (abstains if below).",
    )
    parser.add_argument(
        "--use-child-context",
        action="store_true",
        help="Send compact child chunks instead of expanded parent_content to the LLM.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream answer tokens live to stdout via SSE.",
    )
    parser.add_argument(
        "--fallback-extractive",
        action="store_true",
        help="Fall back to deterministic grounded extractive summary if the LLM API returns an error (e.g., HTTP 402).",
    )
    parser.add_argument(
        "--show-prompt",
        action="store_true",
        help="Include full grounded prompt messages in JSON output for inspection.",
    )

    # Step 5 + Step 6 pass-through options
    parser.add_argument(
        "--retrieve-top-k",
        type=int,
        default=DEFAULT_RETRIEVE_TOP_K,
        help=f"Candidate pool fetched from Step 5 HybridRetriever (default: {DEFAULT_RETRIEVE_TOP_K}).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=DEFAULT_RERANK_TOP_N,
        help=f"Top reranked passages passed from Step 6 to the LLM (default: {DEFAULT_RERANK_TOP_N}).",
    )
    parser.add_argument(
        "--reranker-model",
        type=str,
        default="BAAI/bge-reranker-base",
        help="Step 6 cross-encoder model ID (default: BAAI/bge-reranker-base).",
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
        help="Step 5 retrieval mode (default: hybrid).",
    )
    parser.add_argument(
        "--fusion",
        choices=["rrf", "weighted_sum"],
        default="rrf",
        help="Step 5 fusion algorithm (default: rrf).",
    )
    parser.add_argument(
        "--filter-source",
        action="append",
        default=None,
        help="Filter by source_system (Confluence, JIRA, SNOW, Sharepoint, TeamSupport).",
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
        help=f"Path to .env file with API credentials (default: {DEFAULT_ENV_PATH}).",
    )

    # Output & logging options
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write full generation JSON results (answer, verified citations, telemetry).",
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
                    "(type a question at 'Ask>', 'reset' to clear history, or 'exit' to quit)."
                )
            else:
                raise ValueError(
                    "Provide --query \"...\", --queries-file <path>, --input-json <path>, or --interactive."
                )

        llm_service = GroundedLLMService(
            backend=args.backend,
            model=args.model,
            env_path=args.env_file,
            base_url=args.base_url,
            provider=args.provider,
            azure_endpoint=args.azure_endpoint,
            azure_deployment=args.azure_deployment,
            azure_api_version=args.azure_api_version,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_context_chars=args.max_context_chars,
            max_chars_per_passage=args.max_chars_per_passage,
            min_rerank_probability=args.min_rerank_prob,
            fallback_to_extractive=args.fallback_extractive,
        )
        logger.info(
            "GroundedLLMService ready | backend=%s | model=%s | endpoint=%s",
            llm_service.backend,
            llm_service._effective_model_name(),
            llm_service.endpoint,
        )

        use_parent = not args.use_child_context
        responses: list[GenerationResponse] = []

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
                if args.stream:
                    gen_resp: GenerationResponse | None = None
                    for ev in llm_service.generate_stream(
                        query=q,
                        passages=rec,
                        use_parent=use_parent,
                        max_passages=args.top_n,
                        include_prompt_in_response=args.show_prompt,
                    ):
                        if ev.type == "token":
                            sys.stdout.write(ev.delta)
                            sys.stdout.flush()
                        elif ev.type == "final":
                            gen_resp = ev.response
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                    assert gen_resp is not None
                else:
                    gen_resp = llm_service.generate(
                        query=q,
                        passages=rec,
                        use_parent=use_parent,
                        max_passages=args.top_n,
                        include_prompt_in_response=args.show_prompt,
                    )
                _log_generation_response(gen_resp, already_streamed=args.stream)
                responses.append(gen_resp)
        else:
            hr_mod = _load_retriever_module()
            rr_mod = _load_reranker_module()
            filters = hr_mod.parse_filter_args(args.filter_source, args.filters)

            retriever = hr_mod.HybridRetriever.from_vector_db(
                vector_db_dir=args.vector_db_dir,
                env_path=args.env_file,
                warmup_embedder=(args.mode in ("hybrid", "dense")),
            )
            reranker = rr_mod.CrossEncoderReranker(
                model=args.reranker_model,
                backend="local_onnx",
                env_path=args.env_file,
            )
            reranker.warmup()

            if interactive_mode:
                logger.info(
                    "Entering interactive Grounded RAG Q&A (type 'reset' to clear chat history, 'exit' to quit)."
                )
                chat_history: list[dict[str, str]] = []
                while True:
                    try:
                        user_query = input("\nAsk> ").strip()
                    except (EOFError, KeyboardInterrupt):
                        break
                    if not user_query or user_query.lower() in ("exit", "quit", ":q"):
                        break
                    if user_query.lower() == "reset":
                        chat_history.clear()
                        logger.info("Conversation history cleared.")
                        continue

                    ret_resp, rr_resp, gen_resp = llm_service.answer_question(
                        query=user_query,
                        retriever=retriever,
                        reranker=reranker,
                        retrieve_top_k=args.retrieve_top_k,
                        rerank_top_n=args.top_n,
                        mode=args.mode,
                        fusion_method=args.fusion,
                        filters=filters,
                        chat_history=chat_history,
                        rewrite_followup=bool(chat_history),
                        use_parent=use_parent,
                        stream=args.stream,
                    )
                    _log_generation_response(
                        gen_resp,
                        retrieval_resp=ret_resp,
                        rerank_resp=rr_resp,
                        already_streamed=args.stream,
                    )
                    chat_history.append({"role": "user", "content": user_query})
                    chat_history.append({"role": "assistant", "content": gen_resp.answer})
                    responses.append(gen_resp)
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
                    ret_resp, rr_resp, gen_resp = llm_service.answer_question(
                        query=q,
                        retriever=retriever,
                        reranker=reranker,
                        retrieve_top_k=args.retrieve_top_k,
                        rerank_top_n=args.top_n,
                        mode=args.mode,
                        fusion_method=args.fusion,
                        filters=filters,
                        use_parent=use_parent,
                        stream=args.stream,
                    )
                    _log_generation_response(
                        gen_resp,
                        retrieval_resp=ret_resp,
                        rerank_resp=rr_resp,
                        already_streamed=args.stream,
                    )
                    responses.append(gen_resp)

        if args.output_json and responses:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            json_payload: Any = (
                responses[0].to_dict(include_prompt=args.show_prompt)
                if len(responses) == 1
                else [r.to_dict(include_prompt=args.show_prompt) for r in responses]
            )
            args.output_json.write_text(
                json.dumps(json_payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            logger.info("Saved grounded generation JSON results to: %s", args.output_json)

        if responses and not interactive_mode:
            summary_payload: Any = (
                responses[0].to_dict(include_prompt=args.show_prompt)
                if len(responses) == 1
                else {
                    "total_queries": len(responses),
                    "results": [r.to_dict(include_prompt=args.show_prompt) for r in responses],
                }
            )
            summary_block = (
                "\n=== Grounded LLM Generation Summary ===\n"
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
        logger.error("Grounded LLM service failed: %s", exc)
        return 1
    finally:
        if file_handler is not None:
            logging.getLogger().removeHandler(file_handler)
            file_handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
