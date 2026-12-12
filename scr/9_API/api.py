"""FastAPI HTTP & SSE Streaming API Service for FIS Asset Finance RAG (Step 9).

Implements Step 9 (FastAPI API) per ``Learning/Architecture.md``, wrapping Step 8's
end-to-end ``RAGPipeline`` (``scr/8_Pipeline/rag_pipeline.py``) behind production-ready
REST and Server-Sent Events (SSE) endpoints for Step 10 (Chat UI) and external clients:

  - Step 5 (Retrieval):   ``scr/5_Retrieval/hybrid_retriever.py``
  - Step 6 (Re-ranker):   ``scr/6_ReRanker/reranker.py``
  - Step 7 (Generation):  ``scr/7_Generation/llm_service.py``
  - Step 8 (Pipeline):    ``scr/8_Pipeline/rag_pipeline.py``
  - Step 9 (FastAPI API): ``scr/9_API/api.py``  [THIS SCRIPT]
  - Step 10 (Chat UI):    ``scr/10_UI/chat_ui.py``

Endpoints:
  - ``GET  /``                              Service metadata & endpoint directory
  - ``GET  /health``                        Full component readiness & telemetry probe
  - ``GET  /ready``                         Lightweight readiness check
  - ``GET  /metrics``                       Live end-to-end latency percentiles & grounding stats
  - ``POST /query``                         Synchronous end-to-end grounded RAG Q&A
  - ``POST /query/stream``                  Real-time Server-Sent Events (SSE) stage + token stream
  - ``GET  /sessions``                      List active/persisted multi-turn sessions
  - ``POST /sessions``                      Create (or initialize) a conversation session
  - ``GET  /sessions/{session_id}``         Inspect full session history, rewrites & citations
  - ``PATCH /sessions/{session_id}/filters``Update or clear sticky session metadata filters
  - ``PUT  /sessions/{session_id}/filters`` Alias for setting sticky session metadata filters
  - ``POST /sessions/{session_id}/reset``   Clear turns while retaining session ID & filters
  - ``DELETE /sessions/{session_id}``       Delete a session from memory and disk
  - ``POST /feedback``                      Record user turn feedback (``up``/``down``/``neutral``)

Capabilities:
  1. **Clean Lifespan & Dependency Injection**:
     ``create_app(pipeline=..., config=...)`` initializes and warms up ``RAGPipeline``
     once at startup via FastAPI's ``lifespan`` context manager, while supporting direct
     mock/custom pipeline injection for fast automated testing.
  2. **Non-Blocking Execution & True SSE Streaming**:
     Executes synchronous ONNX/FAISS/LLM pipeline calls off the asyncio event loop using
     threadpool execution and an ``asyncio.Queue`` bridge for ``POST /query/stream``,
     keeping ``/health``, ``/metrics``, and concurrent requests responsive.
  3. **Concurrency Guard, CORS, Optional API Key & Request Tracing**:
     Adds ``X-Request-ID`` and ``X-Process-Time-Ms`` headers, configurable CORS origins
     for Streamlit/React UIs, optional ``X-API-Key`` / ``Bearer`` authentication,
     bounded concurrency semaphore, and structured error envelopes.
  4. **Zero-Friction CLI & Uvicorn Support**:
     Launch directly via ``python scr/9_API/api.py`` (with full pipeline CLI flags) or
     via ``uvicorn api:app --app-dir scr/9_API --host 127.0.0.1 --port 8000``.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import logging
import os
import secrets
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

API_VERSION = "1.0.0"
API_TITLE = "FIS Asset Finance Enterprise RAG API"
API_DESCRIPTION = (
    "Enterprise Retrieval-Augmented Generation (RAG) API for FIS Asset Finance. "
    "Orchestrates Hybrid FAISS + BM25 Retrieval (Step 5), Cross-Encoder Reranking (Step 6), "
    "Grounded LLM Generation with Inline Citation Verification (Step 7), and Multi-Turn "
    "Conversation Memory & Feedback Loop (Step 8)."
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_VECTORDB_DIR = PROJECT_ROOT / "scr" / "4_VectorDB" / "VectorDB"
DEFAULT_PIPELINE_SCRIPT_PATH = PROJECT_ROOT / "scr" / "8_Pipeline" / "rag_pipeline.py"
DEFAULT_API_DIR = Path(__file__).resolve().parent
DEFAULT_SESSION_DIR = DEFAULT_API_DIR / "sessions"
DEFAULT_TELEMETRY_JSONL = DEFAULT_API_DIR / "telemetry.jsonl"

_STREAM_SENTINEL = object()


# ---------------------------------------------------------------------------
# Utility, Environment & Dynamic Module Loading Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _new_request_id() -> str:
    return f"req_{uuid.uuid4().hex[:12]}"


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


def _load_pipeline_module() -> Any:
    return _load_python_module("rag_step8_pipeline", DEFAULT_PIPELINE_SCRIPT_PATH)


def _load_dotenv_if_present(env_path: Path = DEFAULT_ENV_PATH) -> None:
    """Populate os.environ defaults from .env without overriding already-set variables."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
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
            os.environ.setdefault(key, val)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _env_optional_float(name: str) -> float | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        return float(raw.strip())
    except ValueError:
        return None


def _env_optional_str(name: str) -> str | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    return raw.strip()


def _parse_cors_origins(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return ["*"]
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or ["*"]


def _format_sse_frame(event_type: str, data_obj: Any, event_id: int | None = None) -> str:
    """Format a standard Server-Sent Events (SSE) frame."""
    lines: list[str] = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    lines.append(f"event: {event_type}")
    payload = data_obj if isinstance(data_obj, str) else json.dumps(data_obj, ensure_ascii=False)
    for line in payload.splitlines() or [""]:
        lines.append(f"data: {line}")
    return "\n".join(lines) + "\n\n"


# ---------------------------------------------------------------------------
# API & Pipeline Configuration
# ---------------------------------------------------------------------------


@dataclass
class APIConfig:
    """Centralized configuration for Step 9 FastAPI service and underlying Step 8 pipeline."""

    # Server & HTTP settings
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: list[str] = field(default_factory=lambda: ["*"])
    api_key: str | None = None
    max_concurrent_queries: int = 4
    warmup_on_startup: bool = True

    # Pipeline paths & persistence
    vector_db_dir: Path = DEFAULT_VECTORDB_DIR
    env_path: Path = DEFAULT_ENV_PATH
    bm25_cache_path: Path | None = None
    session_store_dir: Path | None = DEFAULT_SESSION_DIR
    telemetry_jsonl_path: Path | None = DEFAULT_TELEMETRY_JSONL

    # Step 5: Hybrid Retrieval
    retrieve_top_k: int = 20
    retrieval_mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    fusion_method: Literal["rrf", "weighted_sum"] = "rrf"
    dense_weight: float = 0.5
    sparse_weight: float = 0.5
    rrf_k: int = 60
    query_backend: str = "local_onnx"

    # Step 6: Cross-Encoder Reranker
    enable_reranker: bool = True
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_backend: Literal["local_onnx", "hf_inference", "cohere_compatible", "local"] = "local_onnx"
    reranker_base_url: str | None = None
    reranker_precision: Literal["auto", "int8", "fp32", "fp16"] = "auto"
    rerank_top_n: int = 5
    rerank_score_threshold: float | None = None

    # Step 7: Grounded LLM Generation
    llm_backend: Literal["auto", "hf_router", "azure_openai", "openai_compatible", "ollama", "extractive"] = "auto"
    llm_model: str | None = None
    llm_provider: str | None = None
    llm_base_url: str | None = None
    azure_endpoint: str | None = None
    azure_deployment: str | None = None
    azure_api_version: str | None = None
    temperature: float = 0.1
    max_tokens: int = 1024
    min_rerank_probability: float | None = None
    use_parent_context: bool = True
    fallback_to_extractive: bool = True

    # Step 8: Conversation Memory & Feedback
    max_history_turns: int = 6
    enable_query_rewriting: bool = True
    enable_followup_suggestions: bool = True
    max_followup_suggestions: int = 3

    @classmethod
    def from_env(cls) -> APIConfig:
        """Build an ``APIConfig`` from ``RAG_API_*`` environment variables (and ``.env``)."""
        _load_dotenv_if_present()

        session_dir_raw = _env_optional_str("RAG_API_SESSION_DIR")
        if session_dir_raw is None:
            session_dir: Path | None = DEFAULT_SESSION_DIR
        elif session_dir_raw.lower() in ("none", "off", "false", "memory"):
            session_dir = None
        else:
            session_dir = Path(session_dir_raw)

        telemetry_raw = _env_optional_str("RAG_API_TELEMETRY_JSONL")
        if telemetry_raw is None:
            telemetry_path: Path | None = DEFAULT_TELEMETRY_JSONL
        elif telemetry_raw.lower() in ("none", "off", "false"):
            telemetry_path = None
        else:
            telemetry_path = Path(telemetry_raw)

        bm25_raw = _env_optional_str("RAG_API_BM25_CACHE")

        return cls(
            host=os.environ.get("RAG_API_HOST", "127.0.0.1").strip() or "127.0.0.1",
            port=_env_int("RAG_API_PORT", 8000),
            cors_origins=_parse_cors_origins(os.environ.get("RAG_API_CORS_ORIGINS")),
            api_key=_env_optional_str("RAG_API_KEY"),
            max_concurrent_queries=max(1, _env_int("RAG_API_MAX_CONCURRENT_QUERIES", 4)),
            warmup_on_startup=_env_bool("RAG_API_WARMUP", True),
            vector_db_dir=Path(os.environ.get("RAG_API_VECTOR_DB_DIR", str(DEFAULT_VECTORDB_DIR))),
            env_path=Path(os.environ.get("RAG_API_ENV_FILE", str(DEFAULT_ENV_PATH))),
            bm25_cache_path=Path(bm25_raw) if bm25_raw else None,
            session_store_dir=session_dir,
            telemetry_jsonl_path=telemetry_path,
            retrieve_top_k=_env_int("RAG_API_RETRIEVE_TOP_K", 20),
            retrieval_mode=os.environ.get("RAG_API_RETRIEVAL_MODE", "hybrid").strip(),  # type: ignore[arg-type]
            fusion_method=os.environ.get("RAG_API_FUSION_METHOD", "rrf").strip(),  # type: ignore[arg-type]
            dense_weight=_env_float("RAG_API_DENSE_WEIGHT", 0.5),
            sparse_weight=_env_float("RAG_API_SPARSE_WEIGHT", 0.5),
            rrf_k=_env_int("RAG_API_RRF_K", 60),
            query_backend=os.environ.get("RAG_API_QUERY_BACKEND", "local_onnx").strip(),
            enable_reranker=_env_bool("RAG_API_ENABLE_RERANKER", True),
            reranker_model=os.environ.get("RAG_API_RERANKER_MODEL", "BAAI/bge-reranker-base").strip(),
            reranker_backend=os.environ.get("RAG_API_RERANKER_BACKEND", "local_onnx").strip(),  # type: ignore[arg-type]
            reranker_base_url=_env_optional_str("RAG_API_RERANKER_BASE_URL"),
            reranker_precision=os.environ.get("RAG_API_RERANKER_PRECISION", "auto").strip(),  # type: ignore[arg-type]
            rerank_top_n=_env_int("RAG_API_RERANK_TOP_N", 5),
            rerank_score_threshold=_env_optional_float("RAG_API_RERANK_SCORE_THRESHOLD"),
            llm_backend=os.environ.get("RAG_API_LLM_BACKEND", "auto").strip(),  # type: ignore[arg-type]
            llm_model=_env_optional_str("RAG_API_LLM_MODEL"),
            llm_provider=_env_optional_str("RAG_API_LLM_PROVIDER"),
            llm_base_url=_env_optional_str("RAG_API_LLM_BASE_URL"),
            azure_endpoint=_env_optional_str("RAG_API_AZURE_ENDPOINT"),
            azure_deployment=_env_optional_str("RAG_API_AZURE_DEPLOYMENT"),
            azure_api_version=_env_optional_str("RAG_API_AZURE_API_VERSION"),
            temperature=_env_float("RAG_API_TEMPERATURE", 0.1),
            max_tokens=_env_int("RAG_API_MAX_TOKENS", 1024),
            min_rerank_probability=_env_optional_float("RAG_API_MIN_RERANK_PROB"),
            use_parent_context=_env_bool("RAG_API_USE_PARENT_CONTEXT", True),
            fallback_to_extractive=_env_bool("RAG_API_FALLBACK_EXTRACTIVE", True),
            max_history_turns=_env_int("RAG_API_MAX_HISTORY_TURNS", 6),
            enable_query_rewriting=_env_bool("RAG_API_ENABLE_QUERY_REWRITING", True),
            enable_followup_suggestions=_env_bool("RAG_API_ENABLE_FOLLOWUP_SUGGESTIONS", True),
            max_followup_suggestions=_env_int("RAG_API_MAX_FOLLOWUP_SUGGESTIONS", 3),
        )

    def to_pipeline_config(self, pipe_mod: Any) -> Any:
        """Convert this ``APIConfig`` to Step 8's ``PipelineConfig``."""
        return pipe_mod.PipelineConfig(
            vector_db_dir=self.vector_db_dir,
            env_path=self.env_path,
            bm25_cache_path=self.bm25_cache_path,
            session_store_dir=self.session_store_dir,
            telemetry_jsonl_path=self.telemetry_jsonl_path,
            retrieve_top_k=self.retrieve_top_k,
            retrieval_mode=self.retrieval_mode,
            fusion_method=self.fusion_method,
            dense_weight=self.dense_weight,
            sparse_weight=self.sparse_weight,
            rrf_k=self.rrf_k,
            query_backend=self.query_backend,
            enable_reranker=self.enable_reranker,
            reranker_model=self.reranker_model,
            reranker_backend=self.reranker_backend,
            reranker_base_url=self.reranker_base_url,
            reranker_precision=self.reranker_precision,
            rerank_top_n=self.rerank_top_n,
            rerank_score_threshold=self.rerank_score_threshold,
            llm_backend=self.llm_backend,
            llm_model=self.llm_model,
            llm_provider=self.llm_provider,
            llm_base_url=self.llm_base_url,
            azure_endpoint=self.azure_endpoint,
            azure_deployment=self.azure_deployment,
            azure_api_version=self.azure_api_version,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            min_rerank_probability=self.min_rerank_probability,
            use_parent_context=self.use_parent_context,
            fallback_to_extractive=self.fallback_to_extractive,
            max_history_turns=self.max_history_turns,
            enable_query_rewriting=self.enable_query_rewriting,
            enable_followup_suggestions=self.enable_followup_suggestions,
            max_followup_suggestions=self.max_followup_suggestions,
            warmup_on_init=self.warmup_on_startup,
        )

    def to_safe_dict(self) -> dict[str, Any]:
        """Serialize configuration for diagnostics while masking secrets."""
        raw = asdict(self)
        for key in ("vector_db_dir", "env_path", "bm25_cache_path", "session_store_dir", "telemetry_jsonl_path"):
            if raw.get(key) is not None:
                raw[key] = str(raw[key])
        raw["api_key"] = "***configured***" if self.api_key else None
        return raw


# ---------------------------------------------------------------------------
# Pydantic Request & Response Schemas
# ---------------------------------------------------------------------------


class QueryRequest(BaseModel):
    """Request body for ``POST /query`` and ``POST /query/stream``."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "query": "Summarize TeamSupport ticket AF-TST-000001 and its root cause.",
                    "session_id": None,
                    "filters": None,
                    "retrieve_top_k": 20,
                    "rerank_top_n": 5,
                    "enable_reranker": True,
                }
            ]
        }
    )

    query: str = Field(..., min_length=1, max_length=8000, description="User question to answer.")
    session_id: str | None = Field(
        default=None,
        max_length=128,
        description="Existing session ID for multi-turn memory & follow-up rewriting; auto-created if omitted.",
    )
    filters: dict[str, Any] | None = Field(
        default=None,
        description="Optional per-turn metadata filters (e.g. {'source_system': 'JIRA'} or {'environment': 'Production'}).",
    )
    retrieve_top_k: int | None = Field(
        default=None,
        ge=1,
        le=100,
        description="Override Step 5 hybrid retrieval candidate count (default: 20).",
    )
    rerank_top_n: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description="Override Step 6 cross-encoder top-N passages sent to LLM (default: 5).",
    )
    retrieval_mode: Literal["hybrid", "dense", "sparse"] | None = Field(
        default=None,
        description="Override Step 5 retrieval mode (hybrid, dense, or sparse).",
    )
    fusion_method: Literal["rrf", "weighted_sum"] | None = Field(
        default=None,
        description="Override Step 5 score fusion method (rrf or weighted_sum).",
    )
    enable_reranker: bool | None = Field(
        default=None,
        description="Override Step 6 cross-encoder reranking toggle.",
    )
    rewrite_followup: bool | None = Field(
        default=None,
        description="Override Step 8 conversational follow-up query rewriting toggle.",
    )
    use_parent: bool | None = Field(
        default=None,
        description="Send expanded parent_content (True) or child chunk content (False) to Step 7 LLM.",
    )
    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Override Step 7 LLM sampling temperature.",
    )
    max_tokens: int | None = Field(
        default=None,
        ge=16,
        le=8192,
        description="Override Step 7 LLM max completion tokens.",
    )
    min_rerank_probability: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional minimum top rerank probability threshold; abstains if evidence falls below.",
    )
    include_stage_details: bool = Field(
        default=False,
        description="Include full Step 5 retrieval and Step 6 rerank passage lists in the response.",
    )
    include_prompt: bool = Field(
        default=False,
        description="Include rendered Step 7 LLM prompt messages for debugging/auditing.",
    )
    save_to_history: bool = Field(
        default=True,
        description="Persist this Q&A turn into the session history (set False for stateless probes).",
    )

    @field_validator("query")
    @classmethod
    def _validate_non_blank_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Query must contain non-whitespace characters.")
        return cleaned

    @field_validator("session_id")
    @classmethod
    def _normalize_session_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class QueryResponse(BaseModel):
    """Structured response returned by ``POST /query``."""

    model_config = ConfigDict(extra="allow")

    request_id: str
    session_id: str
    turn_id: str
    turn_index: int
    original_query: str
    effective_query: str
    rewrite_trace: dict[str, Any]
    answer: str
    abstained: bool
    model: str
    backend: str
    endpoint: str
    filters: dict[str, Any] | None = None
    finish_reason: str | None = None
    is_extractive_fallback: bool = False
    fallback_reason: str | None = None
    created_at: str
    usage: dict[str, Any] | None = None
    latency_ms: dict[str, float]
    verification: dict[str, Any] | None = None
    verified_citations: list[dict[str, Any]] = Field(default_factory=list)
    all_citations: list[dict[str, Any]] = Field(default_factory=list)
    retrieval_summary: dict[str, Any]
    rerank_summary: dict[str, Any] | None = None
    suggested_followups: list[str] = Field(default_factory=list)
    feedback: dict[str, Any] | None = None
    retrieval_response: dict[str, Any] | None = None
    rerank_response: dict[str, Any] | None = None
    prompt_messages: list[dict[str, Any]] | None = None


class SessionCreateRequest(BaseModel):
    """Request body for ``POST /sessions``."""

    session_id: str | None = Field(
        default=None,
        max_length=128,
        description="Optional explicit session ID; auto-generated if omitted.",
    )
    active_filters: dict[str, Any] | None = Field(
        default=None,
        description="Optional sticky metadata filters attached to the session.",
    )
    metadata: dict[str, Any] | None = Field(
        default=None,
        description="Optional custom metadata (e.g. user role, client workspace, UI client tag).",
    )

    @field_validator("session_id")
    @classmethod
    def _clean_sid(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class SessionFiltersRequest(BaseModel):
    """Request body for ``PATCH/PUT /sessions/{session_id}/filters``."""

    filters: dict[str, Any] | None = Field(
        default=None,
        description="Sticky metadata filter map (pass null or {} to clear active filters).",
    )


class SessionSummary(BaseModel):
    """Compact session entry returned by ``GET /sessions``."""

    session_id: str
    turn_count: int
    active_filters: dict[str, Any] | None = None
    created_at: str
    updated_at: str
    last_query: str | None = None


class SessionListResponse(BaseModel):
    """Response body for ``GET /sessions``."""

    total: int
    sessions: list[SessionSummary]


class SessionDetailResponse(BaseModel):
    """Full conversation session transcript returned by ``GET /sessions/{session_id}``."""

    model_config = ConfigDict(extra="allow")

    session_id: str
    created_at: str
    updated_at: str
    active_filters: dict[str, Any] | None = None
    turn_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)
    turns: list[dict[str, Any]] = Field(default_factory=list)


class SessionDeleteResponse(BaseModel):
    """Response body for ``DELETE /sessions/{session_id}``."""

    session_id: str
    deleted: bool


class FeedbackRequest(BaseModel):
    """Request body for ``POST /feedback``."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "session_id": "sess_abc123def456",
                    "turn_id": "turn_123456abcdef",
                    "rating": "up",
                    "comment": "Accurate JIRA link and root cause summary.",
                    "tags": ["accurate", "helpful_citation"],
                }
            ]
        }
    )

    session_id: str = Field(..., min_length=1, max_length=128)
    turn_id: str = Field(..., min_length=1, max_length=128)
    rating: Literal["up", "down", "neutral"]
    comment: str | None = Field(default=None, max_length=4000)
    corrected_answer: str | None = Field(default=None, max_length=12000)
    tags: list[str] = Field(default_factory=list)

    @field_validator("session_id", "turn_id")
    @classmethod
    def _strip_ids(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Identifier must not be blank.")
        return cleaned


class FeedbackResponse(BaseModel):
    """Response body for ``POST /feedback``."""

    feedback_id: str
    session_id: str
    turn_id: str
    rating: Literal["up", "down", "neutral"]
    comment: str | None = None
    corrected_answer: str | None = None
    tags: list[str] = Field(default_factory=list)
    created_at: str


class HealthResponse(BaseModel):
    """Response body for ``GET /health``."""

    model_config = ConfigDict(extra="allow")

    status: Literal["ok", "degraded", "initializing", "error"]
    service: str
    version: str
    uptime_seconds: float
    initialized_at: str | None = None
    init_elapsed_ms: float | None = None
    components: dict[str, Any] = Field(default_factory=dict)
    active_sessions: int = 0
    telemetry: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class MetricsResponse(BaseModel):
    """Response body for ``GET /metrics``."""

    model_config = ConfigDict(extra="allow")

    service: str
    version: str
    uptime_seconds: float
    active_sessions: int
    metrics: dict[str, Any]


class ErrorResponse(BaseModel):
    """Uniform structured error envelope returned by all error handlers."""

    error: str
    detail: Any
    request_id: str | None = None
    timestamp: str = Field(default_factory=_utc_now_iso)


# ---------------------------------------------------------------------------
# FastAPI Application Factory & Route Registration
# ---------------------------------------------------------------------------


def create_app(
    pipeline: Any | None = None,
    config: APIConfig | None = None,
) -> FastAPI:
    """Create and configure the Step 9 FastAPI application.

    Parameters
    ----------
    pipeline:
        Optional pre-constructed ``RAGPipeline`` (or compatible test double).
        When omitted, a ``RAGPipeline`` is built from ``config`` (or ``APIConfig.from_env()``)
        during FastAPI's ``lifespan`` startup.
    config:
        Optional ``APIConfig`` controlling CORS, optional API key, concurrency limit,
        and Step 5-8 pipeline settings.
    """
    resolved_config = config or APIConfig.from_env()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.started_at = time.monotonic()
        application.state.config = resolved_config
        application.state.query_semaphore = asyncio.Semaphore(resolved_config.max_concurrent_queries)
        application.state.init_error = None

        if pipeline is not None:
            application.state.pipeline = pipeline
            logger.info("FastAPI Step 9 using injected RAGPipeline instance.")
        else:
            application.state.pipeline = None
            try:
                t0 = time.perf_counter()
                logger.info(
                    "Initializing Step 8 RAGPipeline (backend=%s, reranker=%s, warmup=%s)...",
                    resolved_config.llm_backend,
                    resolved_config.enable_reranker,
                    resolved_config.warmup_on_startup,
                )
                pipe_mod = _load_pipeline_module()
                pipe_cfg = resolved_config.to_pipeline_config(pipe_mod)
                built_pipeline = await run_in_threadpool(pipe_mod.RAGPipeline, pipe_cfg)
                application.state.pipeline = built_pipeline
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                logger.info(
                    "RAGPipeline ready in %.1fms | sessions=%d",
                    elapsed_ms,
                    built_pipeline.sessions.count(),
                )
            except Exception as exc:
                application.state.init_error = f"{type(exc).__name__}: {exc}"
                logger.exception("Failed to initialize RAGPipeline on startup: %s", exc)

        yield

        logger.info("Shutting down FIS Asset Finance RAG API.")

    application = FastAPI(
        title=API_TITLE,
        description=API_DESCRIPTION,
        version=API_VERSION,
        lifespan=lifespan,
    )

    # Pre-populate state attributes for robustness even before lifespan runs
    application.state.config = resolved_config
    application.state.pipeline = pipeline
    application.state.init_error = None
    application.state.started_at = time.monotonic()
    application.state.query_semaphore = None

    # CORS configuration (supports Step 10 Streamlit / React UIs)
    allow_all = "*" in resolved_config.cors_origins
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if allow_all else resolved_config.cors_origins,
        allow_credentials=not allow_all,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "X-Process-Time-Ms"],
    )

    # ------------------------------------------------------------------
    # Middleware: Request ID & Structured Timing Headers
    # ------------------------------------------------------------------

    @application.middleware("http")
    async def request_tracing_middleware(request: Request, call_next: Any) -> Response:
        req_id = request.headers.get("X-Request-ID") or _new_request_id()
        request.state.request_id = req_id
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.exception(
                "Unhandled error | req_id=%s | %s %s | elapsed=%.1fms",
                req_id,
                request.method,
                request.url.path,
                elapsed_ms,
            )
            raise
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        logger.info(
            "HTTP %s %s -> %d | req_id=%s | elapsed=%.1fms",
            request.method,
            request.url.path,
            response.status_code,
            req_id,
            elapsed_ms,
        )
        return response

    # ------------------------------------------------------------------
    # Exception Handlers (Uniform ErrorResponse Envelopes)
    # ------------------------------------------------------------------

    @application.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        body = ErrorResponse(
            error=f"http_{exc.status_code}",
            detail=exc.detail,
            request_id=req_id,
        )
        return JSONResponse(status_code=exc.status_code, content=jsonable_encoder(body.model_dump()))

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        body = ErrorResponse(
            error="validation_error",
            detail=jsonable_encoder(exc.errors()),
            request_id=req_id,
        )
        code_422 = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422)
        return JSONResponse(status_code=code_422, content=jsonable_encoder(body.model_dump()))

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        body = ErrorResponse(
            error="internal_server_error",
            detail=f"{type(exc).__name__}: {exc}",
            request_id=req_id,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=jsonable_encoder(body.model_dump()),
        )

    # ------------------------------------------------------------------
    # Dependencies (Pipeline Readiness & Optional API Key Auth)
    # ------------------------------------------------------------------

    def _get_uptime_seconds(request: Request) -> float:
        started = getattr(request.app.state, "started_at", None)
        if started is None:
            return 0.0
        return round(max(0.0, time.monotonic() - started), 2)

    def _get_semaphore(request: Request) -> asyncio.Semaphore:
        sem = getattr(request.app.state, "query_semaphore", None)
        if sem is None:
            sem = asyncio.Semaphore(resolved_config.max_concurrent_queries)
            request.app.state.query_semaphore = sem
        return sem

    def require_api_key(
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        authorization: str | None = Header(default=None, alias="Authorization"),
    ) -> None:
        expected = resolved_config.api_key
        if not expected:
            return
        provided = x_api_key
        if not provided and authorization:
            parts = authorization.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer":
                provided = parts[1].strip()
        if not provided or not secrets.compare_digest(provided, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API key. Provide 'X-API-Key' or 'Authorization: Bearer <key>'.",
            )

    def require_pipeline(request: Request) -> Any:
        pipe = getattr(request.app.state, "pipeline", None)
        if pipe is None:
            init_err = getattr(request.app.state, "init_error", None)
            detail = (
                f"RAGPipeline failed to initialize: {init_err}"
                if init_err
                else "RAGPipeline is still initializing."
            )
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=detail)
        return pipe

    def _build_ask_kwargs(body: QueryRequest) -> dict[str, Any]:
        return {
            "query": body.query,
            "session_id": body.session_id,
            "filters": body.filters,
            "retrieve_top_k": body.retrieve_top_k,
            "rerank_top_n": body.rerank_top_n,
            "retrieval_mode": body.retrieval_mode,
            "fusion_method": body.fusion_method,
            "enable_reranker": body.enable_reranker,
            "rewrite_followup": body.rewrite_followup,
            "use_parent": body.use_parent,
            "temperature": body.temperature,
            "max_tokens": body.max_tokens,
            "min_rerank_probability": body.min_rerank_probability,
            "include_prompt": body.include_prompt,
            "save_to_history": body.save_to_history,
        }

    # ------------------------------------------------------------------
    # Operational Routes: /, /health, /ready, /metrics
    # ------------------------------------------------------------------

    @application.get("/", tags=["Operational"], summary="Service overview & endpoint directory")
    async def root(request: Request) -> dict[str, Any]:
        pipe = getattr(request.app.state, "pipeline", None)
        return {
            "service": API_TITLE,
            "version": API_VERSION,
            "status": "ok" if pipe is not None else "initializing",
            "uptime_seconds": _get_uptime_seconds(request),
            "docs_url": "/docs",
            "endpoints": {
                "health": "GET /health",
                "ready": "GET /ready",
                "metrics": "GET /metrics",
                "query": "POST /query",
                "query_stream": "POST /query/stream",
                "list_sessions": "GET /sessions",
                "create_session": "POST /sessions",
                "get_session": "GET /sessions/{session_id}",
                "update_session_filters": "PATCH /sessions/{session_id}/filters",
                "reset_session": "POST /sessions/{session_id}/reset",
                "delete_session": "DELETE /sessions/{session_id}",
                "feedback": "POST /feedback",
            },
        }

    @application.get(
        "/health",
        response_model=HealthResponse,
        tags=["Operational"],
        summary="Full pipeline component readiness & telemetry probe",
    )
    async def health(request: Request, response: Response) -> HealthResponse:
        uptime = _get_uptime_seconds(request)
        pipe = getattr(request.app.state, "pipeline", None)
        init_err = getattr(request.app.state, "init_error", None)

        if pipe is None:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            return HealthResponse(
                status="error" if init_err else "initializing",
                service=API_TITLE,
                version=API_VERSION,
                uptime_seconds=uptime,
                error=init_err or "RAGPipeline has not finished startup.",
            )

        try:
            pipe_health = await run_in_threadpool(pipe.health)
        except Exception as exc:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            return HealthResponse(
                status="error",
                service=API_TITLE,
                version=API_VERSION,
                uptime_seconds=uptime,
                error=f"{type(exc).__name__}: {exc}",
            )

        components = dict(pipe_health.get("components") or {})
        vs_ok = bool(components.get("vector_store", {}).get("loaded", False))
        llm_ok = bool(components.get("llm", {}).get("loaded", False))
        rr_cfg = components.get("reranker", {})
        rr_ok = (not rr_cfg.get("enabled", True)) or bool(rr_cfg.get("loaded", False))
        overall_status: Literal["ok", "degraded"] = "ok" if (vs_ok and llm_ok and rr_ok) else "degraded"
        if overall_status != "ok":
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

        return HealthResponse(
            status=overall_status,
            service=API_TITLE,
            version=API_VERSION,
            uptime_seconds=uptime,
            initialized_at=pipe_health.get("initialized_at"),
            init_elapsed_ms=pipe_health.get("init_elapsed_ms"),
            components=components,
            active_sessions=int(pipe_health.get("active_sessions", 0)),
            telemetry=dict(pipe_health.get("telemetry") or {}),
        )

    @application.get("/ready", tags=["Operational"], summary="Lightweight readiness probe")
    async def ready(request: Request, response: Response) -> dict[str, Any]:
        pipe = getattr(request.app.state, "pipeline", None)
        init_err = getattr(request.app.state, "init_error", None)
        is_ready = pipe is not None and init_err is None
        if not is_ready:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {
            "ready": is_ready,
            "uptime_seconds": _get_uptime_seconds(request),
            "error": init_err,
        }

    @application.get(
        "/metrics",
        response_model=MetricsResponse,
        tags=["Operational"],
        summary="Live end-to-end latency percentiles, grounding rate & token metrics",
        dependencies=[Depends(require_api_key)],
    )
    async def metrics(request: Request, pipe: Any = Depends(require_pipeline)) -> MetricsResponse:
        summary = await run_in_threadpool(pipe.get_metrics)
        active_sessions = (
            pipe.sessions.count()
            if hasattr(pipe, "sessions") and hasattr(pipe.sessions, "count")
            else len(pipe.list_sessions())
        )
        return MetricsResponse(
            service=API_TITLE,
            version=API_VERSION,
            uptime_seconds=_get_uptime_seconds(request),
            active_sessions=int(active_sessions),
            metrics=summary,
        )

    # ------------------------------------------------------------------
    # RAG Query Routes: POST /query and POST /query/stream (SSE)
    # ------------------------------------------------------------------

    @application.post(
        "/query",
        response_model=QueryResponse,
        tags=["RAG Query"],
        summary="Execute a synchronous end-to-end RAG query",
        dependencies=[Depends(require_api_key)],
    )
    async def query_endpoint(
        body: QueryRequest,
        request: Request,
        pipe: Any = Depends(require_pipeline),
    ) -> QueryResponse:
        req_id = getattr(request.state, "request_id", _new_request_id())
        sem = _get_semaphore(request)
        ask_kwargs = _build_ask_kwargs(body)

        async with sem:
            try:
                pipeline_resp = await run_in_threadpool(pipe.ask, **ask_kwargs)
            except ValueError as exc:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
            except Exception as exc:
                if type(exc).__name__ == "LLMAPIError":
                    raise HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail=f"Upstream LLM service error: {exc}",
                    ) from exc
                logger.exception("Error during POST /query | req_id=%s", req_id)
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"RAG pipeline execution failed: {type(exc).__name__}: {exc}",
                ) from exc

        payload = pipeline_resp.to_dict(
            include_stage_details=body.include_stage_details,
            include_prompt=body.include_prompt,
        )
        payload["request_id"] = req_id
        return QueryResponse(**payload)

    @application.post(
        "/query/stream",
        tags=["RAG Query"],
        summary="Stream end-to-end RAG stage progress & LLM tokens over Server-Sent Events (SSE)",
        dependencies=[Depends(require_api_key)],
    )
    async def query_stream_endpoint(
        body: QueryRequest,
        request: Request,
        pipe: Any = Depends(require_pipeline),
    ) -> StreamingResponse:
        req_id = getattr(request.state, "request_id", _new_request_id())
        sem = _get_semaphore(request)
        ask_kwargs = _build_ask_kwargs(body)

        async def sse_event_generator() -> AsyncIterator[str]:
            event_seq = 0
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
            cancel_event = threading.Event()

            def _worker() -> None:
                try:
                    for ev in pipe.ask_stream(**ask_kwargs):
                        if cancel_event.is_set():
                            break
                        loop.call_soon_threadsafe(queue.put_nowait, ("event", ev))
                except Exception as exc:
                    loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, ("done", _STREAM_SENTINEL))

            async with sem:
                worker_thread = threading.Thread(
                    target=_worker,
                    name=f"rag-sse-{req_id}",
                    daemon=True,
                )
                worker_thread.start()

                try:
                    while True:
                        if await request.is_disconnected():
                            cancel_event.set()
                            logger.info("SSE client disconnected | req_id=%s", req_id)
                            break

                        try:
                            kind, item = await asyncio.wait_for(queue.get(), timeout=15.0)
                        except asyncio.TimeoutError:
                            # SSE comment keepalive prevents proxy idle timeouts during long model calls
                            yield ": keepalive\n\n"
                            continue

                        if kind == "done":
                            break

                        if kind == "error":
                            exc = item
                            event_seq += 1
                            err_payload = {
                                "type": "error",
                                "stage": "error",
                                "request_id": req_id,
                                "data": {
                                    "error": type(exc).__name__,
                                    "message": str(exc),
                                },
                            }
                            yield _format_sse_frame("error", err_payload, event_id=event_seq)
                            break

                        ev = item
                        event_seq += 1
                        sse_payload = ev.to_sse_dict(include_stage_details=body.include_stage_details)
                        if ev.type == "final" and ev.response is not None and body.include_prompt:
                            sse_payload["response"] = ev.response.to_dict(
                                include_stage_details=body.include_stage_details,
                                include_prompt=True,
                            )
                        sse_payload["request_id"] = req_id
                        if ev.type == "final" and isinstance(sse_payload.get("response"), dict):
                            sse_payload["response"]["request_id"] = req_id

                        yield _format_sse_frame(ev.type, sse_payload, event_id=event_seq)
                finally:
                    cancel_event.set()

        return StreamingResponse(
            sse_event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Request-ID": req_id,
            },
        )

    # ------------------------------------------------------------------
    # Session Management Routes: /sessions
    # ------------------------------------------------------------------

    @application.get(
        "/sessions",
        response_model=SessionListResponse,
        tags=["Sessions"],
        summary="List active and persisted conversation sessions",
        dependencies=[Depends(require_api_key)],
    )
    async def list_sessions(pipe: Any = Depends(require_pipeline)) -> SessionListResponse:
        raw_sessions = await run_in_threadpool(pipe.list_sessions)
        items = [SessionSummary(**s) for s in raw_sessions]
        return SessionListResponse(total=len(items), sessions=items)

    @application.post(
        "/sessions",
        response_model=SessionDetailResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Sessions"],
        summary="Create (or initialize) a conversation session",
        dependencies=[Depends(require_api_key)],
    )
    async def create_session(
        body: SessionCreateRequest | None = None,
        pipe: Any = Depends(require_pipeline),
    ) -> SessionDetailResponse:
        req = body or SessionCreateRequest()
        session = await run_in_threadpool(
            pipe.sessions.get_or_create,
            req.session_id,
            req.active_filters,
            req.metadata,
        )
        return SessionDetailResponse(**session.to_dict())

    @application.get(
        "/sessions/{session_id}",
        response_model=SessionDetailResponse,
        tags=["Sessions"],
        summary="Get full conversation history & metadata for a session",
        dependencies=[Depends(require_api_key)],
    )
    async def get_session(
        session_id: str,
        pipe: Any = Depends(require_pipeline),
    ) -> SessionDetailResponse:
        session = await run_in_threadpool(pipe.get_session, session_id)
        if session is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session not found: {session_id}",
            )
        return SessionDetailResponse(**session.to_dict())

    @application.patch(
        "/sessions/{session_id}/filters",
        response_model=SessionDetailResponse,
        tags=["Sessions"],
        summary="Update or clear sticky metadata filters for a session",
        dependencies=[Depends(require_api_key)],
    )
    @application.put(
        "/sessions/{session_id}/filters",
        response_model=SessionDetailResponse,
        tags=["Sessions"],
        summary="Replace or clear sticky metadata filters for a session",
        dependencies=[Depends(require_api_key)],
    )
    async def update_session_filters(
        session_id: str,
        body: SessionFiltersRequest,
        pipe: Any = Depends(require_pipeline),
    ) -> SessionDetailResponse:
        existing = await run_in_threadpool(pipe.get_session, session_id)
        if existing is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session not found: {session_id}",
            )
        cleaned_filters = body.filters or None
        updated = await run_in_threadpool(pipe.set_session_filters, session_id, cleaned_filters)
        return SessionDetailResponse(**updated.to_dict())

    @application.post(
        "/sessions/{session_id}/reset",
        response_model=SessionDetailResponse,
        tags=["Sessions"],
        summary="Clear conversation turns while retaining session ID & sticky filters",
        dependencies=[Depends(require_api_key)],
    )
    async def reset_session(
        session_id: str,
        pipe: Any = Depends(require_pipeline),
    ) -> SessionDetailResponse:
        existing = await run_in_threadpool(pipe.get_session, session_id)
        if existing is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session not found: {session_id}",
            )
        reset_sess = await run_in_threadpool(pipe.reset_session, session_id)
        return SessionDetailResponse(**reset_sess.to_dict())

    @application.delete(
        "/sessions/{session_id}",
        response_model=SessionDeleteResponse,
        tags=["Sessions"],
        summary="Delete a session from memory and disk",
        dependencies=[Depends(require_api_key)],
    )
    async def delete_session(
        session_id: str,
        pipe: Any = Depends(require_pipeline),
    ) -> SessionDeleteResponse:
        existed = await run_in_threadpool(pipe.delete_session, session_id)
        if not existed:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session not found: {session_id}",
            )
        return SessionDeleteResponse(session_id=session_id, deleted=True)

    # ------------------------------------------------------------------
    # Feedback Loop Route: POST /feedback
    # ------------------------------------------------------------------

    @application.post(
        "/feedback",
        response_model=FeedbackResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Feedback"],
        summary="Record user feedback (up/down/neutral) on a completed RAG turn",
        dependencies=[Depends(require_api_key)],
    )
    async def submit_feedback(
        body: FeedbackRequest,
        pipe: Any = Depends(require_pipeline),
    ) -> FeedbackResponse:
        try:
            fb = await run_in_threadpool(
                pipe.record_feedback,
                body.session_id,
                body.turn_id,
                body.rating,
                body.comment,
                body.corrected_answer,
                body.tags,
            )
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except ValueError as exc:
            code_422 = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422)
            raise HTTPException(
                status_code=code_422,
                detail=str(exc),
            ) from exc

        return FeedbackResponse(**fb.to_dict())

    return application


# ---------------------------------------------------------------------------
# Logging & CLI Server Runner
# ---------------------------------------------------------------------------


def _create_run_log_path(log_dir: Path) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    base_name = f"api_{now.strftime('%Y-%m-%d_%H-%M-%S')}"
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
        file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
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


def _apply_config_to_env(cfg: APIConfig) -> None:
    """Propagate CLI configuration into ``RAG_API_*`` env vars for Uvicorn reload workers."""
    env_map: dict[str, str | None] = {
        "RAG_API_HOST": cfg.host,
        "RAG_API_PORT": str(cfg.port),
        "RAG_API_CORS_ORIGINS": ",".join(cfg.cors_origins),
        "RAG_API_KEY": cfg.api_key,
        "RAG_API_MAX_CONCURRENT_QUERIES": str(cfg.max_concurrent_queries),
        "RAG_API_WARMUP": "1" if cfg.warmup_on_startup else "0",
        "RAG_API_VECTOR_DB_DIR": str(cfg.vector_db_dir),
        "RAG_API_ENV_FILE": str(cfg.env_path),
        "RAG_API_BM25_CACHE": str(cfg.bm25_cache_path) if cfg.bm25_cache_path else None,
        "RAG_API_SESSION_DIR": str(cfg.session_store_dir) if cfg.session_store_dir else "none",
        "RAG_API_TELEMETRY_JSONL": str(cfg.telemetry_jsonl_path) if cfg.telemetry_jsonl_path else "none",
        "RAG_API_RETRIEVE_TOP_K": str(cfg.retrieve_top_k),
        "RAG_API_RETRIEVAL_MODE": cfg.retrieval_mode,
        "RAG_API_FUSION_METHOD": cfg.fusion_method,
        "RAG_API_ENABLE_RERANKER": "1" if cfg.enable_reranker else "0",
        "RAG_API_RERANKER_MODEL": cfg.reranker_model,
        "RAG_API_RERANKER_PRECISION": cfg.reranker_precision,
        "RAG_API_RERANK_TOP_N": str(cfg.rerank_top_n),
        "RAG_API_RERANK_SCORE_THRESHOLD": (
            str(cfg.rerank_score_threshold) if cfg.rerank_score_threshold is not None else None
        ),
        "RAG_API_LLM_BACKEND": cfg.llm_backend,
        "RAG_API_LLM_MODEL": cfg.llm_model,
        "RAG_API_LLM_PROVIDER": cfg.llm_provider,
        "RAG_API_LLM_BASE_URL": cfg.llm_base_url,
        "RAG_API_AZURE_ENDPOINT": cfg.azure_endpoint,
        "RAG_API_AZURE_DEPLOYMENT": cfg.azure_deployment,
        "RAG_API_AZURE_API_VERSION": cfg.azure_api_version,
        "RAG_API_TEMPERATURE": str(cfg.temperature),
        "RAG_API_MAX_TOKENS": str(cfg.max_tokens),
        "RAG_API_MIN_RERANK_PROB": (
            str(cfg.min_rerank_probability) if cfg.min_rerank_probability is not None else None
        ),
        "RAG_API_USE_PARENT_CONTEXT": "1" if cfg.use_parent_context else "0",
        "RAG_API_FALLBACK_EXTRACTIVE": "1" if cfg.fallback_to_extractive else "0",
        "RAG_API_MAX_HISTORY_TURNS": str(cfg.max_history_turns),
        "RAG_API_ENABLE_QUERY_REWRITING": "1" if cfg.enable_query_rewriting else "0",
        "RAG_API_ENABLE_FOLLOWUP_SUGGESTIONS": "1" if cfg.enable_followup_suggestions else "0",
        "RAG_API_MAX_FOLLOWUP_SUGGESTIONS": str(cfg.max_followup_suggestions),
    }
    for key, val in env_map.items():
        if val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = val


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Step 9 FastAPI HTTP & SSE Streaming Server for the FIS Asset Finance RAG Pipeline "
            "(/query, /query/stream, /sessions, /feedback, /health, /metrics)."
        )
    )

    # Server options
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument("--reload", action="store_true", help="Enable Uvicorn auto-reload for development.")
    parser.add_argument(
        "--cors-origins",
        type=str,
        default="*",
        help="Comma-separated allowed CORS origins (default: '*').",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Optional API key required via X-API-Key or Bearer token on protected endpoints.",
    )
    parser.add_argument(
        "--max-concurrent-queries",
        type=int,
        default=4,
        help="Maximum concurrent RAG query executions (default: 4).",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip pre-warming ONNX embedder & reranker during FastAPI startup.",
    )

    # Persistence & paths
    parser.add_argument(
        "--vector-db-dir",
        type=Path,
        default=DEFAULT_VECTORDB_DIR,
        help=f"Persisted FAISS Vector DB directory from Step 4 (default: {DEFAULT_VECTORDB_DIR}).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=DEFAULT_ENV_PATH,
        help=f"Path to .env file with LLM credentials (default: {DEFAULT_ENV_PATH}).",
    )
    parser.add_argument(
        "--bm25-cache",
        type=Path,
        default=None,
        help="Optional path to load/save cached BM25 inverted index JSON.",
    )
    parser.add_argument(
        "--session-dir",
        type=Path,
        default=DEFAULT_SESSION_DIR,
        help=f"Directory to persist session JSON files and feedback.jsonl (default: {DEFAULT_SESSION_DIR}).",
    )
    parser.add_argument(
        "--in-memory-sessions",
        action="store_true",
        help="Keep sessions & feedback strictly in memory (disable disk persistence).",
    )
    parser.add_argument(
        "--telemetry-jsonl",
        type=Path,
        default=DEFAULT_TELEMETRY_JSONL,
        help=f"Append-only JSONL latency telemetry path (default: {DEFAULT_TELEMETRY_JSONL}).",
    )
    parser.add_argument(
        "--no-telemetry-jsonl",
        action="store_true",
        help="Disable writing per-turn telemetry JSONL.",
    )

    # Step 5 & 6 Retrieval / Reranker options
    parser.add_argument("--retrieve-top-k", type=int, default=20, help="Step 5 retrieval top-K (default: 20).")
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
        help="Step 5 fusion method (default: rrf).",
    )
    parser.add_argument("--no-rerank", action="store_true", help="Disable Step 6 cross-encoder reranking.")
    parser.add_argument("--top-n", type=int, default=5, help="Step 6 reranker top-N (default: 5).")
    parser.add_argument(
        "--reranker-model",
        type=str,
        default="BAAI/bge-reranker-base",
        help="Step 6 cross-encoder model ID (default: BAAI/bge-reranker-base).",
    )
    parser.add_argument(
        "--reranker-precision",
        choices=["auto", "int8", "fp32", "fp16"],
        default="auto",
        help="Step 6 ONNX precision mode (default: auto).",
    )
    parser.add_argument("--score-threshold", type=float, default=None, help="Optional Step 6 rerank score threshold.")

    # Step 7 & 8 LLM / Pipeline options
    parser.add_argument(
        "--backend",
        choices=["auto", "hf_router", "azure_openai", "openai_compatible", "ollama", "extractive"],
        default="auto",
        help="Step 7 LLM backend (default: auto).",
    )
    parser.add_argument("--model", type=str, default=None, help="Optional LLM model ID or Azure deployment.")
    parser.add_argument("--provider", type=str, default=None, help="Optional HF Router provider suffix.")
    parser.add_argument("--base-url", type=str, default=None, help="Optional OpenAI-compatible endpoint URL.")
    parser.add_argument("--azure-endpoint", type=str, default=None, help="Azure OpenAI resource endpoint.")
    parser.add_argument("--azure-deployment", type=str, default=None, help="Azure OpenAI deployment name.")
    parser.add_argument("--azure-api-version", type=str, default=None, help="Azure OpenAI API version.")
    parser.add_argument("--temperature", type=float, default=0.1, help="LLM temperature (default: 0.1).")
    parser.add_argument("--max-tokens", type=int, default=1024, help="LLM max completion tokens (default: 1024).")
    parser.add_argument("--min-rerank-prob", type=float, default=None, help="Minimum rerank probability threshold.")
    parser.add_argument(
        "--use-child-context",
        action="store_true",
        help="Send child chunk content instead of expanded parent_content to Step 7 LLM.",
    )
    parser.add_argument(
        "--no-fallback-extractive",
        action="store_true",
        help="Disable automatic extractive fallback if the upstream LLM API fails.",
    )
    parser.add_argument("--max-history-turns", type=int, default=6, help="Max history turns (default: 6).")
    parser.add_argument("--no-rewrite", action="store_true", help="Disable follow-up query rewriting.")
    parser.add_argument("--no-followups", action="store_true", help="Disable grounded follow-up suggestions.")

    # Logging
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging verbosity (default: INFO).",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_API_DIR,
        help=f"Directory for timestamped API log files (default: {DEFAULT_API_DIR}).",
    )
    parser.add_argument("--no-log-file", action="store_true", help="Disable writing API log files.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    log_path, file_handler = _configure_logging(
        log_level=args.log_level,
        log_dir=args.log_dir,
        enable_log_file=not args.no_log_file,
    )

    cfg = APIConfig(
        host=args.host,
        port=args.port,
        cors_origins=_parse_cors_origins(args.cors_origins),
        api_key=args.api_key or _env_optional_str("RAG_API_KEY"),
        max_concurrent_queries=max(1, args.max_concurrent_queries),
        warmup_on_startup=not args.no_warmup,
        vector_db_dir=args.vector_db_dir,
        env_path=args.env_file,
        bm25_cache_path=args.bm25_cache,
        session_store_dir=None if args.in_memory_sessions else args.session_dir,
        telemetry_jsonl_path=None if args.no_telemetry_jsonl else args.telemetry_jsonl,
        retrieve_top_k=args.retrieve_top_k,
        retrieval_mode=args.mode,
        fusion_method=args.fusion,
        enable_reranker=not args.no_rerank,
        reranker_model=args.reranker_model,
        reranker_precision=args.reranker_precision,
        rerank_top_n=args.top_n,
        rerank_score_threshold=args.score_threshold,
        llm_backend=args.backend,
        llm_model=args.model,
        llm_provider=args.provider,
        llm_base_url=args.base_url,
        azure_endpoint=args.azure_endpoint,
        azure_deployment=args.azure_deployment,
        azure_api_version=args.azure_api_version,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        min_rerank_probability=args.min_rerank_prob,
        use_parent_context=not args.use_child_context,
        fallback_to_extractive=not args.no_fallback_extractive,
        max_history_turns=args.max_history_turns,
        enable_query_rewriting=not args.no_rewrite,
        enable_followup_suggestions=not args.no_followups,
    )

    logger.info("Starting %s v%s on http://%s:%d", API_TITLE, API_VERSION, cfg.host, cfg.port)
    logger.info("Interactive Swagger UI: http://%s:%d/docs", cfg.host, cfg.port)
    if log_path is not None:
        logger.info("API log file: %s", log_path)

    import uvicorn

    try:
        if args.reload:
            _apply_config_to_env(cfg)
            uvicorn.run(
                "api:app",
                app_dir=str(DEFAULT_API_DIR),
                host=cfg.host,
                port=cfg.port,
                reload=True,
                log_level=args.log_level.lower(),
                log_config=None,
            )
        else:
            application = create_app(config=cfg)
            uvicorn.run(
                application,
                host=cfg.host,
                port=cfg.port,
                log_level=args.log_level.lower(),
                log_config=None,
            )
    finally:
        if file_handler is not None:
            file_handler.flush()
            file_handler.close()

    return 0


# Module-level ASGI app for ``uvicorn api:app --app-dir scr/9_API``
app = create_app()


if __name__ == "__main__":
    raise SystemExit(main())
