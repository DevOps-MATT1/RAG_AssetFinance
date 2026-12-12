"""End-to-End RAG Orchestration Pipeline & Feedback Loop for FIS Asset Finance (Step 8).

Implements Step 8 (Feedback Loop ``Answer -> User Question`` & Orchestration) per
``Learning/Architecture.md``, chaining all online RAG stages into a single reusable
orchestrator:
  - Step 5 (Retrieval):   ``scr/5_Retrieval/hybrid_retriever.py``
                          (Dense FAISS + Sparse BM25 + RRF -> Top-20 child passages
                           paired with expanded parent context & citations)
  - Step 6 (Re-ranker):   ``scr/6_ReRanker/reranker.py``
                          (Cross-encoder ``BAAI/bge-reranker`` -> Top-5 unique parents)
  - Step 7 (Generation):  ``scr/7_Generation/llm_service.py``
                          (Strict grounded LLM answer + verified inline ``[1]..[N]`` citations)
  - Step 8 (Pipeline):    ``scr/8_Pipeline/rag_pipeline.py``  [THIS SCRIPT]

And feeds directly into:
  - Step 9 (FastAPI API): ``scr/9_API/api.py`` (wraps ``RAGPipeline`` for ``/query``,
                          ``/query/stream``, ``/sessions``, ``/feedback``, and ``/health``)
  - Step 10 (Chat UI):    ``scr/10_UI/chat_ui.py`` (interactive chat window with streamed
                          answers, citation cards, follow-up chips, and feedback controls)

Capabilities:
  1. **Unified End-to-End Orchestration**:
     Chains Query Rewriting -> Hybrid Retrieval -> Cross-Encoder Reranking ->
     Grounded LLM Generation -> Citation Verification -> Follow-up Suggestions
     under a single ``RAGPipeline`` class with both synchronous (``ask()``) and
     incremental SSE-ready streaming (``ask_stream()``) APIs.
  2. **Multi-Turn Conversation Memory & Follow-Up Query Rewriting**:
     Thread-safe ``SessionManager`` tracks bounded multi-turn conversation history,
     sticky session metadata filters, and per-turn rewrite traces. Resolves
     conversational follow-ups ("What about in Production?", "Which JIRA bug fixed
     that?") via Step 7's LLM rewriter with a deterministic offline heuristic
     fallback that preserves FIS enterprise IDs (``AFEP-*``, ``AFDEV-*``,
     ``RITM*``, ``AF-TST-*``, ``CNH-*``, XML tags, and filenames).
  3. **Feedback Loop (``Answer -> User Question``)**:
     - Generates grounded, zero-cost follow-up question suggestions from verified
       citations and cross-linked enterprise tickets (``linked_jira``,
       ``linked_snow``, ``linked_team_support``) so users can seamlessly drill
       from an answer into the next question.
     - Records explicit user turn feedback (``up`` / ``down`` / ``neutral``,
       comments, tags, optional corrected answers) in memory and optional
       append-only ``feedback.jsonl`` for downstream RAG evaluation.
  4. **End-to-End Latency Telemetry & Health Diagnostics**:
     Logs per-stage and end-to-end latency (query rewrite, embedding, dense FAISS,
     sparse BM25, fusion, parent expansion, rerank tokenize/inference/postprocess,
     prompt build, LLM TTFT/total, citation verification), aggregates live
     percentiles (avg / p50 / p95 / max), persists optional JSONL telemetry, and
     exposes ``health()`` for Step 9 FastAPI probes.
  5. **Zero New Dependencies**:
     Built exclusively on Python stdlib + Steps 5, 6, and 7.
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
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal, Sequence

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_VECTORDB_DIR = PROJECT_ROOT / "scr" / "4_VectorDB" / "VectorDB"
DEFAULT_RETRIEVER_SCRIPT_PATH = PROJECT_ROOT / "scr" / "5_Retrieval" / "hybrid_retriever.py"
DEFAULT_RERANKER_SCRIPT_PATH = PROJECT_ROOT / "scr" / "6_ReRanker" / "reranker.py"
DEFAULT_LLM_SCRIPT_PATH = PROJECT_ROOT / "scr" / "7_Generation" / "llm_service.py"
DEFAULT_LOG_DIR = Path(__file__).resolve().parent

RewriteMethod = Literal["none", "llm", "heuristic", "skipped_first_turn", "skipped_disabled"]
FeedbackRating = Literal["up", "down", "neutral"]
PipelineEventType = Literal["status", "rewrite", "retrieval", "rerank", "token", "final", "error"]

# Enterprise identifier patterns preserved during heuristic follow-up rewriting
_ENTERPRISE_ID_RE = re.compile(
    r"\b(?:AF[A-Z]{2,5}-\d+|AF-TST-\d+|RITM\d+|INC\d+|CHG\d+|PRB\d+|CNH-\d+)\b",
    re.IGNORECASE,
)
_XML_OR_FILE_RE = re.compile(
    r"(?:<[A-Za-z_][A-Za-z0-9_.-]*>|\b[A-Za-z0-9_.-]+\.(?:xml|config|json|cs|sql|pdf)\b)"
)

# Phrases/pronouns that signal a conversational follow-up needing context carry-over
_FOLLOWUP_TRIGGER_RE = re.compile(
    r"(?:^(?:and|also|what about|how about|what else|tell me more|more details|elaborate|"
    r"can you elaborate|any other|in production|in uat|in sit|for production|for uat|for sit|"
    r"can it|does it|is it|was it|did it)\b|"
    r"\b(?:it|its|this|that|these|those|they|them|their|the same|same config|same issue|"
    r"above|previous|earlier|linked jira|linked snow|linked ticket|"
    r"that ticket|that issue|that bug|that record|that config)\b)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Dynamic Module Loading & Utility Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _sanitize_preview(text: str, max_chars: int = 180) -> str:
    single = " ".join((text or "").replace("\r\n", "\n").replace("\r", "\n").splitlines()).strip()
    if max_chars > 0 and len(single) > max_chars:
        return single[:max_chars].rstrip() + "..."
    return single


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return ordered[lo]
    frac = k - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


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


def _load_llm_module() -> Any:
    return _load_python_module("rag_step7_llm_service", DEFAULT_LLM_SCRIPT_PATH)


def _extract_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _serialize_obj(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, (dict, list, str, int, float, bool)):
        return obj
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    try:
        return asdict(obj)
    except Exception:
        return str(obj)


# ---------------------------------------------------------------------------
# Configuration & Pipeline Data Models
# ---------------------------------------------------------------------------


@dataclass
class PipelineConfig:
    """Centralized configuration for end-to-end RAG orchestration (Steps 5 -> 6 -> 7 -> 8)."""

    # Paths & persistence
    vector_db_dir: Path = DEFAULT_VECTORDB_DIR
    env_path: Path = DEFAULT_ENV_PATH
    bm25_cache_path: Path | None = None
    session_store_dir: Path | None = None
    telemetry_jsonl_path: Path | None = None

    # Step 5: Hybrid Retrieval
    retrieve_top_k: int = 20
    retrieval_mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    fusion_method: Literal["rrf", "weighted_sum"] = "rrf"
    dense_weight: float = 0.5
    sparse_weight: float = 0.5
    rrf_k: int = 60
    query_backend: str = "local_onnx"
    default_filters: dict[str, Any] | None = None

    # Step 6: Cross-Encoder Reranker
    enable_reranker: bool = True
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_backend: Literal["local_onnx", "hf_inference", "cohere_compatible", "local"] = "local_onnx"
    reranker_base_url: str | None = None
    reranker_precision: Literal["auto", "int8", "fp32", "fp16"] = "auto"
    rerank_top_n: int = 5
    rerank_deduplicate_parents: bool = True
    rerank_score_threshold: float | None = None
    rerank_blend_weight: float = 0.0
    rerank_min_results_fallback: int = 0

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
    max_context_chars: int = 16000
    max_chars_per_passage: int = 3600
    min_rerank_probability: float | None = None
    use_parent_context: bool = True
    fallback_to_extractive: bool = False

    # Step 8: Conversation Memory, Rewriting & Feedback Loop
    max_history_turns: int = 6
    enable_query_rewriting: bool = True
    enable_heuristic_rewrite_fallback: bool = True
    enable_followup_suggestions: bool = True
    max_followup_suggestions: int = 3
    warmup_on_init: bool = True

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        for key in ("vector_db_dir", "env_path", "bm25_cache_path", "session_store_dir", "telemetry_jsonl_path"):
            if raw.get(key) is not None:
                raw[key] = str(raw[key])
        return raw


@dataclass
class QueryRewriteTrace:
    """Audit record describing how a user follow-up query was prepared for retrieval."""

    original_query: str
    effective_query: str
    was_rewritten: bool
    method: RewriteMethod
    history_turns_used: int = 0
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_query": self.original_query,
            "effective_query": self.effective_query,
            "was_rewritten": self.was_rewritten,
            "method": self.method,
            "history_turns_used": self.history_turns_used,
            "latency_ms": round(self.latency_ms, 3),
        }


@dataclass
class PipelineLatency:
    """Complete end-to-end and per-stage latency telemetry (milliseconds)."""

    query_rewrite_ms: float = 0.0
    retrieval_ms: float = 0.0
    query_embed_ms: float = 0.0
    dense_search_ms: float = 0.0
    sparse_search_ms: float = 0.0
    fusion_ms: float = 0.0
    parent_expand_ms: float = 0.0
    rerank_ms: float = 0.0
    rerank_tokenize_ms: float = 0.0
    rerank_inference_ms: float = 0.0
    rerank_postprocess_ms: float = 0.0
    generation_ms: float = 0.0
    prompt_build_ms: float = 0.0
    llm_ttft_ms: float = 0.0
    llm_total_ms: float = 0.0
    citation_verify_ms: float = 0.0
    orchestration_overhead_ms: float = 0.0
    end_to_end_ms: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "query_rewrite_ms": round(self.query_rewrite_ms, 3),
            "retrieval_ms": round(self.retrieval_ms, 3),
            "query_embed_ms": round(self.query_embed_ms, 3),
            "dense_search_ms": round(self.dense_search_ms, 3),
            "sparse_search_ms": round(self.sparse_search_ms, 3),
            "fusion_ms": round(self.fusion_ms, 3),
            "parent_expand_ms": round(self.parent_expand_ms, 3),
            "rerank_ms": round(self.rerank_ms, 3),
            "rerank_tokenize_ms": round(self.rerank_tokenize_ms, 3),
            "rerank_inference_ms": round(self.rerank_inference_ms, 3),
            "rerank_postprocess_ms": round(self.rerank_postprocess_ms, 3),
            "generation_ms": round(self.generation_ms, 3),
            "prompt_build_ms": round(self.prompt_build_ms, 3),
            "llm_ttft_ms": round(self.llm_ttft_ms, 3),
            "llm_total_ms": round(self.llm_total_ms, 3),
            "citation_verify_ms": round(self.citation_verify_ms, 3),
            "orchestration_overhead_ms": round(self.orchestration_overhead_ms, 3),
            "end_to_end_ms": round(self.end_to_end_ms, 3),
        }


@dataclass
class TurnFeedback:
    """Explicit user feedback captured on a completed conversation turn."""

    feedback_id: str
    session_id: str
    turn_id: str
    rating: FeedbackRating
    comment: str | None = None
    corrected_answer: str | None = None
    tags: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TurnFeedback:
        return cls(
            feedback_id=str(payload["feedback_id"]),
            session_id=str(payload["session_id"]),
            turn_id=str(payload["turn_id"]),
            rating=payload["rating"],
            comment=payload.get("comment"),
            corrected_answer=payload.get("corrected_answer"),
            tags=list(payload.get("tags") or []),
            created_at=str(payload.get("created_at") or _utc_now_iso()),
        )


@dataclass
class ConversationTurn:
    """Persisted record of one Q&A exchange inside a ``ConversationSession``."""

    turn_id: str
    turn_index: int
    user_query: str
    effective_query: str
    was_rewritten: bool
    rewrite_method: RewriteMethod
    answer: str
    abstained: bool
    is_grounded: bool
    model: str
    backend: str
    filters: dict[str, Any] | None = None
    cited_ids: list[str] = field(default_factory=list)
    citation_labels: list[str] = field(default_factory=list)
    suggested_followups: list[str] = field(default_factory=list)
    latency_ms: dict[str, float] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=dict)
    feedback: TurnFeedback | None = None
    created_at: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["feedback"] = self.feedback.to_dict() if self.feedback else None
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ConversationTurn:
        fb_raw = payload.get("feedback")
        return cls(
            turn_id=str(payload["turn_id"]),
            turn_index=int(payload["turn_index"]),
            user_query=str(payload["user_query"]),
            effective_query=str(payload["effective_query"]),
            was_rewritten=bool(payload.get("was_rewritten", False)),
            rewrite_method=payload.get("rewrite_method", "none"),
            answer=str(payload["answer"]),
            abstained=bool(payload.get("abstained", False)),
            is_grounded=bool(payload.get("is_grounded", True)),
            model=str(payload.get("model", "")),
            backend=str(payload.get("backend", "")),
            filters=payload.get("filters"),
            cited_ids=list(payload.get("cited_ids") or []),
            citation_labels=list(payload.get("citation_labels") or []),
            suggested_followups=list(payload.get("suggested_followups") or []),
            latency_ms=dict(payload.get("latency_ms") or {}),
            usage=dict(payload.get("usage") or {}),
            feedback=TurnFeedback.from_dict(fb_raw) if isinstance(fb_raw, dict) else None,
            created_at=str(payload.get("created_at") or _utc_now_iso()),
        )


@dataclass
class ConversationSession:
    """Multi-turn conversation state maintained by ``SessionManager``."""

    session_id: str
    created_at: str = field(default_factory=_utc_now_iso)
    updated_at: str = field(default_factory=_utc_now_iso)
    active_filters: dict[str, Any] | None = None
    turns: list[ConversationTurn] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_chat_history(self, max_turns: int | None = None) -> list[dict[str, str]]:
        """Export bounded ``[{'role': 'user'|'assistant', 'content': ...}]`` history for Step 7."""
        selected = self.turns[-max_turns:] if (max_turns is not None and max_turns > 0) else self.turns
        messages: list[dict[str, str]] = []
        for turn in selected:
            if turn.user_query.strip():
                messages.append({"role": "user", "content": turn.user_query})
            if turn.answer.strip():
                messages.append({"role": "assistant", "content": turn.answer})
        return messages

    def last_turn(self) -> ConversationTurn | None:
        return self.turns[-1] if self.turns else None

    def get_turn(self, turn_id: str) -> ConversationTurn | None:
        for turn in self.turns:
            if turn.turn_id == turn_id:
                return turn
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "active_filters": self.active_filters,
            "turn_count": len(self.turns),
            "metadata": self.metadata,
            "turns": [t.to_dict() for t in self.turns],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ConversationSession:
        return cls(
            session_id=str(payload["session_id"]),
            created_at=str(payload.get("created_at") or _utc_now_iso()),
            updated_at=str(payload.get("updated_at") or _utc_now_iso()),
            active_filters=payload.get("active_filters"),
            turns=[ConversationTurn.from_dict(t) for t in (payload.get("turns") or [])],
            metadata=dict(payload.get("metadata") or {}),
        )


@dataclass
class PipelineResponse:
    """Complete structured output for one orchestrated RAG turn (Step 8)."""

    session_id: str
    turn_id: str
    turn_index: int
    original_query: str
    effective_query: str
    rewrite_trace: QueryRewriteTrace
    answer: str
    abstained: bool
    model: str
    backend: str
    endpoint: str
    filters: dict[str, Any] | None
    verified_citations: list[Any]
    all_citations: list[Any]
    verification: Any
    usage: Any
    latency: PipelineLatency
    retrieval_summary: dict[str, Any]
    rerank_summary: dict[str, Any] | None
    suggested_followups: list[str] = field(default_factory=list)
    is_extractive_fallback: bool = False
    fallback_reason: str | None = None
    finish_reason: str | None = None
    retrieval_response: Any | None = None
    rerank_response: Any | None = None
    generation_response: Any | None = None
    feedback: TurnFeedback | None = None
    created_at: str = field(default_factory=_utc_now_iso)

    def format_markdown(
        self,
        include_sources: bool = True,
        include_followups: bool = True,
        include_latency: bool = False,
    ) -> str:
        """Render answer, verified citation list, and follow-up suggestions as Markdown."""
        lines = [self.answer.strip()]

        if include_sources:
            cits = self.verified_citations or self.all_citations
            if cits:
                heading = "### Verified Citations" if self.verified_citations else "### Retrieved Context Sources"
                lines.append("")
                lines.append(heading)
                for cit in cits:
                    cid = _extract_attr_or_key(cit, "citation_id", "")
                    label = _extract_attr_or_key(cit, "display_label", "")
                    prob = _extract_attr_or_key(cit, "rerank_probability")
                    prob_str = f" (relevance: {prob:.2%})" if prob is not None else ""
                    lines.append(f"- **{cid}** {label}{prob_str}")

        if include_followups and self.suggested_followups:
            lines.append("")
            lines.append("### Suggested Follow-Up Questions")
            for idx, q in enumerate(self.suggested_followups, start=1):
                lines.append(f"{idx}. {q}")

        if include_latency:
            lines.append("")
            lines.append(
                f"_Latency: end-to-end {self.latency.end_to_end_ms:.1f}ms "
                f"(rewrite {self.latency.query_rewrite_ms:.1f}ms | "
                f"retrieve {self.latency.retrieval_ms:.1f}ms | "
                f"rerank {self.latency.rerank_ms:.1f}ms | "
                f"llm {self.latency.llm_total_ms:.1f}ms, ttft {self.latency.llm_ttft_ms:.1f}ms)_"
            )
        return "\n".join(lines)

    def to_dict(
        self,
        include_stage_details: bool = False,
        include_prompt: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "turn_index": self.turn_index,
            "original_query": self.original_query,
            "effective_query": self.effective_query,
            "rewrite_trace": self.rewrite_trace.to_dict(),
            "answer": self.answer,
            "abstained": self.abstained,
            "model": self.model,
            "backend": self.backend,
            "endpoint": self.endpoint,
            "filters": self.filters,
            "finish_reason": self.finish_reason,
            "is_extractive_fallback": self.is_extractive_fallback,
            "fallback_reason": self.fallback_reason,
            "created_at": self.created_at,
            "usage": _serialize_obj(self.usage),
            "latency_ms": self.latency.to_dict(),
            "verification": _serialize_obj(self.verification),
            "verified_citations": [_serialize_obj(c) for c in self.verified_citations],
            "all_citations": [_serialize_obj(c) for c in self.all_citations],
            "retrieval_summary": self.retrieval_summary,
            "rerank_summary": self.rerank_summary,
            "suggested_followups": list(self.suggested_followups),
            "feedback": self.feedback.to_dict() if self.feedback else None,
        }
        if include_stage_details:
            payload["retrieval_response"] = (
                self.retrieval_response.to_dict(include_parent_content=False)
                if self.retrieval_response is not None and hasattr(self.retrieval_response, "to_dict")
                else _serialize_obj(self.retrieval_response)
            )
            payload["rerank_response"] = (
                self.rerank_response.to_dict(include_parent_content=False)
                if self.rerank_response is not None and hasattr(self.rerank_response, "to_dict")
                else _serialize_obj(self.rerank_response)
            )
        if include_prompt and self.generation_response is not None:
            payload["prompt_messages"] = getattr(self.generation_response, "prompt_messages", None)
        return payload


@dataclass
class PipelineStreamEvent:
    """Structured event emitted by ``RAGPipeline.ask_stream()`` for Step 9 FastAPI SSE & Step 10 UI."""

    type: PipelineEventType
    stage: str = ""
    delta: str = ""
    data: dict[str, Any] | None = None
    response: PipelineResponse | None = None

    def to_sse_dict(self, include_stage_details: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": self.type}
        if self.stage:
            payload["stage"] = self.stage
        if self.delta:
            payload["delta"] = self.delta
        if self.data is not None:
            payload["data"] = self.data
        if self.response is not None:
            payload["response"] = self.response.to_dict(include_stage_details=include_stage_details)
        return payload


# ---------------------------------------------------------------------------
# Follow-Up Rewriting (Heuristic Fallback) & Grounded Follow-Up Suggestions
# ---------------------------------------------------------------------------


def heuristic_rewrite_followup(
    query: str,
    chat_history: Sequence[dict[str, str]] | None,
) -> tuple[str, bool]:
    """Deterministic fallback rewriter when LLM rewriting is unavailable or disabled.

    Resolves short or pronoun-heavy follow-ups ("What about in Production?",
    "Which JIRA bug fixed that?") by anchoring them with enterprise identifiers
    or core topic keywords from the most recent user/assistant exchange.
    """
    cleaned = (query or "").strip()
    if not cleaned or not chat_history:
        return cleaned, False

    # Collect last user query and last assistant answer
    last_user = ""
    last_assistant = ""
    for msg in reversed(chat_history):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = str(msg.get("content") or "").strip()
        if role == "assistant" and not last_assistant and content:
            last_assistant = content
        elif role == "user" and not last_user and content:
            last_user = content
        if last_user and last_assistant:
            break

    if not last_user:
        return cleaned, False

    words = cleaned.split()
    already_has_id = bool(_ENTERPRISE_ID_RE.search(cleaned))
    looks_like_followup = bool(_FOLLOWUP_TRIGGER_RE.search(cleaned)) or (len(words) <= 5 and not already_has_id)
    if not looks_like_followup:
        return cleaned, False

    # Extract concrete enterprise IDs / XML tags / filenames from the recent turn
    context_text = f"{last_user} {last_assistant[:800]}"
    anchors: list[str] = []
    seen_lower: set[str] = set()
    cleaned_lower = cleaned.lower()

    for pattern in (_ENTERPRISE_ID_RE, _XML_OR_FILE_RE):
        for match in pattern.finditer(context_text):
            tok = match.group(0)
            tl = tok.lower()
            if tl not in cleaned_lower and tl not in seen_lower:
                seen_lower.add(tl)
                anchors.append(tok)
            if len(anchors) >= 4:
                break
        if len(anchors) >= 4:
            break

    if anchors:
        anchor_str = ", ".join(anchors)
        rewritten = f"{cleaned} (regarding {anchor_str}; prior question: {_sanitize_preview(last_user, 120)})"
        return rewritten, True

    # Fall back to carrying forward the previous user question's topic
    prior_preview = _sanitize_preview(last_user, 140)
    if prior_preview.lower() not in cleaned_lower:
        rewritten = f"{cleaned} (context: {prior_preview})"
        return rewritten, True
    return cleaned, False


def generate_grounded_followups(
    original_query: str,
    passages: Sequence[Any],
    verified_citations: Sequence[Any],
    max_suggestions: int = 3,
) -> list[str]:
    """Generate deterministic, grounded follow-up questions from retrieved metadata & cross-links.

    Supports the ``Answer -> User Question`` feedback loop at zero extra LLM token cost
    by surfacing linked JIRA/SNOW/TeamSupport records, environment comparisons, and
    adjacent configuration sections present in the retrieved FIS Asset Finance passages.
    """
    if max_suggestions <= 0 or not passages:
        return []

    suggestions: list[str] = []
    seen_norm: set[str] = set()
    query_lower = (original_query or "").lower()

    def _add(question: str) -> None:
        q = " ".join(question.split()).strip()
        norm = q.lower()
        if q and norm not in seen_norm and norm != query_lower and len(suggestions) < max_suggestions:
            seen_norm.add(norm)
            suggestions.append(q)

    # 1. Surface cross-linked enterprise tickets (JIRA / SNOW / TeamSupport) not already queried
    linked_jira: list[str] = []
    linked_snow: list[str] = []
    linked_ts: list[str] = []
    clients: list[str] = []
    environments: list[str] = []
    doc_titles: list[str] = []

    for passage in passages:
        meta = _extract_attr_or_key(passage, "metadata") or {}
        if not isinstance(meta, dict):
            continue

        for key, bucket in (
            ("linked_jira", linked_jira),
            ("linked_snow", linked_snow),
            ("linked_team_support", linked_ts),
        ):
            val = meta.get(key)
            if not val:
                continue
            items = val if isinstance(val, list) else [val]
            for item in items:
                s = str(item).strip()
                if s and s.lower() not in query_lower and s not in bucket:
                    bucket.append(s)

        # Also check primary ticket IDs when the query didn't mention them
        for key, bucket in (
            ("issue_key", linked_jira),
            ("record_number", linked_snow),
            ("ticket_number", linked_ts),
        ):
            val = meta.get(key)
            if val:
                s = str(val).strip()
                if s and s.lower() not in query_lower and s not in bucket:
                    bucket.append(s)

        client = meta.get("client_name")
        if client and str(client).strip() and str(client).strip() not in clients:
            clients.append(str(client).strip())

        env = meta.get("normalized_environment") or meta.get("environment")
        if env and str(env).strip() and str(env).strip() not in environments:
            environments.append(str(env).strip())

        title = meta.get("document_title")
        if title and str(title).strip() and str(title).strip() not in doc_titles:
            doc_titles.append(str(title).strip())

    if linked_jira:
        _add(f"What is the root cause, fix version, and resolution in JIRA issue {linked_jira[0]}?")
    if linked_snow:
        _add(f"What deployment or incident details are recorded in ServiceNow {linked_snow[0]}?")
    if linked_ts:
        _add(f"What customer impact and workaround were reported in TeamSupport ticket {linked_ts[0]}?")

    # 2. If a client or environment appeared, suggest an environment/ticket drill-down
    if len(suggestions) < max_suggestions and clients:
        _add(f"Are there any other open or resolved tickets affecting {clients[0]}?")

    if len(suggestions) < max_suggestions and environments:
        env0 = environments[0]
        alt_env = "Production" if env0.lower() != "production" else "UAT"
        _add(f"Are there any additional configuration or deployment considerations for {alt_env}?")

    # 3. Documentation drill-down from verified citations
    if len(suggestions) < max_suggestions and verified_citations:
        first_cit = verified_citations[0]
        title = str(_extract_attr_or_key(first_cit, "title", "") or "")
        source_sys = str(_extract_attr_or_key(first_cit, "source_system", "") or "")
        if title and source_sys.lower() in ("confluence", "sharepoint"):
            _add(f"What troubleshooting steps or prerequisites are mentioned in {title}?")

    return suggestions[:max_suggestions]


# ---------------------------------------------------------------------------
# Thread-Safe Session Store & Telemetry Aggregator
# ---------------------------------------------------------------------------


class SessionManager:
    """Thread-safe multi-turn session & feedback store with optional JSON/JSONL persistence."""

    def __init__(self, store_dir: str | Path | None = None) -> None:
        self._lock = threading.RLock()
        self._sessions: dict[str, ConversationSession] = {}
        self._store_dir: Path | None = Path(store_dir) if store_dir is not None else None
        if self._store_dir is not None:
            self._store_dir.mkdir(parents=True, exist_ok=True)
            self._load_persisted_sessions()

    def _session_file_path(self, session_id: str) -> Path | None:
        if self._store_dir is None:
            return None
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", session_id)
        return self._store_dir / f"session_{safe_id}.json"

    def _feedback_file_path(self) -> Path | None:
        if self._store_dir is None:
            return None
        return self._store_dir / "feedback.jsonl"

    def _load_persisted_sessions(self) -> None:
        if self._store_dir is None or not self._store_dir.exists():
            return
        for path in sorted(self._store_dir.glob("session_*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                sess = ConversationSession.from_dict(data)
                self._sessions[sess.session_id] = sess
            except Exception as exc:
                logger.warning("Skipping unreadable session file %s: %s", path, exc)

    def _persist_session(self, session: ConversationSession) -> None:
        path = self._session_file_path(session.session_id)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(session.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    def _append_feedback_jsonl(self, feedback: TurnFeedback, turn: ConversationTurn) -> None:
        path = self._feedback_file_path()
        if path is None:
            return
        record = {
            **feedback.to_dict(),
            "user_query": turn.user_query,
            "effective_query": turn.effective_query,
            "answer_preview": _sanitize_preview(turn.answer, 240),
            "cited_ids": turn.cited_ids,
            "model": turn.model,
            "backend": turn.backend,
        }
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def get_or_create(
        self,
        session_id: str | None = None,
        active_filters: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ConversationSession:
        with self._lock:
            sid = (session_id or "").strip() or _new_id("sess")
            existing = self._sessions.get(sid)
            if existing is not None:
                return existing
            session = ConversationSession(
                session_id=sid,
                active_filters=dict(active_filters) if active_filters else None,
                metadata=dict(metadata) if metadata else {},
            )
            self._sessions[sid] = session
            self._persist_session(session)
            return session

    def get(self, session_id: str) -> ConversationSession | None:
        with self._lock:
            return self._sessions.get(session_id)

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            summaries: list[dict[str, Any]] = []
            for sess in self._sessions.values():
                last = sess.last_turn()
                summaries.append(
                    {
                        "session_id": sess.session_id,
                        "turn_count": len(sess.turns),
                        "active_filters": sess.active_filters,
                        "created_at": sess.created_at,
                        "updated_at": sess.updated_at,
                        "last_query": last.user_query if last else None,
                    }
                )
            summaries.sort(key=lambda item: item["updated_at"], reverse=True)
            return summaries

    def count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def append_turn(self, session_id: str, turn: ConversationTurn) -> ConversationSession:
        with self._lock:
            session = self.get_or_create(session_id)
            session.turns.append(turn)
            session.updated_at = _utc_now_iso()
            self._persist_session(session)
            return session

    def set_session_filters(self, session_id: str, filters: dict[str, Any] | None) -> ConversationSession:
        with self._lock:
            session = self.get_or_create(session_id)
            session.active_filters = dict(filters) if filters else None
            session.updated_at = _utc_now_iso()
            self._persist_session(session)
            return session

    def reset_session(self, session_id: str) -> ConversationSession:
        with self._lock:
            session = self.get_or_create(session_id)
            session.turns.clear()
            session.updated_at = _utc_now_iso()
            self._persist_session(session)
            return session

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            existed = self._sessions.pop(session_id, None) is not None
            path = self._session_file_path(session_id)
            if path is not None and path.exists():
                try:
                    path.unlink()
                except OSError:
                    pass
            return existed

    def record_feedback(
        self,
        session_id: str,
        turn_id: str,
        rating: FeedbackRating,
        comment: str | None = None,
        corrected_answer: str | None = None,
        tags: Sequence[str] | None = None,
    ) -> TurnFeedback:
        if rating not in ("up", "down", "neutral"):
            raise ValueError(f"Invalid feedback rating '{rating}'. Expected 'up', 'down', or 'neutral'.")
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise KeyError(f"Session not found: {session_id}")
            turn = session.get_turn(turn_id)
            if turn is None:
                raise KeyError(f"Turn '{turn_id}' not found in session '{session_id}'")
            fb = TurnFeedback(
                feedback_id=_new_id("fb"),
                session_id=session_id,
                turn_id=turn_id,
                rating=rating,
                comment=comment.strip() if comment and comment.strip() else None,
                corrected_answer=(
                    corrected_answer.strip() if corrected_answer and corrected_answer.strip() else None
                ),
                tags=[str(t).strip() for t in (tags or []) if str(t).strip()],
            )
            turn.feedback = fb
            session.updated_at = _utc_now_iso()
            self._persist_session(session)
            self._append_feedback_jsonl(fb, turn)
            return fb


class TelemetryAggregator:
    """Thread-safe end-to-end latency, grounding, token, and feedback tracker."""

    def __init__(self, jsonl_path: str | Path | None = None) -> None:
        self._lock = threading.RLock()
        self._jsonl_path: Path | None = Path(jsonl_path) if jsonl_path is not None else None
        if self._jsonl_path is not None:
            self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)

        self._total_turns = 0
        self._grounded_turns = 0
        self._abstained_turns = 0
        self._rewritten_turns = 0
        self._extractive_fallback_turns = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._feedback_counts: dict[str, int] = {"up": 0, "down": 0, "neutral": 0}

        self._stage_samples: dict[str, list[float]] = {
            "query_rewrite_ms": [],
            "retrieval_ms": [],
            "rerank_ms": [],
            "generation_ms": [],
            "llm_ttft_ms": [],
            "end_to_end_ms": [],
        }

    def record_turn(self, response: PipelineResponse) -> None:
        with self._lock:
            self._total_turns += 1
            is_grounded = bool(_extract_attr_or_key(response.verification, "is_grounded", False))
            if is_grounded:
                self._grounded_turns += 1
            if response.abstained:
                self._abstained_turns += 1
            if response.rewrite_trace.was_rewritten:
                self._rewritten_turns += 1
            if response.is_extractive_fallback:
                self._extractive_fallback_turns += 1

            self._total_prompt_tokens += int(_extract_attr_or_key(response.usage, "prompt_tokens", 0) or 0)
            self._total_completion_tokens += int(
                _extract_attr_or_key(response.usage, "completion_tokens", 0) or 0
            )

            self._stage_samples["query_rewrite_ms"].append(response.latency.query_rewrite_ms)
            self._stage_samples["retrieval_ms"].append(response.latency.retrieval_ms)
            self._stage_samples["rerank_ms"].append(response.latency.rerank_ms)
            self._stage_samples["generation_ms"].append(response.latency.generation_ms)
            self._stage_samples["llm_ttft_ms"].append(response.latency.llm_ttft_ms)
            self._stage_samples["end_to_end_ms"].append(response.latency.end_to_end_ms)

            if self._jsonl_path is not None:
                entry = {
                    "timestamp": response.created_at,
                    "session_id": response.session_id,
                    "turn_id": response.turn_id,
                    "turn_index": response.turn_index,
                    "original_query": response.original_query,
                    "effective_query": response.effective_query,
                    "was_rewritten": response.rewrite_trace.was_rewritten,
                    "rewrite_method": response.rewrite_trace.method,
                    "backend": response.backend,
                    "model": response.model,
                    "abstained": response.abstained,
                    "is_grounded": is_grounded,
                    "valid_cited_count": _extract_attr_or_key(response.verification, "valid_cited_count", 0),
                    "total_context_sources": _extract_attr_or_key(response.verification, "total_context_sources", 0),
                    "is_extractive_fallback": response.is_extractive_fallback,
                    "filters": response.filters,
                    "usage": _serialize_obj(response.usage),
                    "latency_ms": response.latency.to_dict(),
                }
                with self._jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def record_feedback(self, rating: FeedbackRating) -> None:
        with self._lock:
            if rating in self._feedback_counts:
                self._feedback_counts[rating] += 1

    def summary(self) -> dict[str, Any]:
        with self._lock:
            latency_stats: dict[str, dict[str, float]] = {}
            for stage, vals in self._stage_samples.items():
                if vals:
                    latency_stats[stage] = {
                        "avg_ms": round(sum(vals) / len(vals), 2),
                        "p50_ms": round(_percentile(vals, 50.0), 2),
                        "p95_ms": round(_percentile(vals, 95.0), 2),
                        "max_ms": round(max(vals), 2),
                    }
                else:
                    latency_stats[stage] = {"avg_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}

            n = self._total_turns
            return {
                "total_turns": n,
                "grounded_rate": round(self._grounded_turns / n, 4) if n else 0.0,
                "abstention_rate": round(self._abstained_turns / n, 4) if n else 0.0,
                "query_rewrite_rate": round(self._rewritten_turns / n, 4) if n else 0.0,
                "extractive_fallback_turns": self._extractive_fallback_turns,
                "tokens": {
                    "prompt_tokens": self._total_prompt_tokens,
                    "completion_tokens": self._total_completion_tokens,
                    "total_tokens": self._total_prompt_tokens + self._total_completion_tokens,
                },
                "feedback": dict(self._feedback_counts),
                "latency_ms": latency_stats,
            }


# ---------------------------------------------------------------------------
# Core End-to-End RAG Orchestration Pipeline
# ---------------------------------------------------------------------------


class RAGPipeline:
    """End-to-End FIS Asset Finance RAG Orchestrator (Steps 5 -> 6 -> 7 -> 8).

    Chains Hybrid Retrieval (FAISS + BM25 + RRF + Parent Expansion), Cross-Encoder
    Reranking (BAAI/bge-reranker), and Grounded LLM Answer Generation with
    multi-turn chat memory, follow-up query rewriting, user feedback capture,
    and end-to-end latency telemetry.
    """

    def __init__(
        self,
        config: PipelineConfig | None = None,
        retriever: Any | None = None,
        reranker: Any | None = None,
        llm_service: Any | None = None,
        session_manager: SessionManager | None = None,
        telemetry: TelemetryAggregator | None = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.sessions = session_manager or SessionManager(store_dir=self.config.session_store_dir)
        self.telemetry = telemetry or TelemetryAggregator(jsonl_path=self.config.telemetry_jsonl_path)

        self._retriever = retriever
        self._reranker = reranker
        self._llm_service = llm_service
        self._init_lock = threading.RLock()
        self.initialized_at: str = _utc_now_iso()
        self.init_elapsed_ms: float = 0.0

        t0 = time.perf_counter()
        self._ensure_components()
        if self.config.warmup_on_init:
            self.warmup()
        self.init_elapsed_ms = (time.perf_counter() - t0) * 1000.0

    @classmethod
    def from_config(cls, config: PipelineConfig) -> RAGPipeline:
        return cls(config=config)

    @classmethod
    def from_defaults(cls, **overrides: Any) -> RAGPipeline:
        cfg = PipelineConfig(**overrides)
        return cls(config=cfg)

    def _ensure_components(self) -> None:
        with self._init_lock:
            if self._retriever is None:
                hr_mod = _load_retriever_module()
                self._retriever = hr_mod.HybridRetriever.from_vector_db(
                    vector_db_dir=self.config.vector_db_dir,
                    env_path=self.config.env_path,
                    query_backend=self.config.query_backend,
                    bm25_cache_path=self.config.bm25_cache_path,
                    default_rrf_k=self.config.rrf_k,
                    default_dense_weight=self.config.dense_weight,
                    default_sparse_weight=self.config.sparse_weight,
                    warmup_embedder=False,
                )

            if self.config.enable_reranker and self._reranker is None:
                rr_mod = _load_reranker_module()
                self._reranker = rr_mod.CrossEncoderReranker(
                    model=self.config.reranker_model,
                    backend=self.config.reranker_backend,
                    env_path=self.config.env_path,
                    base_url=self.config.reranker_base_url,
                    onnx_precision=self.config.reranker_precision,
                )

            if self._llm_service is None:
                llm_mod = _load_llm_module()
                self._llm_service = llm_mod.GroundedLLMService(
                    backend=self.config.llm_backend,
                    model=self.config.llm_model,
                    env_path=self.config.env_path,
                    base_url=self.config.llm_base_url,
                    provider=self.config.llm_provider,
                    azure_endpoint=self.config.azure_endpoint,
                    azure_deployment=self.config.azure_deployment,
                    azure_api_version=self.config.azure_api_version,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                    max_context_chars=self.config.max_context_chars,
                    max_chars_per_passage=self.config.max_chars_per_passage,
                    max_history_turns=self.config.max_history_turns,
                    min_rerank_probability=self.config.min_rerank_probability,
                    fallback_to_extractive=self.config.fallback_to_extractive,
                )

    def warmup(self) -> float:
        """Pre-load Step 5 query embedder and Step 6 cross-encoder ONNX sessions."""
        t0 = time.perf_counter()
        if self._retriever is not None and self.config.retrieval_mode in ("hybrid", "dense"):
            if hasattr(self._retriever, "warmup"):
                self._retriever.warmup()
        if self.config.enable_reranker and self._reranker is not None:
            if hasattr(self._reranker, "warmup"):
                self._reranker.warmup()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info("RAGPipeline warmup complete in %.1fms", elapsed_ms)
        return elapsed_ms

    # ------------------------------------------------------------------
    # Internal Stage Helpers
    # ------------------------------------------------------------------

    def _resolve_filters(
        self,
        session: ConversationSession,
        turn_filters: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Merge default -> session sticky -> per-turn filters (per-turn keys take precedence)."""
        merged: dict[str, Any] = {}
        if self.config.default_filters:
            merged.update(self.config.default_filters)
        if session.active_filters:
            merged.update(session.active_filters)
        if turn_filters:
            merged.update(turn_filters)
        return merged or None

    def _rewrite_query_stage(
        self,
        query: str,
        chat_history: list[dict[str, str]],
        rewrite_followup: bool | None,
    ) -> QueryRewriteTrace:
        t0 = time.perf_counter()
        cleaned = (query or "").strip()
        enabled = self.config.enable_query_rewriting if rewrite_followup is None else bool(rewrite_followup)

        if not enabled:
            return QueryRewriteTrace(
                original_query=cleaned,
                effective_query=cleaned,
                was_rewritten=False,
                method="skipped_disabled",
                history_turns_used=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if not chat_history:
            return QueryRewriteTrace(
                original_query=cleaned,
                effective_query=cleaned,
                was_rewritten=False,
                method="skipped_first_turn",
                history_turns_used=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        turns_used = len(chat_history) // 2
        llm_backend = str(getattr(self._llm_service, "backend", ""))

        # Try Step 7 LLM-based conversational query rewriter first when an active LLM backend is configured
        if llm_backend != "extractive" and hasattr(self._llm_service, "rewrite_followup_query"):
            rewritten = self._llm_service.rewrite_followup_query(cleaned, chat_history)
            rewritten_clean = (rewritten or "").strip()
            if rewritten_clean and rewritten_clean.lower() != cleaned.lower():
                return QueryRewriteTrace(
                    original_query=cleaned,
                    effective_query=rewritten_clean,
                    was_rewritten=True,
                    method="llm",
                    history_turns_used=turns_used,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
            # LLM decided the query is already standalone (or failed gracefully)
            return QueryRewriteTrace(
                original_query=cleaned,
                effective_query=cleaned,
                was_rewritten=False,
                method="llm",
                history_turns_used=turns_used,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Deterministic offline heuristic fallback (e.g. extractive mode)
        if self.config.enable_heuristic_rewrite_fallback:
            rewritten_h, changed = heuristic_rewrite_followup(cleaned, chat_history)
            return QueryRewriteTrace(
                original_query=cleaned,
                effective_query=rewritten_h,
                was_rewritten=changed,
                method="heuristic" if changed else "none",
                history_turns_used=turns_used,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        return QueryRewriteTrace(
            original_query=cleaned,
            effective_query=cleaned,
            was_rewritten=False,
            method="none",
            history_turns_used=turns_used,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _run_retrieval_and_rerank(
        self,
        effective_query: str,
        filters: dict[str, Any] | None,
        retrieve_top_k: int | None = None,
        rerank_top_n: int | None = None,
        retrieval_mode: str | None = None,
        fusion_method: str | None = None,
        enable_reranker: bool | None = None,
    ) -> tuple[Any, Any | None, Any, dict[str, Any], dict[str, Any] | None]:
        """Run Step 5 retrieval and optional Step 6 cross-encoder reranking."""
        assert self._retriever is not None
        use_reranker = self.config.enable_reranker if enable_reranker is None else bool(enable_reranker)
        eff_top_k = retrieve_top_k if retrieve_top_k is not None else self.config.retrieve_top_k
        eff_top_n = rerank_top_n if rerank_top_n is not None else self.config.rerank_top_n
        eff_mode = retrieval_mode or self.config.retrieval_mode
        eff_fusion = fusion_method or self.config.fusion_method

        # Deduplicate parents in Step 5 only if Step 6 reranking is disabled; otherwise let
        # Step 6 score every child chunk first and deduplicate parents post-rerank.
        retrieval_resp = self._retriever.retrieve(
            query=effective_query,
            top_k=eff_top_k,
            mode=eff_mode,
            fusion_method=eff_fusion,
            filters=filters,
            dense_weight=self.config.dense_weight,
            sparse_weight=self.config.sparse_weight,
            rrf_k=self.config.rrf_k,
            include_parent=True,
            deduplicate_parents=(not use_reranker and self.config.rerank_deduplicate_parents),
        )

        retrieval_summary = {
            "mode": getattr(retrieval_resp, "mode", eff_mode),
            "fusion_method": getattr(retrieval_resp, "fusion_method", eff_fusion),
            "dense_candidates": int(getattr(retrieval_resp, "dense_candidates", 0)),
            "sparse_candidates": int(getattr(retrieval_resp, "sparse_candidates", 0)),
            "overlap_count": int(getattr(retrieval_resp, "overlap_count", 0)),
            "returned_count": len(getattr(retrieval_resp, "passages", []) or []),
        }

        rerank_resp: Any | None = None
        rerank_summary: dict[str, Any] | None = None
        passages_for_llm: Any = retrieval_resp

        if use_reranker and self._reranker is not None:
            rerank_resp = self._reranker.rerank(
                query=effective_query,
                candidates=retrieval_resp,
                top_n=eff_top_n,
                deduplicate_parents=self.config.rerank_deduplicate_parents,
                score_threshold=self.config.rerank_score_threshold,
                retrieval_blend_weight=self.config.rerank_blend_weight,
                min_results_fallback=self.config.rerank_min_results_fallback,
            )
            rr_passages = getattr(rerank_resp, "passages", []) or []
            top_prob = (
                round(float(rr_passages[0].rerank_probability), 6)
                if rr_passages and getattr(rr_passages[0], "rerank_probability", None) is not None
                else None
            )
            rerank_summary = {
                "enabled": True,
                "model": getattr(rerank_resp, "resolved_model", self.config.reranker_model),
                "backend": getattr(rerank_resp, "backend", self.config.reranker_backend),
                "input_count": int(getattr(rerank_resp, "input_count", 0)),
                "returned_count": len(rr_passages),
                "top_probability": top_prob,
            }
            passages_for_llm = rerank_resp
        else:
            rerank_summary = {"enabled": False}
            if eff_top_n and hasattr(retrieval_resp, "passages"):
                passages_for_llm = list(retrieval_resp.passages)[:eff_top_n]

        return retrieval_resp, rerank_resp, passages_for_llm, retrieval_summary, rerank_summary

    def _assemble_latency(
        self,
        rewrite_trace: QueryRewriteTrace,
        retrieval_resp: Any,
        rerank_resp: Any | None,
        gen_resp: Any,
        t_start: float,
    ) -> PipelineLatency:
        end_to_end_ms = (time.perf_counter() - t_start) * 1000.0
        ret_lat = getattr(retrieval_resp, "latency", None)
        rr_lat = getattr(rerank_resp, "latency", None) if rerank_resp is not None else None
        gen_lat = getattr(gen_resp, "latency", None)

        retrieval_ms = float(getattr(ret_lat, "total_ms", 0.0) or 0.0)
        rerank_ms = float(getattr(rr_lat, "total_ms", 0.0) or 0.0)
        generation_ms = float(getattr(gen_lat, "total_ms", 0.0) or 0.0)
        overhead_ms = max(0.0, end_to_end_ms - (rewrite_trace.latency_ms + retrieval_ms + rerank_ms + generation_ms))

        return PipelineLatency(
            query_rewrite_ms=rewrite_trace.latency_ms,
            retrieval_ms=retrieval_ms,
            query_embed_ms=float(getattr(ret_lat, "query_embed_ms", 0.0) or 0.0),
            dense_search_ms=float(getattr(ret_lat, "dense_search_ms", 0.0) or 0.0),
            sparse_search_ms=float(getattr(ret_lat, "sparse_search_ms", 0.0) or 0.0),
            fusion_ms=float(getattr(ret_lat, "fusion_ms", 0.0) or 0.0),
            parent_expand_ms=float(getattr(ret_lat, "parent_expand_ms", 0.0) or 0.0),
            rerank_ms=rerank_ms,
            rerank_tokenize_ms=float(getattr(rr_lat, "tokenize_ms", 0.0) or 0.0),
            rerank_inference_ms=float(getattr(rr_lat, "inference_ms", 0.0) or 0.0),
            rerank_postprocess_ms=float(getattr(rr_lat, "postprocess_ms", 0.0) or 0.0),
            generation_ms=generation_ms,
            prompt_build_ms=float(getattr(gen_lat, "prompt_build_ms", 0.0) or 0.0),
            llm_ttft_ms=float(getattr(gen_lat, "llm_ttft_ms", 0.0) or 0.0),
            llm_total_ms=float(getattr(gen_lat, "llm_total_ms", 0.0) or 0.0),
            citation_verify_ms=float(getattr(gen_lat, "citation_verify_ms", 0.0) or 0.0),
            orchestration_overhead_ms=overhead_ms,
            end_to_end_ms=end_to_end_ms,
        )

    def _finalize_turn(
        self,
        session: ConversationSession,
        original_query: str,
        rewrite_trace: QueryRewriteTrace,
        filters: dict[str, Any] | None,
        retrieval_resp: Any,
        rerank_resp: Any | None,
        passages_for_llm: Any,
        retrieval_summary: dict[str, Any],
        rerank_summary: dict[str, Any] | None,
        gen_resp: Any,
        t_start: float,
        save_to_history: bool,
    ) -> PipelineResponse:
        turn_id = _new_id("turn")
        turn_index = len(session.turns) + 1

        passage_list = (
            list(passages_for_llm.passages)
            if hasattr(passages_for_llm, "passages")
            else (list(passages_for_llm) if isinstance(passages_for_llm, (list, tuple)) else [])
        )
        verified_cits = list(getattr(gen_resp, "verified_citations", []) or [])
        all_cits = list(getattr(gen_resp, "all_citations", []) or [])

        suggested_followups: list[str] = []
        if self.config.enable_followup_suggestions and not getattr(gen_resp, "abstained", False):
            suggested_followups = generate_grounded_followups(
                original_query=original_query,
                passages=passage_list,
                verified_citations=verified_cits,
                max_suggestions=self.config.max_followup_suggestions,
            )

        latency = self._assemble_latency(
            rewrite_trace=rewrite_trace,
            retrieval_resp=retrieval_resp,
            rerank_resp=rerank_resp,
            gen_resp=gen_resp,
            t_start=t_start,
        )

        response = PipelineResponse(
            session_id=session.session_id,
            turn_id=turn_id,
            turn_index=turn_index,
            original_query=original_query,
            effective_query=rewrite_trace.effective_query,
            rewrite_trace=rewrite_trace,
            answer=str(getattr(gen_resp, "answer", "")),
            abstained=bool(getattr(gen_resp, "abstained", False)),
            model=str(getattr(gen_resp, "model", "")),
            backend=str(getattr(gen_resp, "backend", "")),
            endpoint=str(getattr(gen_resp, "endpoint", "")),
            filters=filters,
            verified_citations=verified_cits,
            all_citations=all_cits,
            verification=getattr(gen_resp, "verification", None),
            usage=getattr(gen_resp, "usage", None),
            latency=latency,
            retrieval_summary=retrieval_summary,
            rerank_summary=rerank_summary,
            suggested_followups=suggested_followups,
            is_extractive_fallback=bool(getattr(gen_resp, "is_extractive_fallback", False)),
            fallback_reason=getattr(gen_resp, "fallback_reason", None),
            finish_reason=getattr(gen_resp, "finish_reason", None),
            retrieval_response=retrieval_resp,
            rerank_response=rerank_resp,
            generation_response=gen_resp,
        )

        if save_to_history:
            turn_record = ConversationTurn(
                turn_id=turn_id,
                turn_index=turn_index,
                user_query=original_query,
                effective_query=rewrite_trace.effective_query,
                was_rewritten=rewrite_trace.was_rewritten,
                rewrite_method=rewrite_trace.method,
                answer=response.answer,
                abstained=response.abstained,
                is_grounded=bool(_extract_attr_or_key(response.verification, "is_grounded", False)),
                model=response.model,
                backend=response.backend,
                filters=filters,
                cited_ids=[str(_extract_attr_or_key(c, "citation_id", "")) for c in verified_cits],
                citation_labels=[str(_extract_attr_or_key(c, "display_label", "")) for c in verified_cits],
                suggested_followups=suggested_followups,
                latency_ms=latency.to_dict(),
                usage=_serialize_obj(response.usage) or {},
                created_at=response.created_at,
            )
            self.sessions.append_turn(session.session_id, turn_record)

        self.telemetry.record_turn(response)
        return response

    # ------------------------------------------------------------------
    # Public Orchestration API (Sync, Streaming, Batch, Feedback, Health)
    # ------------------------------------------------------------------

    def ask(
        self,
        query: str,
        session_id: str | None = None,
        filters: dict[str, Any] | None = None,
        retrieve_top_k: int | None = None,
        rerank_top_n: int | None = None,
        retrieval_mode: str | None = None,
        fusion_method: str | None = None,
        enable_reranker: bool | None = None,
        rewrite_followup: bool | None = None,
        use_parent: bool | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        min_rerank_probability: float | None = None,
        include_prompt: bool = False,
        save_to_history: bool = True,
    ) -> PipelineResponse:
        """Execute a full end-to-end RAG turn (Rewrite -> Retrieve -> Rerank -> Generate -> Verify)."""
        t_start = time.perf_counter()
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise ValueError("Query must be a non-empty string.")

        session = self.sessions.get_or_create(session_id)
        chat_history = session.to_chat_history(max_turns=self.config.max_history_turns)
        effective_filters = self._resolve_filters(session, filters)

        # Stage 1: Follow-up query rewriting
        rewrite_trace = self._rewrite_query_stage(
            query=cleaned_query,
            chat_history=chat_history,
            rewrite_followup=rewrite_followup,
        )

        # Stage 2 & 3: Step 5 Hybrid Retrieval -> Step 6 Cross-Encoder Reranking
        retrieval_resp, rerank_resp, passages_for_llm, retrieval_summary, rerank_summary = (
            self._run_retrieval_and_rerank(
                effective_query=rewrite_trace.effective_query,
                filters=effective_filters,
                retrieve_top_k=retrieve_top_k,
                rerank_top_n=rerank_top_n,
                retrieval_mode=retrieval_mode,
                fusion_method=fusion_method,
                enable_reranker=enable_reranker,
            )
        )

        # Stage 4: Step 7 Grounded LLM Generation + Inline Citation Verification
        assert self._llm_service is not None
        eff_use_parent = self.config.use_parent_context if use_parent is None else bool(use_parent)
        gen_resp = self._llm_service.generate(
            query=cleaned_query,
            passages=passages_for_llm,
            chat_history=chat_history,
            use_parent=eff_use_parent,
            temperature=temperature,
            max_tokens=max_tokens,
            min_rerank_probability=min_rerank_probability,
            include_prompt_in_response=include_prompt,
        )

        return self._finalize_turn(
            session=session,
            original_query=cleaned_query,
            rewrite_trace=rewrite_trace,
            filters=effective_filters,
            retrieval_resp=retrieval_resp,
            rerank_resp=rerank_resp,
            passages_for_llm=passages_for_llm,
            retrieval_summary=retrieval_summary,
            rerank_summary=rerank_summary,
            gen_resp=gen_resp,
            t_start=t_start,
            save_to_history=save_to_history,
        )

    def ask_stream(
        self,
        query: str,
        session_id: str | None = None,
        filters: dict[str, Any] | None = None,
        retrieve_top_k: int | None = None,
        rerank_top_n: int | None = None,
        retrieval_mode: str | None = None,
        fusion_method: str | None = None,
        enable_reranker: bool | None = None,
        rewrite_followup: bool | None = None,
        use_parent: bool | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        min_rerank_probability: float | None = None,
        include_prompt: bool = False,
        save_to_history: bool = True,
    ) -> Iterator[PipelineStreamEvent]:
        """Stream end-to-end RAG stage events and LLM token deltas for Step 9 FastAPI SSE / Step 10 UI."""
        t_start = time.perf_counter()
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise ValueError("Query must be a non-empty string.")

        session = self.sessions.get_or_create(session_id)
        chat_history = session.to_chat_history(max_turns=self.config.max_history_turns)
        effective_filters = self._resolve_filters(session, filters)

        # Stage 1: Follow-up query rewriting
        yield PipelineStreamEvent(
            type="status",
            stage="rewrite",
            data={"session_id": session.session_id, "message": "Analyzing conversation history & query"},
        )
        rewrite_trace = self._rewrite_query_stage(
            query=cleaned_query,
            chat_history=chat_history,
            rewrite_followup=rewrite_followup,
        )
        yield PipelineStreamEvent(
            type="rewrite",
            stage="rewrite",
            data=rewrite_trace.to_dict(),
        )

        # Stage 2 & 3: Retrieval & Reranking
        yield PipelineStreamEvent(
            type="status",
            stage="retrieval",
            data={"message": "Running hybrid FAISS + BM25 retrieval"},
        )
        retrieval_resp, rerank_resp, passages_for_llm, retrieval_summary, rerank_summary = (
            self._run_retrieval_and_rerank(
                effective_query=rewrite_trace.effective_query,
                filters=effective_filters,
                retrieve_top_k=retrieve_top_k,
                rerank_top_n=rerank_top_n,
                retrieval_mode=retrieval_mode,
                fusion_method=fusion_method,
                enable_reranker=enable_reranker,
            )
        )
        yield PipelineStreamEvent(
            type="retrieval",
            stage="retrieval",
            data={
                **retrieval_summary,
                "latency_ms": round(float(getattr(getattr(retrieval_resp, "latency", None), "total_ms", 0.0)), 3),
            },
        )
        if rerank_summary is not None:
            rr_ms = (
                float(getattr(getattr(rerank_resp, "latency", None), "total_ms", 0.0))
                if rerank_resp is not None
                else 0.0
            )
            yield PipelineStreamEvent(
                type="rerank",
                stage="rerank",
                data={**rerank_summary, "latency_ms": round(rr_ms, 3)},
            )

        # Stage 4: Streamed Grounded LLM Generation
        yield PipelineStreamEvent(
            type="status",
            stage="generation",
            data={"message": "Generating grounded answer with inline citations"},
        )
        assert self._llm_service is not None
        eff_use_parent = self.config.use_parent_context if use_parent is None else bool(use_parent)
        gen_resp: Any | None = None

        for ev in self._llm_service.generate_stream(
            query=cleaned_query,
            passages=passages_for_llm,
            chat_history=chat_history,
            use_parent=eff_use_parent,
            temperature=temperature,
            max_tokens=max_tokens,
            min_rerank_probability=min_rerank_probability,
            include_prompt_in_response=include_prompt,
        ):
            if ev.type == "token":
                yield PipelineStreamEvent(type="token", stage="generation", delta=ev.delta)
            elif ev.type == "final":
                gen_resp = ev.response

        if gen_resp is None:
            raise RuntimeError("Step 7 generate_stream ended without emitting a final GenerationResponse.")

        final_response = self._finalize_turn(
            session=session,
            original_query=cleaned_query,
            rewrite_trace=rewrite_trace,
            filters=effective_filters,
            retrieval_resp=retrieval_resp,
            rerank_resp=rerank_resp,
            passages_for_llm=passages_for_llm,
            retrieval_summary=retrieval_summary,
            rerank_summary=rerank_summary,
            gen_resp=gen_resp,
            t_start=t_start,
            save_to_history=save_to_history,
        )
        yield PipelineStreamEvent(type="final", stage="complete", response=final_response)

    def ask_batch(
        self,
        queries: Sequence[str],
        shared_session: bool = False,
        session_id: str | None = None,
        **ask_kwargs: Any,
    ) -> list[PipelineResponse]:
        """Run a sequence of queries either as independent turns or as a single multi-turn session."""
        results: list[PipelineResponse] = []
        active_sid = (
            self.sessions.get_or_create(session_id).session_id if shared_session else None
        )
        for q in queries:
            resp = self.ask(
                query=q,
                session_id=active_sid if shared_session else None,
                **ask_kwargs,
            )
            results.append(resp)
        return results

    def record_feedback(
        self,
        session_id: str,
        turn_id: str,
        rating: FeedbackRating,
        comment: str | None = None,
        corrected_answer: str | None = None,
        tags: Sequence[str] | None = None,
    ) -> TurnFeedback:
        """Record explicit user feedback for a completed turn and update telemetry counters."""
        fb = self.sessions.record_feedback(
            session_id=session_id,
            turn_id=turn_id,
            rating=rating,
            comment=comment,
            corrected_answer=corrected_answer,
            tags=tags,
        )
        self.telemetry.record_feedback(rating)
        logger.info(
            "Recorded feedback %s | session=%s | turn=%s | rating=%s | tags=%s",
            fb.feedback_id,
            session_id,
            turn_id,
            rating,
            fb.tags,
        )
        return fb

    def get_session(self, session_id: str) -> ConversationSession | None:
        return self.sessions.get(session_id)

    def list_sessions(self) -> list[dict[str, Any]]:
        return self.sessions.list_sessions()

    def set_session_filters(self, session_id: str, filters: dict[str, Any] | None) -> ConversationSession:
        return self.sessions.set_session_filters(session_id, filters)

    def reset_session(self, session_id: str) -> ConversationSession:
        return self.sessions.reset_session(session_id)

    def delete_session(self, session_id: str) -> bool:
        return self.sessions.delete_session(session_id)

    def get_metrics(self) -> dict[str, Any]:
        return self.telemetry.summary()

    def health(self) -> dict[str, Any]:
        """Return component readiness and live telemetry summary for Step 9 ``GET /health``."""
        vs = getattr(self._retriever, "vector_store", None)
        bm25 = getattr(self._retriever, "bm25", None)
        llm_model = (
            self._llm_service._effective_model_name()
            if self._llm_service is not None and hasattr(self._llm_service, "_effective_model_name")
            else getattr(self._llm_service, "model", None)
        )
        return {
            "status": "ok",
            "initialized_at": self.initialized_at,
            "init_elapsed_ms": round(self.init_elapsed_ms, 2),
            "components": {
                "vector_store": {
                    "loaded": vs is not None,
                    "vectors": int(getattr(vs, "ntotal", 0)) if vs is not None else 0,
                    "dimension": int(getattr(vs, "dimension", 0)) if vs is not None else 0,
                    "embedding_model": getattr(vs, "embedding_model", None) if vs is not None else None,
                    "parents": len(getattr(vs, "parents_by_id", {}) or {}) if vs is not None else 0,
                },
                "bm25": {
                    "loaded": bm25 is not None,
                    "docs": int(getattr(bm25, "num_docs", 0)) if bm25 is not None else 0,
                    "vocab_size": int(getattr(bm25, "vocab_size", 0)) if bm25 is not None else 0,
                },
                "reranker": {
                    "enabled": self.config.enable_reranker,
                    "loaded": self._reranker is not None,
                    "model": getattr(self._reranker, "resolved_model", self.config.reranker_model)
                    if self._reranker is not None
                    else None,
                    "backend": getattr(self._reranker, "backend", None) if self._reranker is not None else None,
                },
                "llm": {
                    "loaded": self._llm_service is not None,
                    "backend": getattr(self._llm_service, "backend", None) if self._llm_service is not None else None,
                    "model": llm_model,
                    "endpoint": getattr(self._llm_service, "endpoint", None) if self._llm_service is not None else None,
                },
            },
            "active_sessions": self.sessions.count(),
            "telemetry": self.telemetry.summary(),
        }


# ---------------------------------------------------------------------------
# Logging & CLI Formatting
# ---------------------------------------------------------------------------


def _create_run_log_path(log_dir: Path) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    base_name = f"rag_pipeline_{now.strftime('%Y-%m-%d_%H-%M-%S')}"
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


def _log_pipeline_response(response: PipelineResponse, already_streamed: bool = False) -> None:
    lat = response.latency
    ver = response.verification
    usage = response.usage

    logger.info(
        "Turn #%d (%s | %s) | query=%r | rewritten=%s (%s) | filters=%s",
        response.turn_index,
        response.session_id,
        response.turn_id,
        response.original_query,
        response.rewrite_trace.was_rewritten,
        response.rewrite_trace.method,
        response.filters,
    )
    if response.rewrite_trace.was_rewritten:
        logger.info("Rewritten Query: %r", response.effective_query)

    logger.info(
        "Status: backend=%s | model=%s | grounded=%s | abstained=%s | citations=%d/%d | tokens=%d (%d+%d)",
        response.backend,
        response.model,
        _extract_attr_or_key(ver, "is_grounded", False),
        response.abstained,
        int(_extract_attr_or_key(ver, "valid_cited_count", 0) or 0),
        int(_extract_attr_or_key(ver, "total_context_sources", 0) or 0),
        int(_extract_attr_or_key(usage, "total_tokens", 0) or 0),
        int(_extract_attr_or_key(usage, "prompt_tokens", 0) or 0),
        int(_extract_attr_or_key(usage, "completion_tokens", 0) or 0),
    )
    logger.info(
        "Latency (end-to-end=%.1fms): rewrite=%.1fms | retrieve=%.1fms (embed=%.1f, dense=%.1f, sparse=%.1f) | "
        "rerank=%.1fms | llm=%.1fms (ttft=%.1fms) | verify=%.1fms",
        lat.end_to_end_ms,
        lat.query_rewrite_ms,
        lat.retrieval_ms,
        lat.query_embed_ms,
        lat.dense_search_ms,
        lat.sparse_search_ms,
        lat.rerank_ms,
        lat.llm_total_ms,
        lat.llm_ttft_ms,
        lat.citation_verify_ms,
    )

    warnings = _extract_attr_or_key(ver, "grounding_warnings", []) or []
    for warn in warnings:
        logger.warning("Grounding warning: %s", warn)

    if not already_streamed:
        logger.info("\n--- Grounded Answer ---\n%s", response.answer)

    cits_to_log = response.verified_citations or response.all_citations
    if cits_to_log:
        heading = "Verified Citations" if response.verified_citations else "Context Sources (Uncited)"
        logger.info("%s:", heading)
        for cit in cits_to_log:
            prob = _extract_attr_or_key(cit, "rerank_probability")
            prob_str = f"prob={prob:.4f}" if prob is not None else "prob=-"
            logger.info(
                "  %s | %s | mentions=%d | %s",
                _extract_attr_or_key(cit, "citation_id", ""),
                prob_str,
                int(_extract_attr_or_key(cit, "mention_count", 0) or 0),
                _extract_attr_or_key(cit, "display_label", ""),
            )

    if response.suggested_followups:
        logger.info("Suggested Follow-Ups (use '/followup <n>' in interactive mode):")
        for idx, sq in enumerate(response.suggested_followups, start=1):
            logger.info("  [%d] %s", idx, sq)


def _execute_cli_turn(
    pipeline: RAGPipeline,
    query: str,
    session_id: str | None,
    filters: dict[str, Any] | None,
    stream: bool,
    include_prompt: bool,
) -> PipelineResponse:
    if stream:
        final_resp: PipelineResponse | None = None
        printed_header = False
        for ev in pipeline.ask_stream(
            query=query,
            session_id=session_id,
            filters=filters,
            include_prompt=include_prompt,
        ):
            if ev.type == "rewrite" and ev.data and ev.data.get("was_rewritten"):
                logger.info("Rewritten follow-up query -> %r", ev.data.get("effective_query"))
            elif ev.type == "token":
                if not printed_header:
                    sys.stdout.write("\n--- Grounded Answer (Streaming) ---\n")
                    printed_header = True
                sys.stdout.write(ev.delta)
                sys.stdout.flush()
            elif ev.type == "final":
                final_resp = ev.response
        if printed_header:
            sys.stdout.write("\n")
            sys.stdout.flush()
        assert final_resp is not None
        _log_pipeline_response(final_resp, already_streamed=True)
        return final_resp

    resp = pipeline.ask(
        query=query,
        session_id=session_id,
        filters=filters,
        include_prompt=include_prompt,
    )
    _log_pipeline_response(resp, already_streamed=False)
    return resp


def _run_interactive_repl(
    pipeline: RAGPipeline,
    session_id: str | None,
    initial_filters: dict[str, Any] | None,
    stream: bool,
    include_prompt: bool,
) -> list[PipelineResponse]:
    hr_mod = _load_retriever_module()
    session = pipeline.sessions.get_or_create(session_id, active_filters=initial_filters)
    responses: list[PipelineResponse] = []
    last_response: PipelineResponse | None = None

    logger.info(
        "Interactive FIS Asset Finance RAG Pipeline | session=%s | Type '/help' for commands, 'exit' to quit.",
        session.session_id,
    )

    while True:
        try:
            raw_input = input("\nAsk> ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not raw_input:
            continue
        low = raw_input.lower()
        if low in ("exit", "quit", ":q", "/exit", "/quit"):
            break

        if low in ("/help", "help"):
            print(
                "\nCommands:\n"
                "  /followup <n>                 Ask suggested follow-up #n from the previous answer\n"
                "  /feedback up|down [comment]   Record feedback on the last answer\n"
                "  /filter key=value             Set a sticky session metadata filter (e.g. source_system=JIRA)\n"
                "  /filter clear                 Clear sticky session metadata filters\n"
                "  /history                      Show conversation turns & query rewrites in this session\n"
                "  /metrics                      Show end-to-end latency percentiles & token telemetry\n"
                "  /health                       Show loaded pipeline components & index stats\n"
                "  /export <path.json>           Export this session transcript to JSON\n"
                "  /reset (or reset)             Clear conversation history in this session\n"
                "  /exit (or exit)               Quit interactive session"
            )
            continue

        if low in ("/reset", "reset"):
            pipeline.reset_session(session.session_id)
            last_response = None
            logger.info("Conversation history cleared for session %s.", session.session_id)
            continue

        if low == "/history":
            sess = pipeline.get_session(session.session_id)
            if not sess or not sess.turns:
                logger.info("No turns recorded yet in session %s.", session.session_id)
            else:
                for t in sess.turns:
                    rw = f" -> rewritten: {t.effective_query!r}" if t.was_rewritten else ""
                    fb_str = f" | fb={t.feedback.rating}" if t.feedback else ""
                    e2e = t.latency_ms.get("end_to_end_ms", 0.0)
                    logger.info(
                        "  #%d [%s] (%.1fms%s) Q: %r%s | cites=%s",
                        t.turn_index,
                        t.turn_id,
                        e2e,
                        fb_str,
                        t.user_query,
                        rw,
                        ",".join(t.cited_ids) or "none",
                    )
            continue

        if low == "/metrics":
            print(json.dumps(pipeline.get_metrics(), indent=2, ensure_ascii=False))
            continue

        if low == "/health":
            print(json.dumps(pipeline.health(), indent=2, ensure_ascii=False))
            continue

        if low.startswith("/filter"):
            arg_str = raw_input[len("/filter") :].strip()
            if not arg_str or arg_str.lower() == "clear":
                pipeline.set_session_filters(session.session_id, None)
                logger.info("Cleared sticky session filters.")
            else:
                try:
                    parsed = hr_mod.parse_filter_args(None, arg_str.split())
                    pipeline.set_session_filters(session.session_id, parsed)
                    logger.info("Updated sticky session filters: %s", parsed)
                except ValueError as exc:
                    logger.warning("Invalid filter syntax: %s", exc)
            continue

        if low.startswith("/feedback"):
            if last_response is None:
                logger.warning("No completed turn yet to attach feedback to.")
                continue
            parts = raw_input.split(None, 2)
            if len(parts) < 2 or parts[1].lower() not in ("up", "down", "neutral"):
                logger.warning("Usage: /feedback up|down|neutral [optional comment]")
                continue
            rating_val: FeedbackRating = parts[1].lower()  # type: ignore[assignment]
            comment_val = parts[2].strip() if len(parts) > 2 else None
            fb = pipeline.record_feedback(
                session_id=last_response.session_id,
                turn_id=last_response.turn_id,
                rating=rating_val,
                comment=comment_val,
            )
            last_response.feedback = fb
            continue

        if low.startswith("/export"):
            parts = raw_input.split(None, 1)
            if len(parts) < 2 or not parts[1].strip():
                logger.warning("Usage: /export <output_path.json>")
                continue
            out_path = Path(parts[1].strip())
            sess = pipeline.get_session(session.session_id)
            if sess is not None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(sess.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
                logger.info("Exported session %s to %s", session.session_id, out_path)
            continue

        if low.startswith("/followup"):
            parts = raw_input.split(None, 1)
            if last_response is None or not last_response.suggested_followups:
                logger.warning("No suggested follow-up questions available from the previous turn.")
                continue
            idx = 1
            if len(parts) > 1 and parts[1].strip().isdigit():
                idx = int(parts[1].strip())
            if idx < 1 or idx > len(last_response.suggested_followups):
                logger.warning(
                    "Choose a follow-up index between 1 and %d.", len(last_response.suggested_followups)
                )
                continue
            raw_input = last_response.suggested_followups[idx - 1]
            logger.info("Asking suggested follow-up #%d: %r", idx, raw_input)

        resp = _execute_cli_turn(
            pipeline=pipeline,
            query=raw_input,
            session_id=session.session_id,
            filters=None,
            stream=stream,
            include_prompt=include_prompt,
        )
        last_response = resp
        responses.append(resp)

    return responses


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Step 8 End-to-End RAG Orchestration Pipeline & Feedback Loop "
            "(Query Rewrite -> Step 5 Hybrid Retrieval -> Step 6 Reranker -> Step 7 Grounded LLM)."
        )
    )

    # Execution modes
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Single question to run end-to-end through Steps 5 -> 6 -> 7 -> 8.",
    )
    parser.add_argument(
        "--conversation",
        action="append",
        default=None,
        help=(
            "Repeatable flag to run a scripted multi-turn conversation in one shared session "
            "(e.g. --conversation 'Q1' --conversation 'Follow-up Q2')."
        ),
    )
    parser.add_argument(
        "--queries-file",
        type=Path,
        default=None,
        help="UTF-8 text file with one question per line.",
    )
    parser.add_argument(
        "--shared-session",
        action="store_true",
        help="When using --queries-file, run all lines inside one shared multi-turn session.",
    )
    parser.add_argument(
        "--session-id",
        type=str,
        default=None,
        help="Explicit session ID to create or resume (useful with --session-dir).",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Launch interactive multi-turn RAG chat REPL with /followup, /feedback, /filter, and /metrics.",
    )

    # Step 8 orchestration & persistence
    parser.add_argument(
        "--no-rewrite",
        action="store_true",
        help="Disable conversational follow-up query rewriting.",
    )
    parser.add_argument(
        "--no-followups",
        action="store_true",
        help="Disable grounded follow-up question suggestions.",
    )
    parser.add_argument(
        "--max-history-turns",
        type=int,
        default=6,
        help="Maximum prior user/assistant turns kept in LLM & rewriter window (default: 6).",
    )
    parser.add_argument(
        "--session-dir",
        type=Path,
        default=None,
        help="Optional directory to persist multi-turn session JSON files and feedback.jsonl.",
    )
    parser.add_argument(
        "--telemetry-jsonl",
        type=Path,
        default=None,
        help="Optional path to append structured per-turn end-to-end latency telemetry JSONL.",
    )

    # Step 5 Retrieval options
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
        help="Optional path to load/save cached BM25 inverted index JSON.",
    )
    parser.add_argument(
        "--retrieve-top-k",
        type=int,
        default=20,
        help="Candidate passages retrieved by Step 5 HybridRetriever (default: 20).",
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
        help="Step 5 fusion method (default: rrf).",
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

    # Step 6 Reranker options
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="Bypass Step 6 cross-encoder reranking (ablation / low-latency mode).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=5,
        help="Top reranked passages passed to Step 7 LLM (default: 5).",
    )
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
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=None,
        help="Optional Step 6 minimum reranker score threshold.",
    )

    # Step 7 LLM options
    parser.add_argument(
        "--backend",
        choices=["auto", "hf_router", "azure_openai", "openai_compatible", "ollama", "extractive"],
        default="auto",
        help="Step 7 LLM backend (default: auto).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional LLM model ID or Azure deployment name.",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="Optional Hugging Face Router provider suffix.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Optional custom OpenAI-compatible chat completions URL.",
    )
    parser.add_argument(
        "--azure-endpoint",
        type=str,
        default=None,
        help="Azure OpenAI resource endpoint.",
    )
    parser.add_argument(
        "--azure-deployment",
        type=str,
        default=None,
        help="Azure OpenAI deployment name.",
    )
    parser.add_argument(
        "--azure-api-version",
        type=str,
        default=None,
        help="Azure OpenAI API version.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="LLM sampling temperature (default: 0.1).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="LLM max completion tokens (default: 1024).",
    )
    parser.add_argument(
        "--min-rerank-prob",
        type=float,
        default=None,
        help="Minimum top rerank probability to attempt generation (abstains if below).",
    )
    parser.add_argument(
        "--use-child-context",
        action="store_true",
        help="Send child chunk content instead of expanded parent_content to Step 7 LLM.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream answer tokens live to stdout via SSE.",
    )
    parser.add_argument(
        "--fallback-extractive",
        action="store_true",
        help="Fall back to deterministic grounded extractive summary if LLM API fails.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=DEFAULT_ENV_PATH,
        help=f"Path to .env file with API credentials (default: {DEFAULT_ENV_PATH}).",
    )

    # Output & logging
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write structured pipeline turn result(s) & metrics JSON.",
    )
    parser.add_argument(
        "--include-stage-details",
        action="store_true",
        help="Include full Step 5 and Step 6 passage payloads in JSON output.",
    )
    parser.add_argument(
        "--show-prompt",
        action="store_true",
        help="Include full LLM prompt messages in JSON output.",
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
        has_batch_input = bool(args.query or args.conversation or args.queries_file)
        if not interactive_mode and not has_batch_input:
            if sys.stdin is not None and sys.stdin.isatty():
                interactive_mode = True
                logger.info(
                    "No --query, --conversation, or --queries-file provided; launching interactive RAG chat."
                )
            else:
                raise ValueError(
                    "Provide --query \"...\", --conversation \"Q1\" --conversation \"Q2\", "
                    "--queries-file <path>, or --interactive."
                )

        hr_mod = _load_retriever_module()
        filters = hr_mod.parse_filter_args(args.filter_source, args.filters)

        config = PipelineConfig(
            vector_db_dir=args.vector_db_dir,
            env_path=args.env_file,
            bm25_cache_path=args.bm25_cache,
            session_store_dir=args.session_dir,
            telemetry_jsonl_path=args.telemetry_jsonl,
            retrieve_top_k=args.retrieve_top_k,
            retrieval_mode=args.mode,
            fusion_method=args.fusion,
            default_filters=None if interactive_mode else filters,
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
            fallback_to_extractive=args.fallback_extractive,
            max_history_turns=args.max_history_turns,
            enable_query_rewriting=not args.no_rewrite,
            enable_followup_suggestions=not args.no_followups,
            warmup_on_init=True,
        )

        pipeline = RAGPipeline(config=config)
        health_info = pipeline.health()
        logger.info(
            "RAGPipeline ready in %.1fms | vectors=%d | reranker=%s | llm=%s (%s)",
            pipeline.init_elapsed_ms,
            health_info["components"]["vector_store"]["vectors"],
            health_info["components"]["reranker"]["model"] if config.enable_reranker else "disabled",
            health_info["components"]["llm"]["backend"],
            health_info["components"]["llm"]["model"],
        )

        responses: list[PipelineResponse] = []

        if interactive_mode:
            responses = _run_interactive_repl(
                pipeline=pipeline,
                session_id=args.session_id,
                initial_filters=filters,
                stream=args.stream,
                include_prompt=args.show_prompt,
            )
        elif args.conversation:
            sess = pipeline.sessions.get_or_create(args.session_id)
            for turn_query in args.conversation:
                q = turn_query.strip()
                if not q:
                    continue
                resp = _execute_cli_turn(
                    pipeline=pipeline,
                    query=q,
                    session_id=sess.session_id,
                    filters=filters,
                    stream=args.stream,
                    include_prompt=args.show_prompt,
                )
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
                raise ValueError("No valid non-empty queries were provided.")

            shared_sid = (
                pipeline.sessions.get_or_create(args.session_id).session_id
                if (args.shared_session or args.session_id)
                else None
            )
            for q in queries:
                resp = _execute_cli_turn(
                    pipeline=pipeline,
                    query=q,
                    session_id=shared_sid,
                    filters=filters,
                    stream=args.stream,
                    include_prompt=args.show_prompt,
                )
                responses.append(resp)

        summary_payload = {
            "total_turns": len(responses),
            "metrics": pipeline.get_metrics(),
            "results": [
                r.to_dict(
                    include_stage_details=args.include_stage_details,
                    include_prompt=args.show_prompt,
                )
                for r in responses
            ],
        }

        if args.output_json and responses:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(
                json.dumps(summary_payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            logger.info("Saved end-to-end pipeline JSON results to: %s", args.output_json)

        if responses and not interactive_mode:
            summary_block = (
                "\n=== Step 8 RAG Pipeline Summary ===\n"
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
        logger.error("Step 8 RAG pipeline failed: %s", exc)
        return 1
    finally:
        if file_handler is not None:
            logging.getLogger().removeHandler(file_handler)
            file_handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
