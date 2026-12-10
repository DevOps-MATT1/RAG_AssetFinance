"""Text embedding pipeline for the FIS Asset Finance RAG system (Step 3).

Implements Step 3 (Embedding) downstream of:
  - Step 1 (Ingestion): ``scr/1_Ingestion/loader.py``
  - Step 2 (Chunking):  ``scr/2_Chunking/Chunker.py``
                        -> ``scr/2_Chunking/output/chunks_*.jsonl``

Default configuration:
  - Model:   ``BAAI/bge-large-en-v1.5`` (1024-dim, 512-token context window)
  - Backend: ``local_onnx`` (runs official Hugging Face ONNX weights locally via
             ``onnxruntime`` + ``tokenizers`` — zero API inference credits needed)
  - Input:   ``scr/2_Chunking/output/chunks_hierarchical_children.jsonl``
             (falls back to ``chunks_recursive.jsonl`` / ``chunks_*.jsonl``)
  - Output:  ``scr/3_Embedding/Data/vector_embeddings.jsonl``
  - API Key: Loaded from ``.env`` (``HUGGINGFACEHUB_API_TOKEN``, ``HF_TOKEN``,
             or ``HUGGINGFACE_API_KEY``) for Hugging Face Hub downloads / APIs
  - Logs:    Timestamped log file in ``scr/3_Embedding/`` recording Date,
             Chunk ID, Chunk Text, Embedding Dimension, and Time Taken for
             every processed chunk, plus an end-of-run JSON summary.

Supported backends:
  1. ``local_onnx`` (default)
     Downloads and caches the model's official ``onnx/model.onnx`` and
     ``tokenizer.json`` from Hugging Face Hub (using the token in ``.env``) and
     runs fast multi-threaded inference locally with ``onnxruntime`` + ``numpy``.
     Auto-detects pooling mode (CLS vs. mean) from ``1_Pooling/config.json``.
  2. ``hf_router``
     Hugging Face Inference Router OpenAI-compatible embeddings endpoint
     (``https://router.huggingface.co/v1/embeddings``).
  3. ``hf_inference``
     Hugging Face Serverless Feature-Extraction endpoint
     (``https://router.huggingface.co/hf-inference/models/<model>/pipeline/feature-extraction``).
  4. ``openai_compatible``
     Any OpenAI-compatible ``/v1/embeddings`` endpoint (e.g., Ollama
     ``http://localhost:11434/v1/embeddings``, vLLM, LM Studio, DeepInfra direct).
  5. ``local``
     Local inference via ``sentence-transformers`` (lazy import).

Note on BGE passage vs. query formatting:
  Per the ``BAAI/bge-large-en-v1.5`` specification, document/passage chunks are
  embedded as raw text (no prefix). Only short retrieval queries prepend
  ``"Represent this sentence for searching relevant passages: "`` at query time
  (Step 5).
"""

from __future__ import annotations

import argparse
import glob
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

BackendType = Literal["local_onnx", "hf_router", "hf_inference", "openai_compatible", "local"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_CHUNKING_OUTPUT_DIR = PROJECT_ROOT / "scr" / "2_Chunking" / "output"
DEFAULT_EMBEDDING_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_PATH = DEFAULT_EMBEDDING_DIR / "Data" / "vector_embeddings.jsonl"

DEFAULT_MODEL = "BAAI/bge-large-en-v1.5"
HF_ROUTER_EMBEDDINGS_URL = "https://router.huggingface.co/v1/embeddings"
HF_INFERENCE_URL_TEMPLATE = (
    "https://router.huggingface.co/hf-inference/models/{model}/pipeline/feature-extraction"
)

ENV_TOKEN_KEYS: tuple[str, ...] = (
    "HUGGINGFACEHUB_API_TOKEN",
    "HF_TOKEN",
    "HUGGINGFACE_API_KEY",
)

RETRYABLE_HTTP_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _local_now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, int(len(sorted_values) * pct))
    return sorted_values[idx]


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def _sanitize_chunk_text_for_log(text: str, max_chars: int = 200) -> str:
    """Format chunk text onto a single readable line for per-chunk log entries."""
    single_line = " ".join(text.replace("\r\n", "\n").replace("\r", "\n").splitlines()).strip()
    if max_chars > 0 and len(single_line) > max_chars:
        return single_line[:max_chars].rstrip() + "..."
    return single_line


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


# ---------------------------------------------------------------------------
# Core Data Models
# ---------------------------------------------------------------------------


@dataclass
class EmbeddedChunk:
    """A chunk record paired with its dense vector embedding and telemetry."""

    chunk_id: str
    doc_id: str
    content: str
    embedding: list[float]
    embedding_dim: int
    embedding_model: str
    embedded_at: str
    embedding_time_sec: float
    strategy: str = ""
    level: str = ""
    chunk_index: int = 0
    parent_id: str | None = None
    char_count: int = 0
    token_estimate: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "parent_id": self.parent_id,
            "strategy": self.strategy,
            "level": self.level,
            "chunk_index": self.chunk_index,
            "content": self.content,
            "embedding": self.embedding,
            "embedding_dim": self.embedding_dim,
            "embedding_model": self.embedding_model,
            "embedded_at": self.embedded_at,
            "embedding_time_sec": round(self.embedding_time_sec, 6),
            "char_count": self.char_count,
            "token_estimate": self.token_estimate,
            "metadata": self.metadata,
        }


@dataclass
class SourceEmbeddingStats:
    """Per-source embedding telemetry."""

    source: str
    chunks_embedded: int = 0
    chunks_skipped_existing: int = 0
    chunks_skipped_empty: int = 0
    chunks_failed: int = 0
    embedding_dim: int = 0
    total_time_sec: float = 0.0
    avg_time_sec: float = 0.0
    max_time_sec: float = 0.0


@dataclass
class EmbeddingRunSummary:
    """Aggregate summary emitted at the end of an embedding run."""

    model: str
    backend: str
    provider: str | None
    endpoint: str
    input_files: list[str]
    output_path: str
    total_chunks_loaded: int = 0
    total_chunks_filtered_out: int = 0
    total_chunks_skipped_existing: int = 0
    total_chunks_embedded: int = 0
    total_chunks_failed: int = 0
    embedding_dim: int = 0
    batch_size: int = 16
    normalized: bool = True
    total_elapsed_seconds: float = 0.0
    avg_chunk_time_sec: float = 0.0
    p90_chunk_time_sec: float = 0.0
    max_chunk_time_sec: float = 0.0
    sources: dict[str, SourceEmbeddingStats] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "backend": self.backend,
            "provider": self.provider,
            "endpoint": self.endpoint,
            "input_files": self.input_files,
            "output_path": self.output_path,
            "total_chunks_loaded": self.total_chunks_loaded,
            "total_chunks_filtered_out": self.total_chunks_filtered_out,
            "total_chunks_skipped_existing": self.total_chunks_skipped_existing,
            "total_chunks_embedded": self.total_chunks_embedded,
            "total_chunks_failed": self.total_chunks_failed,
            "embedding_dim": self.embedding_dim,
            "batch_size": self.batch_size,
            "normalized": self.normalized,
            "total_elapsed_seconds": round(self.total_elapsed_seconds, 3),
            "avg_chunk_time_sec": round(self.avg_chunk_time_sec, 6),
            "p90_chunk_time_sec": round(self.p90_chunk_time_sec, 6),
            "max_chunk_time_sec": round(self.max_chunk_time_sec, 6),
            "sources": {name: asdict(st) for name, st in self.sources.items()},
        }


# ---------------------------------------------------------------------------
# Input / Output Chunk Loading Helpers
# ---------------------------------------------------------------------------


def resolve_input_files(input_spec: str | Path | None = None) -> list[Path]:
    """Resolve one or more ``chunks_*.jsonl`` files from an explicit path, glob, or default."""
    if input_spec is None:
        preferred = [
            DEFAULT_CHUNKING_OUTPUT_DIR / "chunks_hierarchical_children.jsonl",
            DEFAULT_CHUNKING_OUTPUT_DIR / "chunks_recursive.jsonl",
            DEFAULT_CHUNKING_OUTPUT_DIR / "chunks_hierarchical.jsonl",
        ]
        for candidate in preferred:
            if candidate.exists():
                return [candidate]
        fallback = sorted(DEFAULT_CHUNKING_OUTPUT_DIR.glob("chunks_*.jsonl"))
        if fallback:
            return fallback
        raise FileNotFoundError(
            f"No chunk JSONL files found in {DEFAULT_CHUNKING_OUTPUT_DIR}. "
            "Run scr/2_Chunking/Chunker.py first or pass --input."
        )

    spec_str = str(input_spec)
    if any(ch in spec_str for ch in ("*", "?", "[")):
        matches = sorted(Path(p) for p in glob.glob(spec_str))
        if not matches:
            raise FileNotFoundError(f"No files matched input pattern: {spec_str}")
        return matches

    path = Path(input_spec)
    if path.is_dir():
        preferred = path / "chunks_hierarchical_children.jsonl"
        if preferred.exists():
            return [preferred]
        matches = sorted(path.glob("chunks_*.jsonl"))
        if not matches:
            raise FileNotFoundError(f"No chunks_*.jsonl files found in directory: {path}")
        return matches

    if not path.exists():
        raise FileNotFoundError(f"Input chunk JSONL file not found: {path}")
    return [path]


def load_chunks_from_jsonl(
    input_files: Sequence[Path],
    include_parents: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Read chunk records from JSONL files and optionally skip parent-only records.

    Returns ``(chunks_to_embed, filtered_out_count)``.
    """
    chunks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    filtered_out = 0

    for path in input_files:
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc

                level = str(record.get("level") or "").lower()
                if not include_parents and level == "parent":
                    filtered_out += 1
                    continue

                chunk_id = str(record.get("chunk_id") or f"{path.stem}:line{line_no}")
                if chunk_id in seen_ids:
                    filtered_out += 1
                    continue
                seen_ids.add(chunk_id)

                record["chunk_id"] = chunk_id
                chunks.append(record)

    return chunks, filtered_out


def load_existing_chunk_hashes(output_path: Path) -> dict[str, str | None]:
    """Read already-embedded ``chunk_id -> content_hash`` pairs from an existing output JSONL."""
    existing: dict[str, str | None] = {}
    if not output_path.exists():
        return existing

    with output_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = record.get("chunk_id")
            if cid:
                meta = record.get("metadata") or {}
                existing[str(cid)] = meta.get("content_hash")
    return existing


def load_existing_chunk_ids(output_path: Path) -> set[str]:
    """Read already-embedded ``chunk_id`` values from an existing output JSONL for incremental mode."""
    return set(load_existing_chunk_hashes(output_path).keys())


def _compact_jsonl_keep_latest_chunk_id(jsonl_path: Path) -> None:
    """Rewrite *jsonl_path* keeping only the latest line for each ``chunk_id``."""
    if not jsonl_path.exists():
        return
    ordered_lines: list[tuple[str | None, str]] = []
    last_index: dict[str, int] = {}
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            cid: str | None = None
            try:
                rec = json.loads(line)
                if rec.get("chunk_id"):
                    cid = str(rec["chunk_id"])
            except json.JSONDecodeError:
                pass
            idx = len(ordered_lines)
            ordered_lines.append((cid, line))
            if cid is not None:
                last_index[cid] = idx

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for idx, (cid, line) in enumerate(ordered_lines):
            if cid is None or last_index.get(cid) == idx:
                fh.write(line + "\n")


# ---------------------------------------------------------------------------
# Embedding Clients (HF Router, HF Inference, OpenAI-Compatible, Local)
# ---------------------------------------------------------------------------


class EmbeddingAPIError(RuntimeError):
    """Raised when an embedding backend returns a non-retryable error."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _extract_vectors_from_hf_feature_extraction(
    payload: Any,
    expected_count: int,
) -> list[list[float]]:
    """Normalize 1D, 2D, or 3D (token-level) HF feature-extraction responses to 2D vectors."""
    if not isinstance(payload, list) or not payload:
        raise EmbeddingAPIError(f"Unexpected empty or non-list feature-extraction response: {type(payload)}")

    # Single text -> 1D list[float]
    if isinstance(payload[0], (int, float)):
        return [[float(x) for x in payload]]

    # 2D: either batch of sentence embeddings (expected_count > 1) or single-text token embeddings
    if isinstance(payload[0], list) and payload[0] and isinstance(payload[0][0], (int, float)):
        if expected_count == 1 and len(payload) > 1:
            # Mean-pool token embeddings for single input
            dim = len(payload[0])
            n_tokens = len(payload)
            pooled = [sum(float(tok[d]) for tok in payload) / n_tokens for d in range(dim)]
            return [pooled]
        return [[float(x) for x in row] for row in payload]

    # 3D: batch of token-level embeddings -> mean-pool each item
    if (
        isinstance(payload[0], list)
        and payload[0]
        and isinstance(payload[0][0], list)
        and payload[0][0]
        and isinstance(payload[0][0][0], (int, float))
    ):
        results: list[list[float]] = []
        for item in payload:
            dim = len(item[0])
            n_tokens = len(item)
            pooled = [sum(float(tok[d]) for tok in item) / n_tokens for d in range(dim)]
            results.append(pooled)
        return results

    raise EmbeddingAPIError("Unrecognized tensor nesting in HF feature-extraction response.")


class TextEmbedder:
    """Multi-backend text embedding client supporting Local ONNX, HF Router, HF Inference, OpenAI-compatible, and local SentenceTransformers."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        backend: BackendType = "local_onnx",
        api_token: str | None = None,
        provider: str | None = None,
        base_url: str | None = None,
        dimensions: int | None = None,
        normalize: bool = True,
        timeout_sec: float = 120.0,
        max_retries: int = 4,
        retry_backoff_sec: float = 2.0,
    ) -> None:
        self.model = model
        self.backend: BackendType = backend
        self.api_token = api_token
        self.provider = provider
        self.dimensions = dimensions
        self.normalize = normalize
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec
        self._local_model: Any | None = None
        self._onnx_session: Any | None = None
        self._onnx_tokenizer: Any | None = None
        self._onnx_input_names: set[str] = set()
        self._onnx_pooling_mode: str = "cls"
        self._onnx_max_length: int = 512

        if backend == "local_onnx":
            self.endpoint = f"local-onnx://{model}"
        elif backend == "hf_router":
            self.endpoint = base_url or HF_ROUTER_EMBEDDINGS_URL
            if not self.api_token:
                raise ValueError(
                    "Hugging Face API token is required for backend='hf_router'. "
                    "Set HUGGINGFACEHUB_API_TOKEN (or HF_TOKEN) in .env."
                )
        elif backend == "hf_inference":
            self.endpoint = base_url or HF_INFERENCE_URL_TEMPLATE.format(model=model)
            if not self.api_token:
                raise ValueError(
                    "Hugging Face API token is required for backend='hf_inference'. "
                    "Set HUGGINGFACEHUB_API_TOKEN (or HF_TOKEN) in .env."
                )
        elif backend == "openai_compatible":
            if not base_url:
                raise ValueError(
                    "--base-url is required when using backend='openai_compatible' "
                    "(e.g., http://localhost:11434/v1/embeddings)."
                )
            self.endpoint = base_url
        elif backend == "local":
            self.endpoint = f"local://{model}"
        else:
            raise ValueError(f"Unsupported backend: {backend}")

    def warmup(self) -> None:
        """Pre-load local model weights so one-time initialization does not skew chunk timings."""
        if self.backend == "local_onnx":
            self._init_local_onnx()
        elif self.backend == "local":
            self._init_local_sentence_transformer()

    def _effective_router_model(self) -> str:
        if self.provider and ":" not in self.model:
            return f"{self.model}:{self.provider}"
        return self.model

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
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw)
            except urllib.error.HTTPError as exc:
                status = exc.code
                try:
                    err_body = exc.read().decode("utf-8", errors="replace").strip()
                except Exception:
                    err_body = ""

                if status in RETRYABLE_HTTP_STATUS_CODES and attempt <= self.max_retries:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    if retry_after and retry_after.isdigit():
                        sleep_s = float(retry_after)
                    else:
                        sleep_s = self.retry_backoff_sec * (2 ** (attempt - 1))
                    logger.warning(
                        "HTTP %d from %s (attempt %d/%d). Retrying in %.1fs... Details: %s",
                        status,
                        url,
                        attempt,
                        self.max_retries + 1,
                        sleep_s,
                        err_body[:300],
                    )
                    time.sleep(sleep_s)
                    last_error = exc
                    continue

                hint = ""
                if status == 401:
                    hint = " Check that HUGGINGFACEHUB_API_TOKEN in .env is valid."
                elif status == 402:
                    hint = (
                        " Hugging Face Inference Provider credits are exhausted for this account. "
                        "Add HF Inference credits / subscribe to HF PRO, or run locally with "
                        "--backend local (sentence-transformers) or --backend openai_compatible "
                        "(e.g., Ollama)."
                    )
                elif status == 403:
                    hint = " Ensure your HF token has 'Make calls to Inference Providers' permission."
                elif status in (400, 404):
                    hint = " Verify the model name and selected --backend / --provider."

                raise EmbeddingAPIError(
                    f"Embedding API HTTP {status} from {url}: {err_body or exc.reason}.{hint}",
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
                raise EmbeddingAPIError(
                    f"Network error calling {url} after {attempt} attempts: {exc}"
                ) from exc

        raise EmbeddingAPIError(f"Embedding request failed: {last_error}")

    def _embed_openai_style(self, texts: list[str]) -> list[list[float]]:
        headers = {"Content-Type": "application/json"}
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"

        payload: dict[str, Any] = {
            "model": self._effective_router_model() if self.backend == "hf_router" else self.model,
            "input": texts,
            "encoding_format": "float",
        }
        if self.dimensions is not None:
            payload["dimensions"] = self.dimensions

        response = self._post_json_with_retry(self.endpoint, payload, headers)
        data = response.get("data") if isinstance(response, dict) else None
        if not isinstance(data, list) or len(data) != len(texts):
            raise EmbeddingAPIError(
                f"Expected {len(texts)} embeddings from {self.endpoint}, got {type(data).__name__} "
                f"(len={len(data) if isinstance(data, list) else 'N/A'})."
            )

        # Preserve original input order using the 'index' field when present
        ordered = sorted(data, key=lambda item: item.get("index", 0))
        vectors: list[list[float]] = []
        for item in ordered:
            vec = item.get("embedding")
            if not isinstance(vec, list) or not vec:
                raise EmbeddingAPIError("Received empty or invalid 'embedding' field in API response.")
            float_vec = [float(x) for x in vec]
            if self.normalize:
                float_vec = _l2_normalize(float_vec)
            vectors.append(float_vec)
        return vectors

    def _embed_hf_inference(self, texts: list[str]) -> list[list[float]]:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_token}",
        }
        payload: dict[str, Any] = {
            "inputs": texts if len(texts) > 1 else texts[0],
            "options": {"wait_for_model": True},
        }
        response = self._post_json_with_retry(self.endpoint, payload, headers)
        vectors = _extract_vectors_from_hf_feature_extraction(response, expected_count=len(texts))
        if len(vectors) != len(texts):
            raise EmbeddingAPIError(
                f"Expected {len(texts)} vectors from HF inference, got {len(vectors)}."
            )
        if self.normalize:
            vectors = [_l2_normalize(v) for v in vectors]
        return vectors

    def _init_local_onnx(self) -> None:
        if self._onnx_session is not None and self._onnx_tokenizer is not None:
            return
        try:
            import numpy as np  # type: ignore  # noqa: F401
            import onnxruntime as ort  # type: ignore
            from huggingface_hub import hf_hub_download  # type: ignore
            from tokenizers import Tokenizer  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "local_onnx backend requires onnxruntime, numpy, tokenizers, and huggingface_hub. "
                "Install with: pip install onnxruntime numpy tokenizers huggingface_hub"
            ) from exc

        t_load = time.perf_counter()
        logger.info("Preparing local ONNX model from Hugging Face Hub: %s", self.model)

        model_path = hf_hub_download(
            repo_id=self.model,
            filename="onnx/model.onnx",
            token=self.api_token,
        )
        tokenizer_path = hf_hub_download(
            repo_id=self.model,
            filename="tokenizer.json",
            token=self.api_token,
        )

        # Detect pooling mode from 1_Pooling/config.json when available
        pooling_mode = "cls" if "bge" in self.model.lower() else "mean"
        try:
            pooling_cfg_path = hf_hub_download(
                repo_id=self.model,
                filename="1_Pooling/config.json",
                token=self.api_token,
            )
            pooling_cfg = json.loads(Path(pooling_cfg_path).read_text(encoding="utf-8"))
            if pooling_cfg.get("pooling_mode_cls_token"):
                pooling_mode = "cls"
            elif pooling_cfg.get("pooling_mode_mean_tokens"):
                pooling_mode = "mean"
        except Exception:
            pass

        # Detect max_seq_length from sentence_bert_config.json when available
        max_len = 512
        try:
            sb_cfg_path = hf_hub_download(
                repo_id=self.model,
                filename="sentence_bert_config.json",
                token=self.api_token,
            )
            sb_cfg = json.loads(Path(sb_cfg_path).read_text(encoding="utf-8"))
            if isinstance(sb_cfg.get("max_seq_length"), int) and sb_cfg["max_seq_length"] > 0:
                max_len = int(sb_cfg["max_seq_length"])
        except Exception:
            pass

        tokenizer = Tokenizer.from_file(tokenizer_path)
        tokenizer.enable_truncation(max_length=max_len)
        pad_id = tokenizer.token_to_id("[PAD]")
        if pad_id is None:
            pad_id = tokenizer.token_to_id("<pad>") or 0
        pad_token = tokenizer.id_to_token(pad_id) or "[PAD]"
        tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_token)

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        available_providers = ort.get_available_providers()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in available_providers
            else ["CPUExecutionProvider"]
        )
        session = ort.InferenceSession(model_path, sess_options=sess_options, providers=providers)

        self._onnx_session = session
        self._onnx_tokenizer = tokenizer
        self._onnx_input_names = {inp.name for inp in session.get_inputs()}
        self._onnx_pooling_mode = pooling_mode
        self._onnx_max_length = max_len

        logger.info(
            "Loaded ONNX model %s in %.2fs (providers=%s, pooling=%s, max_seq_length=%d)",
            self.model,
            time.perf_counter() - t_load,
            session.get_providers(),
            pooling_mode,
            max_len,
        )

    def _embed_local_onnx(self, texts: list[str]) -> list[list[float]]:
        import numpy as np  # type: ignore

        self._init_local_onnx()
        assert self._onnx_session is not None and self._onnx_tokenizer is not None

        encodings = self._onnx_tokenizer.encode_batch(texts)
        input_ids = np.array([enc.ids for enc in encodings], dtype=np.int64)
        attention_mask = np.array([enc.attention_mask for enc in encodings], dtype=np.int64)

        feed_dict: dict[str, Any] = {}
        if "input_ids" in self._onnx_input_names:
            feed_dict["input_ids"] = input_ids
        if "attention_mask" in self._onnx_input_names:
            feed_dict["attention_mask"] = attention_mask
        if "token_type_ids" in self._onnx_input_names:
            feed_dict["token_type_ids"] = np.array([enc.type_ids for enc in encodings], dtype=np.int64)

        outputs = self._onnx_session.run(None, feed_dict)
        hidden = np.asarray(outputs[0], dtype=np.float32)

        if hidden.ndim == 2:
            pooled = hidden
        elif hidden.ndim == 3:
            if self._onnx_pooling_mode == "cls":
                pooled = hidden[:, 0, :]
            else:
                mask = attention_mask.astype(np.float32)[..., None]
                denom = np.clip(mask.sum(axis=1), 1e-9, None)
                pooled = (hidden * mask).sum(axis=1) / denom
        else:
            raise EmbeddingAPIError(f"Unexpected ONNX output tensor rank: {hidden.ndim}")

        if self.dimensions is not None and self.dimensions < pooled.shape[1]:
            pooled = pooled[:, : self.dimensions]

        if self.normalize:
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            pooled = pooled / np.clip(norms, 1e-12, None)

        return [[float(x) for x in row] for row in pooled.tolist()]

    def _init_local_sentence_transformer(self) -> None:
        if self._local_model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for --backend local. "
                "Install it with: pip install sentence-transformers torch"
            ) from exc

        logger.info("Loading local SentenceTransformer model: %s", self.model)
        kwargs: dict[str, Any] = {}
        if self.api_token:
            kwargs["token"] = self.api_token
        self._local_model = SentenceTransformer(self.model, **kwargs)

    def _embed_local(self, texts: list[str]) -> list[list[float]]:
        self._init_local_sentence_transformer()
        assert self._local_model is not None

        encode_kwargs: dict[str, Any] = {
            "normalize_embeddings": self.normalize,
            "show_progress_bar": False,
        }
        raw_vecs = self._local_model.encode(texts, **encode_kwargs)
        vectors: list[list[float]] = []
        for row in raw_vecs:
            vec = [float(x) for x in row.tolist()]
            if self.dimensions is not None and self.dimensions < len(vec):
                vec = vec[: self.dimensions]
                if self.normalize:
                    vec = _l2_normalize(vec)
            vectors.append(vec)
        return vectors

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a non-empty list of texts and return one float vector per input."""
        if not texts:
            return []
        if self.backend == "local_onnx":
            return self._embed_local_onnx(texts)
        if self.backend in ("hf_router", "openai_compatible"):
            return self._embed_openai_style(texts)
        if self.backend == "hf_inference":
            return self._embed_hf_inference(texts)
        if self.backend == "local":
            return self._embed_local(texts)
        raise ValueError(f"Unsupported backend: {self.backend}")


# ---------------------------------------------------------------------------
# Embedding Pipeline Runner
# ---------------------------------------------------------------------------


def run_embedding_pipeline(
    input_files: Sequence[Path],
    output_path: Path,
    embedder: TextEmbedder,
    batch_size: int = 16,
    include_parents: bool = False,
    resume: bool = True,
    limit: int | None = None,
    log_text_chars: int = 200,
    request_delay_sec: float = 0.0,
) -> EmbeddingRunSummary:
    """Embed chunks from *input_files*, stream vectors to *output_path*, and log per-chunk telemetry."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    overall_start = time.perf_counter()

    chunks, filtered_out = load_chunks_from_jsonl(input_files, include_parents=include_parents)
    total_loaded = len(chunks)
    if limit is not None and limit > 0:
        chunks = chunks[:limit]

    existing_hashes: dict[str, str | None] = (
        load_existing_chunk_hashes(output_path) if resume else {}
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_mode = "a" if (resume and output_path.exists()) else "w"

    logger.info(
        "Loaded %d indexable chunks (filtered out %d parent/duplicate records) from %d file(s)",
        total_loaded,
        filtered_out,
        len(input_files),
    )
    if limit is not None:
        logger.info("Applying --limit %d (processing %d chunk(s))", limit, len(chunks))
    if existing_hashes:
        logger.info(
            "Incremental append mode: found %d already-embedded chunk(s) in %s",
            len(existing_hashes),
            output_path,
        )
    logger.info(
        "Embedding model=%s | backend=%s | endpoint=%s | batch_size=%d | output=%s",
        embedder.model,
        embedder.backend,
        embedder.endpoint,
        batch_size,
        output_path,
    )

    summary = EmbeddingRunSummary(
        model=embedder.model,
        backend=embedder.backend,
        provider=embedder.provider,
        endpoint=embedder.endpoint,
        input_files=[str(p) for p in input_files],
        output_path=str(output_path),
        total_chunks_loaded=total_loaded,
        total_chunks_filtered_out=filtered_out,
        batch_size=batch_size,
        normalized=embedder.normalize,
    )

    pending: list[dict[str, Any]] = []
    replaced_chunk_ids: set[str] = set()
    source_stats: dict[str, SourceEmbeddingStats] = {}

    def _get_source_stat(chunk_record: dict[str, Any]) -> SourceEmbeddingStats:
        meta = chunk_record.get("metadata") or {}
        src = str(meta.get("source_system") or "Unknown")
        if src not in source_stats:
            source_stats[src] = SourceEmbeddingStats(source=src)
        return source_stats[src]

    for record in chunks:
        stat = _get_source_stat(record)
        chunk_id = str(record["chunk_id"])
        if chunk_id in existing_hashes:
            new_hash = (record.get("metadata") or {}).get("content_hash")
            old_hash = existing_hashes[chunk_id]
            if new_hash is None or old_hash == new_hash:
                stat.chunks_skipped_existing += 1
                summary.total_chunks_skipped_existing += 1
                continue
            replaced_chunk_ids.add(chunk_id)
        content = str(record.get("content") or "").strip()
        if not content:
            stat.chunks_skipped_empty += 1
            logger.warning("Skipping empty chunk: %s", chunk_id)
            continue
        pending.append(record)

    chunk_times: list[float] = []
    total_pending = len(pending)

    if total_pending > 0:
        embedder.warmup()

    out_fh = None
    try:
        for batch_start in range(0, total_pending, batch_size):
            batch = pending[batch_start : batch_start + batch_size]
            texts = [str(rec.get("content") or "") for rec in batch]

            t0 = time.perf_counter()
            vectors = embedder.embed_batch(texts)
            batch_elapsed = time.perf_counter() - t0
            per_chunk_elapsed = batch_elapsed / len(batch)
            embedded_at_utc = _utc_now_iso()
            log_date = _local_now_str()

            if out_fh is None:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                needs_leading_newline = False
                if file_mode == "a" and output_path.exists() and output_path.stat().st_size > 0:
                    with output_path.open("rb") as rfh:
                        rfh.seek(-1, os.SEEK_END)
                        needs_leading_newline = rfh.read(1) != b"\n"
                out_fh = output_path.open(file_mode, encoding="utf-8")
                if needs_leading_newline:
                    out_fh.write("\n")

            for offset, (record, vector) in enumerate(zip(batch, vectors)):
                global_idx = batch_start + offset + 1
                dim = len(vector)
                chunk_id = str(record["chunk_id"])
                content = str(record.get("content") or "")
                meta = dict(record.get("metadata") or {})

                embedded = EmbeddedChunk(
                    chunk_id=chunk_id,
                    doc_id=str(record.get("doc_id") or ""),
                    content=content,
                    embedding=vector,
                    embedding_dim=dim,
                    embedding_model=embedder.model,
                    embedded_at=embedded_at_utc,
                    embedding_time_sec=per_chunk_elapsed,
                    strategy=str(record.get("strategy") or ""),
                    level=str(record.get("level") or ""),
                    chunk_index=int(record.get("chunk_index") or 0),
                    parent_id=record.get("parent_id"),
                    char_count=int(record.get("char_count") or len(content)),
                    token_estimate=int(record.get("token_estimate") or 0),
                    metadata=meta,
                )

                out_fh.write(json.dumps(embedded.to_dict(), ensure_ascii=False) + "\n")

                stat = _get_source_stat(record)
                stat.chunks_embedded += 1
                stat.embedding_dim = dim
                stat.total_time_sec += per_chunk_elapsed
                if per_chunk_elapsed > stat.max_time_sec:
                    stat.max_time_sec = per_chunk_elapsed

                chunk_times.append(per_chunk_elapsed)
                summary.total_chunks_embedded += 1
                summary.embedding_dim = dim

                # Required per-chunk log fields: Date, Chunk ID, Chunk Text, Embedding Dimension, Time Taken
                chunk_preview = _sanitize_chunk_text_for_log(content, max_chars=log_text_chars)
                logger.info(
                    "[%d/%d] Date: %s | Chunk ID: %s | Dim: %d | Time Taken: %.4fs | Chunk Text: %s",
                    global_idx,
                    total_pending,
                    log_date,
                    chunk_id,
                    dim,
                    per_chunk_elapsed,
                    chunk_preview,
                )

            out_fh.flush()

            if request_delay_sec > 0 and (batch_start + batch_size) < total_pending:
                time.sleep(request_delay_sec)
    finally:
        if out_fh is not None:
            out_fh.close()

    if replaced_chunk_ids and summary.total_chunks_embedded > 0:
        _compact_jsonl_keep_latest_chunk_id(output_path)
        logger.info(
            "Updated %d modified chunk embedding(s) in %s",
            len(replaced_chunk_ids),
            output_path,
        )

    for stat in source_stats.values():
        if stat.chunks_embedded > 0:
            stat.avg_time_sec = round(stat.total_time_sec / stat.chunks_embedded, 6)
            stat.total_time_sec = round(stat.total_time_sec, 4)
            stat.max_time_sec = round(stat.max_time_sec, 6)

    sorted_times = sorted(chunk_times)
    summary.total_elapsed_seconds = time.perf_counter() - overall_start
    summary.avg_chunk_time_sec = (sum(chunk_times) / len(chunk_times)) if chunk_times else 0.0
    summary.p90_chunk_time_sec = _percentile(sorted_times, 0.90)
    summary.max_chunk_time_sec = sorted_times[-1] if sorted_times else 0.0
    summary.sources = source_stats

    logger.info(
        "Completed embedding: %d chunks embedded (dim=%d) -> %s in %.2fs",
        summary.total_chunks_embedded,
        summary.embedding_dim,
        output_path,
        summary.total_elapsed_seconds,
    )
    return summary


# ---------------------------------------------------------------------------
# Logging & CLI
# ---------------------------------------------------------------------------


def _create_run_log_path(log_dir: Path) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    base_name = f"embedding_{now.strftime('%Y-%m-%d_%H-%M-%S')}"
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
            "Generate dense vector embeddings for FIS Asset Finance RAG chunks "
            "using BAAI/bge-large-en-v1.5 and save them to JSONL."
        )
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help=(
            "Input chunk JSONL path, directory, or glob pattern (e.g., "
            "scr/2_Chunking/output/chunks_*.jsonl). Defaults to "
            "scr/2_Chunking/output/chunks_hierarchical_children.jsonl."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output vector embeddings JSONL path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Embedding model ID (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--backend",
        choices=["local_onnx", "hf_router", "hf_inference", "openai_compatible", "local"],
        default="local_onnx",
        help=(
            "Embedding execution backend: 'local_onnx' (official HF ONNX weights via onnxruntime, "
            "default — fast local CPU/GPU with zero API credits), 'hf_router' (HF Router /v1/embeddings), "
            "'hf_inference' (HF Serverless feature-extraction), 'openai_compatible' (custom --base-url "
            "such as Ollama/vLLM), or 'local' (sentence-transformers)."
        ),
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help=(
            "Optional HF Inference Provider suffix for hf_router (e.g., 'deepinfra', "
            "'primeintellect'). Omit for Hugging Face automatic routing."
        ),
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Optional override URL for the embeddings endpoint (required for openai_compatible).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=DEFAULT_ENV_PATH,
        help=f"Path to .env file containing HUGGINGFACEHUB_API_TOKEN (default: {DEFAULT_ENV_PATH}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Number of chunks to embed per API call (default: 16; use 1 for exact per-chunk latency).",
    )
    parser.add_argument(
        "--dimensions",
        type=int,
        default=None,
        help="Optional Matryoshka output embedding dimension (default: full model dimension, 1024 for bge-large-en-v1.5).",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Disable L2 normalization of output embedding vectors.",
    )
    parser.add_argument(
        "--include-parents",
        action="store_true",
        help="Also embed 'parent' level chunks if present in input JSONL (skipped by default).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Skip unchanged chunk_ids already present in --output and append new embeddings (enabled by default).",
    )
    parser.add_argument(
        "--rebuild",
        "--overwrite",
        dest="rebuild",
        action="store_true",
        help="Re-embed all chunks from scratch and overwrite --output instead of incrementally appending.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of chunks to embed (useful for quick smoke tests).",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.0,
        help="Optional pause in seconds between API batches to respect rate limits.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="HTTP request timeout in seconds (default: 120).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=4,
        help="Maximum retry attempts on transient HTTP/network errors (default: 4).",
    )
    parser.add_argument(
        "--log-text-chars",
        type=int,
        default=200,
        help=(
            "Max characters of chunk text printed per chunk in the log file "
            "(default: 200; set 0 to log the full chunk text)."
        ),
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
        default=DEFAULT_EMBEDDING_DIR,
        help=f"Directory where datetime-stamped log files are written (default: {DEFAULT_EMBEDDING_DIR}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    log_path, file_handler = _configure_logging(args.log_level, args.log_dir)

    try:
        logger.info("Log file: %s", log_path)
        token, token_source = resolve_hf_api_token(env_path=args.env_file)
        if token_source:
            logger.info("Loaded API token from %s (.env: %s)", token_source, args.env_file)
        else:
            logger.warning("No Hugging Face API token found in environment or %s", args.env_file)

        input_files = resolve_input_files(args.input)
        logger.info("Resolved input chunk file(s): %s", [str(p) for p in input_files])

        embedder = TextEmbedder(
            model=args.model,
            backend=args.backend,
            api_token=token,
            provider=args.provider,
            base_url=args.base_url,
            dimensions=args.dimensions,
            normalize=not args.no_normalize,
            timeout_sec=args.timeout,
            max_retries=args.max_retries,
        )

        summary = run_embedding_pipeline(
            input_files=input_files,
            output_path=args.output,
            embedder=embedder,
            batch_size=args.batch_size,
            include_parents=args.include_parents,
            resume=not args.rebuild,
            limit=args.limit,
            log_text_chars=args.log_text_chars,
            request_delay_sec=args.request_delay,
        )

        summary_block = (
            "\n=== Embedding Summary ===\n"
            + json.dumps(summary.to_dict(), indent=2)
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
        logger.error("Embedding pipeline failed: %s", exc)
        return 1
    finally:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
