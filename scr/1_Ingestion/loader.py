"""Multi-source data ingestion loader for the FIS Asset Finance RAG pipeline.

Loads raw knowledge artifacts from the five enterprise documentation sources:
  1. Confluence   - Technical PDF guides & reference manuals
  2. JIRA         - RSS-format XML issue exports (with comments, code changes, custom fields)
  3. SNOW         - ServiceNow JSON records (INC / RITM / CHG)
  4. SharePoint   - Product collateral PDFs and reference text/link files
  5. Team Support - Support ticket JSON exports (with solutions & investigation history)

Produces normalized ``LoadedDocument`` instances with unified + domain-specific
metadata (including cross-system correlation IDs across SNOW, JIRA, and Team
Support), ready for downstream cleaning, chunking, embedding, and indexing in
either custom pipelines, LangChain, or LlamaIndex.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

logger = logging.getLogger(__name__)

# Matches timestamped export snapshots such as:
#   team-support-tickets_2026-12-07_22-41-11.json
#   jira-synthetic-data_2026-12-07_22-41-11.xml
SNAPSHOT_FILENAME_RE = re.compile(
    r"^(?P<prefix>.+)_(?P<timestamp>\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})$"
)

# Environment normalization map from Documentation/DATA_CORRELATION_MODEL.md
ENVIRONMENT_NORMALIZATION_MAP: dict[str, str] = {
    "PROD": "Production",
    "GOLD": "Production",
    "PRODUCTION": "Production",
    "UAT": "UAT",
    "STAGING": "SIT",
    "SIT": "SIT",
}

VERSION_RE = re.compile(r"\b(\d{4}\.\d{2}\.\d+)\b")
URL_RE = re.compile(r"https?://[^\s<>\"']+")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOCS_ROOT = PROJECT_ROOT / "Documentation"
DEFAULT_LOG_DIR = Path(__file__).resolve().parent
DEFAULT_INGEST_OUTPUT_PATH = DEFAULT_LOG_DIR / "output" / "ingested_documents.jsonl"

DEFAULT_SOURCE_PATHS: dict[str, Path] = {
    "confluence": DEFAULT_DOCS_ROOT / "Confluence",
    "jira": DEFAULT_DOCS_ROOT / "JIRA",
    "snow": DEFAULT_DOCS_ROOT / "SNOW",
    "sharepoint": DEFAULT_DOCS_ROOT / "Sharepoint",
    # Supports both "Team Support" (folder on disk) and "TeamSupport" (alias in Load.txt)
    "team_support": DEFAULT_DOCS_ROOT / "Team Support",
}

SOURCE_DIRECTORY_FALLBACKS: dict[str, tuple[str, ...]] = {
    "confluence": ("Confluence",),
    "jira": ("JIRA", "Jira"),
    "snow": ("SNOW", "ServiceNow"),
    "sharepoint": ("Sharepoint", "SharePoint"),
    "team_support": ("Team Support", "TeamSupport"),
}

PROCESSED_DIR_NAME = "Processed"
FAILED_DIR_NAME = "Failed"
EXCLUDED_SUBDIRS: frozenset[str] = frozenset({
    PROCESSED_DIR_NAME.lower(),
    FAILED_DIR_NAME.lower(),
})


# ---------------------------------------------------------------------------
# Core Data Models
# ---------------------------------------------------------------------------


@dataclass
class LoadedDocument:
    """Normalized document emitted by the ingestion loader."""

    doc_id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "content": self.content,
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
            metadata={"doc_id": self.doc_id, **self.metadata},
        )

    def to_llamaindex_document(self) -> Any:
        """Convert to ``llama_index.core.Document`` (lazy import)."""
        try:
            from llama_index.core import Document as LIDocument  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "llama-index-core is not installed. Install it with: pip install llama-index-core"
            ) from exc

        return LIDocument(
            doc_id=self.doc_id,
            text=self.content,
            metadata=dict(self.metadata),
        )


@dataclass
class SourceLoadStats:
    """Per-source ingestion telemetry."""

    source: str
    directory: str
    files_discovered: int = 0
    files_processed: int = 0
    files_failed: int = 0
    files_skipped: int = 0
    files_moved_to_processed: int = 0
    files_moved_to_failed: int = 0
    documents_loaded: int = 0
    errors: list[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0


@dataclass
class LoadResult:
    """Aggregate result returned by ``DataIngestionLoader``."""

    documents: list[LoadedDocument] = field(default_factory=list)
    stats: dict[str, SourceLoadStats] = field(default_factory=dict)
    total_elapsed_seconds: float = 0.0

    @property
    def total_documents(self) -> int:
        return len(self.documents)

    @property
    def has_errors(self) -> bool:
        return any(bool(s.errors) for s in self.stats.values())

    def to_langchain_documents(self) -> list[Any]:
        return [doc.to_langchain_document() for doc in self.documents]

    def to_llamaindex_documents(self) -> list[Any]:
        return [doc.to_llamaindex_document() for doc in self.documents]

    def save_jsonl_with_stats(
        self,
        output_path: str | Path,
        append: bool = True,
    ) -> tuple[Path, dict[str, Any]]:
        """Persist or incrementally amend loaded documents in a UTF-8 JSONL file.

        When ``append=True`` and *output_path* already exists:
          - New ``doc_id`` entries are appended to the file.
          - Existing ``doc_id`` entries whose ``content_hash`` changed are updated in place.
          - Unchanged ``doc_id`` entries are skipped without duplicating lines.
          - If this run loaded 0 new documents, the existing file is left untouched.
        """
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if not append or not path.exists():
            with path.open("w", encoding="utf-8") as fh:
                for doc in self.documents:
                    fh.write(json.dumps(doc.to_dict(), ensure_ascii=False) + "\n")
            return path, {
                "path": str(path),
                "mode": "overwrite" if not append else "create",
                "added": len(self.documents),
                "updated": 0,
                "unchanged": 0,
                "total_in_file": len(self.documents),
            }

        existing_records: list[dict[str, Any]] = []
        existing_index: dict[str, tuple[int, str | None]] = {}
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
                meta = rec.get("metadata") or {}
                idx = len(existing_records)
                existing_records.append(rec)
                if did:
                    existing_index[did] = (idx, meta.get("content_hash"))

        if not self.documents:
            return path, {
                "path": str(path),
                "mode": "append",
                "added": 0,
                "updated": 0,
                "unchanged": 0,
                "total_in_file": len(existing_records),
            }

        to_append: list[dict[str, Any]] = []
        updated = 0
        unchanged = 0

        for doc in self.documents:
            doc_dict = doc.to_dict()
            new_hash = (doc.metadata or {}).get("content_hash")
            if doc.doc_id in existing_index:
                idx, old_hash = existing_index[doc.doc_id]
                if new_hash is not None and old_hash == new_hash:
                    unchanged += 1
                    continue
                existing_records[idx] = doc_dict
                existing_index[doc.doc_id] = (idx, new_hash)
                updated += 1
            else:
                to_append.append(doc_dict)

        if updated > 0:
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
            "updated": updated,
            "unchanged": unchanged,
            "total_in_file": total_in_file,
        }

    def save_jsonl(self, output_path: str | Path, append: bool = True) -> Path:
        """Persist or amend loaded documents as UTF-8 JSONL (one JSON object per line)."""
        path, _ = self.save_jsonl_with_stats(output_path, append=append)
        return path

    def summary_dict(self) -> dict[str, Any]:
        return {
            "total_documents": self.total_documents,
            "total_elapsed_seconds": round(self.total_elapsed_seconds, 3),
            "has_errors": self.has_errors,
            "sources": {name: asdict(st) for name, st in self.stats.items()},
        }


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_environment(env: str | None) -> str | None:
    if not env:
        return None
    cleaned = env.strip()
    return ENVIRONMENT_NORMALIZATION_MAP.get(cleaned.upper(), cleaned)


def _normalize_text(text: str) -> str:
    """Collapse noisy control characters while keeping paragraph structure."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _sha256_short(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _is_in_excluded_subdir(path: Path, root: Path) -> bool:
    """Return True if *path* is inside a ``Processed`` or ``Failed`` subdirectory of *root*."""
    try:
        rel_parents = path.relative_to(root).parts[:-1]
    except ValueError:
        return False
    return any(part.lower() in EXCLUDED_SUBDIRS for part in rel_parents)


def _move_file_to_dir(file_path: Path, target_dir: Path) -> Path:
    """Move *file_path* into *target_dir*, avoiding overwrites if a file with the same name exists."""
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / file_path.name
    if dest.exists():
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        dest = target_dir / f"{file_path.stem}_{stamp}{file_path.suffix}"
        counter = 1
        while dest.exists():
            dest = target_dir / f"{file_path.stem}_{stamp}_{counter}{file_path.suffix}"
            counter += 1
    shutil.move(str(file_path), str(dest))
    return dest


def _select_files(
    directory: Path,
    extensions: set[str],
    latest_snapshot_only: bool = True,
) -> tuple[list[Path], list[Path]]:
    """Return ``(selected_files, skipped_older_snapshots)`` from *directory*.

    Files already located in ``Processed`` or ``Failed`` subdirectories are
    excluded so previously handled files are never re-ingested.

    When ``latest_snapshot_only`` is True, files matching
    ``<prefix>_YYYY-MM-DD_HH-MM-SS.<ext>`` are grouped by ``(prefix, ext)`` and
    only the lexicographically newest timestamp snapshot is kept.
    """
    candidates: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(directory):
        # Prune Processed and Failed folders in-place so they are never scanned
        dirnames[:] = [d for d in sorted(dirnames) if d.lower() not in EXCLUDED_SUBDIRS]
        current_dir = Path(dirpath)
        for fname in sorted(filenames):
            fpath = current_dir / fname
            if fpath.suffix.lower() in extensions:
                candidates.append(fpath)
    candidates.sort()
    if not latest_snapshot_only:
        return candidates, []

    snapshot_groups: dict[tuple[Path, str, str], list[tuple[str, Path]]] = {}
    non_snapshot_files: list[Path] = []

    for path in candidates:
        match = SNAPSHOT_FILENAME_RE.match(path.stem)
        if match:
            key = (path.parent, match.group("prefix"), path.suffix.lower())
            snapshot_groups.setdefault(key, []).append((match.group("timestamp"), path))
        else:
            non_snapshot_files.append(path)

    selected = list(non_snapshot_files)
    skipped: list[Path] = []
    for entries in snapshot_groups.values():
        entries.sort(key=lambda item: item[0])
        selected.append(entries[-1][1])
        skipped.extend(path for _, path in entries[:-1])

    selected.sort()
    skipped.sort()
    return selected, skipped


def _detect_pdf_backend() -> str | None:
    """Return the first available PDF extraction backend name, or None."""
    try:
        import pymupdf  # type: ignore  # noqa: F401
        return "pymupdf"
    except ImportError:
        pass
    try:
        import fitz  # type: ignore  # noqa: F401
        return "pymupdf"
    except ImportError:
        pass
    try:
        import pypdf  # type: ignore  # noqa: F401
        return "pypdf"
    except ImportError:
        pass
    try:
        import pdfplumber  # type: ignore  # noqa: F401
        return "pdfplumber"
    except ImportError:
        pass
    return None


def _extract_pdf_pages(
    pdf_path: Path,
    backend: str,
    max_pages: int | None = None,
) -> tuple[list[tuple[int, str]], int, dict[str, str]]:
    """Extract ``[(page_number_1_based, text), ...]``, ``total_pages``, and PDF metadata."""
    pages: list[tuple[int, str]] = []
    pdf_meta: dict[str, str] = {}

    if backend == "pymupdf":
        try:
            import pymupdf as _pymupdf  # type: ignore
        except ImportError:
            import fitz as _pymupdf  # type: ignore

        pdf_bytes = pdf_path.read_bytes()
        with _pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            total_pages = len(doc)
            raw_meta = doc.metadata or {}
            for key in ("title", "author", "subject", "creator", "creationDate"):
                val = raw_meta.get(key)
                if val:
                    pdf_meta[key] = str(val).strip()
            limit = min(total_pages, max_pages) if max_pages else total_pages
            for idx in range(limit):
                text = _normalize_text(doc[idx].get_text("text") or "")
                pages.append((idx + 1, text))
        return pages, total_pages, pdf_meta

    if backend == "pypdf":
        from pypdf import PdfReader  # type: ignore

        with pdf_path.open("rb") as fh:
            reader = PdfReader(fh)
            total_pages = len(reader.pages)
            raw_meta = reader.metadata or {}
            for src_key, dst_key in (
                ("/Title", "title"),
                ("/Author", "author"),
                ("/Subject", "subject"),
                ("/Creator", "creator"),
            ):
                val = raw_meta.get(src_key)
                if val:
                    pdf_meta[dst_key] = str(val).strip()
            limit = min(total_pages, max_pages) if max_pages else total_pages
            for idx in range(limit):
                text = _normalize_text(reader.pages[idx].extract_text() or "")
                pages.append((idx + 1, text))
        return pages, total_pages, pdf_meta

    if backend == "pdfplumber":
        import pdfplumber  # type: ignore

        with pdf_path.open("rb") as fh:
            with pdfplumber.open(fh) as pdf:
                total_pages = len(pdf.pages)
                raw_meta = pdf.metadata or {}
                for src_key, dst_key in (
                    ("Title", "title"),
                    ("Author", "author"),
                    ("Subject", "subject"),
                    ("Creator", "creator"),
                ):
                    val = raw_meta.get(src_key)
                    if val:
                        pdf_meta[dst_key] = str(val).strip()
                limit = min(total_pages, max_pages) if max_pages else total_pages
                for idx in range(limit):
                    text = _normalize_text(pdf.pages[idx].extract_text() or "")
                    pages.append((idx + 1, text))
        return pages, total_pages, pdf_meta

    raise ValueError(f"Unsupported PDF backend: {backend}")


# ---------------------------------------------------------------------------
# Source-Specific Parsers
# ---------------------------------------------------------------------------


def _load_pdf_file(
    pdf_path: Path,
    source_system: str,
    category: str,
    backend: str,
    loaded_at: str,
    max_pages: int | None = None,
) -> list[LoadedDocument]:
    """Load one PDF into page-level ``LoadedDocument`` objects."""
    pages, total_pages, pdf_meta = _extract_pdf_pages(
        pdf_path=pdf_path,
        backend=backend,
        max_pages=max_pages,
    )
    version_match = VERSION_RE.search(pdf_path.stem)
    product_version = version_match.group(1) if version_match else None
    doc_title = pdf_meta.get("title") or pdf_path.stem

    documents: list[LoadedDocument] = []
    for page_num, text in pages:
        if not text:
            continue
        doc_id = f"{source_system.lower()}:{pdf_path.stem}:p{page_num}"
        metadata: dict[str, Any] = {
            "source_system": source_system,
            "source_type": "pdf_page",
            "category": category,
            "document_title": doc_title,
            "file_name": pdf_path.name,
            "file_path": str(pdf_path),
            "page_number": page_num,
            "total_pages": total_pages,
            "pdf_backend": backend,
            "content_hash": _sha256_short(text),
            "loaded_at": loaded_at,
        }
        if product_version:
            metadata["product_version"] = product_version
        if pdf_meta.get("author"):
            metadata["author"] = pdf_meta["author"]
        documents.append(LoadedDocument(doc_id=doc_id, content=text, metadata=metadata))
    return documents


def _load_text_file(
    txt_path: Path,
    source_system: str,
    category: str,
    loaded_at: str,
) -> list[LoadedDocument]:
    """Load a plain text / markdown file (e.g., SharePoint Links.txt)."""
    raw_text = txt_path.read_text(encoding="utf-8", errors="replace")
    content = _normalize_text(raw_text)
    if not content:
        return []

    urls = URL_RE.findall(content)
    doc_id = f"{source_system.lower()}:{txt_path.stem}"
    metadata: dict[str, Any] = {
        "source_system": source_system,
        "source_type": "text_file",
        "category": category,
        "document_title": txt_path.stem,
        "file_name": txt_path.name,
        "file_path": str(txt_path),
        "content_hash": _sha256_short(content),
        "loaded_at": loaded_at,
    }
    if urls:
        metadata["urls"] = urls
        metadata["url_count"] = len(urls)

    return [LoadedDocument(doc_id=doc_id, content=content, metadata=metadata)]


def _load_snow_json_file(json_path: Path, loaded_at: str) -> list[LoadedDocument]:
    """Parse ServiceNow JSON export into one ``LoadedDocument`` per record."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    records = data.get("records", [])
    domain = data.get("domain", "FIS Asset Finance")
    generated_at = data.get("generatedAt")

    documents: list[LoadedDocument] = []
    for record in records:
        number = str(record.get("number", "")).strip()
        if not number:
            continue
        rec_type = record.get("type")
        client = record.get("clientName")
        env = record.get("environment")
        norm_env = _normalize_environment(env)
        status = record.get("status")
        severity = record.get("severity")
        assigned_to = record.get("assignedTo")
        activity_time = record.get("activityTime")
        activity = record.get("activity", "")
        work_notes = record.get("workNotes", "")

        content_lines = [
            f"ServiceNow Record: {number} ({rec_type})",
            f"Domain: {domain}",
            f"Client: {client} | Environment: {env} (Normalized: {norm_env})",
            f"Status: {status} | Severity: {severity} | Assigned To: {assigned_to}",
            f"Activity Time: {activity_time}",
            f"Activity: {activity}",
            f"Work Notes: {work_notes}",
        ]
        content = _normalize_text("\n".join(content_lines))

        metadata: dict[str, Any] = {
            "source_system": "SNOW",
            "source_type": "snow_record",
            "record_number": number,
            "record_type": rec_type,
            "client_name": client,
            "environment": env,
            "normalized_environment": norm_env,
            "status": status,
            "severity": severity,
            "assigned_to": assigned_to,
            "activity_time": activity_time,
            "dataset_generated_at": generated_at,
            "file_name": json_path.name,
            "file_path": str(json_path),
            "content_hash": _sha256_short(content),
            "loaded_at": loaded_at,
        }
        documents.append(
            LoadedDocument(doc_id=f"snow:{number}", content=content, metadata=metadata)
        )
    return documents


def _xml_text(element: ET.Element | None, path: str | None = None) -> str | None:
    target = element.find(path) if (element is not None and path) else element
    if target is None or target.text is None:
        return None
    value = target.text.strip()
    return value or None


def _load_jira_xml_file(xml_path: Path, loaded_at: str) -> list[LoadedDocument]:
    """Parse JIRA RSS XML export into one ``LoadedDocument`` per issue."""
    with xml_path.open("rb") as fh:
        tree = ET.parse(fh)
    root = tree.getroot()
    channel = root.find("channel")
    if channel is None:
        raise ValueError(f"Missing <channel> root in JIRA XML: {xml_path}")

    domain = _xml_text(channel, "domain") or "FIS Asset Finance"
    generated_at = _xml_text(channel, "generatedAt")

    documents: list[LoadedDocument] = []
    for item in channel.findall("item"):
        key = _xml_text(item, "key")
        if not key:
            continue

        title = _xml_text(item, "title") or key
        summary = _xml_text(item, "summary") or ""
        description = _xml_text(item, "description") or ""
        issue_type = _xml_text(item, "type")
        priority = _xml_text(item, "priority")
        status = _xml_text(item, "status")
        resolution = _xml_text(item, "resolution")
        component = _xml_text(item, "component")
        env = _xml_text(item, "environment")
        norm_env = _normalize_environment(env)
        fix_version = _xml_text(item, "fixVersion")
        assignee = _xml_text(item, "assignee")
        reporter = _xml_text(item, "reporter")
        created_at = _xml_text(item, "created")
        updated_at = _xml_text(item, "updated")
        resolved_at = _xml_text(item, "resolved")
        epic_link = _xml_text(item, "epicLink")

        project_el = item.find("project")
        project_key = project_el.attrib.get("key") if project_el is not None else None
        project_name = _xml_text(project_el)

        parent_el = item.find("parent")
        parent_key = _xml_text(parent_el)

        client_el = item.find("client")
        client_name = _xml_text(client_el)
        hosting_type = client_el.attrib.get("hostingType") if client_el is not None else None
        hosted = client_el.attrib.get("hosted") if client_el is not None else None

        # Custom fields
        custom_fields: dict[str, list[str]] = {}
        for cf in item.findall("./customfields/customfield"):
            cf_id = cf.attrib.get("id", "")
            vals = [
                v.text.strip()
                for v in cf.findall("./customfieldvalues/customfieldvalue")
                if v.text and v.text.strip()
            ]
            if cf_id and vals:
                custom_fields[cf_id] = vals

        product_type = (custom_fields.get("customfield_10102") or [None])[0]
        origination_channel = (custom_fields.get("customfield_10103") or [None])[0]
        contract_ref = (custom_fields.get("customfield_10104") or [None])[0]
        linked_team_support = custom_fields.get("customfield_10105", [])
        linked_snow = custom_fields.get("customfield_10106", [])

        # Comments
        comment_blocks: list[str] = []
        for comment in item.findall("./comments/comment"):
            c_author = comment.attrib.get("author", "Unknown")
            c_created = comment.attrib.get("created", "")
            c_text = (comment.text or "").strip()
            if c_text:
                comment_blocks.append(f"- [{c_created}] {c_author}: {c_text}")

        # Suggested code changes
        code_el = item.find("suggestedCodeChanges")
        code_lang = _xml_text(code_el, "language")
        code_file = _xml_text(code_el, "filePath")
        code_summary = _xml_text(code_el, "changeSummary")
        code_before = _xml_text(code_el, "beforeSnippet")
        code_after = _xml_text(code_el, "afterSnippet")
        code_testing = _xml_text(code_el, "testingNotes")

        sections: list[str] = [
            f"JIRA Issue: {title}",
            f"Key: {key} | Project: {project_name} ({project_key}) | Type: {issue_type}",
            f"Status: {status} | Resolution: {resolution} | Priority: {priority}",
            f"Component: {component} | Fix Version: {fix_version}",
            f"Client: {client_name} (Hosted: {hosted}) | Environment: {env} (Normalized: {norm_env})",
            f"Product: {product_type} | Channel: {origination_channel} | Contract Reference: {contract_ref}",
            f"Assignee: {assignee} | Reporter: {reporter}",
            f"Created: {created_at} | Updated: {updated_at}" + (f" | Resolved: {resolved_at}" if resolved_at else ""),
        ]
        if epic_link:
            sections.append(f"Epic Link: {epic_link}")
        if parent_key:
            sections.append(f"Parent Issue: {parent_key}")
        if linked_snow:
            sections.append(f"Linked ServiceNow Records: {', '.join(linked_snow)}")
        if linked_team_support:
            sections.append(f"Linked Team Support Tickets: {', '.join(linked_team_support)}")

        sections.append(f"\nSummary:\n{summary}")
        if description:
            sections.append(f"\nDescription:\n{description}")
        if comment_blocks:
            sections.append("\nComments:\n" + "\n".join(comment_blocks))
        if code_el is not None and any((code_file, code_summary, code_before, code_after)):
            code_lines = [
                "\nSuggested Code Changes:",
                f"Language: {code_lang} | File: {code_file}",
            ]
            if code_summary:
                code_lines.append(f"Summary: {code_summary}")
            if code_before:
                code_lines.append(f"Before:\n{code_before}")
            if code_after:
                code_lines.append(f"After:\n{code_after}")
            if code_testing:
                code_lines.append(f"Testing Notes: {code_testing}")
            sections.append("\n".join(code_lines))

        content = _normalize_text("\n".join(sections))

        metadata: dict[str, Any] = {
            "source_system": "JIRA",
            "source_type": "jira_issue",
            "domain": domain,
            "issue_key": key,
            "project_key": project_key,
            "issue_type": issue_type,
            "priority": priority,
            "status": status,
            "resolution": resolution,
            "component": component,
            "client_name": client_name,
            "hosting_type": hosting_type,
            "hosted": hosted,
            "product_type": product_type,
            "origination_channel": origination_channel,
            "contract_reference": contract_ref,
            "environment": env,
            "normalized_environment": norm_env,
            "fix_version": fix_version,
            "assignee": assignee,
            "reporter": reporter,
            "epic_link": epic_link,
            "parent_key": parent_key,
            "linked_snow": linked_snow,
            "linked_team_support": linked_team_support,
            "comment_count": len(comment_blocks),
            "code_language": code_lang,
            "code_file_path": code_file,
            "created_at": created_at,
            "updated_at": updated_at,
            "resolved_at": resolved_at,
            "dataset_generated_at": generated_at,
            "file_name": xml_path.name,
            "file_path": str(xml_path),
            "content_hash": _sha256_short(content),
            "loaded_at": loaded_at,
        }
        documents.append(
            LoadedDocument(doc_id=f"jira:{key}", content=content, metadata=metadata)
        )
    return documents


def _format_list_field(label: str, values: Any) -> str | None:
    if not values:
        return None
    if isinstance(values, list):
        items = [str(v).strip() for v in values if str(v).strip()]
        if not items:
            return None
        return f"  {label}: " + "; ".join(items)
    text = str(values).strip()
    return f"  {label}: {text}" if text else None


def _load_team_support_json_file(json_path: Path, loaded_at: str) -> list[LoadedDocument]:
    """Parse Team Support JSON export into one ``LoadedDocument`` per ticket."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    tickets = data.get("tickets", [])
    platform = data.get("platform", "FIS Asset Finance")
    generated_at = data.get("generatedAt")

    documents: list[LoadedDocument] = []
    for ticket in tickets:
        ticket_num = str(ticket.get("ticketNumber", "")).strip()
        if not ticket_num:
            continue

        summary = ticket.get("summary", "")
        description = ticket.get("description", "")
        status = ticket.get("status")
        severity = ticket.get("severity")
        group = ticket.get("group")
        assigned_to = ticket.get("assignedTo")
        component = ticket.get("component")
        client_name = ticket.get("clientName")
        hosted = ticket.get("Hosted")
        product = ticket.get("product")
        contract_ref = ticket.get("contractReference")
        env = ticket.get("environment")
        norm_env = _normalize_environment(env)
        created_at = ticket.get("createdAt")
        updated_at = ticket.get("updatedAt")
        created_by = ticket.get("createdBy")
        linked_jira = ticket.get("linkedJira")
        linked_snow_objs = ticket.get("linkedSnow") or []
        linked_snow_numbers = [
            str(s.get("number")).strip()
            for s in linked_snow_objs
            if isinstance(s, dict) and s.get("number")
        ]

        sections: list[str] = [
            f"Team Support Ticket: {ticket_num} - {summary}",
            f"Platform: {platform} | Group: {group} | Assigned To: {assigned_to}",
            f"Status: {status} | Severity: {severity} | Component: {component}",
            f"Client: {client_name} (Hosted: {hosted}) | Environment: {env} (Normalized: {norm_env})",
            f"Product: {product} | Contract Reference: {contract_ref}",
            f"Created: {created_at} by {created_by} | Updated: {updated_at}",
        ]
        if linked_jira:
            sections.append(f"Linked JIRA Issue: {linked_jira}")
        if linked_snow_objs:
            snow_lines = ["Linked ServiceNow Records:"]
            for s in linked_snow_objs:
                snow_lines.append(
                    f"- {s.get('number')} ({s.get('type')}, {s.get('environment')}, "
                    f"Status: {s.get('status')}): {s.get('shortDescription')}"
                )
            sections.append("\n".join(snow_lines))

        if description:
            sections.append(f"\nDescription:\n{description}")

        # Solution block (if resolved/closed)
        solution = ticket.get("solution")
        has_solution = isinstance(solution, dict) and bool(solution)
        if has_solution:
            sol_lines = [
                "\nSolution:",
                f"Provided At: {solution.get('providedAt')} | Provided By: {solution.get('providedBy')}",
                f"Scenario: {solution.get('scenario')}",
            ]
            for key_name, label in (
                ("issue", "Issue"),
                ("cause", "Root Cause"),
                ("explanation", "Explanation"),
                ("stepsApplied", "Steps Applied"),
                ("outcome", "Outcome"),
                ("clientAction", "Client Action"),
            ):
                formatted = _format_list_field(label, solution.get(key_name))
                if formatted:
                    sol_lines.append(formatted)
            sections.append("\n".join(sol_lines))

        # Status & Investigation History
        visibility_tags: set[str] = set()
        history_entries = ticket.get("statusHistory") or []
        if history_entries:
            hist_lines = ["\nStatus & Investigation History:"]
            for entry in history_entries:
                tags = entry.get("tags") or []
                visibility_tags.update(str(t) for t in tags)
                tag_str = ", ".join(tags) if tags else "Untagged"
                from_st = entry.get("fromStatus") or "Initial"
                to_st = entry.get("toStatus")
                hist_lines.append(
                    f"- [{entry.get('at')}] {from_st} -> {to_st} "
                    f"(By: {entry.get('changedBy')}, Tags: {tag_str})"
                )
                notes = entry.get("investigationNotes") or {}
                if isinstance(notes, dict):
                    if notes.get("scenario"):
                        hist_lines.append(f"  Scenario: {notes['scenario']}")
                    for key_name, label in (
                        ("investigationPerformed", "Investigation"),
                        ("logFindings", "Log Findings"),
                        ("databaseFindings", "Database Findings"),
                        ("networkInfrastructure", "Network/Infra"),
                        ("actionTaken", "Action Taken"),
                        ("rootCause", "Root Cause"),
                        ("probableCause", "Probable Cause"),
                        ("nextAction", "Next Action"),
                    ):
                        formatted = _format_list_field(label, notes.get(key_name))
                        if formatted:
                            hist_lines.append(formatted)
                if entry.get("comment"):
                    hist_lines.append(f"  Comment: {entry['comment']}")
            sections.append("\n".join(hist_lines))

        content = _normalize_text("\n".join(sections))
        sorted_tags = sorted(visibility_tags)

        metadata: dict[str, Any] = {
            "source_system": "TeamSupport",
            "source_type": "team_support_ticket",
            "ticket_number": ticket_num,
            "status": status,
            "severity": severity,
            "group": group,
            "assigned_to": assigned_to,
            "component": component,
            "client_name": client_name,
            "hosted": hosted,
            "product_type": product,
            "contract_reference": contract_ref,
            "environment": env,
            "normalized_environment": norm_env,
            "linked_jira": linked_jira,
            "linked_snow": linked_snow_numbers,
            "has_solution": has_solution,
            "status_history_count": len(history_entries),
            "visibility_tags": sorted_tags,
            "has_internal_notes": "Post Tag" in visibility_tags,
            "created_at": created_at,
            "updated_at": updated_at,
            "dataset_generated_at": generated_at,
            "file_name": json_path.name,
            "file_path": str(json_path),
            "content_hash": _sha256_short(content),
            "loaded_at": loaded_at,
        }
        documents.append(
            LoadedDocument(
                doc_id=f"team_support:{ticket_num}",
                content=content,
                metadata=metadata,
            )
        )
    return documents


# ---------------------------------------------------------------------------
# Main Ingestion Loader
# ---------------------------------------------------------------------------


class DataIngestionLoader:
    """Orchestrates loading documents across Confluence, JIRA, SNOW, SharePoint, and Team Support."""

    def __init__(
        self,
        source_paths: dict[str, str | Path] | None = None,
        docs_root: str | Path | None = None,
        latest_snapshot_only: bool = True,
        max_pdf_pages: int | None = None,
        strict_pdf_backend: bool = False,
        move_files: bool = True,
    ) -> None:
        self.docs_root = Path(docs_root) if docs_root else DEFAULT_DOCS_ROOT
        self.latest_snapshot_only = latest_snapshot_only
        self.max_pdf_pages = max_pdf_pages
        self.strict_pdf_backend = strict_pdf_backend
        self.move_files = move_files
        self.source_paths = self._resolve_source_paths(source_paths)
        self.pdf_backend = _detect_pdf_backend()

    def _resolve_source_paths(
        self,
        overrides: dict[str, str | Path] | None,
    ) -> dict[str, Path]:
        resolved: dict[str, Path] = {}
        overrides = overrides or {}

        for source_key, candidates in SOURCE_DIRECTORY_FALLBACKS.items():
            if source_key in overrides and overrides[source_key]:
                override_path = Path(overrides[source_key])
                if override_path.exists():
                    resolved[source_key] = override_path
                    continue
                # Fallback if caller passed "TeamSupport" while folder is "Team Support"
                matched = next(
                    (
                        override_path.parent / alt
                        for alt in candidates
                        if (override_path.parent / alt).exists()
                    ),
                    override_path,
                )
                resolved[source_key] = matched
            else:
                matched = next(
                    (
                        self.docs_root / alt
                        for alt in candidates
                        if (self.docs_root / alt).exists()
                    ),
                    self.docs_root / candidates[0],
                )
                resolved[source_key] = matched
        return resolved

    def _require_pdf_backend(self, source_name: str, stats: SourceLoadStats) -> str | None:
        if self.pdf_backend:
            return self.pdf_backend
        msg = (
            f"No PDF extraction library found for '{source_name}'. "
            "Install one with: pip install pymupdf  (or: pip install pypdf)"
        )
        if self.strict_pdf_backend:
            raise RuntimeError(msg)
        logger.warning(msg)
        stats.errors.append(msg)
        return None

    def _handle_processed_file(
        self,
        path: Path,
        source_dir: Path,
        file_docs: list[LoadedDocument],
        stats: SourceLoadStats,
    ) -> None:
        """Move a successfully processed file into ``<source_dir>/Processed``."""
        if not self.move_files:
            return
        target_dir = source_dir / PROCESSED_DIR_NAME
        try:
            dest_path = _move_file_to_dir(path, target_dir)
            for doc in file_docs:
                doc.metadata["file_path"] = str(dest_path)
            stats.files_moved_to_processed += 1
            logger.info("%s: moved processed file %s -> %s", stats.source, path.name, dest_path)
        except Exception as exc:
            logger.exception("Failed moving processed file %s to %s", path, target_dir)
            stats.errors.append(f"Move to {PROCESSED_DIR_NAME} failed for {path.name}: {exc}")

    def _handle_failed_file(
        self,
        path: Path,
        source_dir: Path,
        stats: SourceLoadStats,
    ) -> None:
        """Record a failed file and move it into ``<source_dir>/Failed``."""
        stats.files_failed += 1
        if not self.move_files:
            return
        target_dir = source_dir / FAILED_DIR_NAME
        try:
            dest_path = _move_file_to_dir(path, target_dir)
            stats.files_moved_to_failed += 1
            logger.warning("%s: moved failed file %s -> %s", stats.source, path.name, dest_path)
        except Exception as exc:
            logger.exception("Failed moving errored file %s to %s", path, target_dir)
            stats.errors.append(f"Move to {FAILED_DIR_NAME} failed for {path.name}: {exc}")

    def load_confluence(self) -> tuple[list[LoadedDocument], SourceLoadStats]:
        source_dir = self.source_paths["confluence"]
        stats = SourceLoadStats(source="confluence", directory=str(source_dir))
        t0 = time.perf_counter()
        loaded_at = _utc_now_iso()
        docs: list[LoadedDocument] = []

        if not source_dir.exists():
            stats.errors.append(f"Directory not found: {source_dir}")
            stats.elapsed_seconds = time.perf_counter() - t0
            return docs, stats

        files, skipped = _select_files(
            source_dir, {".pdf", ".txt", ".md"}, self.latest_snapshot_only
        )
        stats.files_discovered = len(files) + len(skipped)
        stats.files_skipped = len(skipped)

        pdf_files = [f for f in files if f.suffix.lower() == ".pdf"]
        other_files = [f for f in files if f.suffix.lower() != ".pdf"]

        backend = self._require_pdf_backend("confluence", stats) if pdf_files else None

        for path in pdf_files:
            if not backend:
                self._handle_failed_file(path, source_dir, stats)
                continue
            try:
                category = (
                    "Oracle Database Reference"
                    if "oracle" in path.stem.lower()
                    else "FIS Asset Finance Technical Documentation"
                )
                file_docs = _load_pdf_file(
                    pdf_path=path,
                    source_system="Confluence",
                    category=category,
                    backend=backend,
                    loaded_at=loaded_at,
                    max_pages=self.max_pdf_pages,
                )
                docs.extend(file_docs)
                stats.files_processed += 1
                logger.info("Confluence: loaded %d pages from %s", len(file_docs), path.name)
                self._handle_processed_file(path, source_dir, file_docs, stats)
            except Exception as exc:
                logger.exception("Failed loading Confluence PDF %s", path)
                stats.errors.append(f"{path.name}: {exc}")
                self._handle_failed_file(path, source_dir, stats)

        for path in other_files:
            try:
                file_docs = _load_text_file(
                    txt_path=path,
                    source_system="Confluence",
                    category="Confluence Text Note",
                    loaded_at=loaded_at,
                )
                docs.extend(file_docs)
                stats.files_processed += 1
                logger.info("Confluence: loaded text file %s", path.name)
                self._handle_processed_file(path, source_dir, file_docs, stats)
            except Exception as exc:
                logger.exception("Failed loading Confluence file %s", path)
                stats.errors.append(f"{path.name}: {exc}")
                self._handle_failed_file(path, source_dir, stats)

        stats.documents_loaded = len(docs)
        stats.elapsed_seconds = time.perf_counter() - t0
        return docs, stats

    def load_sharepoint(self) -> tuple[list[LoadedDocument], SourceLoadStats]:
        source_dir = self.source_paths["sharepoint"]
        stats = SourceLoadStats(source="sharepoint", directory=str(source_dir))
        t0 = time.perf_counter()
        loaded_at = _utc_now_iso()
        docs: list[LoadedDocument] = []

        if not source_dir.exists():
            stats.errors.append(f"Directory not found: {source_dir}")
            stats.elapsed_seconds = time.perf_counter() - t0
            return docs, stats

        files, skipped = _select_files(
            source_dir, {".pdf", ".txt", ".md"}, self.latest_snapshot_only
        )
        stats.files_discovered = len(files) + len(skipped)
        stats.files_skipped = len(skipped)

        pdf_files = [f for f in files if f.suffix.lower() == ".pdf"]
        text_files = [f for f in files if f.suffix.lower() != ".pdf"]

        backend = self._require_pdf_backend("sharepoint", stats) if pdf_files else None

        for path in pdf_files:
            if not backend:
                self._handle_failed_file(path, source_dir, stats)
                continue
            try:
                file_docs = _load_pdf_file(
                    pdf_path=path,
                    source_system="Sharepoint",
                    category="Product Collateral & Business Primers",
                    backend=backend,
                    loaded_at=loaded_at,
                    max_pages=self.max_pdf_pages,
                )
                docs.extend(file_docs)
                stats.files_processed += 1
                logger.info("Sharepoint: loaded %d pages from %s", len(file_docs), path.name)
                self._handle_processed_file(path, source_dir, file_docs, stats)
            except Exception as exc:
                logger.exception("Failed loading Sharepoint PDF %s", path)
                stats.errors.append(f"{path.name}: {exc}")
                self._handle_failed_file(path, source_dir, stats)

        for path in text_files:
            try:
                file_docs = _load_text_file(
                    txt_path=path,
                    source_system="Sharepoint",
                    category="Reference Links & Notes",
                    loaded_at=loaded_at,
                )
                docs.extend(file_docs)
                stats.files_processed += 1
                logger.info("Sharepoint: loaded text file %s", path.name)
                self._handle_processed_file(path, source_dir, file_docs, stats)
            except Exception as exc:
                logger.exception("Failed loading Sharepoint text file %s", path)
                stats.errors.append(f"{path.name}: {exc}")
                self._handle_failed_file(path, source_dir, stats)

        stats.documents_loaded = len(docs)
        stats.elapsed_seconds = time.perf_counter() - t0
        return docs, stats

    def load_jira(self) -> tuple[list[LoadedDocument], SourceLoadStats]:
        source_dir = self.source_paths["jira"]
        stats = SourceLoadStats(source="jira", directory=str(source_dir))
        t0 = time.perf_counter()
        loaded_at = _utc_now_iso()
        docs: list[LoadedDocument] = []

        if not source_dir.exists():
            stats.errors.append(f"Directory not found: {source_dir}")
            stats.elapsed_seconds = time.perf_counter() - t0
            return docs, stats

        files, skipped = _select_files(source_dir, {".xml"}, self.latest_snapshot_only)
        stats.files_discovered = len(files) + len(skipped)
        stats.files_skipped = len(skipped)

        for path in files:
            try:
                file_docs = _load_jira_xml_file(path, loaded_at=loaded_at)
                docs.extend(file_docs)
                stats.files_processed += 1
                logger.info("JIRA: loaded %d issues from %s", len(file_docs), path.name)
                self._handle_processed_file(path, source_dir, file_docs, stats)
            except Exception as exc:
                logger.exception("Failed loading JIRA XML %s", path)
                stats.errors.append(f"{path.name}: {exc}")
                self._handle_failed_file(path, source_dir, stats)

        stats.documents_loaded = len(docs)
        stats.elapsed_seconds = time.perf_counter() - t0
        return docs, stats

    def load_snow(self) -> tuple[list[LoadedDocument], SourceLoadStats]:
        source_dir = self.source_paths["snow"]
        stats = SourceLoadStats(source="snow", directory=str(source_dir))
        t0 = time.perf_counter()
        loaded_at = _utc_now_iso()
        docs: list[LoadedDocument] = []

        if not source_dir.exists():
            stats.errors.append(f"Directory not found: {source_dir}")
            stats.elapsed_seconds = time.perf_counter() - t0
            return docs, stats

        files, skipped = _select_files(source_dir, {".json"}, self.latest_snapshot_only)
        stats.files_discovered = len(files) + len(skipped)
        stats.files_skipped = len(skipped)

        for path in files:
            try:
                file_docs = _load_snow_json_file(path, loaded_at=loaded_at)
                docs.extend(file_docs)
                stats.files_processed += 1
                logger.info("SNOW: loaded %d records from %s", len(file_docs), path.name)
                self._handle_processed_file(path, source_dir, file_docs, stats)
            except Exception as exc:
                logger.exception("Failed loading SNOW JSON %s", path)
                stats.errors.append(f"{path.name}: {exc}")
                self._handle_failed_file(path, source_dir, stats)

        stats.documents_loaded = len(docs)
        stats.elapsed_seconds = time.perf_counter() - t0
        return docs, stats

    def load_team_support(self) -> tuple[list[LoadedDocument], SourceLoadStats]:
        source_dir = self.source_paths["team_support"]
        stats = SourceLoadStats(source="team_support", directory=str(source_dir))
        t0 = time.perf_counter()
        loaded_at = _utc_now_iso()
        docs: list[LoadedDocument] = []

        if not source_dir.exists():
            stats.errors.append(f"Directory not found: {source_dir}")
            stats.elapsed_seconds = time.perf_counter() - t0
            return docs, stats

        files, skipped = _select_files(source_dir, {".json"}, self.latest_snapshot_only)
        stats.files_discovered = len(files) + len(skipped)
        stats.files_skipped = len(skipped)
        if skipped:
            logger.info(
                "TeamSupport: skipped %d older snapshot(s): %s",
                len(skipped),
                ", ".join(p.name for p in skipped),
            )

        for path in files:
            try:
                file_docs = _load_team_support_json_file(path, loaded_at=loaded_at)
                docs.extend(file_docs)
                stats.files_processed += 1
                logger.info("TeamSupport: loaded %d tickets from %s", len(file_docs), path.name)
                self._handle_processed_file(path, source_dir, file_docs, stats)
            except Exception as exc:
                logger.exception("Failed loading TeamSupport JSON %s", path)
                stats.errors.append(f"{path.name}: {exc}")
                self._handle_failed_file(path, source_dir, stats)

        stats.documents_loaded = len(docs)
        stats.elapsed_seconds = time.perf_counter() - t0
        return docs, stats

    def load_source(self, source_name: str) -> tuple[list[LoadedDocument], SourceLoadStats]:
        dispatch: dict[str, Callable[[], tuple[list[LoadedDocument], SourceLoadStats]]] = {
            "confluence": self.load_confluence,
            "jira": self.load_jira,
            "snow": self.load_snow,
            "sharepoint": self.load_sharepoint,
            "team_support": self.load_team_support,
            "teamsupport": self.load_team_support,
        }
        key = source_name.strip().lower().replace(" ", "_")
        if key not in dispatch:
            raise ValueError(
                f"Unknown source '{source_name}'. Valid sources: confluence, jira, snow, sharepoint, team_support"
            )
        return dispatch[key]()

    def load_all(self, sources: Iterable[str] | None = None) -> LoadResult:
        """Load documents from all configured sources (or a subset)."""
        selected = list(sources) if sources else [
            "confluence",
            "jira",
            "snow",
            "sharepoint",
            "team_support",
        ]
        result = LoadResult()
        seen_ids: set[str] = set()
        t0 = time.perf_counter()

        for src in selected:
            docs, stats = self.load_source(src)
            deduped_docs: list[LoadedDocument] = []
            for doc in docs:
                if doc.doc_id in seen_ids:
                    logger.debug("Skipping duplicate doc_id: %s", doc.doc_id)
                    continue
                seen_ids.add(doc.doc_id)
                deduped_docs.append(doc)
            stats.documents_loaded = len(deduped_docs)
            result.documents.extend(deduped_docs)
            result.stats[stats.source] = stats

        result.total_elapsed_seconds = time.perf_counter() - t0
        return result


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Load multi-source FIS Asset Finance data for RAG ingestion."
    )
    parser.add_argument(
        "--docs-root",
        type=Path,
        default=DEFAULT_DOCS_ROOT,
        help="Root Documentation directory containing source folders.",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["all"],
        help="Sources to load: all, confluence, jira, snow, sharepoint, team_support.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_INGEST_OUTPUT_PATH,
        help=(
            "Output JSONL path for persisted LoadedDocument records "
            f"(default: {DEFAULT_INGEST_OUTPUT_PATH}; new records are appended/amended by default)."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite --output from scratch instead of amending/appending new documents.",
    )
    parser.add_argument(
        "--no-output",
        action="store_true",
        help="Skip writing ingested documents to the output JSONL file.",
    )
    parser.add_argument(
        "--all-snapshots",
        action="store_true",
        help="Load all timestamped snapshots instead of only the latest per dataset.",
    )
    parser.add_argument(
        "--max-pdf-pages",
        type=int,
        default=None,
        help="Optional cap on pages read per PDF (useful for quick smoke tests).",
    )
    parser.add_argument(
        "--strict-pdf",
        action="store_true",
        help="Fail immediately if no PDF library (pymupdf/pypdf/pdfplumber) is installed.",
    )
    parser.add_argument(
        "--no-move",
        action="store_true",
        help="Do not move processed/failed files into Processed/Failed subdirectories.",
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
        help="Directory where datetime-stamped log files are written (default: scr/Ingestion).",
    )
    return parser


def _create_run_log_path(log_dir: Path) -> Path:
    """Return a brand-new datetime-stamped log file path inside *log_dir*."""
    log_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    base_name = f"loader_{now.strftime('%Y-%m-%d_%H-%M-%S')}"
    candidate = log_dir / f"{base_name}.log"
    if not candidate.exists():
        return candidate
    # Ensure uniqueness even if invoked multiple times within the same second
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
    """Mirror terminal logs identically to a new datetime-stamped log file."""
    log_path = _create_run_log_path(log_dir)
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
    log_path, file_handler = _configure_logging(args.log_level, args.log_dir)

    try:
        logger.info("Log file: %s", log_path)
        sources = None if ("all" in [s.lower() for s in args.sources]) else args.sources
        loader = DataIngestionLoader(
            docs_root=args.docs_root,
            latest_snapshot_only=not args.all_snapshots,
            max_pdf_pages=args.max_pdf_pages,
            strict_pdf_backend=args.strict_pdf,
            move_files=not args.no_move,
        )

        logger.info(
            "Starting ingestion from %s (PDF backend: %s)",
            loader.docs_root,
            loader.pdf_backend or "NONE",
        )
        result = loader.load_all(sources=sources)

        ingest_file_stats: dict[str, Any] | None = None
        if args.output and not args.no_output:
            saved, ingest_file_stats = result.save_jsonl_with_stats(
                args.output,
                append=not args.overwrite,
            )
            logger.info(
                "Ingest file (%s): added=%d | updated=%d | unchanged=%d | total=%d -> %s",
                ingest_file_stats["mode"],
                ingest_file_stats["added"],
                ingest_file_stats["updated"],
                ingest_file_stats["unchanged"],
                ingest_file_stats["total_in_file"],
                saved,
            )

        summary_payload = result.summary_dict()
        if ingest_file_stats is not None:
            summary_payload["ingest_file"] = ingest_file_stats

        summary_block = (
            "\n=== Ingestion Summary ===\n"
            + json.dumps(summary_payload, indent=2)
            + "\n"
        )
        # Flush buffered log records before appending summary identically to both outputs
        for handler in logging.getLogger().handlers:
            handler.flush()
        sys.stdout.write(summary_block)
        sys.stdout.flush()
        if file_handler.stream is not None:
            file_handler.stream.write(summary_block)
            file_handler.stream.flush()

        return 1 if result.has_errors else 0
    finally:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
