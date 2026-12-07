"""Deterministic pre-Baguet canonical normalizer for public docs and JSONL records."""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import CartridgeFormatError, CartridgeSecurityError

MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_DIR_DEPTH = 16
SUPPORTED_EXTENSIONS = {".md", ".mdx", ".rst", ".txt", ".html", ".htm", ".jsonl", ".json"}

_SCRIPT_STYLE_RE = re.compile(r"<(script|style|nav|footer|header)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_WS_LINE_RE = re.compile(r"[ \t]+\n")
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$", re.MULTILINE)


@dataclass(frozen=True)
class DocumentChunk:
    """Normalized immutable chunk ready for compression and hybrid indexing."""

    doc_id: str
    source: str
    version: str
    url: str
    section: str
    title: str
    lang: str
    text: str
    chunk_sha256: str
    upstream_ref: str = ""
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "doc_id": self.doc_id,
            "source": self.source,
            "version": self.version,
            "url": self.url,
            "section": self.section,
            "title": self.title,
            "lang": self.lang,
            "text": self.text,
            "chunk_sha256": self.chunk_sha256,
            "upstream_ref": self.upstream_ref,
        }
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


def normalize_text(raw_text: str, ext: str = ".md") -> str:
    """Normalize HTML/MDX/RST/Markdown into clean deterministic Markdown text."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    low_ext = ext.lower()
    if low_ext in {".html", ".htm"}:
        text = _SCRIPT_STYLE_RE.sub("\n", text)
        text = re.sub(r"</(h[1-6]|p|div|li|tr|section|article)>", "\n", text, flags=re.IGNORECASE)
        text = _TAG_RE.sub("", text)
        text = html.unescape(text)
    elif low_ext == ".mdx":
        text = re.sub(r"^\s*(?:import|export)\s+.+$", "", text, flags=re.MULTILINE)
        text = _TAG_RE.sub("", text)
    text = _WS_LINE_RE.sub("\n", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def chunk_markdown(
    text: str,
    *,
    source: str,
    version: str = "latest",
    url: str = "",
    title: str = "",
    lang: str = "en",
    upstream_ref: str = "",
    chunk_chars: int = 2000,
    overlap_chars: int = 150,
    min_chunk_chars: int = 350,
    extra_metadata: Mapping[str, Any] | None = None,
) -> list[DocumentChunk]:
    """Split normalized text into deterministic heading-aware chunks."""
    if chunk_chars < 128:
        raise ValueError("chunk_chars must be >= 128.")
    if overlap_chars < 0 or overlap_chars >= chunk_chars:
        raise ValueError("overlap_chars must be in [0, chunk_chars).")
    clean = normalize_text(text)
    if not clean:
        return []

    matches = list(_HEADING_RE.finditer(clean))
    sections: list[tuple[str, str]] = []
    if not matches:
        sections.append((title or source, clean))
    else:
        if matches[0].start() > 0:
            intro = clean[: matches[0].start()].strip()
            if intro:
                sections.append((title or "Introduction", intro))
        for idx, m in enumerate(matches):
            sec_title = m.group(2).strip()
            start = m.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(clean)
            body = clean[start:end].strip()
            if body:
                sections.append((sec_title, body))

    merged_sections: list[tuple[str, str]] = []
    for sec_name, sec_body in sections:
        if not merged_sections:
            merged_sections.append((sec_name, sec_body))
            continue
        prev_name, prev_body = merged_sections[-1]
        combined_len = len(prev_body) + 2 + len(sec_body)
        if combined_len <= chunk_chars and (len(prev_body) < min_chunk_chars or len(sec_body) < min_chunk_chars or combined_len <= chunk_chars):
            merged_sections[-1] = (prev_name, f"{prev_body}\n\n{sec_body}")
        else:
            merged_sections.append((sec_name, sec_body))

    chunks: list[DocumentChunk] = []
    step = max(1, chunk_chars - overlap_chars)
    for sec_idx, (sec_name, sec_body) in enumerate(merged_sections):
        pos = 0
        sub_idx = 0
        while pos < len(sec_body):
            piece = sec_body[pos : pos + chunk_chars].strip()
            if piece:
                digest = hashlib.sha256(piece.encode("utf-8")).hexdigest()
                doc_id = f"{source}:{sec_idx}:{sub_idx}:{digest[:12]}"
                chunks.append(
                    DocumentChunk(
                        doc_id=doc_id,
                        source=source,
                        version=version,
                        url=url,
                        section=sec_name,
                        title=title or sec_name,
                        lang=lang,
                        text=piece,
                        chunk_sha256=digest,
                        upstream_ref=upstream_ref,
                        metadata=dict(extra_metadata) if extra_metadata else None,
                    )
                )
            if pos + chunk_chars >= len(sec_body):
                break
            pos += step
            sub_idx += 1
    return chunks


def normalize_records(records: Sequence[Mapping[str, Any]]) -> list[DocumentChunk]:
    """Normalize structured JSON/JSONL records into canonical DocumentChunks."""
    out: list[DocumentChunk] = []
    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise CartridgeFormatError("Each record must be a JSON object.")
        raw_text = str(rec.get("text") or "").strip()
        if not raw_text:
            continue
        clean = normalize_text(raw_text)
        digest = hashlib.sha256(clean.encode("utf-8")).hexdigest()
        source = str(rec.get("source") or "custom")
        doc_id = str(rec.get("doc_id") or f"{source}:{idx}:{digest[:12]}")
        reserved = {"doc_id", "source", "version", "url", "section", "title", "lang", "text", "chunk_sha256", "upstream_ref", "metadata"}
        extra = {k: v for k, v in rec.items() if k not in reserved}
        if isinstance(rec.get("metadata"), Mapping):
            extra.update(dict(rec["metadata"]))
        out.append(
            DocumentChunk(
                doc_id=doc_id,
                source=source,
                version=str(rec.get("version") or "latest"),
                url=str(rec.get("url") or ""),
                section=str(rec.get("section") or ""),
                title=str(rec.get("title") or source),
                lang=str(rec.get("lang") or "en"),
                text=clean,
                chunk_sha256=digest,
                upstream_ref=str(rec.get("upstream_ref") or ""),
                metadata=extra or None,
            )
        )
    return out


def safe_resolve_under(root: Path, candidate: str | Path) -> Path:
    """Resolve candidate strictly inside root, blocking symlinks and traversal."""
    root_resolved = root.resolve()
    cand_path = Path(candidate)
    if cand_path.is_absolute():
        resolved = cand_path.resolve()
    else:
        resolved = (root_resolved / cand_path).resolve()
    if not resolved.is_relative_to(root_resolved):
        raise CartridgeSecurityError("Path escapes allowed workspace directory.")
    cur = resolved
    while cur != root_resolved:
        if cur.is_symlink():
            raise CartridgeSecurityError("Symlinks are not permitted inside workspace.")
        cur = cur.parent
    return resolved


def load_directory(
    directory: str | Path,
    *,
    source: str | None = None,
    version: str = "latest",
    lang: str = "en",
    chunk_chars: int = 2000,
    overlap_chars: int = 150,
) -> list[DocumentChunk]:
    """Safely walk a directory (rejecting symlinks) and normalize all supported files."""
    root = Path(directory)
    if root.is_symlink() or not root.is_dir():
        raise CartridgeSecurityError("Source directory must be a regular non-symlink directory.")
    root_resolved = root.resolve()
    chunks: list[DocumentChunk] = []

    for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
        rel_parts = Path(dirpath).relative_to(root_resolved).parts
        if len(rel_parts) > MAX_DIR_DEPTH:
            raise CartridgeSecurityError("Maximum directory depth exceeded.")
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and not (Path(dirpath) / d).is_symlink())
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            fpath = Path(dirpath) / fname
            if fpath.is_symlink() or not fpath.is_file():
                continue
            if fpath.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            if fpath.stat().st_size > MAX_FILE_BYTES:
                raise CartridgeFormatError(f"File exceeds {MAX_FILE_BYTES} bytes limit: {fname}")
            rel = fpath.relative_to(root_resolved).as_posix()
            raw = fpath.read_text(encoding="utf-8", errors="replace")
            if fpath.suffix.lower() == ".jsonl":
                recs = [json.loads(line) for line in raw.splitlines() if line.strip()]
                chunks.extend(normalize_records(recs))
            elif fpath.suffix.lower() == ".json":
                obj = json.loads(raw)
                recs = obj if isinstance(obj, list) else [obj]
                chunks.extend(normalize_records(recs))
            else:
                norm = normalize_text(raw, ext=fpath.suffix)
                chunks.extend(
                    chunk_markdown(
                        norm,
                        source=source or rel,
                        version=version,
                        title=fpath.stem,
                        lang=lang,
                        chunk_chars=chunk_chars,
                        overlap_chars=overlap_chars,
                        extra_metadata={"file": rel},
                    )
                )
    return chunks
