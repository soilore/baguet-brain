from __future__ import annotations

import json
from pathlib import Path

import pytest

from baguet_brain.errors import CartridgeFormatError, CartridgeSecurityError
from baguet_brain.ingest import chunk_markdown, load_directory, normalize_records, normalize_text, safe_resolve_under


def test_normalize_html_and_mdx_strips_noise() -> None:
    html_src = "<html><head><style>body{}</style><script>alert(1)</script></head><body><h1>MCP Spec</h1><p>Use stdio &amp; JSON-RPC.</p></body></html>"
    md = normalize_text(html_src, ext=".html")
    assert "alert(1)" not in md
    assert "MCP Spec" in md
    assert "Use stdio & JSON-RPC." in md

    mdx_src = "import { Card } from '@ui/card';\n\n# LangGraph\n\n<Card>Graph state</Card>\n"
    mdx = normalize_text(mdx_src, ext=".mdx")
    assert "import {" not in mdx
    assert "Graph state" in mdx


def test_chunk_markdown_and_load_directory(tmp_path: Path) -> None:
    (tmp_path / "doc.md").write_text("# Section A\n\nFastMCP tools.\n\n## Section B\n\nSub-millisecond search.", encoding="utf-8")
    (tmp_path / "extra.jsonl").write_text(json.dumps({"doc_id": "j1", "source": "nvd", "text": "CVE-2026-0001 details"}) + "\n", encoding="utf-8")
    chunks = load_directory(tmp_path, source="test-src", version="2026.12")
    assert len(chunks) == 2
    assert any(c.section == "Section A" and "Sub-millisecond search." in c.text for c in chunks)
    assert any(c.doc_id == "j1" and c.source == "nvd" for c in chunks)

    records = normalize_records([{"text": "  Alpha beta  ", "source": "s", "lang": "en", "tier": "core"}, {"text": ""}])
    assert len(records) == 1
    assert records[0].metadata == {"tier": "core"}


def test_ingest_rejects_symlinks_traversal_and_oversize(tmp_path: Path) -> None:
    outside = tmp_path / "outside.md"
    outside.write_text("# Secret", encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()
    link = ws / "link.md"
    link.symlink_to(outside)

    with pytest.raises(CartridgeSecurityError):
        safe_resolve_under(ws, "../outside.md")
    with pytest.raises(CartridgeSecurityError):
        safe_resolve_under(ws, "link.md")

    loaded = load_directory(ws)
    assert loaded == []

    big = ws / "huge.md"
    big.write_bytes(b"a" * (16 * 1024 * 1024 + 1))
    with pytest.raises(CartridgeFormatError):
        load_directory(ws)
    with pytest.raises(ValueError):
        chunk_markdown("hello", source="x", chunk_chars=32)
