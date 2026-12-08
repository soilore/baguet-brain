from __future__ import annotations

from pathlib import Path

import pytest

from baguet_brain.cartridge import BrainCartridge, pack_directory, pack_records
from baguet_brain.errors import CartridgeFormatError


def test_pack_directory_and_hybrid_dense_bm25_where_queries(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "mcp.md").write_text(
        "# FastMCP Server\n\nFastMCP exposes stdio tools for local RAG cartridges with zero PyTorch.",
        encoding="utf-8",
    )
    (docs / "kv.md").write_text(
        "# KV Cache Offloading\n\nBaguetTransformersCache deduplicates shared system prompt prefixes across sessions.",
        encoding="utf-8",
    )

    out = tmp_path / "knowledge.bgtv"
    pack_directory(docs, out, name="demo", version="2026.12", embedder="hash")
    assert out.is_file()

    cart = BrainCartridge.open(out)
    info = cart.info()
    assert info["name"] == "demo"
    assert info["chunk_count"] == 2
    assert info["verified_official"] is False

    hybrid_hits = cart.query("FastMCP stdio RAG", k=2, mode="hybrid")
    assert len(hybrid_hits) == 2
    assert "FastMCP" in hybrid_hits[0].text

    dense_hits = cart.query("deduplicates system prompt prefixes", k=1, mode="dense")
    assert len(dense_hits) == 1

    bm25_hits = cart.query("BaguetTransformersCache", k=1, mode="bm25")
    assert len(bm25_hits) == 1
    assert "BaguetTransformersCache" in bm25_hits[0].text

    filtered = cart.query("FastMCP", k=5, where={"file": "mcp.md"})
    assert len(filtered) == 1
    assert filtered[0].metadata == {"file": "mcp.md"}

    empty_filtered = cart.query("FastMCP", k=5, where={"file": "nonexistent.md"})
    assert empty_filtered == []


def test_pack_records_empty_raises(tmp_path: Path) -> None:
    with pytest.raises(CartridgeFormatError):
        pack_records([{"text": ""}], tmp_path / "empty.bgtv", embedder="hash")


def test_open_automatically_loads_embedded_bgtpr_prior(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from baguet_sdk import core

    prior = core.BaguetPriorDictionary(
        custom_words=[b"FastMCP", b"BaguetTransformersCache", b"hybrid"],
        custom_transitions={(b"FastMCP",): [b"hybrid"]},
    )
    prior_file = tmp_path / "domain.bgtpr"
    prior_file.write_bytes(prior.export_bpd_bytes())

    real_engine = core.BaguetEngine

    def _pack_engine(*args, **kwargs):
        kwargs.setdefault("enforce_tier", False)
        return real_engine(*args, **kwargs)

    monkeypatch.setattr(core, "BaguetEngine", _pack_engine)
    out = tmp_path / "with_prior.bgtv"
    pack_records(
        [
            {"text": "FastMCP hybrid RAG knowledge pack with automatic prior.", "title": "MCP"},
            {"text": "BaguetTransformersCache prefix sharing.", "title": "KV"},
        ],
        out,
        name="prior-demo",
        embedder="hash",
        prior_path=prior_file,
    )
    monkeypatch.undo()

    # Community-tier open() without any prior_path or license_key must auto-load SLAB_PRIOR
    cart = BrainCartridge.open(out)
    assert cart.info()["has_prior"] is True
    hits = cart.query("FastMCP hybrid", k=1, mode="hybrid")
    assert len(hits) == 1
    assert "FastMCP" in hits[0].text


def test_embedded_sketch_and_legacy_v1_chunks_decode(tmp_path: Path) -> None:
    from baguet_brain.cartridge import _decode_chunks_payload, pack_chunks
    from baguet_brain.ingest import chunk_markdown

    legacy = [{"doc_id": "1", "text": "hello"}]
    assert _decode_chunks_payload(legacy) == legacy

    chunks = chunk_markdown("# Title\n\nZero-unpack compute on compressed memory.", source="s")
    out = tmp_path / "embedded.bgtv"
    pack_chunks(chunks, out, name="emb", embedder="hash", embed_sketch=True, embed_bm25=True)
    cart = BrainCartridge.open(out)
    assert cart.manifest["sketch_embedded"] is True
    assert cart.manifest["bm25_embedded"] is True
    assert len(cart.query("compressed memory", k=1)) == 1


def test_multi_shard_bgtv_pack_and_hybrid_search(tmp_path: Path) -> None:
    from baguet_brain.cartridge import pack_chunks
    from baguet_brain.ingest import normalize_records

    records = [
        {"doc_id": f"doc-{i}", "source": "s", "text": f"Topic {i}: Baguet zero unpack search shard {i}"}
        for i in range(12)
    ]
    chunks = normalize_records(records)
    out = tmp_path / "multi_shard.bgtv"
    pack_chunks(
        chunks,
        out,
        name="multi-shard-test",
        embedder="hash",
        chunk_shard_max_bytes=400,
        emb_shard_max_bytes=3072,
    )
    cart = BrainCartridge.open(out)
    assert cart.manifest.get("multi_shard") is True
    assert len(cart.manifest["chunk_shards"]) >= 2
    assert len(cart.manifest["embedding_shards"]) >= 2
    assert len(cart.chunks) == 12
    hits = cart.query("shard 11", k=3, mode="hybrid")
    assert any("shard 11" in h.text for h in hits)
