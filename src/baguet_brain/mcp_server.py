"""Jailed MCP server exposing read-only cartridge tools over stdio."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .cartridge import BrainCartridge
from .catalog import default_cartridge_dir
from .errors import CartridgeSecurityError
from .ingest import safe_resolve_under


def _resolve_cartridge_path(root: Path, cartridge_name: str) -> Path:
    fname = cartridge_name if cartridge_name.endswith(".bgtv") else f"{cartridge_name}.bgtv"
    resolved = safe_resolve_under(root, fname)
    if not resolved.is_file():
        raise CartridgeSecurityError(f"Cartridge not found in workspace: {fname}")
    return resolved


def handle_list_cartridges(root: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not root.is_dir():
        return items
    for p in sorted(root.glob("*.bgtv")):
        if p.is_symlink() or not p.is_file():
            continue
        try:
            c = BrainCartridge.open(p)
            items.append(c.info())
        except Exception:
            continue
    return items


def handle_inspect_cartridge(root: Path, cartridge: str) -> dict[str, Any]:
    path = _resolve_cartridge_path(root, cartridge)
    return BrainCartridge.open(path).info()


def handle_search_cartridge(
    root: Path,
    cartridge: str,
    query: str,
    *,
    k: int = 5,
    mode: str = "hybrid",
    where: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    path = _resolve_cartridge_path(root, cartridge)
    c = BrainCartridge.open(path)
    hits = c.query(query, k=k, mode=mode, where=where)
    return [
        {
            "doc_id": h.doc_id,
            "score": round(h.score, 6),
            "title": h.title,
            "section": h.section,
            "source": h.source,
            "url": h.url,
            "text": h.text,
        }
        for h in hits
    ]


def run_mcp_server(cartridge_dir: str | Path | None = None) -> None:
    """Start the FastMCP stdio server jailed to cartridge_dir."""
    from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]

    root = (Path(cartridge_dir) if cartridge_dir else default_cartridge_dir()).resolve()
    mcp = FastMCP("baguet-brain")

    @mcp.tool()
    def list_cartridges() -> str:
        """List all installed .bgtv cartridges in the local workspace."""
        return json.dumps(handle_list_cartridges(root), indent=2)

    @mcp.tool()
    def inspect_cartridge(cartridge: str) -> str:
        """Inspect metadata and Ed25519 attestation status of a .bgtv cartridge."""
        return json.dumps(handle_inspect_cartridge(root, cartridge), indent=2)

    @mcp.tool()
    def search_cartridge(
        cartridge: str,
        query: str,
        k: int = 5,
        mode: str = "hybrid",
        where_json: str = "",
    ) -> str:
        """Search a .bgtv cartridge using hybrid (Dense + BM25 RRF), dense, or bm25 mode."""
        where = json.loads(where_json) if where_json.strip() else None
        return json.dumps(
            handle_search_cartridge(root, cartridge, query, k=k, mode=mode, where=where),
            indent=2,
        )

    mcp.run(transport="stdio")
