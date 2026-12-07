from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from baguet_brain.cartridge import pack_records
from baguet_brain.errors import CartridgeSecurityError
from baguet_brain.mcp_server import handle_inspect_cartridge, handle_list_cartridges, handle_search_cartridge
from baguet_brain.server import create_app


def test_mcp_and_fastapi_jailed_search_and_traversal_block(tmp_path: Path) -> None:
    cdir = tmp_path / "cartridges"
    cdir.mkdir()
    pack_records(
        [
            {"doc_id": "d1", "source": "k8s", "text": "Kubernetes Pod OOMKilled exit code 137"},
            {"doc_id": "d2", "source": "mcp", "text": "FastMCP stdio server tool definitions"},
        ],
        cdir / "cloud.bgtv",
        name="cloud",
        embedder="hash",
    )

    listed = handle_list_cartridges(cdir)
    assert len(listed) == 1
    assert handle_inspect_cartridge(cdir, "cloud")["name"] == "cloud"

    hits = handle_search_cartridge(cdir, "cloud", "OOMKilled exit code 137", k=1)
    assert len(hits) == 1 and hits[0]["doc_id"] == "d1"

    with pytest.raises(CartridgeSecurityError):
        handle_search_cartridge(cdir, "../../etc/passwd", "root")

    client = TestClient(create_app(cdir))
    assert client.get("/health").json()["ok"] is True
    assert len(client.get("/cartridges").json()["cartridges"]) == 1

    resp = client.post("/query", json={"cartridge": "cloud", "query": "FastMCP stdio", "k": 1, "mode": "hybrid"})
    assert resp.status_code == 200
    assert resp.json()["results"][0]["doc_id"] == "d2"

    bad_resp = client.post("/query", json={"cartridge": "../escape", "query": "test", "k": 1})
    assert bad_resp.status_code == 403
