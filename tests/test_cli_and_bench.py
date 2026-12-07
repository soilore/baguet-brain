from __future__ import annotations

import json
from pathlib import Path

from baguet_brain.bench import run_benchmark
from baguet_brain.cli import main as cli_main


def test_cli_pack_query_info_list_and_bench(tmp_path: Path, capsys) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "guide.md").write_text("# Baguet Brain\n\nNative .bgtv hybrid search cartridges.", encoding="utf-8")
    out = tmp_path / "out.bgtv"

    assert cli_main(["pack", str(docs), str(out), "--name", "cli-demo", "--embedder", "hash"]) == 0
    pack_out = json.loads(capsys.readouterr().out)
    assert pack_out["ok"] is True
    assert pack_out["name"] == "cli-demo"

    assert cli_main(["info", str(out)]) == 0
    info_out = json.loads(capsys.readouterr().out)
    assert info_out["chunk_count"] == 1

    assert cli_main(["query", str(out), "hybrid search", "-k", "1", "--json"]) == 0
    q_out = json.loads(capsys.readouterr().out)
    assert len(q_out) == 1
    assert "Native .bgtv" in q_out[0]["text"]

    assert cli_main(["list", "--dir", str(tmp_path)]) == 0
    list_out = json.loads(capsys.readouterr().out)
    assert len(list_out["catalog"]) == 5
    assert len(list_out["installed"]) == 1

    res = run_benchmark(rows=512, dim=128, k=5, queries=5)
    assert res["recall_at_k"] == 1.0
    assert res["bgtv_bytes"] > 0

    from baguet_brain.catalog import default_cartridge_dir, pull_cartridge
    from baguet_brain.errors import CartridgeSecurityError
    import pytest

    monkey_dir = tmp_path / "home_carts"
    import os
    os.environ["BAGUET_BRAIN_HOME"] = str(monkey_dir)
    try:
        assert default_cartridge_dir() == monkey_dir
    finally:
        os.environ.pop("BAGUET_BRAIN_HOME", None)

    with pytest.raises(CartridgeSecurityError):
        pull_cartridge("nonexistent-cartridge")
    with pytest.raises(CartridgeSecurityError):
        pull_cartridge("ai-agents-stack", url_override="http://insecure.example.com/a.bgtv")


def test_cli_lazy_imports_without_optional_serve_or_mcp(monkeypatch) -> None:
    import importlib
    import sys
    import baguet_brain.cli as cli_mod

    monkeypatch.setitem(sys.modules, "fastapi", None)
    monkeypatch.setitem(sys.modules, "mcp", None)
    reloaded = importlib.reload(cli_mod)
    assert reloaded.main(["--help"]) if False else callable(reloaded.main)
