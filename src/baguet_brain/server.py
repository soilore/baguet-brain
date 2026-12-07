"""FastAPI REST server for baguet-brain cartridges (defaults to 127.0.0.1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .catalog import default_cartridge_dir
from .errors import BaguetBrainError, CartridgeSecurityError
from .mcp_server import handle_list_cartridges, handle_search_cartridge


class QueryRequest(BaseModel):
    cartridge: str = Field(..., min_length=1, max_length=128)
    query: str = Field(..., min_length=1, max_length=4096)
    k: int = Field(default=5, ge=1, le=50)
    mode: str = Field(default="hybrid", pattern="^(hybrid|dense|bm25)$")
    where: dict[str, Any] | None = None


def create_app(cartridge_dir: str | Path | None = None) -> FastAPI:
    root = (Path(cartridge_dir) if cartridge_dir else default_cartridge_dir()).resolve()
    app = FastAPI(title="baguet-brain", version="1.0.2")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "service": "baguet-brain"}

    @app.get("/cartridges")
    def list_cartridges() -> dict[str, Any]:
        return {"cartridges": handle_list_cartridges(root)}

    @app.post("/query")
    def query_cartridge(req: QueryRequest) -> dict[str, Any]:
        try:
            hits = handle_search_cartridge(
                root,
                req.cartridge,
                req.query,
                k=req.k,
                mode=req.mode,
                where=req.where,
            )
            return {"ok": True, "results": hits}
        except CartridgeSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except BaguetBrainError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


def run_server(*, host: str = "127.0.0.1", port: int = 8787, cartridge_dir: str | Path | None = None) -> None:
    import uvicorn  # type: ignore[import-not-found]

    uvicorn.run(create_app(cartridge_dir), host=host, port=port, log_level="info")
