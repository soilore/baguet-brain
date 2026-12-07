"""CLI entrypoint for baguet-brain."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .bench import run_benchmark
from .cartridge import BrainCartridge, pack_directory
from .catalog import OFFICIAL_CATALOG, default_cartridge_dir, pull_cartridge
from .errors import BaguetBrainError
from .mcp_server import handle_list_cartridges


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="baguet-brain", description="Portable single-file offline hybrid search and developer knowledge packs")
    parser.add_argument("--version", action="version", version=f"baguet-brain {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Normalize a docs directory into a .bgtv cartridge")
    p_pack.add_argument("input_dir", help="Input directory with Markdown/HTML/MDX/JSONL files")
    p_pack.add_argument("output", help="Output .bgtv cartridge path")
    p_pack.add_argument("--name", default=None, help="Cartridge name")
    p_pack.add_argument("--version", dest="cart_version", default="1.0", help="Cartridge version")
    p_pack.add_argument("--embedder", default="auto", help="Embedder backend: auto, onnx, or hash")
    p_pack.add_argument("--prior", default=None, help="Optional .bgtpr domain prior path")
    p_pack.add_argument("--encrypt", action="store_true", help="Enable optional BGT-AE encryption (Growth+ tier; slight latency overhead)")
    p_pack.add_argument("--passphrase", default=None, help="Passphrase (>=12 chars) if --encrypt is set")
    p_pack.add_argument("--license-key", default=None, help="Optional BGTL1 license key")

    p_query = sub.add_parser("query", help="Query a .bgtv cartridge")
    p_query.add_argument("cartridge", help="Path to .bgtv cartridge")
    p_query.add_argument("query", help="Search query text")
    p_query.add_argument("-k", type=int, default=5, help="Number of results")
    p_query.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")
    p_query.add_argument("--where", default=None, help="JSON metadata filter, e.g. '{\"source\":\"mcp\"}'")
    p_query.add_argument("--verify-official", action="store_true", help="Require official Ed25519 attestation")
    p_query.add_argument("--passphrase", default=None, help="Passphrase for encrypted cartridges")
    p_query.add_argument("--json", dest="as_json", action="store_true", help="Output JSON")

    p_info = sub.add_parser("info", help="Inspect .bgtv cartridge metadata and signature")
    p_info.add_argument("cartridge", help="Path to .bgtv cartridge")
    p_info.add_argument("--verify", action="store_true", help="Require official Ed25519 attestation")
    p_info.add_argument("--passphrase", default=None)

    p_pull = sub.add_parser("pull", help="Download and verify an official signed .bgtv cartridge")
    p_pull.add_argument("name", choices=sorted(OFFICIAL_CATALOG.keys()))
    p_pull.add_argument("--dir", dest="dest_dir", default=None, help="Target cartridge directory")

    p_list = sub.add_parser("list", help="List official catalog and installed cartridges")
    p_list.add_argument("--dir", dest="cart_dir", default=None)

    p_bench = sub.add_parser("bench", help="Benchmark BaguetEmbeddingIndex (.bgtv) vs NumPy FP16")
    p_bench.add_argument("--rows", type=int, default=4096)
    p_bench.add_argument("--dim", type=int, default=384)
    p_bench.add_argument("-k", type=int, default=10)
    p_bench.add_argument("--queries", type=int, default=20)

    p_mcp = sub.add_parser("mcp", help="Run stdio MCP server jailed to cartridge directory")
    p_mcp.add_argument("--dir", dest="cart_dir", default=None)

    p_serve = sub.add_parser("serve", help="Run FastAPI REST server (defaults to 127.0.0.1:8787)")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8787)
    p_serve.add_argument("--dir", dest="cart_dir", default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.cmd == "pack":
            passphrase = args.passphrase
            if args.encrypt and not passphrase:
                passphrase = getpass.getpass("Cartridge encryption passphrase (>=12 chars): ")
            if args.encrypt:
                print(
                    "[notice] --encrypt enables optional BGT-AE authenticated encryption (Growth/Enterprise tier; adds minor cryptographic overhead).",
                    file=sys.stderr,
                )
            out = pack_directory(
                args.input_dir,
                args.output,
                name=args.name,
                version=args.cart_version,
                embedder=args.embedder,
                prior_path=args.prior,
                encrypt=bool(args.encrypt),
                passphrase=passphrase,
                license_key=args.license_key,
            )
            c = BrainCartridge.open(out, passphrase=passphrase, license_key=args.license_key)
            print(json.dumps({"ok": True, **c.info()}, indent=2))
            return 0

        if args.cmd == "query":
            where = json.loads(args.where) if args.where else None
            c = BrainCartridge.open(args.cartridge, passphrase=args.passphrase, verify_official=args.verify_official)
            hits = c.query(args.query, k=args.k, mode=args.mode, where=where)
            if args.as_json:
                print(
                    json.dumps(
                        [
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
                        ],
                        indent=2,
                    )
                )
            else:
                for idx, h in enumerate(hits, 1):
                    print(f"[{idx}] ({h.score:.4f}) {h.title} :: {h.section}\n    {h.text[:220]}")
            return 0

        if args.cmd == "info":
            c = BrainCartridge.open(args.cartridge, passphrase=args.passphrase, verify_official=args.verify)
            print(json.dumps(c.info(), indent=2))
            return 0

        if args.cmd == "pull":
            dest = pull_cartridge(args.name, dest_dir=args.dest_dir)
            print(json.dumps({"ok": True, "cartridge": args.name, "path": str(dest)}, indent=2))
            return 0

        if args.cmd == "list":
            root = Path(args.cart_dir).resolve() if args.cart_dir else default_cartridge_dir().resolve()
            payload = {
                "catalog": [
                    {"name": spec.name, "cadence": spec.cadence, "description": spec.description}
                    for spec in OFFICIAL_CATALOG.values()
                ],
                "installed": handle_list_cartridges(root),
            }
            print(json.dumps(payload, indent=2))
            return 0

        if args.cmd == "bench":
            print(json.dumps(run_benchmark(rows=args.rows, dim=args.dim, k=args.k, queries=args.queries), indent=2))
            return 0

        if args.cmd == "mcp":
            try:
                from .mcp_server import run_mcp_server
            except ImportError as exc:
                raise BaguetBrainError("MCP server requires optional dependencies: pip install 'baguet-brain[mcp]'") from exc
            run_mcp_server(args.cart_dir)
            return 0

        if args.cmd == "serve":
            try:
                from .server import run_server
            except ImportError as exc:
                raise BaguetBrainError("REST server requires optional dependencies: pip install 'baguet-brain[serve]'") from exc
            run_server(host=args.host, port=args.port, cartridge_dir=args.cart_dir)
            return 0
    except BaguetBrainError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
