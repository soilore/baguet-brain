<p align="center">
  <img src="https://raw.githubusercontent.com/soilore/baguet-brain/main/assets/baguet-brain-banner.png" alt="BAGUET BRAIN" width="100%" />
</p>

<p align="center">
  <a href="https://pypi.org/project/baguet-brain/"><img src="https://img.shields.io/badge/release-1.0.4-1D4ED8.svg?style=flat-square" alt="Release" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-181717.svg?style=flat-square" alt="License" /></a>
  <a href="https://pypi.org/project/baguet-brain/"><img src="https://img.shields.io/badge/python-3.10%2B-181717.svg?style=flat-square" alt="Python" /></a>
  <a href="https://baguet.soilore.com"><img src="https://img.shields.io/badge/engine-Baguet%201.0-D92B2B.svg?style=flat-square" alt="Powered by Baguet" /></a>
</p>

# baguet-brain — Open-Source Compute-on-Compressed-Memory Knowledge Engine (MIT)

**Query compressed semantic vectors and text directly in memory — zero unzipping, zero vector database, zero Docker, zero PyTorch.**

`baguet-brain` is **not** a `.zip` or `.tar.gz` archive. Traditional archives are dead files on disk — you have to unpack everything before you can read or search a single line.

`baguet-brain` brings **Compute on Compressed Memory** to AI coding agents (**Cursor, Claude Code, Codex, Antigravity**) and local Python apps. It packs normalized documentation, compact 384-dimensional semantic vectors, and lexical search structures into **one self-contained portable file** and executes **exact sub-millisecond hybrid search (`100% Recall@10`) directly over compressed memory** — with **75% smaller footprint** than an uncompressed RAG/Vector DB stack.

---

## Why `baguet-brain` Is Different from Archives and Vector DBs

- **Compute on Compressed Memory (Zero-Unpack Search):** Queries run directly against compressed vector blocks using algebraic pruning bounds, instead of inflating a full `float32` matrix or HNSW graph in RAM.
- **One Portable File Instead of 4 Moving Parts:** Replaces raw text dumps + a vector database server + HNSW index files + a separate keyword search service with a single file you can commit to Git, share, or mount offline.
- **Exact Retrieval, Not Approximate:** Combines compressed dense vector search with BM25 keyword matching via Reciprocal Rank Fusion (RRF), without lossy HNSW graph drift.
- **Zero Heavy Runtime:** Runs on CPU via compact open-source 384-dim semantic embeddings (ONNX Runtime) and the **Baguet** lossless engine — no PyTorch, no GPU, no Docker, no cloud API keys.
- **Agent-Native:** Built-in `stdio` Model Context Protocol (MCP) server and local REST API (`127.0.0.1`).
- **Automatic Multi-Shard Scaling:** Large documentation corpora automatically split into `24 MiB` text chunks and `32 MiB` compressed embedding shards (`.bgtv`), enabling free consumption of official signed packs up to `1 GiB` (`baguet>=1.0.16`).

---

## Measured Benchmarks (Standard RAG Stack vs. `baguet-brain`)

Each ready-to-use pack below was measured against a standard uncompressed RAG stack storing the same normalized text, `float32` semantic vectors, HNSW (`M=32`) graph index, and BM25 lexical index:

| Knowledge Pack | Chunks | Standard RAG Stack | `baguet-brain` Single File | Total Footprint Saved | Text Lossless Reduction | Zero-Unpack Query (p50) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ai-agents-stack` | 81 | 380,498 B | **94,418 B** | **75.19%** (`4.03x`) | 66.42% | **1.99 ms** |
| `fullstack-core` | 30 | 143,264 B | **36,899 B** | **74.24%** (`3.88x`) | 64.15% | **0.20 ms** |
| `cloud-devops` | 114 | 518,851 B | **129,413 B** | **75.06%** (`4.01x`) | 68.33% | **5.29 ms** |
| `secops-cve-owasp` | 235 | 1,021,488 B | **256,404 B** | **74.90%** (`3.98x`) | 65.62% | **7.22 ms** |
| `arxiv-ai-core` | 52 | 269,845 B | **65,581 B** | **75.70%** (`4.11x`) | 61.42% | **1.14 ms** |

*Latency reflects median Top-5 exact hybrid retrieval (Zero-Unpack compressed vector search + BM25) on Apple Silicon CPU.*

---

## Quickstart: Compute on One Knowledge Pack in 30 Seconds

### 1. Install

```bash
pip install "baguet-brain[onnx]"
```

Or install everything including MCP and REST server support:

```bash
pip install "baguet-brain[all]"
```

### 2. Pull Only the Pack You Need

You do **not** need to download all 5 packs. Pull any single pack individually by name:

```bash
baguet-brain pull ai-agents-stack
```

This downloads `ai-agents-stack.bgtv` (~92 KiB) into `~/.baguet-brain/cartridges/` and verifies its SHA-256 checksum automatically.

### 3. Search Directly on Compressed Memory

```bash
baguet-brain query ~/.baguet-brain/cartridges/ai-agents-stack.bgtv "MCP stdio server tools" -k 5
```

Inspect metadata for any local pack:

```bash
baguet-brain info ~/.baguet-brain/cartridges/ai-agents-stack.bgtv
```

---

## Ready-to-Use Developer Knowledge Packs

| Pack Name | What's Inside | Refresh Cadence | Individual Pull Command |
| :--- | :--- | :--- | :--- |
| `ai-agents-stack` | Model Context Protocol (MCP) spec & Python SDK, LangGraph, PydanticAI, LlamaIndex, Anthropic & OpenAI SDKs, SafeTensors, Transformers | Weekly | `baguet-brain pull ai-agents-stack` |
| `fullstack-core` | React, TypeScript, FastAPI, Pydantic v2, PostgreSQL, Vite, SQLAlchemy | Biweekly | `baguet-brain pull fullstack-core` |
| `cloud-devops` | Kubernetes, Docker Compose spec, OpenTofu, Cloudflare Workers SDK, OpenTelemetry, Prometheus, GitHub Actions Runner | Biweekly | `baguet-brain pull cloud-devops` |
| `secops-cve-owasp` | OWASP Top 10, OWASP LLM Top 10, SQLi/XSS/Auth/Secrets/SSRF/Docker/K8s CheatSheets, Critical NVD CVEs | Weekly | `baguet-brain pull secops-cve-owasp` |
| `arxiv-ai-core` | Recent arXiv systems & inference papers (FlashAttention, KV-Cache compression, PagedAttention, LoRA/QLoRA, hybrid RAG) | Monthly | `baguet-brain pull arxiv-ai-core` |

---

## Pack Your Own Local Documentation

Turn any local folder of Markdown, Python, TypeScript, or JSON docs into a portable Compute-on-Compressed-Memory pack:

```bash
baguet-brain pack ./docs ./company-kb.bgtv --name company-kb
```

- **Optional local encryption:** pass `--encrypt --passphrase "..."` (12+ characters) to protect sensitive internal docs at rest.
- **Automatic domain dictionary support:** if a pack includes an embedded domain prior dictionary (`--prior`), `baguet-brain` loads and verifies it automatically on open with zero extra flags.

Query your custom pack via Python:

```python
from baguet_brain import BrainCartridge

brain = BrainCartridge.open("./company-kb.bgtv")
for hit in brain.query("authentication middleware", k=5, mode="hybrid"):
    print(f"[{hit.score:.3f}] {hit.title} — {hit.source}")
    print(hit.text[:240])
```

---

## Connect to AI Coding Agents (MCP & REST)

### Model Context Protocol (`stdio` MCP)

Add `baguet-brain` to **Cursor**, **Claude Code**, **Codex**, or **Antigravity**:

```json
{
  "mcpServers": {
    "baguet-brain": {
      "command": "baguet-brain",
      "args": ["mcp", "--dir", "~/.baguet-brain/cartridges"]
    }
  }
}
```

Available MCP tools: `list_cartridges`, `search_cartridge`, and `get_chunk`.

### Local REST API

```bash
baguet-brain serve --host 127.0.0.1 --port 8787
```

Query via HTTP:

```bash
curl -s -X POST http://127.0.0.1:8787/query \
  -H "Content-Type: application/json" \
  -d '{"cartridge": "ai-agents-stack", "query": "FastMCP stdio server", "k": 5}'
```

---

## Complete CLI & Python API Reference

| Command | Purpose | Key Options |
| :--- | :--- | :--- |
| `baguet-brain list` | List all 5 official knowledge packs and locally installed packs | `--dir` |
| `baguet-brain pull <name>` | Download and verify SHA-256 + official integrity attestation from Hugging Face | `--dir` |
| `baguet-brain query <file> "<text>"` | Run Zero-Unpack exact hybrid, dense, or BM25 search directly on compressed memory | `-k`, `--mode hybrid\|dense\|bm25`, `--where`, `--verify-official`, `--passphrase`, `--json` |
| `baguet-brain info <file>` | Inspect chunk count, dimensions, embedder, encryption status, and verification | `--verify`, `--passphrase` |
| `baguet-brain pack <dir> <out>` | Normalize a local folder (`.md`, `.mdx`, `.html`, `.py`, `.ts`, `.jsonl`) into one portable pack | `--name`, `--version`, `--embedder auto\|onnx\|hash`, `--prior`, `--encrypt`, `--passphrase`, `--license-key` |
| `baguet-brain bench` | Reproduce compressed search vs. uncompressed FP16 benchmark locally | `--rows`, `--dim`, `-k`, `--queries` |
| `baguet-brain mcp` | Start a sandboxed `stdio` MCP server exposing `list_cartridges`, `search_cartridge`, `get_chunk` | `--dir` |
| `baguet-brain serve` | Start local FastAPI REST server (`POST /query`, `GET /health`, `GET /cartridges`) | `--host`, `--port`, `--dir` |

Python SDK helpers (`from baguet_brain import ...`): `pull_cartridge`, `pack_directory`, `pack_records`, `pack_chunks`, `BrainCartridge.open()`, `BrainCartridge.query()`, and `BrainCartridge.info()`.

---

## Powered by Baguet

`baguet-brain` is an open-source MIT project built on top of **[Baguet 1.0](https://baguet.soilore.com)** — the lossless compressed-memory and zero-decompression compute engine.

- **Website:** [baguet.soilore.com](https://baguet.soilore.com)
- **Documentation:** [baguet.soilore.com/legal/guide](https://baguet.soilore.com/legal/guide)
- **Core SDK Repository:** [github.com/soilore/baguet](https://github.com/soilore/baguet)
- **Ready-to-Use Packs (Hugging Face):** [huggingface.co/datasets/soilore/baguet-brain-cartridges](https://huggingface.co/datasets/soilore/baguet-brain-cartridges)
- **Ready-to-Use Packs (Kaggle):** [kaggle.com/datasets/soiloretech/baguet-brain-cartridges](https://www.kaggle.com/datasets/soiloretech/baguet-brain-cartridges)

## License

`baguet-brain` is released under the [MIT License](LICENSE).
