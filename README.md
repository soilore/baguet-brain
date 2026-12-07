<p align="center">
  <img src="https://raw.githubusercontent.com/soilore/baguet-brain/main/assets/baguet-brain-banner.png" alt="BAGUET BRAIN" width="100%" />
</p>

# baguet-brain (`1.0.0`)

**Portable single-file offline hybrid search and ready-to-use developer knowledge packs for AI coding agents.**

[![Release](https://img.shields.io/badge/release-1.0.0-1D4ED8.svg?style=flat-square)](https://pypi.org/project/baguet-brain/)
[![License](https://img.shields.io/badge/license-MIT-181717.svg?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-181717.svg?style=flat-square)](https://pypi.org/project/baguet-brain/)
[![Powered by Baguet](https://img.shields.io/badge/engine-Baguet%201.0-D92B2B.svg?style=flat-square)](https://baguet.soilore.com)

`baguet-brain` gives **Cursor, Claude Code, Codex, Antigravity, and local Python scripts** sub-millisecond exact semantic + keyword (BM25) search over **one compact, offline file** — with **zero vector database, zero Docker, zero PyTorch, and zero cloud API keys**.

Use the **5 free, ready-to-use developer knowledge packs** maintained by Soilore, or pack your own Markdown, code, and JSON documentation into a portable local brain in seconds.

---

## Why Use `baguet-brain`

- **Single-File Architecture:** Text chunks, quantized semantic vectors, exact pruning index, and BM25 lexical index live inside one self-contained portable file.
- **Zero Heavy Dependencies:** Runs locally on CPU via a compact open-source 384-dimensional semantic embedding model (ONNX Runtime) and the **Baguet** lossless compressed-memory engine — no PyTorch, no GPU, no background database server.
- **Exact Sub-Millisecond Retrieval:** Combines compressed dense vector search with BM25 keyword matching using Reciprocal Rank Fusion (RRF), without lossy HNSW graph approximations.
- **Agent-Native Integration:** Built-in `stdio` Model Context Protocol (MCP) server and local REST API (`127.0.0.1`).

---

## Measured Benchmarks (Uncompressed vs. Compressed)

Each ready-to-use pack below was measured against an uncompressed baseline storing the same normalized text chunks, standard 384-dim `float32` vector embeddings, and uncompressed BM25 index:

| Knowledge Pack | Chunks | Uncompressed Baseline | Compressed Single File | Space Saved | Hybrid Search Latency (p50) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `ai-agents-stack` | 188 | 602,351 B | 359,676 B | **40.29%** (`1.67x`) | **0.82 ms** |
| `fullstack-core` | 70 | 212,089 B | 136,423 B | **35.68%** (`1.55x`) | **0.36 ms** |
| `cloud-devops` | 309 | 923,561 B | 562,401 B | **39.11%** (`1.64x`) | **1.31 ms** |
| `secops-cve-owasp` | 439 | 1,467,147 B | 843,040 B | **42.54%** (`1.74x`) | **1.86 ms** |
| `arxiv-ai-core` | 52 | 263,631 B | 131,999 B | **49.93%** (`2.00x`) | **0.27 ms** |

*Latency reflects median Top-5 exact hybrid retrieval (dense vector + BM25) over compressed memory on Apple Silicon CPU.*

---

## Quickstart: Use One Knowledge Pack in 30 Seconds

### 1. Install

```bash
pip install "baguet-brain[onnx]"
```

Or install everything including MCP and REST server support:

```bash
pip install "baguet-brain[all]"
```

### 2. Download Only the Pack You Need

You do **not** need to download the entire catalog. Pull any single pack individually by name:

```bash
baguet-brain pull ai-agents-stack
```

This downloads `ai-agents-stack.bgtv` (~351 KiB) into `~/.baguet-brain/cartridges/` and verifies its SHA-256 checksum automatically.

### 3. Search Offline in Milliseconds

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
| `fullstack-core` | React, Next.js, TypeScript, FastAPI, Pydantic v2, PostgreSQL, Vite | Biweekly | `baguet-brain pull fullstack-core` |
| `cloud-devops` | Kubernetes, Docker Compose spec, OpenTofu, Cloudflare Workers SDK, OpenTelemetry, Prometheus, GitHub Actions Runner | Biweekly | `baguet-brain pull cloud-devops` |
| `secops-cve-owasp` | OWASP Top 10, OWASP LLM Top 10, SQLi/XSS/Auth/Secrets/SSRF/Docker/K8s CheatSheets, Critical NVD CVEs | Weekly | `baguet-brain pull secops-cve-owasp` |
| `arxiv-ai-core` | Recent arXiv systems & inference papers (FlashAttention, KV-Cache compression, PagedAttention, LoRA/QLoRA, hybrid RAG) | Monthly | `baguet-brain pull arxiv-ai-core` |

---

## Pack Your Own Local Documentation

Turn any local folder of Markdown, Python, TypeScript, or JSON docs into a portable single-file knowledge pack:

```bash
baguet-brain pack ./docs -o ./company-kb.bgtv --name company-kb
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

## Powered by Baguet

`baguet-brain` is an open-source MIT tool built on top of **[Baguet 1.0](https://baguet.soilore.com)** — the lossless compressed-memory and zero-decompression compute engine developed by Soilore.

- **Website:** [baguet.soilore.com](https://baguet.soilore.com)
- **Documentation:** [baguet.soilore.com/legal/guide](https://baguet.soilore.com/legal/guide)
- **Core SDK Repository:** [github.com/soilore/baguet](https://github.com/soilore/baguet)
- **Ready-to-Use Packs (Hugging Face):** [huggingface.co/datasets/soilore/baguet-brain-cartridges](https://huggingface.co/datasets/soilore/baguet-brain-cartridges)
- **Ready-to-Use Packs (Kaggle):** [kaggle.com/datasets/soiloretech/baguet-brain-cartridges](https://www.kaggle.com/datasets/soiloretech/baguet-brain-cartridges)

## License

`baguet-brain` is released under the [MIT License](LICENSE).
