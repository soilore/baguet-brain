<p align="center">
  <img src="https://raw.githubusercontent.com/soilore/baguet-brain/main/assets/baguet-brain-banner.png" alt="BAGUET BRAIN" width="100%" />
</p>

<p align="center">
  <a href="https://pypi.org/project/baguet-brain/"><img src="https://img.shields.io/badge/release-1.0.4-1D4ED8.svg?style=flat-square" alt="Release" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-181717.svg?style=flat-square" alt="License" /></a>
  <a href="https://pypi.org/project/baguet-brain/"><img src="https://img.shields.io/badge/python-3.10%2B-181717.svg?style=flat-square" alt="Python" /></a>
  <a href="https://baguet.soilore.com"><img src="https://img.shields.io/badge/engine-Baguet%201.0-D92B2B.svg?style=flat-square" alt="Powered by Baguet" /></a>
  <a href="https://huggingface.co/datasets/soilore/baguet-brain-cartridges"><img src="https://img.shields.io/badge/HuggingFace-Cartridges-181717.svg?style=flat-square" alt="HF Cartridges" /></a>
  <a href="https://www.kaggle.com/datasets/soiloretech/baguet-brain-cartridges"><img src="https://img.shields.io/badge/Kaggle-Dataset-181717.svg?style=flat-square" alt="Kaggle Dataset" /></a>
</p>

# `baguet-brain` — Open-Source Compute-on-Compressed-Memory Knowledge Engine (MIT)

**Query compressed semantic vectors and text directly in memory — zero unzipping, zero vector database, zero Docker, zero PyTorch.**

`baguet-brain` is **not** a `.zip` or `.tar.gz` archive. Traditional archives are cold storage — you have to unpack everything before you can read or search a single line.

`baguet-brain` brings **Compute on Compressed Memory** to AI coding agents (**Cursor, Claude Code, Codex, Antigravity**) and local Python apps. It packs normalized documentation, 384-dimensional semantic vectors (`BAAI/bge-small-en-v1.5`, FP16), quantized block sketches, and an optional BM25 lexical index into **one self-contained `.bgtv` (`BGTV6\x04`) file** and executes **exact sub-10 ms hybrid search (`100% Recall@10`) directly over compressed slabs** — with **~75% smaller footprint** than an uncompressed RAG/Vector DB stack.

---

## Why `baguet-brain` Beats Archives and Vector DBs

- **Compute on Compressed Memory (Zero-Unpack Search):** Queries run directly against compressed `BGT` vector blocks using algebraic pruning bounds, instead of inflating a full `float32` matrix or HNSW graph in RAM.
- **One Portable File Instead of 4 Moving Parts:** Replaces raw text dumps + a vector database server + HNSW index files + a separate keyword search service with a single `.bgtv` file you can commit to Git or ship offline.
- **Automatic Multi-Shard Scaling:** Large corpora automatically shard at `24 MiB` chunk / `32 MiB` embedding boundaries inside `.bgtv` and query transparently across all shards via `lazy_mmap=True`.
- **Zero Heavy Runtime & Agent-Native:** Runs on CPU via ONNX Runtime — no PyTorch, no GPU, no Docker, no cloud API keys — with a built-in `stdio` Model Context Protocol (MCP) server and local REST API (`127.0.0.1`).
- **Cryptographic Integrity:** Official cartridges carry an Ed25519 attestation (`BAGUET-OFFICIAL-CARTRIDGE-V1`) and SHA-256 slab hashes verified on open.

**Plan Tiers & Large Vaults:** Consuming, verifying, and querying official Ed25519-signed `.bgtv` cartridges (including multi-shard vaults up to `1 GiB` on `baguet>=1.0.16`) is **100% free with zero tier limits**. Community single-file limits apply only to creating unsigned custom local vaults.

---

## Free Official 2026 Knowledge Cartridges

Pull, verify, and query any official `.bgtv` cartridge with zero API keys or rate limits:

| Cartridge | Cadence | Chunks | Stack → `.bgtv` | Saved | Query p50 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `ai-agents-stack` | Weekly | 81 | 380 KB → 94.4 KB | -75.2% (4.03x) | 1.99 ms |
| `fullstack-core` | Biweekly | 30 | 143 KB → 36.9 KB | -74.2% (3.88x) | 0.20 ms |
| `cloud-devops` | Biweekly | 114 | 519 KB → 129.4 KB | -75.1% (4.01x) | 5.29 ms |
| `secops-cve-owasp` | Weekly | 235 | 1.02 MB → 256.4 KB | -74.9% (3.98x) | 7.22 ms |
| `arxiv-ai-core` | Monthly | 52 | 270 KB → 65.6 KB | -75.7% (4.11x) | 1.14 ms |

---

## Quickstart

```bash
pip install "baguet-brain[onnx]"
```

```bash
# Pull an official Ed25519-signed cartridge
baguet-brain pull ai-agents-stack

# Query directly on compressed slabs (no unpacking)
baguet-brain query ~/.baguet-brain/cartridges/ai-agents-stack.bgtv "MCP tool schema validation" -k 5

# Pack your own local docs directory into a .bgtv cartridge
baguet-brain pack ./docs ./my-knowledge.bgtv --name my-docs
```

```python
from baguet_brain import BrainCartridge, pull_cartridge

path = pull_cartridge("ai-agents-stack")
cart = BrainCartridge.open(path, verify_official=True)
for hit in cart.query("LangGraph state checkpointing", k=5, mode="hybrid"):
    print(f"[{hit.score:.4f}] {hit.title}: {hit.text[:120]}")
```

---

## Complete CLI & Python API Reference

### CLI Commands

| Command | Purpose |
| :--- | :--- |
| `baguet-brain list` | List official cartridges and locally installed `.bgtv` files |
| `baguet-brain pull <name>` | Download and verify an official Ed25519-signed `.bgtv` cartridge |
| `baguet-brain pack <dir> <out.bgtv>` | Ingest Markdown/text/code docs and pack a `.bgtv` cartridge |
| `baguet-brain query <cart.bgtv> "<q>"` | Run hybrid/dense/BM25 search directly over compressed slabs |
| `baguet-brain info <cart.bgtv>` | Inspect manifest metadata, shard count, and attestation status |
| `baguet-brain bench` | Run synthetic 4096×384 exact `Recall@10` + latency benchmark |

### Python API

- `pack_directory(input_dir, output_path, *, name=None, version="1.0", embedder="auto", encrypt=False, passphrase=None)`
- `pack_records(records, output_path, *, name="custom", version="1.0", embedder="auto", encrypt=False, passphrase=None)`
- `pack_chunks(chunks, output_path, *, chunk_shard_max_bytes=25165824, emb_shard_max_bytes=33554432, ...)`
- `pull_cartridge(name, *, dest_dir=None, require_official_signature=True) -> Path`
- `BrainCartridge.open(path, *, passphrase=None, verify_official=False) -> BrainCartridge`
- `BrainCartridge.query(text, *, k=5, mode="hybrid", where=None) -> list[SearchResult]`
