"""Reproducible benchmark comparing BaguetEmbeddingIndex (.bgtv) vs NumPy FP16/FP32."""

from __future__ import annotations

import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from baguet_sdk import ai, core

from .bm25 import BM25Index
from .cartridge import BrainCartridge, _write_cartridge_slab


def run_benchmark(*, rows: int = 4096, dim: int = 384, k: int = 10, queries: int = 20) -> dict[str, Any]:
    """Run an end-to-end exact Top-K benchmark on L2-normalized FP16 embeddings."""
    rng = np.random.default_rng(42)
    mat_f32 = rng.standard_normal((rows, dim), dtype=np.float32)
    mat_f32 /= np.maximum(np.linalg.norm(mat_f32, axis=1, keepdims=True), 1e-12)
    mat_f16 = mat_f32.astype(np.float16)
    q_mat = rng.standard_normal((queries, dim), dtype=np.float32)
    q_mat /= np.maximum(np.linalg.norm(q_mat, axis=1, keepdims=True), 1e-12)

    eng = core.BaguetEngine()
    emb_pkt, _ = ai.compress_embeddings(mat_f16, engine=eng)
    sketch = ai.build_embedding_sketch_index(emb_pkt, block_size=64, engine=eng)
    idx = ai.BaguetEmbeddingIndex(emb_pkt, sketch, engine=eng)

    with tempfile.TemporaryDirectory() as td:
        out_bgtv = Path(td) / "bench.bgtv"
        bm25_pkt, _ = eng.compress_bytes(BM25Index.build(["bench doc"]).to_bytes())
        chunks_pkt, _ = eng.compress_bytes(b"[]")
        _write_cartridge_slab(
            out_bgtv,
            manifest={
                "schema": "baguet.brain.cartridge.v1",
                "name": "bench",
                "version": "1.0",
                "chunk_count": 0,
                "dim": dim,
                "dtype": "float16",
                "embedder": "bench",
                "block_size": 64,
                "encrypted": False,
                "hashes": {},
            },
            emb_pkt=emb_pkt,
            sketch_bytes=sketch,
            bm25_pkt=bm25_pkt,
            chunks_pkt=chunks_pkt,
            engine=eng,
        )
        bgtv_bytes = out_bgtv.stat().st_size

    # Warmup
    idx.query(q_mat[0], k=k, metric="dot")
    _ = mat_f16.astype(np.float32) @ q_mat[0]

    bag_times_ms: list[float] = []
    np_times_ms: list[float] = []
    recalls: list[float] = []

    for i in range(queries):
        q = q_mat[i]
        t0 = time.perf_counter()
        b_ids, _ = idx.query(q, k=k, metric="dot")
        bag_times_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        sims = mat_f16.astype(np.float32) @ q
        top_np = np.argpartition(sims, -k)[-k:]
        top_np = top_np[np.argsort(sims[top_np])[::-1]]
        np_times_ms.append((time.perf_counter() - t1) * 1000.0)

        overlap = len(set(b_ids.tolist()) & set(top_np.tolist()))
        recalls.append(overlap / float(k))

    return {
        "rows": rows,
        "dim": dim,
        "k": k,
        "queries": queries,
        "raw_fp32_bytes": int(mat_f32.nbytes),
        "raw_fp16_bytes": int(mat_f16.nbytes),
        "bgtv_bytes": int(bgtv_bytes),
        "baguet_p50_ms": round(statistics.median(bag_times_ms), 3),
        "numpy_fp16_p50_ms": round(statistics.median(np_times_ms), 3),
        "speedup_vs_numpy_fp16": round(statistics.median(np_times_ms) / max(statistics.median(bag_times_ms), 1e-6), 2),
        "recall_at_k": round(sum(recalls) / len(recalls), 4),
    }
