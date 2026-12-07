"""Pluggable L2-normalized embedding backends (ONNX Runtime INT8 + zero-dep Hash fallback)."""

from __future__ import annotations

import hashlib
import re
from typing import Protocol, Sequence

import numpy as np

from .errors import BaguetBrainError

DEFAULT_ONNX_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_DIM = 384
_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class Embedder(Protocol):
    """Protocol implemented by all baguet-brain embedding providers."""

    name: str
    dim: int

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        """Return contiguous float32 L2-normalized matrix of shape (len(texts), dim)."""
        ...


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return np.ascontiguousarray((mat / norms).astype(np.float32))


class HashEmbedder:
    """Deterministic zero-dependency 384-dim feature-hashing embedder for air-gapped/CI use."""

    def __init__(self, dim: int = DEFAULT_DIM) -> None:
        self.dim = int(dim)
        self.name = f"hash-v1-{self.dim}"

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            low = str(text or "").lower()
            tokens = _TOKEN_RE.findall(low)
            for tok in tokens:
                h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "little")
                col = h % self.dim
                sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
                mat[row_idx, col] += sign
                for i in range(max(0, len(tok) - 2)):
                    tri = tok[i : i + 3]
                    th = int.from_bytes(hashlib.blake2b(tri.encode("utf-8"), digest_size=8).digest(), "little")
                    mat[row_idx, th % self.dim] += 0.5 if ((th >> 8) & 1) == 0 else -0.5
        return _l2_normalize(mat)


class OnnxEmbedder:
    """Quantized ONNX Runtime embedder (zero PyTorch dependency)."""

    def __init__(self, model_id: str = DEFAULT_ONNX_MODEL, *, max_length: int = 512) -> None:
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
            from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
            from tokenizers import Tokenizer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise BaguetBrainError(
                "ONNX embedder requires optional extras: pip install 'baguet-brain[onnx]'"
            ) from exc

        self.name = model_id
        self.max_length = int(max_length)
        tok_path = hf_hub_download(repo_id=model_id, filename="tokenizer.json")
        onnx_path = hf_hub_download(repo_id=model_id, filename="onnx/model.onnx")
        self._tokenizer = Tokenizer.from_file(tok_path)
        self._tokenizer.enable_truncation(max_length=self.max_length)
        self._tokenizer.enable_padding(length=self.max_length)
        self._session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self._input_names = {inp.name for inp in self._session.get_inputs()}
        out_shape = self._session.get_outputs()[0].shape
        self.dim = int(out_shape[-1]) if isinstance(out_shape[-1], int) else DEFAULT_DIM

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        prefixed = [
            f"Represent this sentence for searching relevant passages: {t}" if is_query else t
            for t in texts
        ]
        encodings = self._tokenizer.encode_batch(prefixed)
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
        outputs = self._session.run(None, feeds)[0]
        mask_exp = attention_mask[:, :, None].astype(np.float32)
        pooled = (outputs * mask_exp).sum(axis=1) / np.maximum(mask_exp.sum(axis=1), 1e-9)
        return _l2_normalize(pooled)


def resolve_embedder(spec: str = "auto", *, dim: int = DEFAULT_DIM) -> Embedder:
    """Resolve an embedder by name ('auto', 'hash', 'onnx', or HuggingFace repo id)."""
    norm = str(spec or "auto").strip()
    if norm == "hash":
        return HashEmbedder(dim=dim)
    if norm == "onnx":
        return OnnxEmbedder(DEFAULT_ONNX_MODEL)
    if norm == "auto":
        try:
            return OnnxEmbedder(DEFAULT_ONNX_MODEL)
        except Exception:
            return HashEmbedder(dim=dim)
    return OnnxEmbedder(norm)
