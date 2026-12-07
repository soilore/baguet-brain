"""Deterministic BM25 inverted index and Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from typing import Sequence

_WORD_RE = re.compile(r"[a-z0-9_]{2,}")


def tokenize(text: str) -> list[str]:
    """Tokenize text safely into lowercase alphanumeric terms."""
    return _WORD_RE.findall(str(text or "").lower())


class BM25Index:
    """Compact serialized BM25 inverted index."""

    def __init__(
        self,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        doc_count: int = 0,
        avgdl: float = 0.0,
        doc_lens: Sequence[int] = (),
        postings: dict[str, list[list[int]]] | None = None,
    ) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.doc_count = int(doc_count)
        self.avgdl = float(avgdl)
        self.doc_lens = list(doc_lens)
        self.postings: dict[str, list[list[int]]] = postings or {}

    @classmethod
    def build(cls, texts: Sequence[str], *, k1: float = 1.5, b: float = 0.75) -> "BM25Index":
        doc_lens: list[int] = []
        postings: dict[str, list[list[int]]] = defaultdict(list)
        for doc_id, text in enumerate(texts):
            toks = tokenize(text)
            doc_lens.append(len(toks))
            counts = Counter(toks)
            for term, tf in counts.items():
                postings[term].append([doc_id, int(tf)])
        doc_count = len(doc_lens)
        avgdl = (sum(doc_lens) / doc_count) if doc_count else 0.0
        return cls(
            k1=k1,
            b=b,
            doc_count=doc_count,
            avgdl=avgdl,
            doc_lens=doc_lens,
            postings=dict(postings),
        )

    def to_bytes(self) -> bytes:
        payload = {
            "schema": "baguet.brain.bm25.v1",
            "k1": self.k1,
            "b": self.b,
            "doc_count": self.doc_count,
            "avgdl": self.avgdl,
            "doc_lens": self.doc_lens,
            "postings": self.postings,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")

    @classmethod
    def from_bytes(cls, raw: bytes) -> "BM25Index":
        data = json.loads(raw.decode("utf-8"))
        return cls(
            k1=float(data["k1"]),
            b=float(data["b"]),
            doc_count=int(data["doc_count"]),
            avgdl=float(data["avgdl"]),
            doc_lens=list(data["doc_lens"]),
            postings=dict(data["postings"]),
        )

    def search(
        self,
        query: str,
        *,
        k: int = 10,
        allowed_ids: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        if self.doc_count == 0 or k <= 0:
            return []
        q_terms = tokenize(query)
        if not q_terms:
            return []
        scores: dict[int, float] = defaultdict(float)
        avgdl = self.avgdl if self.avgdl > 0 else 1.0
        for term in set(q_terms):
            plist = self.postings.get(term)
            if not plist:
                continue
            df = len(plist)
            idf = math.log(1.0 + (self.doc_count - df + 0.5) / (df + 0.5))
            for doc_id, tf in plist:
                if allowed_ids is not None and doc_id not in allowed_ids:
                    continue
                dl = self.doc_lens[doc_id]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                scores[doc_id] += idf * ((tf * (self.k1 + 1.0)) / denom)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:k]


def reciprocal_rank_fusion(
    dense_hits: Sequence[tuple[int, float]],
    bm25_hits: Sequence[tuple[int, float]],
    *,
    k: int = 5,
    rrf_k: int = 60,
) -> list[tuple[int, float]]:
    """Fuse dense and lexical rankings deterministically via Reciprocal Rank Fusion."""
    fused: dict[int, float] = defaultdict(float)
    for rank, (doc_id, _) in enumerate(dense_hits, start=1):
        fused[int(doc_id)] += 1.0 / (rrf_k + rank)
    for rank, (doc_id, _) in enumerate(bm25_hits, start=1):
        fused[int(doc_id)] += 1.0 / (rrf_k + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:k]
