"""Native .bgtv (BGTV6 lazy mmap) hybrid RAG cartridge reader and writer."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from baguet_sdk import ai, core, license as baguet_license

from .bm25 import BM25Index, reciprocal_rank_fusion
from .embedder import Embedder, resolve_embedder
from .errors import BaguetBrainError, CartridgeFormatError, CartridgeSecurityError
from .ingest import DocumentChunk, load_directory, normalize_records

CARTRIDGE_SCHEMA = "baguet.brain.cartridge.v1"
CHUNKS_SCHEMA_V2 = "baguet.brain.chunks.v2"
SLAB_MANIFEST = "manifest.json"
SLAB_EMBEDDINGS = "embeddings.bgt"
SLAB_SKETCH = "sketch.bin"
SLAB_BM25 = "bm25.bgt"
SLAB_CHUNKS = "chunks.bgt"
SLAB_PRIOR = "prior.bgtpr"
SLAB_ATTESTATION = "attestation.json"

MAX_CARTRIDGE_JSON_BYTES = 64 * 1024 * 1024
CHUNK_SHARD_MAX_BYTES = 24 * 1024 * 1024
EMB_SHARD_MAX_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True)
class SearchResult:
    doc_id: str
    score: float
    text: str
    title: str
    source: str
    section: str
    version: str
    url: str
    lang: str
    metadata: dict[str, Any] | None = None


def _canonical_json_bytes(obj: Mapping[str, Any]) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _sanitize_error(exc: Exception) -> str:
    msg = str(exc) or exc.__class__.__name__
    for marker in ("/Users/", "/home/", "/var/", "BAGUET_"):
        if marker in msg:
            return exc.__class__.__name__
    return msg[:240]


def _encode_chunks_v2(chunks: Sequence[DocumentChunk]) -> bytes:
    """Encode DocumentChunks into a compact interned columnar JSON payload."""
    tables: dict[str, list[str]] = {
        "sources": [],
        "versions": [],
        "urls": [],
        "titles": [],
        "langs": [],
        "refs": [],
    }
    lookups: dict[str, dict[str, int]] = {k: {} for k in tables}

    def _intern(key: str, val: str) -> int:
        tbl = lookups[key]
        idx = tbl.get(val)
        if idx is None:
            idx = len(tables[key])
            tables[key].append(val)
            tbl[val] = idx
        return idx

    rows: list[list[Any]] = []
    for c in chunks:
        row: list[Any] = [
            c.doc_id,
            _intern("sources", c.source),
            _intern("versions", c.version),
            _intern("urls", c.url),
            c.section,
            _intern("titles", c.title),
            _intern("langs", c.lang),
            _intern("refs", c.upstream_ref),
            c.text,
        ]
        if c.metadata:
            row.append(dict(c.metadata))
        rows.append(row)

    payload = {
        "schema": CHUNKS_SCHEMA_V2,
        **tables,
        "rows": rows,
    }
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def _decode_chunks_payload(raw_obj: Any) -> list[dict[str, Any]]:
    """Decode both legacy v1 list chunks and compact v2 interned columnar chunks."""
    if isinstance(raw_obj, list):
        return raw_obj
    if isinstance(raw_obj, dict) and raw_obj.get("schema") == CHUNKS_SCHEMA_V2:
        sources = raw_obj.get("sources") or []
        versions = raw_obj.get("versions") or []
        urls = raw_obj.get("urls") or []
        titles = raw_obj.get("titles") or []
        langs = raw_obj.get("langs") or []
        refs = raw_obj.get("refs") or []
        out: list[dict[str, Any]] = []
        for row in raw_obj.get("rows") or []:
            item: dict[str, Any] = {
                "doc_id": row[0],
                "source": sources[row[1]],
                "version": versions[row[2]],
                "url": urls[row[3]],
                "section": row[4],
                "title": titles[row[5]],
                "lang": langs[row[6]],
                "upstream_ref": refs[row[7]],
                "text": row[8],
            }
            if len(row) > 9 and row[9] is not None:
                item["metadata"] = row[9]
            out.append(item)
        return out
    raise CartridgeFormatError("Unsupported chunks payload schema.")


def _matches_where(chunk: Mapping[str, Any], where: Mapping[str, Any] | None) -> bool:
    if not where:
        return True
    extra = chunk.get("metadata") if isinstance(chunk.get("metadata"), Mapping) else {}
    for key, expected in where.items():
        actual = chunk.get(key)
        if actual is None and extra:
            actual = extra.get(key)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


def _split_chunk_batches(
    chunks: Sequence[DocumentChunk],
    vectors: np.ndarray,
    chunk_shard_max_bytes: int,
    emb_shard_max_bytes: int,
) -> list[tuple[int, int]]:
    """Split chunks and aligned vectors into bounded shard ranges."""
    row_bytes = max(1, int(vectors.shape[1] * vectors.itemsize)) if vectors.ndim == 2 else 1
    batches: list[tuple[int, int]] = []
    start = 0
    cur_json_bytes = 2
    cur_emb_bytes = 0
    for idx, ch in enumerate(chunks):
        item_bytes = len(_encode_chunks_v2([ch])) + 1
        would_exceed = (
            idx > start
            and (
                (cur_json_bytes + item_bytes > chunk_shard_max_bytes)
                or (cur_emb_bytes + row_bytes > emb_shard_max_bytes)
            )
        )
        if would_exceed:
            batches.append((start, idx))
            start = idx
            cur_json_bytes = 2
            cur_emb_bytes = 0
        cur_json_bytes += item_bytes
        cur_emb_bytes += row_bytes
    if start < len(chunks):
        batches.append((start, len(chunks)))
    return batches


def _make_engine(
    *,
    prior: Any | None = None,
    license_key: str | bytes | None = None,
    passphrase: str | None = None,
) -> core.BaguetEngine:
    token: str | None = None
    sym_key: bytes | None = None
    if isinstance(license_key, str) and license_key.startswith("BGTL1."):
        token = license_key
    elif license_key:
        sym_key = license_key.encode("utf-8") if isinstance(license_key, str) else bytes(license_key)
    if passphrase:
        sym_key = passphrase.encode("utf-8")
    return core.BaguetEngine(prior=prior, license_key=sym_key, license_token=token)


def _write_cartridge_slab(
    out_path: Path,
    *,
    manifest: dict[str, Any],
    extra_slabs: Mapping[str, bytes] | None = None,
    emb_pkt: bytes | None = None,
    sketch_bytes: bytes | None = None,
    bm25_pkt: bytes | None = None,
    chunks_pkt: bytes | None = None,
    prior_bytes: bytes | None = None,
    attestation: Mapping[str, Any] | None = None,
    encrypt: bool = False,
    passphrase: str | None = None,
    engine: core.BaguetEngine | None = None,
) -> None:
    eng = engine or _make_engine(passphrase=passphrase if encrypt else None)
    pool = core.BaguetVirtualSlabPool(engine=eng, encrypt_manifest=bool(encrypt))
    use_ae = bool(encrypt)
    pool.put_file(SLAB_MANIFEST, _canonical_json_bytes(manifest), use_bgt_ae=use_ae)
    if extra_slabs is not None:
        for slab_key, slab_blob in extra_slabs.items():
            pool.put_file(slab_key, slab_blob, use_bgt_ae=use_ae)
    else:
        if emb_pkt is not None:
            pool.put_file(SLAB_EMBEDDINGS, emb_pkt, use_bgt_ae=use_ae)
        if sketch_bytes is not None:
            pool.put_file(SLAB_SKETCH, sketch_bytes, use_bgt_ae=use_ae)
        if bm25_pkt is not None:
            pool.put_file(SLAB_BM25, bm25_pkt, use_bgt_ae=use_ae)
        if chunks_pkt is not None:
            pool.put_file(SLAB_CHUNKS, chunks_pkt, use_bgt_ae=use_ae)
    if prior_bytes is not None:
        pool.put_file(SLAB_PRIOR, prior_bytes, use_bgt_ae=use_ae)
    if attestation is not None:
        pool.put_file(SLAB_ATTESTATION, _canonical_json_bytes(attestation), use_bgt_ae=use_ae)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        pool.save_to_disk(
            str(tmp_path),
            encrypt_manifest=bool(encrypt),
            public_readable=not encrypt,
            format_version=6,
        )
        if encrypt:
            os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, out_path)
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise BaguetBrainError(f"Failed to write cartridge: {_sanitize_error(exc)}") from exc


def pack_chunks(
    chunks: Sequence[DocumentChunk],
    output_path: str | Path,
    *,
    name: str = "custom",
    version: str = "1.0",
    embedder: Embedder | str = "auto",
    prior_path: str | Path | None = None,
    encrypt: bool = False,
    passphrase: str | None = None,
    license_key: str | None = None,
    block_size: int = 64,
    embed_sketch: bool | None = None,
    embed_bm25: bool | None = None,
    chunk_shard_max_bytes: int = CHUNK_SHARD_MAX_BYTES,
    emb_shard_max_bytes: int = EMB_SHARD_MAX_BYTES,
) -> Path:
    """Compress chunks + dense embeddings + sketch + BM25 into a single .bgtv cartridge."""
    if not chunks:
        raise CartridgeFormatError("Cannot pack an empty cartridge (0 chunks).")
    if encrypt and (not passphrase or len(passphrase) < 12):
        raise CartridgeSecurityError("Encrypted cartridges require a passphrase of at least 12 characters.")

    emb_backend = resolve_embedder(embedder) if isinstance(embedder, str) else embedder
    texts = [c.text for c in chunks]
    vectors = emb_backend.encode(texts, is_query=False).astype(np.float16)

    prior_bytes: bytes | None = None
    prior_obj: Any = None
    if prior_path is not None:
        p = Path(prior_path)
        if p.is_symlink() or not p.is_file():
            raise CartridgeSecurityError("Prior path must be a regular non-symlink file.")
        prior_bytes = p.read_bytes()
        prior_key = (license_key or passphrase).encode("utf-8") if (license_key or passphrase) else None
        try:
            prior_obj = core.BaguetPriorDictionary.import_bpd_bytes(prior_bytes, secret_key=prior_key)
        except Exception:
            if prior_key is not None:
                prior_obj = core.BaguetPriorDictionary.import_bpd_bytes(prior_bytes, secret_key=None)
            else:
                raise
    pool_eng = _make_engine(license_key=license_key, passphrase=passphrase if encrypt else None)
    eng = _make_engine(prior=prior_obj, license_key=license_key, passphrase=passphrase if encrypt else None)
    pool_eng._check_tier_allowance(0x0002, "RAG Top-K", "Pro", int(vectors.nbytes), allow_sandbox=True)
    sketch_eng = core.BaguetEngine() if not encrypt else pool_eng

    chunks_raw = _encode_chunks_v2(chunks)

    include_sketch = (len(chunks) > 4096) if embed_sketch is None else bool(embed_sketch)
    include_bm25 = (len(chunks) > 4096) if embed_bm25 is None else bool(embed_bm25)

    use_multi_shard = (len(chunks_raw) > chunk_shard_max_bytes) or (int(vectors.nbytes) > emb_shard_max_bytes)
    batches = (
        _split_chunk_batches(chunks, vectors, chunk_shard_max_bytes, emb_shard_max_bytes)
        if use_multi_shard
        else [(0, len(chunks))]
    )

    extra_slabs: dict[str, bytes] = {}
    hashes: dict[str, str] = {}
    bm25_pkt: bytes | None = None
    if include_bm25:
        bm25_idx = BM25Index.build(texts)
        bm25_pkt, _ = eng.compress_bytes(bm25_idx.to_bytes(), use_bgt_ae=bool(encrypt))
        extra_slabs[SLAB_BM25] = bm25_pkt
        hashes[SLAB_BM25] = hashlib.sha256(bm25_pkt).hexdigest()

    if len(batches) <= 1:
        emb_pkt, _ = ai.compress_embeddings(vectors, engine=pool_eng, use_bgt_ae=bool(encrypt))
        sketch_bytes: bytes | None = None
        if include_sketch:
            sketch_bytes = ai.build_embedding_sketch_index(
                emb_pkt,
                block_size=block_size,
                engine=sketch_eng,
                require_bgt_ae=bool(encrypt),
            )
        chunks_pkt, _ = eng.compress_bytes(chunks_raw, use_bgt_ae=bool(encrypt))
        extra_slabs[SLAB_EMBEDDINGS] = emb_pkt
        extra_slabs[SLAB_CHUNKS] = chunks_pkt
        hashes[SLAB_EMBEDDINGS] = hashlib.sha256(emb_pkt).hexdigest()
        hashes[SLAB_CHUNKS] = hashlib.sha256(chunks_pkt).hexdigest()
        if sketch_bytes is not None:
            extra_slabs[SLAB_SKETCH] = sketch_bytes
            hashes[SLAB_SKETCH] = hashlib.sha256(sketch_bytes).hexdigest()
        if prior_bytes is not None:
            hashes[SLAB_PRIOR] = hashlib.sha256(prior_bytes).hexdigest()

        manifest: dict[str, Any] = {
            "schema": CARTRIDGE_SCHEMA,
            "cartridge_id": name,
            "name": name,
            "version": version,
            "chunk_count": len(chunks),
            "dim": int(vectors.shape[1]),
            "dtype": "float16",
            "embedder": emb_backend.name,
            "block_size": int(block_size),
            "sketch_embedded": include_sketch,
            "bm25_embedded": include_bm25,
            "encrypted": bool(encrypt),
            "hashes": hashes,
            "shard_sha256s": [hashes[SLAB_EMBEDDINGS]],
        }
    else:
        chunk_shards: list[str] = []
        embedding_shards: list[str] = []
        sketch_shards: list[str | None] = []
        shard_offsets: list[int] = []
        shard_counts: list[int] = []
        shard_sha256s: list[str] = []
        for idx, (start, end) in enumerate(batches):
            c_key = f"chunks.{idx:03d}.bgt"
            e_key = f"embeddings.{idx:03d}.bgt"
            s_key = f"sketch.{idx:03d}.bin"
            sub_chunks_raw = _encode_chunks_v2(chunks[start:end])
            c_pkt, _ = eng.compress_bytes(sub_chunks_raw, use_bgt_ae=bool(encrypt))
            e_pkt, _ = ai.compress_embeddings(vectors[start:end], engine=pool_eng, use_bgt_ae=bool(encrypt))
            extra_slabs[c_key] = c_pkt
            extra_slabs[e_key] = e_pkt
            hashes[c_key] = hashlib.sha256(c_pkt).hexdigest()
            hashes[e_key] = hashlib.sha256(e_pkt).hexdigest()
            if include_sketch:
                s_bytes = ai.build_embedding_sketch_index(
                    e_pkt,
                    block_size=block_size,
                    engine=sketch_eng,
                    require_bgt_ae=bool(encrypt),
                )
                extra_slabs[s_key] = s_bytes
                hashes[s_key] = hashlib.sha256(s_bytes).hexdigest()
                sketch_shards.append(s_key)
            else:
                sketch_shards.append(None)
            chunk_shards.append(c_key)
            embedding_shards.append(e_key)
            shard_offsets.append(start)
            shard_counts.append(end - start)
            shard_sha256s.append(hashes[e_key])
        if prior_bytes is not None:
            hashes[SLAB_PRIOR] = hashlib.sha256(prior_bytes).hexdigest()

        manifest = {
            "schema": CARTRIDGE_SCHEMA,
            "cartridge_id": name,
            "name": name,
            "version": version,
            "chunk_count": len(chunks),
            "dim": int(vectors.shape[1]),
            "dtype": "float16",
            "embedder": emb_backend.name,
            "block_size": int(block_size),
            "sketch_embedded": include_sketch,
            "bm25_embedded": include_bm25,
            "encrypted": bool(encrypt),
            "multi_shard": True,
            "chunk_shards": chunk_shards,
            "embedding_shards": embedding_shards,
            "sketch_shards": sketch_shards,
            "shard_offsets": shard_offsets,
            "shard_counts": shard_counts,
            "hashes": hashes,
            "shard_sha256s": shard_sha256s,
        }

    out = Path(output_path)
    _write_cartridge_slab(
        out,
        manifest=manifest,
        extra_slabs=extra_slabs,
        prior_bytes=prior_bytes,
        encrypt=encrypt,
        passphrase=passphrase,
        engine=pool_eng,
    )
    return out


def pack_directory(
    input_dir: str | Path,
    output_path: str | Path,
    *,
    name: str | None = None,
    version: str = "1.0",
    embedder: Embedder | str = "auto",
    prior_path: str | Path | None = None,
    encrypt: bool = False,
    passphrase: str | None = None,
    license_key: str | None = None,
    chunk_chars: int = 2000,
    overlap_chars: int = 150,
) -> Path:
    """Normalize a local docs directory and pack it into a .bgtv cartridge."""
    chunks = load_directory(input_dir, source=name, version=version, chunk_chars=chunk_chars, overlap_chars=overlap_chars)
    return pack_chunks(
        chunks,
        output_path,
        name=name or Path(input_dir).name,
        version=version,
        embedder=embedder,
        prior_path=prior_path,
        encrypt=encrypt,
        passphrase=passphrase,
        license_key=license_key,
    )


def pack_records(
    records: Sequence[Mapping[str, Any]],
    output_path: str | Path,
    *,
    name: str = "custom",
    version: str = "1.0",
    embedder: Embedder | str = "auto",
    prior_path: str | Path | None = None,
    encrypt: bool = False,
    passphrase: str | None = None,
    license_key: str | None = None,
) -> Path:
    """Normalize structured JSON records and pack them into a .bgtv cartridge."""
    chunks = normalize_records(records)
    return pack_chunks(
        chunks,
        output_path,
        name=name,
        version=version,
        embedder=embedder,
        prior_path=prior_path,
        encrypt=encrypt,
        passphrase=passphrase,
        license_key=license_key,
    )


class BrainCartridge:
    """Open, verify, and query a .bgtv hybrid RAG cartridge."""

    def __init__(
        self,
        *,
        path: Path,
        manifest: dict[str, Any],
        chunks: list[dict[str, Any]],
        dense_index: ai.BaguetEmbeddingIndex,
        dense_indexes: list[tuple[int, ai.BaguetEmbeddingIndex]] | None = None,
        bm25_index: BM25Index,
        verified_official: bool,
        attestation: dict[str, Any] | None,
        has_prior: bool = False,
        engine: core.BaguetEngine | None = None,
    ) -> None:
        self.path = path
        self.manifest = manifest
        self.chunks = chunks
        self.dense_index = dense_index
        self.dense_indexes = dense_indexes if dense_indexes is not None else [(0, dense_index)]
        self.bm25_index = bm25_index
        self.verified_official = verified_official
        self.attestation = attestation
        self.has_prior = has_prior
        self._engine = engine or core.BaguetEngine()

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        passphrase: str | None = None,
        verify_official: bool = False,
        license_key: str | None = None,
        keyring: Mapping[str, bytes] | None = None,
    ) -> "BrainCartridge":
        p = Path(path)
        if p.is_symlink() or not p.is_file():
            raise CartridgeSecurityError("Cartridge path must be a regular non-symlink file.")

        eng = _make_engine(license_key=license_key, passphrase=passphrase)
        try:
            pool = core.BaguetVirtualSlabPool(engine=eng)
            pool.load_from_disk(str(p), lazy_mmap=True)
        except Exception as exc:
            raise CartridgeFormatError(f"Unable to open .bgtv container: {_sanitize_error(exc)}") from exc

        if not pool.has_file(SLAB_MANIFEST):
            raise CartridgeFormatError(f"Missing required cartridge entry: {SLAB_MANIFEST}")

        manifest_bytes = pool.get_file(SLAB_MANIFEST)
        if len(manifest_bytes) > 1024 * 1024:
            raise CartridgeSecurityError("Cartridge manifest exceeds maximum allowed size.")
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        if manifest.get("schema") != CARTRIDGE_SCHEMA:
            raise CartridgeFormatError("Unsupported cartridge schema.")

        hashes = manifest.get("hashes") or {}
        is_multi_shard = bool(manifest.get("multi_shard", False))
        to_verify: list[tuple[str, bytes]] = []
        bm25_pkt = pool.get_file(SLAB_BM25) if pool.has_file(SLAB_BM25) else None
        if bm25_pkt is not None or SLAB_BM25 in hashes:
            if bm25_pkt is None:
                raise CartridgeSecurityError(f"Missing integrity-bound entry: {SLAB_BM25}")
            to_verify.append((SLAB_BM25, bm25_pkt))

        if not is_multi_shard:
            for req_key in (SLAB_EMBEDDINGS, SLAB_CHUNKS):
                if not pool.has_file(req_key):
                    raise CartridgeFormatError(f"Missing required cartridge entry: {req_key}")
            emb_pkt = pool.get_file(SLAB_EMBEDDINGS)
            chunks_pkt = pool.get_file(SLAB_CHUNKS)
            sketch_bytes = pool.get_file(SLAB_SKETCH) if pool.has_file(SLAB_SKETCH) else None
            to_verify.extend([(SLAB_EMBEDDINGS, emb_pkt), (SLAB_CHUNKS, chunks_pkt)])
            if sketch_bytes is not None or SLAB_SKETCH in hashes:
                if sketch_bytes is None:
                    raise CartridgeSecurityError(f"Missing integrity-bound entry: {SLAB_SKETCH}")
                to_verify.append((SLAB_SKETCH, sketch_bytes))
            shard_specs: list[tuple[int, bytes, bytes, bytes | None]] = [(0, emb_pkt, chunks_pkt, sketch_bytes)]
        else:
            chunk_shards = list(manifest.get("chunk_shards") or [])
            embedding_shards = list(manifest.get("embedding_shards") or [])
            sketch_shards = list(manifest.get("sketch_shards") or [None] * len(chunk_shards))
            shard_offsets = [int(x) for x in (manifest.get("shard_offsets") or [])]
            if not chunk_shards or len(chunk_shards) != len(embedding_shards) or len(chunk_shards) != len(shard_offsets):
                raise CartridgeFormatError("Invalid multi-shard cartridge metadata.")
            shard_specs = []
            for c_key, e_key, s_key, offset in zip(chunk_shards, embedding_shards, sketch_shards, shard_offsets):
                if not pool.has_file(c_key):
                    raise CartridgeFormatError(f"Missing required cartridge entry: {c_key}")
                if not pool.has_file(e_key):
                    raise CartridgeFormatError(f"Missing required cartridge entry: {e_key}")
                c_pkt = pool.get_file(c_key)
                e_pkt = pool.get_file(e_key)
                s_bytes = pool.get_file(s_key) if (s_key and pool.has_file(s_key)) else None
                if s_key and s_bytes is None:
                    raise CartridgeSecurityError(f"Missing integrity-bound entry: {s_key}")
                to_verify.extend([(c_key, c_pkt), (e_key, e_pkt)])
                if s_key and s_bytes is not None:
                    to_verify.append((s_key, s_bytes))
                shard_specs.append((offset, e_pkt, c_pkt, s_bytes))

        for key, blob in to_verify:
            expected = hashes.get(key)
            if not expected or hashlib.sha256(blob).hexdigest() != expected:
                raise CartridgeSecurityError(f"Integrity hash mismatch for {key}.")

        verified_official = False
        att_obj: dict[str, Any] | None = None
        if pool.has_file(SLAB_ATTESTATION):
            att_raw = pool.get_file(SLAB_ATTESTATION)
            att_obj = json.loads(att_raw.decode("utf-8"))
            sig = str(att_obj.get("signature") or "")
            kid = str(att_obj.get("kid") or "bgt-cartridge-2026-01")
            try:
                baguet_license.verify_official_cartridge_attestation(
                    _canonical_json_bytes(manifest),
                    sig,
                    kid=kid,
                    keyring=keyring,
                )
                verified_official = True
            except Exception as exc:
                raise CartridgeSecurityError(f"Official Ed25519 attestation failed: {_sanitize_error(exc)}") from exc
        elif verify_official:
            raise CartridgeSecurityError("Cartridge does not contain an official Ed25519 attestation.")

        att_arg = (
            {
                "manifest_bytes": _canonical_json_bytes(manifest),
                "signature": str(att_obj["signature"]),
                "kid": str(att_obj.get("kid") or "bgt-cartridge-2026-01"),
                **({"keyring": keyring} if keyring is not None else {}),
            }
            if verified_official and att_obj is not None and keyring is None
            else None
        )

        has_prior = False
        payload_eng = eng
        if pool.has_file(SLAB_PRIOR):
            prior_bytes = pool.get_file(SLAB_PRIOR)
            expected_prior = hashes.get(SLAB_PRIOR)
            if expected_prior and hashlib.sha256(prior_bytes).hexdigest() != expected_prior:
                raise CartridgeSecurityError(f"Integrity hash mismatch for {SLAB_PRIOR}.")
            secret_candidates: list[bytes | None] = []
            if passphrase:
                secret_candidates.append(passphrase.encode("utf-8"))
            if license_key and license_key != passphrase:
                secret_candidates.append(license_key.encode("utf-8"))
            secret_candidates.append(None)
            prior_obj = None
            last_prior_exc: Exception | None = None
            for cand in secret_candidates:
                try:
                    prior_obj = core.BaguetPriorDictionary.import_bpd_bytes(prior_bytes, secret_key=cand)
                    break
                except Exception as exc:
                    last_prior_exc = exc
            if prior_obj is None:
                raise CartridgeSecurityError(
                    f"Failed to load embedded prior dictionary: {_sanitize_error(last_prior_exc or ValueError('invalid prior'))}"
                )
            payload_eng = _make_engine(prior=prior_obj, license_key=license_key, passphrase=passphrase)
            has_prior = True

        encrypted = bool(manifest.get("encrypted", False))
        chunks: list[dict[str, Any]] = []
        dense_indexes: list[tuple[int, ai.BaguetEmbeddingIndex]] = []
        try:
            for offset, s_emb_pkt, s_chunks_pkt, s_sketch in shard_specs:
                active_sketch = s_sketch
                if active_sketch is None:
                    active_sketch = ai.build_embedding_sketch_index(
                        s_emb_pkt,
                        block_size=int(manifest.get("block_size", 64)),
                        engine=eng,
                        require_bgt_ae=bool(encrypted),
                    )
                s_dense_index = ai.BaguetEmbeddingIndex(
                    s_emb_pkt,
                    active_sketch,
                    engine=eng,
                    require_bgt_ae=bool(encrypted),
                    cartridge_attestation=att_arg,
                )
                dense_indexes.append((offset, s_dense_index))
                chunks_raw = payload_eng.decompress_bytes(s_chunks_pkt, require_bgt_ae=bool(encrypted))
                if len(chunks_raw) > MAX_CARTRIDGE_JSON_BYTES:
                    raise CartridgeSecurityError("Cartridge payload exceeds safe decompression bound.")
                chunks.extend(_decode_chunks_payload(json.loads(chunks_raw.decode("utf-8"))))
            bm25_raw = (
                payload_eng.decompress_bytes(bm25_pkt, require_bgt_ae=bool(encrypted))
                if bm25_pkt is not None
                else None
            )
        except Exception as exc:
            raise CartridgeSecurityError(f"Failed to authenticate cartridge payloads: {_sanitize_error(exc)}") from exc

        if bm25_raw is not None and len(bm25_raw) > MAX_CARTRIDGE_JSON_BYTES:
            raise CartridgeSecurityError("Cartridge payload exceeds safe decompression bound.")

        bm25_index = (
            BM25Index.from_bytes(bm25_raw)
            if bm25_raw is not None
            else BM25Index.build([str(c.get("text") or "") for c in chunks])
        )
        return cls(
            path=p,
            manifest=manifest,
            chunks=chunks,
            dense_index=dense_indexes[0][1],
            dense_indexes=dense_indexes,
            bm25_index=bm25_index,
            verified_official=verified_official,
            attestation=att_obj,
            has_prior=has_prior,
            engine=eng,
        )

    def info(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "size_bytes": self.path.stat().st_size,
            "schema": self.manifest.get("schema"),
            "name": self.manifest.get("name"),
            "version": self.manifest.get("version"),
            "chunk_count": self.manifest.get("chunk_count"),
            "dim": self.manifest.get("dim"),
            "embedder": self.manifest.get("embedder"),
            "encrypted": bool(self.manifest.get("encrypted", False)),
            "verified_official": self.verified_official,
            "has_prior": self.has_prior,
        }

    def query(
        self,
        text: str,
        *,
        k: int = 5,
        mode: str = "hybrid",
        where: Mapping[str, Any] | None = None,
        embedder: Embedder | str | None = None,
    ) -> list[SearchResult]:
        if k <= 0:
            return []
        norm_mode = str(mode or "hybrid").lower()
        if norm_mode not in {"hybrid", "dense", "bm25"}:
            raise ValueError("mode must be one of: hybrid, dense, bm25")

        allowed_ids: set[int] | None = None
        if where:
            allowed_ids = {idx for idx, ch in enumerate(self.chunks) if _matches_where(ch, where)}
            if not allowed_ids:
                return []

        fetch_k = min(len(self.chunks), max(k * 4, k + 16))
        dense_hits: list[tuple[int, float]] = []
        bm25_hits: list[tuple[int, float]] = []

        if norm_mode in {"hybrid", "dense"}:
            if not self.verified_official:
                total_emb_bytes = (
                    int(self.manifest.get("chunk_count") or len(self.chunks))
                    * int(self.manifest.get("dim") or 384)
                    * 2
                )
                self._engine._check_tier_allowance(
                    0x0002,
                    "RAG Top-K",
                    "Pro",
                    total_emb_bytes,
                    allow_sandbox=True,
                )
            if embedder is None:
                spec = "hash" if str(self.manifest.get("embedder", "")).startswith("hash-") else str(self.manifest.get("embedder") or "auto")
                emb_backend = resolve_embedder(spec, dim=int(self.manifest.get("dim") or 384))
            elif isinstance(embedder, str):
                emb_backend = resolve_embedder(embedder, dim=int(self.manifest.get("dim") or 384))
            else:
                emb_backend = embedder
            q_vec = emb_backend.encode([text], is_query=True)[0]
            for offset, d_idx in self.dense_indexes:
                ids, scores = d_idx.query(q_vec, k=fetch_k, metric="dot")
                for idx_val, score_val in zip(ids.tolist(), scores.tolist()):
                    if idx_val < 0:
                        continue
                    global_idx = offset + int(idx_val)
                    if allowed_ids is not None and global_idx not in allowed_ids:
                        continue
                    dense_hits.append((global_idx, float(score_val)))
            dense_hits.sort(key=lambda item: item[1], reverse=True)
            dense_hits = dense_hits[:fetch_k]

        if norm_mode in {"hybrid", "bm25"}:
            bm25_hits = self.bm25_index.search(text, k=fetch_k, allowed_ids=allowed_ids)

        if norm_mode == "dense":
            final_pairs = dense_hits[:k]
        elif norm_mode == "bm25":
            final_pairs = bm25_hits[:k]
        else:
            final_pairs = reciprocal_rank_fusion(dense_hits, bm25_hits, k=k)

        results: list[SearchResult] = []
        for idx_val, score_val in final_pairs:
            ch = self.chunks[idx_val]
            results.append(
                SearchResult(
                    doc_id=str(ch.get("doc_id") or idx_val),
                    score=float(score_val),
                    text=str(ch.get("text") or ""),
                    title=str(ch.get("title") or ""),
                    source=str(ch.get("source") or ""),
                    section=str(ch.get("section") or ""),
                    version=str(ch.get("version") or ""),
                    url=str(ch.get("url") or ""),
                    lang=str(ch.get("lang") or "en"),
                    metadata=ch.get("metadata") if isinstance(ch.get("metadata"), dict) else None,
                )
            )
        return results
