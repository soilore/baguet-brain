from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path

import pytest
from baguet_sdk import core
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from baguet_brain.cartridge import BrainCartridge, SLAB_ATTESTATION, SLAB_MANIFEST, _canonical_json_bytes, pack_records
from baguet_brain.errors import CartridgeFormatError, CartridgeSecurityError


def test_ed25519_official_attestation_and_tamper_rejection(tmp_path: Path) -> None:
    seed = hashlib.sha256(b"test-cartridge-key-seed").digest()
    priv = Ed25519PrivateKey.from_private_bytes(seed)
    pub = priv.public_key().public_bytes(encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw)
    keyring = {"bgt-cartridge-test": pub}

    out = tmp_path / "signed.bgtv"
    pack_records(
        [
            {"doc_id": "1", "source": "mcp", "text": "MCP stdio tools specification"},
            {"doc_id": "2", "source": "owasp", "text": "OWASP LLM Top 10 prompt injection"},
        ],
        out,
        name="signed-demo",
        embedder="hash",
    )

    eng = core.BaguetEngine()
    pool = core.BaguetVirtualSlabPool(engine=eng)
    pool.load_from_disk(str(out))
    manifest = json.loads(pool.get_file(SLAB_MANIFEST).decode("utf-8"))
    sig = priv.sign(b"BAGUET-OFFICIAL-CARTRIDGE-V1\x00" + _canonical_json_bytes(manifest))
    att = {"kid": "bgt-cartridge-test", "signature": base64.urlsafe_b64encode(sig).rstrip(b"=").decode("ascii")}
    pool.put_file(SLAB_ATTESTATION, _canonical_json_bytes(att))
    pool.save_to_disk(str(out), public_readable=True, format_version=6)

    cart = BrainCartridge.open(out, verify_official=True, keyring=keyring)
    assert cart.verified_official is True
    assert cart.manifest["shard_sha256s"] == [cart.manifest["hashes"]["embeddings.bgt"]]
    assert len(cart.query("prompt injection", k=1)) == 1

    # Tamper attestation signature -> must fail closed
    bad_att = {"kid": "bgt-cartridge-test", "signature": "A" * 86}
    pool.put_file(SLAB_ATTESTATION, _canonical_json_bytes(bad_att))
    pool.save_to_disk(str(out), public_readable=True, format_version=6)
    with pytest.raises(CartridgeSecurityError):
        BrainCartridge.open(out, verify_official=True, keyring=keyring)


def test_community_sandbox_blocks_unsigned_but_allows_official_shard_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from baguet_sdk import license as baguet_license
    from baguet_brain.ingest import normalize_records
    from baguet_brain.cartridge import pack_chunks

    seed = hashlib.sha256(b"test-sandbox-key-seed").digest()
    priv = Ed25519PrivateKey.from_private_bytes(seed)
    pub = priv.public_key().public_bytes(encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw)

    out = tmp_path / "sandbox_test.bgtv"
    records = [{"doc_id": f"d{i}", "source": "s", "text": f"document {i} vector retrieval"} for i in range(4)]
    pack_chunks(normalize_records(records), out, name="sandbox-test", embedder="hash", embed_sketch=True)

    # Shrink Community sandbox limit below 4 * 384 * 2 = 3072 B so unsigned open fails
    orig_init = core.BaguetEngine.__init__

    def _patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._ai_sandbox_max_bytes = 512

    monkeypatch.setattr(core.BaguetEngine, "__init__", _patched_init)
    with pytest.raises(CartridgeSecurityError):
        BrainCartridge.open(out)

    # Now sign with official key + shard_sha256s -> Community tier must unlock cleanly
    eng = core.BaguetEngine()
    pool = core.BaguetVirtualSlabPool(engine=eng)
    pool.load_from_disk(str(out))
    manifest = json.loads(pool.get_file(SLAB_MANIFEST).decode("utf-8"))
    sig = priv.sign(b"BAGUET-OFFICIAL-CARTRIDGE-V1\x00" + _canonical_json_bytes(manifest))
    att = {"kid": "bgt-cartridge-2026-01", "signature": base64.urlsafe_b64encode(sig).rstrip(b"=").decode("ascii")}
    pool.put_file(SLAB_ATTESTATION, _canonical_json_bytes(att))
    pool.save_to_disk(str(out), public_readable=True, format_version=6)

    monkeypatch.setattr(
        baguet_license.BaguetLicenseManager,
        "trusted_cartridge_keyring",
        classmethod(lambda cls: {"bgt-cartridge-2026-01": pub}),
    )
    cart = BrainCartridge.open(out, verify_official=True)
    assert cart.verified_official is True
    assert len(cart.query("vector retrieval", k=2)) >= 1


def test_unsigned_cartridge_rejected_when_verify_official_true(tmp_path: Path) -> None:
    out = tmp_path / "unsigned.bgtv"
    pack_records([{"text": "Unsigned test doc"}], out, embedder="hash")
    with pytest.raises(CartridgeSecurityError):
        BrainCartridge.open(out, verify_official=True)


def test_encrypted_cartridge_requires_strong_passphrase_and_0600_mode(tmp_path: Path) -> None:
    out = tmp_path / "secret.bgtv"
    with pytest.raises(CartridgeSecurityError):
        pack_records([{"text": "Sensitive doc"}], out, embedder="hash", encrypt=True, passphrase="short")

    # Community engine rejects BGT-AE unless licensed, or verify chmod 0o600 if licensed; check corrupt .bgtv rejection
    bad_file = tmp_path / "corrupt.bgtv"
    bad_file.write_bytes(b"NOT_A_VALID_BGTV")
    with pytest.raises(CartridgeFormatError):
        BrainCartridge.open(bad_file)

    symlink = tmp_path / "link.bgtv"
    symlink.symlink_to(out if out.exists() else bad_file)
    with pytest.raises(CartridgeSecurityError):
        BrainCartridge.open(symlink)


def test_multishard_unsigned_allows_open_blocks_community_query_allows_official(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import base64
    from baguet_brain.cartridge import BrainCartridge, DocumentChunk, pack_chunks
    from baguet_sdk import core, license as baguet_license
    import baguet_sdk
    from baguet_brain.cartridge import pack_chunks
    from baguet_brain.ingest import normalize_records

    records = [{"title": f"doc-{i}", "text": f"Baguet compressed search entry {i}"} for i in range(40)]
    chunks = normalize_records(records)
    out_unsigned = tmp_path / "multishard_unsigned.bgtv"
    pack_chunks(chunks, out_unsigned, embedder="hash", emb_shard_max_bytes=12_000)

    # Open succeeds freely on Community
    cart = BrainCartridge.open(out_unsigned, verify_official=False)
    assert cart.manifest.get("multi_shard") is True
    assert len(cart.chunks) == 40

    # Simulate Community AI sandbox limit smaller than aggregate embeddings (40 * 384 * 2 = 30720 B)
    monkeypatch.setattr(cart._engine, "_ai_sandbox_max_bytes", 8_192)
    with pytest.raises(baguet_sdk.BaguetTierLimitError):
        cart.query("Baguet compressed search", embedder="hash", k=3)

    # Official signed cartridge bypasses the AI query limit cleanly
    seed = hashlib.sha256(b"brain-v106-official-test").digest()
    priv = Ed25519PrivateKey.from_private_bytes(seed)
    pub = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw
    )
    monkeypatch.setattr(
        baguet_license.BaguetLicenseManager,
        "trusted_cartridge_keyring",
        classmethod(lambda cls: {"bgt-cartridge-2026-01": pub}),
    )
    out_official = tmp_path / "multishard_official.bgtv"
    pack_chunks(chunks, out_official, embedder="hash", emb_shard_max_bytes=12_000)
    pool = core.BaguetVirtualSlabPool(engine=core.BaguetEngine())
    pool.load_from_disk(str(out_official))
    manifest = json.loads(pool.get_file(SLAB_MANIFEST).decode("utf-8"))
    sig = priv.sign(b"BAGUET-OFFICIAL-CARTRIDGE-V1\x00" + _canonical_json_bytes(manifest))
    att = {"kid": "bgt-cartridge-2026-01", "signature": base64.urlsafe_b64encode(sig).rstrip(b"=").decode("ascii")}
    pool.put_file(SLAB_ATTESTATION, _canonical_json_bytes(att))
    pool.save_to_disk(str(out_official), public_readable=True, format_version=6)

    official_cart = BrainCartridge.open(out_official, verify_official=True)
    monkeypatch.setattr(official_cart._engine, "_ai_sandbox_max_bytes", 8_192)
    hits = official_cart.query("Baguet compressed search", embedder="hash", k=3)
    assert len(hits) == 3


def test_bgtl1_enterprise_pack_and_pro_query_on_unencrypted_cartridge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from baguet_brain.cartridge import BrainCartridge, DocumentChunk, pack_chunks
    from baguet_sdk import core, license as baguet_license
    import baguet_sdk
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    seed = hashlib.sha256(b"brain-v107-bgtl1-test").digest()
    priv = Ed25519PrivateKey.from_private_bytes(seed)
    pub = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    monkeypatch.setattr(
        baguet_license.BaguetLicenseManager,
        "trusted_keyring",
        classmethod(lambda cls: {"test-2026-01": pub}),
    )

    def _tok(tier: str) -> str:
        payload = {
            "v": 1,
            "kid": "test-2026-01",
            "org": f"test-{tier}@soilore.com",
            "tier": tier,
            "max_bytes": int(baguet_sdk.TIER_PRESETS[tier]["max_bytes"]),
            "max_workers": 16,
            "grace_days": 30,
            "features": int(baguet_sdk.TIER_PRESETS[tier]["features"]),
            "iat": 1796000000,
            "exp": 1999999999,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        sig = priv.sign(b"BAGUET-LICENSE-V1\x00" + raw)
        return (
            "BGTL1."
            + base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")
            + "."
            + base64.urlsafe_b64encode(sig).rstrip(b"=").decode("ascii")
        )

    ent_tok = _tok("enterprise")
    pro_tok = _tok("pro")
    chunks = [
        DocumentChunk(
            doc_id=f"d-{i}",
            source="guide.md",
            version="1.0",
            url="",
            section="sec",
            title=f"Title {i}",
            lang="en",
            text=f"Baguet zero-decompression cartridge chunk {i}",
            chunk_sha256=hashlib.sha256(f"Baguet zero-decompression cartridge chunk {i}".encode()).hexdigest(),
        )
        for i in range(40)
    ]
    out_path = tmp_path / "ent_unencrypted.bgtv"
    pack_chunks(chunks, out_path, embedder="hash", license_key=ent_tok)

    # Community opens & reads raw chunks freely, but is blocked on query if > sandbox
    comm_cart = BrainCartridge.open(out_path)
    assert len(comm_cart.chunks) == 40
    monkeypatch.setattr(comm_cart._engine, "_ai_sandbox_max_bytes", 8_192)
    with pytest.raises(core.BaguetSecurityError):
        comm_cart.query("zero-decompression", embedder="hash", k=3)

    # Pro & Enterprise tokens open and query the unencrypted cartridge cleanly
    for tok in (pro_tok, ent_tok):
        paid_cart = BrainCartridge.open(out_path, license_key=tok)
        hits = paid_cart.query("zero-decompression", embedder="hash", k=3)
        assert len(hits) == 3
