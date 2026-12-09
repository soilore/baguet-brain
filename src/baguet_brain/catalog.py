"""Official Soilore knowledge pack catalog and pull helper."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from .cartridge import BrainCartridge
from .errors import CartridgeSecurityError

DEFAULT_HF_REPO = "soilore/baguet-brain-cartridges"


@dataclass(frozen=True)
class CartridgeSpec:
    name: str
    description: str
    cadence: str
    filename: str
    remote_path: str = ""
    hf_repo: str = DEFAULT_HF_REPO
    sha256: str = ""

    @property
    def download_url(self) -> str:
        path = self.remote_path or self.filename
        return f"https://huggingface.co/datasets/{self.hf_repo}/resolve/main/{path}"


OFFICIAL_CATALOG: Mapping[str, CartridgeSpec] = {
    "ai-agents-stack": CartridgeSpec(
        name="ai-agents-stack",
        description="MCP specification, LangGraph, PydanticAI, LlamaIndex, Anthropic/OpenAI SDKs, and Transformers/SafeTensors.",
        cadence="weekly",
        filename="ai-agents-stack.bgtv",
        remote_path="dev/ai-agents-stack.bgtv",
        sha256="ce3c38cc63590664e825ce99412b59f6d9b6f22a603fd5950d7d8c5e2445b429",
    ),
    "fullstack-core": CartridgeSpec(
        name="fullstack-core",
        description="React, Next.js, TypeScript, FastAPI, Pydantic v2, PostgreSQL, and Vite documentation.",
        cadence="biweekly",
        filename="fullstack-core.bgtv",
        remote_path="dev/fullstack-core.bgtv",
        sha256="3c33b1959e2037f5bbb6b72074f9cda654f2dc30f8e4557327fb8294630cf4f7",
    ),
    "cloud-devops": CartridgeSpec(
        name="cloud-devops",
        description="Kubernetes, Docker, OpenTofu/Terraform, GitHub Actions, Cloudflare Workers, and OpenTelemetry.",
        cadence="biweekly",
        filename="cloud-devops.bgtv",
        remote_path="cloud/cloud-devops.bgtv",
        sha256="d5c6f268a1ff1a72240c9505419feda7342a5d2c1b48444f6fddfb0111b62495",
    ),
    "secops-cve-owasp": CartridgeSpec(
        name="secops-cve-owasp",
        description="OWASP Top 10 (Web + LLM/Agentic), CWE Top 25, and critical NVD CVEs for offline security audits.",
        cadence="weekly",
        filename="secops-cve-owasp.bgtv",
        remote_path="secops/secops-cve-owasp.bgtv",
        sha256="f888cfdb68b2d744d7e9397aefafcfa58632a90163dabed197044f1ab9eda29e",
    ),
    "arxiv-ai-core": CartridgeSpec(
        name="arxiv-ai-core",
        description="Canonical LLM systems, FlashAttention, KV-Cache, quantization, RAG, and agentic systems papers.",
        cadence="monthly",
        filename="arxiv-ai-core.bgtv",
        remote_path="science/arxiv-ai-core.bgtv",
        sha256="5460ca3cf2da5ab089f8a0fe4266e299ddd2aabaae9510cfe96c124fdc12cf09",
    ),
}


def default_cartridge_dir() -> Path:
    env_dir = os.environ.get("BAGUET_BRAIN_HOME", "").strip()
    base = Path(env_dir).expanduser() if env_dir else (Path.home() / ".baguet-brain" / "cartridges")
    base.mkdir(parents=True, exist_ok=True)
    return base


def pull_cartridge(
    name: str,
    *,
    dest_dir: str | Path | None = None,
    url_override: str | None = None,
    expected_sha256: str | None = None,
    require_official_signature: bool = True,
) -> Path:
    """Download, verify SHA-256 + attestation, and atomically install a knowledge pack."""
    spec = OFFICIAL_CATALOG.get(name)
    if spec is None and not url_override:
        raise CartridgeSecurityError(f"Unknown official cartridge: {name}")
    url = url_override or spec.download_url  # type: ignore[union-attr]
    if not url.startswith("https://"):
        raise CartridgeSecurityError("Cartridge downloads require HTTPS.")

    target_dir = Path(dest_dir).resolve() if dest_dir else default_cartridge_dir().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    filename = spec.filename if spec else f"{name}.bgtv"
    dest_path = target_dir / filename
    tmp_path = target_dir / f".{filename}.tmp"

    req = urllib.request.Request(url, headers={"User-Agent": "baguet-brain/1.0.7"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()

    want_sha = expected_sha256 or (spec.sha256 if spec else "")
    if want_sha:
        actual_sha = hashlib.sha256(data).hexdigest()
        if actual_sha.lower() != want_sha.lower():
            raise CartridgeSecurityError("Downloaded cartridge SHA-256 mismatch.")

    tmp_path.write_bytes(data)
    try:
        opened = BrainCartridge.open(tmp_path, verify_official=require_official_signature)
        if require_official_signature and not opened.verified_official:
            raise CartridgeSecurityError("Cartridge failed official Ed25519 attestation.")
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    os.replace(tmp_path, dest_path)
    return dest_path
