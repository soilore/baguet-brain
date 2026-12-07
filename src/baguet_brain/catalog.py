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
    hf_repo: str = DEFAULT_HF_REPO
    sha256: str = ""

    @property
    def download_url(self) -> str:
        return f"https://huggingface.co/datasets/{self.hf_repo}/resolve/main/{self.filename}"


OFFICIAL_CATALOG: Mapping[str, CartridgeSpec] = {
    "ai-agents-stack": CartridgeSpec(
        name="ai-agents-stack",
        description="MCP specification, LangGraph, PydanticAI, LlamaIndex, Anthropic/OpenAI SDKs, and Transformers/SafeTensors.",
        cadence="weekly",
        filename="ai-agents-stack.bgtv",
        sha256="e766f5fb3eb2bb20ae7640feb4f18b7a19e5d35f551aba4089a93298e5547ceb",
    ),
    "fullstack-core": CartridgeSpec(
        name="fullstack-core",
        description="React, Next.js, TypeScript, FastAPI, Pydantic v2, PostgreSQL, and Vite documentation.",
        cadence="biweekly",
        filename="fullstack-core.bgtv",
        sha256="dcd5298820b674ccc4e0d59ae4c1d535e030ebd1045978ccbcf694e0b9d068bb",
    ),
    "cloud-devops": CartridgeSpec(
        name="cloud-devops",
        description="Kubernetes, Docker, OpenTofu/Terraform, GitHub Actions, Cloudflare Workers, and OpenTelemetry.",
        cadence="biweekly",
        filename="cloud-devops.bgtv",
        sha256="f40ffa692d9d1ee20b38b6b6d11b947fd1234430eedca4446df5c51cd5337272",
    ),
    "secops-cve-owasp": CartridgeSpec(
        name="secops-cve-owasp",
        description="OWASP Top 10 (Web + LLM/Agentic), CWE Top 25, and critical NVD CVEs for offline security audits.",
        cadence="weekly",
        filename="secops-cve-owasp.bgtv",
        sha256="744c588473ec62d0096480c36a812f5f4a6027d14967e54f7addca2169784474",
    ),
    "arxiv-ai-core": CartridgeSpec(
        name="arxiv-ai-core",
        description="Canonical LLM systems, FlashAttention, KV-Cache, quantization, RAG, and agentic systems papers.",
        cadence="monthly",
        filename="arxiv-ai-core.bgtv",
        sha256="da97cc54a14c66c8d21918b96f46e8d7f461904b03663ede0187b49c5425f45f",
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

    req = urllib.request.Request(url, headers={"User-Agent": "baguet-brain/1.0.2"})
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
