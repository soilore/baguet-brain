"""baguet-brain: Single-file offline hybrid RAG knowledge packs powered by Baguet."""

from __future__ import annotations

from .cartridge import BrainCartridge, SearchResult, pack_chunks, pack_directory, pack_records
from .catalog import OFFICIAL_CATALOG, CartridgeSpec, pull_cartridge
from .errors import BaguetBrainError, CartridgeFormatError, CartridgeSecurityError

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "BrainCartridge",
    "SearchResult",
    "CartridgeSpec",
    "OFFICIAL_CATALOG",
    "BaguetBrainError",
    "CartridgeFormatError",
    "CartridgeSecurityError",
    "pack_chunks",
    "pack_directory",
    "pack_records",
    "pull_cartridge",
]
