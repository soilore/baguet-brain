"""Sanitized public exceptions for baguet-brain."""

from __future__ import annotations


class BaguetBrainError(Exception):
    """Base error for baguet-brain operations."""


class CartridgeFormatError(BaguetBrainError):
    """Raised when a .bgtv cartridge has an invalid or unsupported schema."""


class CartridgeSecurityError(BaguetBrainError):
    """Raised on path traversal, symlink escape, or cryptographic verification failure."""
