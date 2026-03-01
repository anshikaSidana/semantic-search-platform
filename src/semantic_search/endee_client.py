from __future__ import annotations

"""Backward-compatible alias for legacy Endee manager imports."""

from .backends.endee import EndeeSearchBackend as EndeeIndexManager

__all__ = ["EndeeIndexManager"]
