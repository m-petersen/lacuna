"""Errors for the reference-set subpackage."""

from __future__ import annotations


class ReferenceSetError(Exception):
    """Raised for user-facing reference-set errors (ingestion, products, scoring)."""
