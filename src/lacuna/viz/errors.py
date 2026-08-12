"""Errors for the visualization subpackage."""

from __future__ import annotations


class VizError(Exception):
    """Raised for user-facing visualization errors."""


class RendererUnavailable(VizError):
    """A renderer's backend is unavailable (missing extra, no GL, no atlas).

    Report building converts this into a degradation note instead of a
    failure.
    """
