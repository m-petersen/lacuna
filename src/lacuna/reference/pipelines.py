"""Registry of fingerprint pipelines built on the shared reference core.

Every pipeline scores a lesion against a reference set through the same
three lenses. What differs is the reference data, the BIDS ``method``
entity its outputs carry, how it is named to users, and how its targets are
grouped for plotting. Those live here so shared code can look them up
instead of testing for one pipeline by name.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FingerprintPipeline:
    """One fingerprint pipeline's non-shared parts.

    Attributes
    ----------
    method : str
        BIDS ``method-`` entity for this pipeline's outputs, e.g. ``"ntf"``.
    display_name : str
        User-facing name in logs and report headings.
    analysis_class : str
        The registered analysis class name that implements it.
    endpoint_combine : {"product", "mean"}
        Structural endpoint combination rule. ``"product"`` multiplies the
        raw values at a streamline's two ends; it is the only rule the
        structural aggregates are defined for.
    """

    method: str
    display_name: str
    analysis_class: str
    endpoint_combine: str = "product"


FINGERPRINT_PIPELINES: dict[str, FingerprintPipeline] = {
    "ntf": FingerprintPipeline(
        method="ntf",
        display_name="Neurotransmitter fingerprinting",
        analysis_class="Fingerprint",
    ),
}


def get_pipeline(method: str) -> FingerprintPipeline:
    """Look up a pipeline by its ``method`` entity."""
    try:
        return FINGERPRINT_PIPELINES[method]
    except KeyError:
        known = ", ".join(sorted(FINGERPRINT_PIPELINES))
        raise KeyError(f"Unknown fingerprint pipeline {method!r} (known: {known})") from None


def is_fingerprint(method: str) -> bool:
    """True when ``method`` names a fingerprint pipeline.

    Intended to replace literal ``analysis == "ntf"`` tests in the report
    builder, the statistics CLI and the check command when a second
    pipeline lands.
    """
    return method in FINGERPRINT_PIPELINES
