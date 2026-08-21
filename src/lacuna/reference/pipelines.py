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
    domain : str
        The reference-set ``domain`` this pipeline's CLI targets require
        (recorded in a saved set's ``provenance.json``). The scoring engine
        itself is domain-agnostic; ``run``/``prepare`` refuse a set whose
        recorded domain does not match, so a reference set built for one
        pipeline cannot be silently scored (or extended) by another.
    dir_flag : str
        The CLI flag name for this pipeline's reference-set directory, e.g.
        ``"--ntatlas-dir"``. Error messages that tell a user which flag to
        pass use this word, not a hardcoded one, so the hint matches the
        pipeline that actually raised it.
    fetch_command : str
        The ``lacuna fetch ...`` command that downloads this pipeline's
        bundled reference data, e.g. ``"lacuna fetch ntatlas"``. Named in
        error messages when the reference-set directory is missing.
    prepare_command : str
        The ``lacuna prepare ...`` command that builds this pipeline's
        reference-set directory, e.g. ``"lacuna prepare ntf"``. Named in
        error messages when a lens's product (or its containing directory)
        needs to be (re)built.
    axis_strategy : str
        NAME of the radar-axis ordering/coloring strategy for this
        pipeline's fingerprints, resolved by the viz layer
        (``lacuna.viz.ntatlas.fingerprint_axis_order``). A name rather than
        a callable so this registry never has to import plotting code.
        ``"nt-system"`` groups and colors axes by neurotransmitter system;
        ``"alphabetical"`` sorts by target name with a single color -- the
        right default for a domain (like tf's gene sets) with no such
        grouping.
    map_noun : str
        The noun this pipeline uses for its raw per-target maps in report
        prose, e.g. ``"neurotransmitter maps"`` / ``"gene-set expression
        maps"``. Used to phrase the focal-lens lesion facet caption in the
        pipeline's own vocabulary instead of a hardcoded NT-specific one.
    """

    method: str
    display_name: str
    analysis_class: str
    endpoint_combine: str = "product"
    domain: str = ""
    dir_flag: str = ""
    fetch_command: str = ""
    prepare_command: str = ""
    axis_strategy: str = "alphabetical"
    map_noun: str = ""


FINGERPRINT_PIPELINES: dict[str, FingerprintPipeline] = {
    "ntf": FingerprintPipeline(
        method="ntf",
        display_name="Neurotransmitter fingerprinting",
        analysis_class="Fingerprint",
        domain="neurotransmitter",
        dir_flag="--ntatlas-dir",
        fetch_command="lacuna fetch ntatlas",
        prepare_command="lacuna prepare ntf",
        axis_strategy="nt-system",
        map_noun="neurotransmitter maps",
    ),
    "tf": FingerprintPipeline(
        method="tf",
        display_name="Transcriptomic fingerprinting",
        analysis_class="Transcriptome",
        domain="transcriptomic",
        dir_flag="--mrna-dir",
        fetch_command="lacuna fetch mrna",
        prepare_command="lacuna prepare tf",
        axis_strategy="alphabetical",
        map_noun="gene-set expression maps",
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


def is_fingerprint_class(analysis_class: str) -> bool:
    """True when ``analysis_class`` names a registered fingerprint pipeline's
    analysis class.

    Export naming dispatches on the analysis class that produced a result --
    not on duck-typed metadata -- so a result from an unrelated analysis can
    never be misrouted into the fingerprint naming scheme. This makes that
    dispatch cover every registered pipeline instead of one hardcoded class.
    """
    return any(p.analysis_class == analysis_class for p in FINGERPRINT_PIPELINES.values())
