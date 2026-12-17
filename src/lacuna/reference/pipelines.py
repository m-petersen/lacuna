"""Registry of profile pipelines built on the shared reference core.

Every pipeline scores a lesion against a reference set through the same
three lenses. What differs is the reference data, the BIDS ``method``
entity its outputs carry, how it is named to users, and how its targets are
grouped for plotting. Those live here so shared code can look them up
instead of testing for one pipeline by name.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProfilingPipeline:
    """One profile pipeline's non-shared parts.

    Attributes
    ----------
    method : str
        BIDS ``method-`` entity for this pipeline's outputs, e.g. ``"ntp"``.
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
        reference-set directory, e.g. ``"lacuna prepare ntp"``. Named in
        error messages when a lens's product (or its containing directory)
        needs to be (re)built.
    axis_strategy : str
        NAME of the radar-axis ordering/coloring strategy for this
        pipeline's profiles, resolved by the viz layer
        (``lacuna.viz.ntatlas.profile_axis_order``). A name rather than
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
    sources : tuple of str
        Alternative map families for the same targets, each a reference set
        in its own subdirectory of the atlas directory (ntp: ``pet`` and
        ``mrna``). Empty for a pipeline whose directory IS one set.
    default_sources : tuple of str
        The sources ``lacuna run`` scores when ``--source`` is not given.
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
    sources: tuple[str, ...] = ()
    default_sources: tuple[str, ...] = ()


PROFILING_PIPELINES: dict[str, ProfilingPipeline] = {
    "ntp": ProfilingPipeline(
        method="ntp",
        display_name="Neurotransmitter profiling",
        analysis_class="Profiling",
        domain="neurotransmitter",
        dir_flag="--ntatlas-dir",
        fetch_command="lacuna fetch ntatlas",
        prepare_command="lacuna prepare ntp",
        axis_strategy="nt-system",
        map_noun="neurotransmitter maps",
        sources=("pet", "mrna"),
        default_sources=("pet",),
    ),
    "tf": ProfilingPipeline(
        method="tf",
        display_name="Transcriptomic profiling",
        analysis_class="Transcriptome",
        domain="transcriptomic",
        dir_flag="--mrna-dir",
        fetch_command="lacuna fetch mrna",
        prepare_command="lacuna prepare tf",
        axis_strategy="alphabetical",
        map_noun="gene-set expression maps",
    ),
}


def get_pipeline(method: str) -> ProfilingPipeline:
    """Look up a pipeline by its ``method`` entity."""
    try:
        return PROFILING_PIPELINES[method]
    except KeyError:
        known = ", ".join(sorted(PROFILING_PIPELINES))
        raise KeyError(f"Unknown profile pipeline {method!r} (known: {known})") from None


def is_profiling(method: str) -> bool:
    """True when ``method`` names a profile pipeline.

    Intended to replace literal ``analysis == "ntp"`` tests in the report
    builder, the statistics CLI and the check command when a second
    pipeline lands.
    """
    return method in PROFILING_PIPELINES


def is_profiling_class(analysis_class: str) -> bool:
    """True when ``analysis_class`` names a registered profile pipeline's
    analysis class.

    Export naming dispatches on the analysis class that produced a result --
    not on duck-typed metadata -- so a result from an unrelated analysis can
    never be misrouted into the profile naming scheme. This makes that
    dispatch cover every registered pipeline instead of one hardcoded class.
    """
    return any(p.analysis_class == analysis_class for p in PROFILING_PIPELINES.values())


#: The ``--source`` value that selects every source a pipeline offers.
ALL_SOURCES = "both"


def expand_source_choice(pipeline: ProfilingPipeline, choice: str | None) -> tuple[str, ...] | None:
    """Turn a ``--source`` value into the sources it selects.

    ``None`` (flag not given) stays ``None`` so the caller can apply its own
    default; ``"both"`` selects every source the pipeline offers.
    """
    if choice is None:
        return None
    if choice == ALL_SOURCES:
        return pipeline.sources
    if choice not in pipeline.sources:
        offered = ", ".join(pipeline.sources) or "none"
        raise ValueError(f"Unknown source {choice!r} for {pipeline.method} (offered: {offered}).")
    return (choice,)


def resolve_set_dirs(
    atlas_dir: str | Path,
    pipeline: ProfilingPipeline,
    sources: Sequence[str] | None,
) -> dict[str | None, Path]:
    """Map each requested source to the reference-set directory holding it.

    Two layouts are accepted. The bundled atlas keeps one set per source in
    a subdirectory (``<atlas>/pet``, ``<atlas>/mrna``); a custom atlas saved
    via the Python API is a single flat set (``provenance.json`` at the
    top), returned as ``{None: atlas_dir}``. ``sources=None`` means every
    source present.
    """
    from lacuna.reference.errors import ReferenceSetError

    atlas_dir = Path(atlas_dir)
    fetch_hint = f"{pipeline.fetch_command} --output-dir {atlas_dir}"
    if (atlas_dir / "provenance.json").exists():
        # A flat set has no sources to choose between. Asking for the
        # pipeline's default is what `run` always does, so allow that.
        if sources is not None and tuple(sources) not in ((), pipeline.default_sources):
            raise ReferenceSetError(
                f"{atlas_dir} holds a single reference set, so --source cannot select "
                f"{', '.join(sources)}. Sources need the bundled atlas layout "
                f"({', '.join(f'{s}/' for s in pipeline.sources)}) from: {fetch_hint}"
            )
        return {None: atlas_dir}

    present = [s for s in pipeline.sources if (atlas_dir / s / "provenance.json").exists()]
    if sources is None:
        if not present:
            raise ReferenceSetError(
                f"{atlas_dir} is not a prepared atlas (no provenance.json, and none of "
                f"the source subdirectories {', '.join(pipeline.sources) or '-'}). "
                f"Fetch it first: {fetch_hint}"
            )
        return {s: atlas_dir / s for s in present}

    missing = [s for s in sources if s not in present]
    if missing:
        raise ReferenceSetError(
            f"No {', '.join(missing)} maps under {atlas_dir} (expected "
            f"{', '.join(str(atlas_dir / s / 'provenance.json') for s in missing)}). "
            f"Fetch the atlas, which includes every source: {fetch_hint}"
        )
    return {s: atlas_dir / s for s in sources}
