"""The registry of profile pipelines sharing the reference core."""

from __future__ import annotations

import pytest

from lacuna.reference.pipelines import (
    PROFILING_PIPELINES,
    get_pipeline,
    is_profiling,
    is_profiling_class,
)


def test_ntp_is_registered():
    pipeline = get_pipeline("ntp")
    assert pipeline.method == "ntp"
    assert pipeline.display_name == "Neurotransmitter profiling"
    assert pipeline.endpoint_combine == "product"


def test_unknown_pipeline_lists_the_known_ones():
    with pytest.raises(KeyError, match="ntp"):
        get_pipeline("nope")


def test_every_pipeline_has_a_unique_method_entity():
    methods = [p.method for p in PROFILING_PIPELINES.values()]
    assert len(methods) == len(set(methods))


def test_registry_is_keyed_by_method():
    for key, pipeline in PROFILING_PIPELINES.items():
        assert key == pipeline.method


def test_is_profiling_recognises_registered_methods():
    assert is_profiling("ntp")
    assert not is_profiling("fd")
    assert not is_profiling("snm")


def test_a_pipeline_carries_its_cli_vocabulary():
    """Error hints must name the command a user actually types."""
    ntp = get_pipeline("ntp")
    assert ntp.dir_flag == "--ntatlas-dir"
    assert ntp.fetch_command == "lacuna fetch ntatlas"
    assert ntp.prepare_command == "lacuna prepare ntp"


def test_every_pipeline_defines_its_vocabulary():
    for pipeline in PROFILING_PIPELINES.values():
        assert pipeline.dir_flag.startswith("--")
        assert pipeline.fetch_command.startswith("lacuna fetch ")
        assert pipeline.prepare_command.startswith("lacuna prepare ")


def test_is_profiling_class_recognises_registered_analysis_classes():
    assert is_profiling_class("Profiling")
    assert is_profiling_class("Transcriptome")
    assert not is_profiling_class("FocalDamage")
    assert not is_profiling_class("NotARealAnalysisClass")
