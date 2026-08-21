"""The registry of fingerprint pipelines sharing the reference core."""

from __future__ import annotations

import pytest

from lacuna.reference.pipelines import (
    FINGERPRINT_PIPELINES,
    get_pipeline,
    is_fingerprint,
    is_fingerprint_class,
)


def test_ntf_is_registered():
    pipeline = get_pipeline("ntf")
    assert pipeline.method == "ntf"
    assert pipeline.display_name == "Neurotransmitter fingerprinting"
    assert pipeline.endpoint_combine == "product"


def test_unknown_pipeline_lists_the_known_ones():
    with pytest.raises(KeyError, match="ntf"):
        get_pipeline("nope")


def test_every_pipeline_has_a_unique_method_entity():
    methods = [p.method for p in FINGERPRINT_PIPELINES.values()]
    assert len(methods) == len(set(methods))


def test_registry_is_keyed_by_method():
    for key, pipeline in FINGERPRINT_PIPELINES.items():
        assert key == pipeline.method


def test_is_fingerprint_recognises_registered_methods():
    assert is_fingerprint("ntf")
    assert not is_fingerprint("fd")
    assert not is_fingerprint("snm")


def test_a_pipeline_carries_its_cli_vocabulary():
    """Error hints must name the command a user actually types."""
    ntf = get_pipeline("ntf")
    assert ntf.dir_flag == "--ntatlas-dir"
    assert ntf.fetch_command == "lacuna fetch ntatlas"
    assert ntf.prepare_command == "lacuna prepare ntf"


def test_every_pipeline_defines_its_vocabulary():
    for pipeline in FINGERPRINT_PIPELINES.values():
        assert pipeline.dir_flag.startswith("--")
        assert pipeline.fetch_command.startswith("lacuna fetch ")
        assert pipeline.prepare_command.startswith("lacuna prepare ")


def test_is_fingerprint_class_recognises_registered_analysis_classes():
    assert is_fingerprint_class("Fingerprint")
    assert is_fingerprint_class("Transcriptome")
    assert not is_fingerprint_class("FocalDamage")
    assert not is_fingerprint_class("NotARealAnalysisClass")
