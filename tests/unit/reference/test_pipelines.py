"""The registry of fingerprint pipelines sharing the reference core."""

from __future__ import annotations

import pytest

from lacuna.reference.pipelines import FINGERPRINT_PIPELINES, get_pipeline, is_fingerprint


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
