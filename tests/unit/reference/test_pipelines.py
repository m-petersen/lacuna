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


# ---------------------------------------------------------------------------
# Sources: ntp scores the same targets from PET and from mRNA maps, each a
# reference set in its own subdirectory of the atlas.
# ---------------------------------------------------------------------------


def _fake_set(path):
    path.mkdir(parents=True)
    (path / "provenance.json").write_text("{}")
    return path


def test_ntp_offers_pet_and_mrna_with_pet_as_default():
    pipeline = get_pipeline("ntp")
    assert pipeline.sources == ("pet", "mrna")
    assert pipeline.default_sources == ("pet",)


def test_tf_has_no_sources():
    assert get_pipeline("tf").sources == ()


def test_expand_source_choice():
    from lacuna.reference.pipelines import expand_source_choice

    pipeline = get_pipeline("ntp")
    assert expand_source_choice(pipeline, "pet") == ("pet",)
    assert expand_source_choice(pipeline, "mrna") == ("mrna",)
    assert expand_source_choice(pipeline, "both") == ("pet", "mrna")
    assert expand_source_choice(pipeline, None) is None
    with pytest.raises(ValueError, match="pet, mrna"):
        expand_source_choice(pipeline, "fmri")


class TestResolveSetDirs:
    def test_requested_sources_map_to_their_subdirectories(self, tmp_path):
        from lacuna.reference.pipelines import resolve_set_dirs

        pet = _fake_set(tmp_path / "pet")
        mrna = _fake_set(tmp_path / "mrna")
        pipeline = get_pipeline("ntp")
        assert resolve_set_dirs(tmp_path, pipeline, ("pet",)) == {"pet": pet}
        assert resolve_set_dirs(tmp_path, pipeline, ("pet", "mrna")) == {"pet": pet, "mrna": mrna}

    def test_no_request_means_every_source_present(self, tmp_path):
        from lacuna.reference.pipelines import resolve_set_dirs

        mrna = _fake_set(tmp_path / "mrna")
        assert resolve_set_dirs(tmp_path, get_pipeline("ntp"), None) == {"mrna": mrna}

    def test_missing_source_names_the_fetch_command(self, tmp_path):
        from lacuna.reference.errors import ReferenceSetError
        from lacuna.reference.pipelines import resolve_set_dirs

        _fake_set(tmp_path / "pet")
        with pytest.raises(ReferenceSetError, match="mrna.*lacuna fetch ntatlas"):
            resolve_set_dirs(tmp_path, get_pipeline("ntp"), ("mrna",))

    def test_flat_set_is_one_set_without_a_source(self, tmp_path):
        """A custom atlas saved via the Python API is a single flat set."""
        from lacuna.reference.pipelines import resolve_set_dirs

        _fake_set(tmp_path / "atlas")
        assert resolve_set_dirs(tmp_path / "atlas", get_pipeline("ntp"), None) == {
            None: tmp_path / "atlas"
        }

    def test_flat_set_rejects_a_source_request(self, tmp_path):
        from lacuna.reference.errors import ReferenceSetError
        from lacuna.reference.pipelines import resolve_set_dirs

        _fake_set(tmp_path / "atlas")
        with pytest.raises(ReferenceSetError, match="single reference set"):
            resolve_set_dirs(tmp_path / "atlas", get_pipeline("ntp"), ("mrna",))

    def test_flat_set_accepts_the_default_source_request(self, tmp_path):
        """`run ntp` always passes the default (pet); a custom flat atlas
        must still run without the user having to drop --source."""
        from lacuna.reference.pipelines import resolve_set_dirs

        _fake_set(tmp_path / "atlas")
        pipeline = get_pipeline("ntp")
        assert resolve_set_dirs(tmp_path / "atlas", pipeline, pipeline.default_sources) == {
            None: tmp_path / "atlas"
        }

    def test_empty_directory_points_at_fetch(self, tmp_path):
        from lacuna.reference.errors import ReferenceSetError
        from lacuna.reference.pipelines import resolve_set_dirs

        (tmp_path / "atlas").mkdir()
        with pytest.raises(ReferenceSetError, match="lacuna fetch ntatlas"):
            resolve_set_dirs(tmp_path / "atlas", get_pipeline("ntp"), None)
