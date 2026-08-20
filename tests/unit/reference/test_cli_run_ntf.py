"""Tests for `lacuna run ntf` (CLI parser, construction wiring, BIDS export naming).

Fixture patterns mirror ``tests/unit/cli/test_lesion_mask_export.py`` (BIDS
tree) and ``tests/unit/reference/test_fingerprint_analysis.py`` (synthetic
reference-map set). The end-to-end path uses the focal lens only, which
needs nothing beyond a prepared reference-map set (no connectome/tractogram
products), keeping the test fast.
"""

from __future__ import annotations

import json

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from lacuna.reference.store import save_set
from lacuna.reference.types import ReferenceMapSet

SPACE = "MNI152NLin6Asym"
AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])
SHAPE = (8, 8, 8)


def _make_bids_dataset(root, subjects=("sub-01",)):
    root.mkdir(parents=True, exist_ok=True)
    desc = {"Name": "Test", "BIDSVersion": "1.6.0", "DatasetType": "raw"}
    (root / "dataset_description.json").write_text(json.dumps(desc))

    for sub in subjects:
        sub_dir = root / sub / "anat"
        sub_dir.mkdir(parents=True)
        data = np.zeros(SHAPE, dtype=np.uint8)
        data[0:2, 0:2, 0:2] = 1
        nib.save(nib.Nifti1Image(data, AFFINE), sub_dir / f"{sub}_desc-lesion_mask.nii.gz")
    return root


def _make_refset(name: str = "testset") -> ReferenceMapSet:
    rng = np.random.default_rng(0)
    maps = {}
    for target in ("A", "B"):
        vals = rng.standard_normal(SHAPE).astype(np.float32)
        maps[target] = nib.Nifti1Image(vals, AFFINE)
    return ReferenceMapSet(
        name=name, maps=maps, space=SPACE, resolution=2.0, domain="neurotransmitter"
    )


@pytest.fixture
def bids_root(tmp_path):
    return _make_bids_dataset(tmp_path / "bids")


@pytest.fixture
def reference_dir(tmp_path):
    root = tmp_path / "reference"
    save_set(_make_refset(), root)
    return root


# ----------------------------------------------------------------------
# Parser
# ----------------------------------------------------------------------


class TestParser:
    def test_requires_ntatlas_dir(self):
        from lacuna.cli.parser import build_parser

        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["run", "ntf", "/tmp/in", "/tmp/out"])

    def test_parses_shared_and_ntf_args(self):
        from lacuna.cli.parser import build_parser

        parser = build_parser()
        args = parser.parse_args(
            [
                "run",
                "ntf",
                "/tmp/in",
                "/tmp/out",
                "--ntatlas-dir",
                "/tmp/ntatlas",
                "--lenses",
                "focal",
                "structural",
                "--func-connectome-path",
                "/tmp/connectome.h5",
                "--struct-connectome-path",
                "/tmp/tracto.tck",
                "--participant-label",
                "01",
                "--mask-space",
                "MNI152NLin6Asym",
                "--overwrite",
                "-v",
            ]
        )
        assert args.analysis == "ntf"
        assert str(args.ntatlas_dir) == "/tmp/ntatlas"
        assert args.lenses == ["focal", "structural"]
        assert str(args.func_connectome_path) == "/tmp/connectome.h5"
        assert str(args.struct_connectome_path) == "/tmp/tracto.tck"
        assert args.participant_label == ["01"]
        assert args.mask_space == "MNI152NLin6Asym"
        assert args.overwrite is True
        assert args.verbose_count == 1
        assert args.structural_score == "mean"  # default
        assert args.functional_score == "temporal"  # default
        assert args.spatial_score == "mean"  # default

    def test_parses_spatial_score(self):
        from lacuna.cli.parser import build_parser

        parser = build_parser()
        args = parser.parse_args(
            [
                "run",
                "ntf",
                "/tmp/in",
                "/tmp/out",
                "--ntatlas-dir",
                "/tmp/ntatlas",
                "--functional-score",
                "spatial",
                "--spatial-score",
                "sumpos",
            ]
        )
        assert args.spatial_score == "sumpos"
        with pytest.raises(SystemExit):
            parser.parse_args(
                [
                    "run",
                    "ntf",
                    "/tmp/in",
                    "/tmp/out",
                    "--ntatlas-dir",
                    "/tmp/ntatlas",
                    "--spatial-score",
                    "max",
                ]
            )

    def test_parses_functional_score(self):
        from lacuna.cli.parser import build_parser

        parser = build_parser()
        args = parser.parse_args(
            [
                "run",
                "ntf",
                "/tmp/in",
                "/tmp/out",
                "--ntatlas-dir",
                "/tmp/ntatlas",
                "--functional-score",
                "spatial",
            ]
        )
        assert args.functional_score == "spatial"
        with pytest.raises(SystemExit):
            parser.parse_args(
                [
                    "run",
                    "ntf",
                    "/tmp/in",
                    "/tmp/out",
                    "--ntatlas-dir",
                    "/tmp/ntatlas",
                    "--functional-score",
                    "fancy",
                ]
            )

    def test_parses_structural_score(self):
        from lacuna.cli.parser import build_parser

        parser = build_parser()
        args = parser.parse_args(
            [
                "run",
                "ntf",
                "/tmp/in",
                "/tmp/out",
                "--ntatlas-dir",
                "/tmp/ntatlas",
                "--structural-score",
                "share",
            ]
        )
        assert args.structural_score == "share"
        with pytest.raises(SystemExit):
            parser.parse_args(
                [
                    "run",
                    "ntf",
                    "/tmp/in",
                    "/tmp/out",
                    "--ntatlas-dir",
                    "/tmp/ntatlas",
                    "--structural-score",
                    "median",
                ]
            )

    def test_lenses_choices_validated(self):
        from lacuna.cli.parser import build_parser

        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(
                [
                    "run",
                    "ntf",
                    "/tmp/in",
                    "/tmp/out",
                    "--ntatlas-dir",
                    "/tmp/ntatlas",
                    "--lenses",
                    "bogus",
                ]
            )

    def test_fingerprint_alias(self):
        from lacuna.cli.parser import build_parser

        parser = build_parser()
        args = parser.parse_args(
            [
                "run",
                "neurotransmitterfingerprinting",
                "/tmp/in",
                "/tmp/out",
                "--ntatlas-dir",
                "/tmp/ntatlas",
            ]
        )
        assert args.analysis == "neurotransmitterfingerprinting"

    def test_reference_maps_is_not_a_run_option(self):
        """`lacuna run ntf` scores the atlas under --ntatlas-dir; atlas
        sources are not a run concern (--reference-maps exists nowhere on
        the ntf CLI any more)."""
        from lacuna.cli.parser import build_parser

        parser = build_parser()
        args = parser.parse_args(
            ["run", "ntf", "/tmp/in", "/tmp/out", "--ntatlas-dir", "/tmp/ntatlas"]
        )
        assert not hasattr(args, "reference_maps")
        with pytest.raises(SystemExit):
            parser.parse_args(
                [
                    "run",
                    "ntf",
                    "/tmp/in",
                    "/tmp/out",
                    "--ntatlas-dir",
                    "/tmp/ntatlas",
                    "--reference-maps",
                    "nt",
                ]
            )

    def test_optional_args_default_none(self):
        from lacuna.cli.parser import build_parser

        parser = build_parser()
        args = parser.parse_args(
            ["run", "ntf", "/tmp/in", "/tmp/out", "--ntatlas-dir", "/tmp/ntatlas"]
        )
        assert args.lenses is None
        assert args.func_connectome_path is None
        assert args.struct_connectome_path is None
        # Shared run + performance args are present
        assert args.nprocs == -1
        assert args.batch_size == -1
        assert args.overwrite is False


# ----------------------------------------------------------------------
# RunConfig construction wiring
# ----------------------------------------------------------------------


class TestRunConfigWiring:
    def test_analysis_options_carry_ntf_kwargs(self, tmp_path):
        from lacuna.cli.main import RunConfig
        from lacuna.cli.parser import build_parser

        reference = tmp_path / "reference"
        parser = build_parser()
        args = parser.parse_args(
            [
                "run",
                "ntf",
                str(tmp_path),
                str(tmp_path),
                "--ntatlas-dir",
                str(reference),
                "--lenses",
                "focal",
            ]
        )
        config = RunConfig.from_args(args)
        assert config.analysis_options["ntatlas_dir"] == reference
        assert config.analysis_options["lenses"] == ["focal"]
        # No set selection is wired from this CLI target.
        assert "sets" not in config.analysis_options
        # Must NOT be routed through the FNM/SNM connectome-registration path.
        assert "_connectome_path" not in config.analysis_options

    def test_connectome_and_tractogram_pass_through_directly(self, tmp_path):
        from lacuna.cli.main import RunConfig
        from lacuna.cli.parser import build_parser

        reference = tmp_path / "reference"
        connectome = tmp_path / "connectome.h5"
        tractogram = tmp_path / "tracto.tck"
        parser = build_parser()
        args = parser.parse_args(
            [
                "run",
                "ntf",
                str(tmp_path),
                str(tmp_path),
                "--ntatlas-dir",
                str(reference),
                "--func-connectome-path",
                str(connectome),
                "--struct-connectome-path",
                str(tractogram),
            ]
        )
        config = RunConfig.from_args(args)
        assert config.analysis_options["connectome_path"] == connectome
        assert config.analysis_options["tractogram_path"] == tractogram
        assert "_connectome_path" not in config.analysis_options
        assert "sets" not in config.analysis_options
        assert "lenses" not in config.analysis_options


class TestAtlasDirValidation:
    """--ntatlas-dir must BE a prepared atlas (flat layout, provenance.json
    at the top level); anything else fails with the fetch hint."""

    def test_non_atlas_directory_fails_with_fetch_hint(self, bids_root, tmp_path, caplog):
        import logging

        from lacuna.cli.main import main

        not_an_atlas = tmp_path / "empty"
        not_an_atlas.mkdir()
        with caplog.at_level(logging.ERROR):
            result = main(
                [
                    "run",
                    "ntf",
                    str(bids_root),
                    str(tmp_path / "output"),
                    "--ntatlas-dir",
                    str(not_an_atlas),
                    "--mask-space",
                    SPACE,
                    "--lenses",
                    "focal",
                ]
            )
        assert result != 0
        assert "provenance.json" in caplog.text
        assert "fetch ntatlas" in caplog.text

    def test_non_nt_domain_atlas_is_rejected(self, bids_root, tmp_path, caplog):
        """run ntf refuses an atlas whose domain is not 'neurotransmitter';
        the domain-agnostic engine is not exposed on this CLI target."""
        import logging
        from dataclasses import replace

        from lacuna.cli.main import main

        atlas = tmp_path / "gene_atlas"
        save_set(replace(_make_refset(), domain="custom"), atlas)

        with caplog.at_level(logging.ERROR):
            result = main(
                [
                    "run",
                    "ntf",
                    str(bids_root),
                    str(tmp_path / "output"),
                    "--ntatlas-dir",
                    str(atlas),
                    "--mask-space",
                    SPACE,
                    "--lenses",
                    "focal",
                ]
            )
        assert result != 0
        assert "neurotransmitter" in caplog.text
        assert "custom" in caplog.text

    def test_prepared_atlas_runs(self, bids_root, reference_dir, tmp_path, caplog):
        import logging

        from lacuna.cli.main import main

        with caplog.at_level(logging.INFO):
            result = main(
                [
                    "run",
                    "ntf",
                    str(bids_root),
                    str(tmp_path / "output"),
                    "--ntatlas-dir",
                    str(reference_dir),
                    "--mask-space",
                    SPACE,
                    "--lenses",
                    "focal",
                ]
            )
        assert result == 0
        # User-facing logs use the display name, not the class name.
        assert "Running analysis: Neurotransmitter fingerprinting" in caplog.text
        assert "Running analysis: Fingerprint\n" not in caplog.text


# ----------------------------------------------------------------------
# End-to-end export naming
# ----------------------------------------------------------------------


class TestEndToEndExport:
    @pytest.mark.fast
    def test_run_ntf_exports_expected_filename_and_columns(
        self, bids_root, reference_dir, tmp_path
    ):
        from lacuna.cli.main import main

        output_dir = tmp_path / "output"
        result = main(
            [
                "run",
                "ntf",
                str(bids_root),
                str(output_dir),
                "--ntatlas-dir",
                str(reference_dir),
                "--mask-space",
                SPACE,
                "--lenses",
                "focal",
            ]
        )
        assert result == 0

        expected = (
            output_dir
            / "sub-01"
            / "anat"
            / "sub-01_label-lesion_method-ntf_lens-focal_fingerprint.tsv"
        )
        assert expected.exists(), sorted(p.name for p in output_dir.rglob("*"))

        df = pd.read_csv(expected, sep="\t")
        assert list(df.columns[:2]) == ["element", "value"]
        assert set(df["element"]) == {"A", "B"}
        assert df["value"].map(lambda v: np.isfinite(v)).all()

        sidecar = expected.with_suffix(".json")
        assert sidecar.exists()
        sidecar_data = json.loads(sidecar.read_text())
        assert sidecar_data["Metadata"]["set"] == "testset"
        assert sidecar_data["Metadata"]["lens"] == "focal"

    @pytest.mark.fast
    def test_normalize_targets_zscores_the_written_values(self, bids_root, reference_dir, tmp_path):
        """--normalize-targets zscore rewrites 'value' as a per-subject
        z-score across targets, and the sidecar says so."""
        from lacuna.cli.main import main

        output_dir = tmp_path / "output"
        result = main(
            [
                "run",
                "ntf",
                str(bids_root),
                str(output_dir),
                "--ntatlas-dir",
                str(reference_dir),
                "--mask-space",
                SPACE,
                "--lenses",
                "focal",
                "--normalize-targets",
                "zscore",
            ]
        )
        assert result == 0

        written = (
            output_dir
            / "sub-01"
            / "anat"
            / "sub-01_label-lesion_method-ntf_lens-focal_fingerprint.tsv"
        )
        values = pd.read_csv(written, sep="\t")["value"].to_numpy()
        assert values.mean() == pytest.approx(0.0, abs=1e-12)
        assert values.std(ddof=1) == pytest.approx(1.0)

        sidecar = json.loads(written.with_suffix(".json").read_text())
        assert sidecar["Metadata"]["normalize_targets"] == "zscore"

    @pytest.mark.fast
    def test_lenses_focal_restricts_to_focal_output(self, bids_root, reference_dir, tmp_path):
        from lacuna.cli.main import main

        output_dir = tmp_path / "output"
        result = main(
            [
                "run",
                "ntf",
                str(bids_root),
                str(output_dir),
                "--ntatlas-dir",
                str(reference_dir),
                "--mask-space",
                SPACE,
                "--lenses",
                "focal",
            ]
        )
        assert result == 0
        fingerprint_files = list(output_dir.rglob("*_fingerprint.tsv"))
        assert len(fingerprint_files) == 1
        assert "lens-focal" in fingerprint_files[0].name

    @pytest.mark.fast
    def test_lenses_structural_without_tractogram_fails(self, bids_root, reference_dir, tmp_path):
        """Explicitly requesting a lens whose input/product is missing must
        hard-fail (Fingerprint's actionable-error contract), proving --lenses
        is actually threaded through to the analysis constructor."""
        from lacuna.cli.main import main

        output_dir = tmp_path / "output"
        result = main(
            [
                "run",
                "ntf",
                str(bids_root),
                str(output_dir),
                "--ntatlas-dir",
                str(reference_dir),
                "--mask-space",
                SPACE,
                "--lenses",
                "structural",
            ]
        )
        assert result != 0
        assert not list(output_dir.rglob("*_fingerprint.tsv"))


# ----------------------------------------------------------------------
# Extra t/z/p columns (functional lens) — unit-level export test
# ----------------------------------------------------------------------


class TestFunctionalExtraColumns:
    def test_spatial_functional_exports_desc_spatial_with_sumpos(self, tmp_path):
        """The spatial functional method exports one desc-spatialmean file
        (default --spatial-score mean) with both aggregates as columns."""
        from lacuna.core.data_types import ParcelData
        from lacuna.io.bids import export_parcel_data

        result = ParcelData(
            name="fingerprint_testset_functional_spatialmean",
            data={"A": 0.5, "B": -0.2},
            region_labels=["A", "B"],
            aggregation_method="spatial_mean",
            metadata={
                "set": "testset",
                "lens": "functional",
                "method": "spatialmean",
                "sumpos": {"B": 0.0, "A": 1.5},
            },
        )
        tsv_path = export_parcel_data(
            result,
            tmp_path,
            subject_id="sub-01",
            desc="method-ntf_lens-functional_desc-spatialmean_fingerprint",
        )
        assert "desc-spatialmean" in tsv_path.name
        df = pd.read_csv(tsv_path, sep="\t")
        assert list(df["element"]) == ["A", "B"]
        assert list(df["sumpos"]) == [1.5, 0.0]

    def test_functional_extras_added_as_columns(self, tmp_path):
        """Each extra dict's key order is deliberately shuffled relative to
        `data` (and to each other), so a positional zip instead of a
        element-keyed lookup would misalign values and fail this test."""
        from lacuna.core.data_types import ParcelData
        from lacuna.io.bids import export_parcel_data

        result = ParcelData(
            name="fingerprint_testset_functional",
            data={"A": 0.5, "B": -0.2, "C": 1.3},
            region_labels=["A", "B", "C"],
            aggregation_method="mean",
            metadata={
                "set": "testset",
                "lens": "functional",
                "method": "temporal",
                "t": {"C": 9.9, "A": 2.1, "B": -1.0},
                "sd": {"B": 0.9, "C": 8.8, "A": 2.0},
                "n_subjects": 12,
            },
        )
        tsv_path = export_parcel_data(
            result,
            tmp_path,
            subject_id="sub-01",
            desc="method-ntf_lens-functional_desc-temporal_fingerprint",
        )
        df = pd.read_csv(tsv_path, sep="\t")
        assert list(df.columns) == ["element", "value", "t", "sd"]
        assert df.loc[df["element"] == "A", "t"].item() == pytest.approx(2.1)
        assert df.loc[df["element"] == "A", "sd"].item() == pytest.approx(2.0)
        assert df.loc[df["element"] == "B", "t"].item() == pytest.approx(-1.0)
        assert df.loc[df["element"] == "B", "sd"].item() == pytest.approx(0.9)
        assert df.loc[df["element"] == "C", "t"].item() == pytest.approx(9.9)
        assert df.loc[df["element"] == "C", "sd"].item() == pytest.approx(8.8)

    def test_structural_mean_and_share_added_as_columns(self, tmp_path):
        """The structural lens exports both aggregates as named columns next
        to value (which duplicates whichever one --structural-score chose),
        so downstream readers never have to know the flag to find either."""
        from lacuna.core.data_types import ParcelData
        from lacuna.io.bids import export_parcel_data

        result = ParcelData(
            name="fingerprint_testset_structural",
            data={"A": 0.5, "B": -0.2},
            region_labels=["A", "B"],
            aggregation_method="mean",
            metadata={
                "set": "testset",
                "lens": "structural",
                "method": "mean",
                "structural_score": "mean",
                "mean": {"A": 0.5, "B": -0.2},
                "share": {"A": 0.012, "B": 0.003},
                "n_streamlines": 42,
            },
        )
        tsv_path = export_parcel_data(
            result,
            tmp_path,
            subject_id="sub-01",
            desc="method-ntf_lens-structural_fingerprint",
        )
        df = pd.read_csv(tsv_path, sep="\t")
        assert list(df.columns) == ["element", "value", "mean", "share"]
        assert df.loc[df["element"] == "A", "mean"].item() == pytest.approx(0.5)
        assert df.loc[df["element"] == "A", "share"].item() == pytest.approx(0.012)
        assert df.loc[df["element"] == "B", "share"].item() == pytest.approx(0.003)

    def test_focal_result_has_no_extra_columns(self, tmp_path):
        from lacuna.core.data_types import ParcelData
        from lacuna.io.bids import export_parcel_data

        result = ParcelData(
            name="fingerprint_testset_focal",
            data={"A": 0.5, "B": -0.2},
            region_labels=["A", "B"],
            aggregation_method="mean",
            metadata={"set": "testset", "lens": "focal", "method": "mean"},
        )
        tsv_path = export_parcel_data(result, tmp_path, subject_id="sub-01", desc="ntf-focal")
        df = pd.read_csv(tsv_path, sep="\t")
        assert list(df.columns) == ["element", "value"]

    def test_non_fingerprint_result_unaffected_by_extras_logic(self, tmp_path):
        """A ParcelData without set/lens metadata (e.g. FocalDamage output)
        must never pick up t/z/p columns even if such keys happen to exist."""
        from lacuna.core.data_types import ParcelData
        from lacuna.io.bids import export_parcel_data

        result = ParcelData(
            name="damage_scores",
            data={"A": 0.5, "B": -0.2},
            metadata={"t": {"A": 1.0, "B": 2.0}},
        )
        tsv_path = export_parcel_data(result, tmp_path, subject_id="sub-01", desc="fd-desc")
        df = pd.read_csv(tsv_path, sep="\t")
        assert list(df.columns) == ["element", "value"]


# ----------------------------------------------------------------------
# Export-site defensive sanitization + namespace-based dispatch
# ----------------------------------------------------------------------


class TestExportDispatchAndSanitization:
    """`lacuna prepare ntf` now rejects non-slug set names, but the export
    site sanitizes independently (defense in depth) and must dispatch on
    the analysis namespace, not on duck-typed metadata keys."""

    def _subject_with_result(self, namespace: str, parcel_data):
        from lacuna.core.subject_data import SubjectData

        mask_array = np.zeros(SHAPE, dtype=np.uint8)
        mask_array[0:2, 0:2, 0:2] = 1
        subject = SubjectData(
            mask_img=nib.Nifti1Image(mask_array, AFFINE),
            space=SPACE,
            resolution=2.0,
            metadata={"subject_id": "sub-01"},
        )
        subject._results = {namespace: {parcel_data.name: parcel_data}}
        return subject

    def test_export_sanitizes_unsafe_set_name(self, tmp_path):
        """A set name that reached export unsanitized (e.g. built outside
        'lacuna prepare ntf', or a bug upstream) must still not corrupt the
        filename: to_bids_label strips the underscores rather than letting
        BIDS entity parsing truncate/collide on them."""
        from lacuna.core.data_types import ParcelData
        from lacuna.io.bids import export_bids_derivatives

        parcel_data = ParcelData(
            name="fingerprint_my_pet_maps_focal",
            data={"A": 0.5, "B": -0.2},
            metadata={"set": "my_pet_maps", "lens": "focal", "method": "mean"},
        )
        subject = self._subject_with_result("Fingerprint", parcel_data)

        output_dir = tmp_path / "output"
        export_bids_derivatives(subject, output_dir, export_provenance=False)

        expected = (
            output_dir
            / "sub-01"
            / "anat"
            / "sub-01_label-lesion_method-ntf_lens-focal_fingerprint.tsv"
        )
        assert expected.exists(), sorted(p.name for p in (output_dir / "sub-01" / "anat").iterdir())
        # The set name is not a filename entity, so an unsafe one cannot leak
        # into the name in any form.
        anat = output_dir / "sub-01" / "anat"
        assert not list(anat.glob("*my_pet_maps*"))
        assert not list(anat.glob("*refmap-*"))

    def test_non_fingerprint_namespace_not_misrouted_even_with_set_and_lens_keys(self, tmp_path):
        """A ParcelData from a different analysis that happens to carry 'set'
        and 'lens' metadata keys must NOT be routed through the ntf naming
        scheme -- dispatch is by namespace, not by duck-typed metadata."""
        from lacuna.core.data_types import ParcelData
        from lacuna.io.bids import export_bids_derivatives

        parcel_data = ParcelData(
            name="atlas-testatlas_source-FocalDamage_desc-damagepct",
            data={"A": 0.5, "B": -0.2},
            metadata={"set": "coincidence", "lens": "also_coincidence"},
        )
        subject = self._subject_with_result("FocalDamage", parcel_data)

        output_dir = tmp_path / "output"
        export_bids_derivatives(subject, output_dir, export_provenance=False)

        anat_files = list((output_dir / "sub-01" / "anat").iterdir())
        assert not any("fingerprint" in f.name for f in anat_files)
        assert not any("refmap-" in f.name for f in anat_files)
