"""Tests for `lacuna run ntp` (CLI parser, construction wiring, BIDS export naming).

Fixture patterns mirror ``tests/unit/cli/test_lesion_mask_export.py`` (BIDS
tree) and ``tests/unit/reference/test_profiling_analysis.py`` (synthetic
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
            parser.parse_args(["run", "ntp", "/tmp/in", "/tmp/out"])

    def test_parses_shared_and_ntp_args(self):
        from lacuna.cli.parser import build_parser

        parser = build_parser()
        args = parser.parse_args(
            [
                "run",
                "ntp",
                "/tmp/in",
                "/tmp/out",
                "--ntatlas-dir",
                "/tmp/ntatlas",
                "--lenses",
                "focal",
                "structural",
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
        assert args.analysis == "ntp"
        assert str(args.ntatlas_dir) == "/tmp/ntatlas"
        assert args.lenses == ["focal", "structural"]
        assert str(args.struct_connectome_path) == "/tmp/tracto.tck"
        assert args.participant_label == ["01"]
        assert args.mask_space == "MNI152NLin6Asym"
        assert args.overwrite is True
        assert args.verbose_count == 1
        assert args.structural_score == "mean"  # default
        assert args.functional_score == "mean"  # default
        assert args.focal_score == "mean"  # default

    def test_parses_score_flags(self):
        from lacuna.cli.parser import build_parser

        parser = build_parser()
        args = parser.parse_args(
            [
                "run",
                "ntp",
                "/tmp/in",
                "/tmp/out",
                "--ntatlas-dir",
                "/tmp/ntatlas",
                "--functional-score",
                "share",
                "--focal-score",
                "all",
            ]
        )
        assert args.functional_score == "share"
        assert args.focal_score == "all"
        with pytest.raises(SystemExit):
            parser.parse_args(
                [
                    "run",
                    "ntp",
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
                "ntp",
                "/tmp/in",
                "/tmp/out",
                "--ntatlas-dir",
                "/tmp/ntatlas",
                "--functional-score",
                "all",
            ]
        )
        assert args.functional_score == "all"
        with pytest.raises(SystemExit):
            parser.parse_args(
                [
                    "run",
                    "ntp",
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
                "ntp",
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
                    "ntp",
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
                    "ntp",
                    "/tmp/in",
                    "/tmp/out",
                    "--ntatlas-dir",
                    "/tmp/ntatlas",
                    "--lenses",
                    "bogus",
                ]
            )

    def test_profile_alias(self):
        from lacuna.cli.parser import build_parser

        parser = build_parser()
        args = parser.parse_args(
            [
                "run",
                "neurotransmitterprofiling",
                "/tmp/in",
                "/tmp/out",
                "--ntatlas-dir",
                "/tmp/ntatlas",
            ]
        )
        assert args.analysis == "neurotransmitterprofiling"

    def test_reference_maps_is_not_a_run_option(self):
        """`lacuna run ntp` scores the atlas under --ntatlas-dir; atlas
        sources are not a run concern (--reference-maps exists nowhere on
        the ntp CLI any more)."""
        from lacuna.cli.parser import build_parser

        parser = build_parser()
        args = parser.parse_args(
            ["run", "ntp", "/tmp/in", "/tmp/out", "--ntatlas-dir", "/tmp/ntatlas"]
        )
        assert not hasattr(args, "reference_maps")
        with pytest.raises(SystemExit):
            parser.parse_args(
                [
                    "run",
                    "ntp",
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
            ["run", "ntp", "/tmp/in", "/tmp/out", "--ntatlas-dir", "/tmp/ntatlas"]
        )
        assert args.lenses is None
        assert args.struct_connectome_path is None
        # Shared run + performance args are present
        assert args.nprocs == -1
        assert args.batch_size == -1
        assert args.overwrite is False


# ----------------------------------------------------------------------
# RunConfig construction wiring
# ----------------------------------------------------------------------


class TestRunConfigWiring:
    def test_analysis_options_carry_ntp_kwargs(self, tmp_path):
        from lacuna.cli.main import RunConfig
        from lacuna.cli.parser import build_parser

        reference = tmp_path / "reference"
        parser = build_parser()
        args = parser.parse_args(
            [
                "run",
                "ntp",
                str(tmp_path),
                str(tmp_path),
                "--ntatlas-dir",
                str(reference),
                "--lenses",
                "focal",
            ]
        )
        config = RunConfig.from_args(args)
        assert config.analysis_options["refset_dir"] == reference
        assert config.analysis_options["lenses"] == ["focal"]
        # No set selection is wired from this CLI target.
        assert "sets" not in config.analysis_options
        # Must NOT be routed through the FNM/SNM connectome-registration path.
        assert "_connectome_path" not in config.analysis_options

    def test_tractogram_passes_through_directly(self, tmp_path):
        from lacuna.cli.main import RunConfig
        from lacuna.cli.parser import build_parser

        reference = tmp_path / "reference"
        tractogram = tmp_path / "tracto.tck"
        parser = build_parser()
        args = parser.parse_args(
            [
                "run",
                "ntp",
                str(tmp_path),
                str(tmp_path),
                "--ntatlas-dir",
                str(reference),
                "--struct-connectome-path",
                str(tractogram),
            ]
        )
        config = RunConfig.from_args(args)
        # The functional lens reads prepared network maps, so run takes no
        # connectome any more -- only the tractogram reaches the analysis.
        assert "connectome_path" not in config.analysis_options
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
                    "ntp",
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
        """run ntp refuses an atlas whose domain is not 'neurotransmitter';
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
                    "ntp",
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
                    "ntp",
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
        assert "Running analysis: Neurotransmitter profiling" in caplog.text
        assert "Running analysis: Profiling\n" not in caplog.text


# ----------------------------------------------------------------------
# End-to-end export naming
# ----------------------------------------------------------------------


class TestEndToEndExport:
    @pytest.mark.fast
    def test_run_ntp_exports_expected_filename_and_columns(
        self, bids_root, reference_dir, tmp_path
    ):
        from lacuna.cli.main import main

        output_dir = tmp_path / "output"
        result = main(
            [
                "run",
                "ntp",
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
            / "sub-01_label-lesion_method-ntp_lens-focal_desc-mean_profile.tsv"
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
    def test_source_both_writes_one_profile_per_source(self, bids_root, tmp_path):
        from lacuna.cli.main import main

        atlas = tmp_path / "ntatlas"
        save_set(_make_refset("pet"), atlas / "pet")
        save_set(_make_refset("mrna"), atlas / "mrna")
        output_dir = tmp_path / "output"
        result = main(
            [
                "run",
                "ntp",
                str(bids_root),
                str(output_dir),
                "--ntatlas-dir",
                str(atlas),
                "--source",
                "both",
                "--mask-space",
                SPACE,
                "--lenses",
                "focal",
            ]
        )
        assert result == 0
        anat = output_dir / "sub-01" / "anat"
        for source in ("pet", "mrna"):
            path = (
                anat
                / f"sub-01_label-lesion_method-ntp_source-{source}_lens-focal_desc-mean_profile.tsv"
            )
            assert path.exists(), sorted(p.name for p in anat.iterdir())
            meta = json.loads(path.with_suffix(".json").read_text())["Metadata"]
            assert meta["source"] == source
            assert meta["refset_dir"] == str(atlas / source)

    @pytest.mark.fast
    def test_default_source_is_pet(self, bids_root, tmp_path):
        from lacuna.cli.main import main

        atlas = tmp_path / "ntatlas"
        save_set(_make_refset("pet"), atlas / "pet")
        save_set(_make_refset("mrna"), atlas / "mrna")
        output_dir = tmp_path / "output"
        args = ["run", "ntp", str(bids_root), str(output_dir), "--ntatlas-dir", str(atlas)]
        assert main([*args, "--mask-space", SPACE, "--lenses", "focal"]) == 0
        names = sorted(p.name for p in (output_dir / "sub-01" / "anat").glob("*_profile.tsv"))
        assert names and all("source-pet" in n for n in names), names

    @pytest.mark.fast
    def test_normalize_targets_zscores_the_written_values(self, bids_root, reference_dir, tmp_path):
        """--normalize-targets zscore rewrites 'value' as a per-subject
        z-score across targets, and the sidecar says so."""
        from lacuna.cli.main import main

        output_dir = tmp_path / "output"
        result = main(
            [
                "run",
                "ntp",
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
            / "sub-01_label-lesion_method-ntp_lens-focal_desc-mean_profile.tsv"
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
                "ntp",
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
        profile_files = list(output_dir.rglob("*_profile.tsv"))
        assert len(profile_files) == 1
        assert "lens-focal" in profile_files[0].name

    @pytest.mark.fast
    def test_lenses_structural_without_tractogram_fails(self, bids_root, reference_dir, tmp_path):
        """Explicitly requesting a lens whose input/product is missing must
        hard-fail (Profiling's actionable-error contract), proving --lenses
        is actually threaded through to the analysis constructor."""
        from lacuna.cli.main import main

        output_dir = tmp_path / "output"
        result = main(
            [
                "run",
                "ntp",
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
        assert not list(output_dir.rglob("*_profile.tsv"))


# ----------------------------------------------------------------------
# Extra t/z/p columns (functional lens) — unit-level export test
# ----------------------------------------------------------------------


class TestFunctionalExtraColumns:

    def test_focal_result_has_no_extra_columns(self, tmp_path):
        from lacuna.core.data_types import ParcelData
        from lacuna.io.bids import export_parcel_data

        result = ParcelData(
            name="profile_testset_focal_mean",
            data={"A": 0.5, "B": -0.2},
            region_labels=["A", "B"],
            aggregation_method="mean",
            metadata={"set": "testset", "lens": "focal", "method": "mean"},
        )
        tsv_path = export_parcel_data(result, tmp_path, subject_id="sub-01", desc="ntp-focal")
        df = pd.read_csv(tsv_path, sep="\t")
        assert list(df.columns) == ["element", "value"]

    def test_non_profile_result_unaffected_by_extras_logic(self, tmp_path):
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
    """`lacuna prepare ntp` now rejects non-slug set names, but the export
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
        'lacuna prepare ntp', or a bug upstream) must still not corrupt the
        filename: to_bids_label strips the underscores rather than letting
        BIDS entity parsing truncate/collide on them."""
        from lacuna.core.data_types import ParcelData
        from lacuna.io.bids import export_bids_derivatives

        parcel_data = ParcelData(
            name="profile_my_pet_maps_focal_mean",
            data={"A": 0.5, "B": -0.2},
            metadata={"set": "my_pet_maps", "lens": "focal", "method": "mean"},
        )
        subject = self._subject_with_result("Profiling", parcel_data)

        output_dir = tmp_path / "output"
        export_bids_derivatives(subject, output_dir, export_provenance=False)

        expected = (
            output_dir
            / "sub-01"
            / "anat"
            / "sub-01_label-lesion_method-ntp_lens-focal_desc-mean_profile.tsv"
        )
        assert expected.exists(), sorted(p.name for p in (output_dir / "sub-01" / "anat").iterdir())
        # The set name is not a filename entity, so an unsafe one cannot leak
        # into the name in any form.
        anat = output_dir / "sub-01" / "anat"
        assert not list(anat.glob("*my_pet_maps*"))
        assert not list(anat.glob("*refmap-*"))

    def test_non_profile_namespace_not_misrouted_even_with_set_and_lens_keys(self, tmp_path):
        """A ParcelData from a different analysis that happens to carry 'set'
        and 'lens' metadata keys must NOT be routed through the ntp naming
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
        assert not any("profile" in f.name for f in anat_files)
        assert not any("refmap-" in f.name for f in anat_files)


class TestEveryHelpPageRenders:
    """`--help` must not crash on any subcommand.

    argparse runs every help string through ``help % params``, so a literal
    percent sign is read as a conversion specifier. "16.8% of" became "% o",
    an octal conversion, and `lacuna run ntp --help` died with
    "TypeError: %o format: an integer is required, not dict". A "10% subsample"
    was worse in a way: "% s" does not raise, it silently formats the params
    dict into the help text.
    """

    @staticmethod
    def _walk(parser, path="lacuna"):
        yield path, parser
        for action in parser._actions:
            for name, sub in getattr(action, "_name_parser_map", {}).items():
                yield from TestEveryHelpPageRenders._walk(sub, f"{path} {name}")

    def test_all_subcommand_help_pages_render(self):
        from lacuna.cli.parser import build_parser

        broken = []
        for path, parser in self._walk(build_parser()):
            try:
                parser.format_help()
            except Exception as exc:  # noqa: BLE001 - reporting every failure at once
                broken.append(f"{path}: {type(exc).__name__}: {exc}")
        assert not broken, "help pages that fail to render:\n" + "\n".join(broken)

    def test_no_help_string_leaks_a_params_dict(self):
        """An unescaped '% s' renders the params dict instead of raising."""
        from lacuna.cli.parser import build_parser

        offenders = []
        for path, parser in self._walk(build_parser()):
            text = parser.format_help()
            if "'prog'" in text or "{'" in text:
                offenders.append(path)
        assert not offenders, f"help text contains a formatted dict: {offenders}"
