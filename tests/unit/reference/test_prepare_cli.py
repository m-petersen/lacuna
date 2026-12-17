"""Tests for `lacuna prepare ntp` (products-only) and `lacuna fetch ntatlas`.

`prepare ntp` is deliberately NT-specific: it takes a prepared atlas
directory (from `lacuna fetch ntatlas`, or a custom one saved via the
Python API) and adds the per-lens products. There is no atlas-building
mode on this CLI target -- custom atlases are a library concern
(`lacuna.reference.store.build_reference_set` /
`lacuna.reference.roi.build_set_from_roi_table` + `save_set`).
"""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from lacuna.cli.parser import build_parser
from lacuna.data.ntatlas import load_collection, parse_target
from lacuna.prepare.profiling import run_prepare_profiling_cli
from lacuna.reference.products import FUNCTIONAL_PRODUCT_FILENAME, STRUCTURAL_PRODUCT_FILENAME
from lacuna.reference.store import PROVENANCE_FILENAME, build_reference_set, load_set, save_set

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _write_nt_map(src: Path, map_id: str, shape=(6, 6, 6)) -> None:
    affine = np.eye(4) * 2
    affine[3, 3] = 1
    rng = np.random.default_rng(hash(map_id) % 2**32)
    data = rng.random(shape).astype(np.float32) + 0.1
    out = src / f"{map_id}_space-MNI152NLin6Asym_desc-proc.nii.gz"
    nib.save(nib.Nifti1Image(data, affine), str(out))


def _dopamine_map_ids(targets: tuple[str, ...] = ("D1", "D23")) -> list[str]:
    coll = load_collection()
    return [mid for mid in coll["systems"]["Dopamine"] if parse_target(mid) in targets]


@pytest.fixture
def atlas_dir(tmp_path):
    """A prepared flat atlas (built via the library, as `fetch ntatlas` does)."""
    src = tmp_path / "mymaps"
    src.mkdir()
    for mid in _dopamine_map_ids():
        _write_nt_map(src, mid)
    out = tmp_path / "atlas"
    refset = build_reference_set(src, name="mymaps", domain="neurotransmitter")
    save_set(refset, out)
    return out


def _args(**overrides) -> Namespace:
    defaults = {
        "ntatlas_dir": None,
        "func_connectome_path": None,
        "struct_connectome_path": None,
        "overwrite": False,
        "verbose_count": 0,
    }
    defaults.update(overrides)
    return Namespace(**defaults)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


class TestParser:
    def test_accepts_products_invocation(self, tmp_path):
        parser = build_parser()
        args = parser.parse_args(
            [
                "prepare",
                "ntp",
                "--ntatlas-dir",
                str(tmp_path / "atlas"),
                "--func-connectome-path",
                str(tmp_path / "conn"),
                "--struct-connectome-path",
                str(tmp_path / "trk.tck"),
                "--overwrite",
                "-v",
            ]
        )
        assert args.prepare_target == "ntp"
        assert args.ntatlas_dir == tmp_path / "atlas"
        assert args.func_connectome_path == tmp_path / "conn"
        assert args.struct_connectome_path == tmp_path / "trk.tck"
        assert args.overwrite is True
        assert args.verbose_count == 1

    def test_ntatlas_dir_required(self):
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["prepare", "ntp", "--func-connectome-path", "/tmp/conn"])

    def test_atlas_building_flags_are_gone(self, tmp_path):
        """No build mode on this CLI target: the old atlas-building flags
        must be rejected, not silently accepted."""
        parser = build_parser()
        for flag, value in (
            ("--reference-maps", "nt"),
            ("--atlas-name", "custom"),
            ("--parcellation", "schaefer2018parcels400networks17"),
            ("--space", "MNI152NLin6Asym"),
            ("--normalize", "own-support"),
        ):
            with pytest.raises(SystemExit):
                parser.parse_args(
                    [
                        "prepare",
                        "ntp",
                        "--ntatlas-dir",
                        str(tmp_path / "atlas"),
                        flag,
                        value,
                    ]
                )


# ---------------------------------------------------------------------------
# Handler: products-only contract
# ---------------------------------------------------------------------------


class TestPrepareProducts:
    def test_func_connectome_builds_functional_product(self, atlas_dir, tmp_path, monkeypatch):
        import lacuna.prepare.profiling as fp_mod

        recorded = []

        def fake_build_functional(refset, *, connectome_path, output_dir, overwrite, verbose):
            recorded.append((refset, connectome_path, output_dir))

        monkeypatch.setattr(fp_mod, "build_functional_product", fake_build_functional)

        conn = tmp_path / "connectome"
        rc = run_prepare_profiling_cli(_args(ntatlas_dir=atlas_dir, func_connectome_path=conn))
        assert rc == 0
        assert len(recorded) == 1
        refset, connectome_path, output_dir = recorded[0]
        assert refset.name == "mymaps"
        assert connectome_path == conn
        assert output_dir == atlas_dir

    def test_struct_connectome_builds_structural_product(self, atlas_dir, tmp_path, monkeypatch):
        import lacuna.prepare.profiling as fp_mod

        recorded = []

        def fake_build_structural(refset, *, tractogram_path, output_dir, overwrite):
            recorded.append((refset, tractogram_path, output_dir))

        monkeypatch.setattr(fp_mod, "build_structural_product", fake_build_structural)

        trk = tmp_path / "tracks.tck"
        rc = run_prepare_profiling_cli(_args(ntatlas_dir=atlas_dir, struct_connectome_path=trk))
        assert rc == 0
        assert len(recorded) == 1
        refset, tractogram_path, output_dir = recorded[0]
        assert refset.name == "mymaps"
        assert tractogram_path == trk
        assert output_dir == atlas_dir

    def test_neither_path_is_an_actionable_error(self, atlas_dir, capsys):
        rc = run_prepare_profiling_cli(_args(ntatlas_dir=atlas_dir))
        assert rc == 1
        err = capsys.readouterr().err
        assert "--func-connectome-path" in err
        assert "--struct-connectome-path" in err

    def test_non_nt_atlas_is_rejected(self, tmp_path, capsys):
        """ntp is the neurotransmitter target: the engine underneath is
        domain-agnostic, but this CLI target refuses other domains."""
        src = tmp_path / "genes"
        src.mkdir()
        for mid in _dopamine_map_ids():
            _write_nt_map(src, mid)
        out = tmp_path / "gene_atlas"
        save_set(build_reference_set(src, name="genes", domain="custom"), out)

        rc = run_prepare_profiling_cli(
            _args(ntatlas_dir=out, func_connectome_path=tmp_path / "conn")
        )
        assert rc == 1
        err = capsys.readouterr().err
        assert "neurotransmitter" in err
        assert "custom" in err

    def test_missing_atlas_points_at_fetch(self, tmp_path, capsys):
        out = tmp_path / "nothing_here"
        rc = run_prepare_profiling_cli(
            _args(ntatlas_dir=out, func_connectome_path=tmp_path / "conn")
        )
        assert rc == 1
        err = capsys.readouterr().err
        assert "provenance.json" in err
        assert "fetch ntatlas" in err

    def test_product_skipped_when_already_exists_without_overwrite(
        self, atlas_dir, tmp_path, monkeypatch
    ):
        import lacuna.prepare.profiling as fp_mod

        (atlas_dir / FUNCTIONAL_PRODUCT_FILENAME).write_bytes(b"stub")

        def fail_if_called(*_a, **_kw):
            raise AssertionError("must not rebuild an existing product without --overwrite")

        monkeypatch.setattr(fp_mod, "build_functional_product", fail_if_called)

        rc = run_prepare_profiling_cli(
            _args(ntatlas_dir=atlas_dir, func_connectome_path=tmp_path / "connectome")
        )
        assert rc == 0

    def test_report_built_after_products(self, atlas_dir, tmp_path, monkeypatch):
        """prepare ntp ends by writing the atlas report (report.html)."""
        import lacuna.prepare.profiling as fp_mod
        import lacuna.viz.ntatlas as viz_mod

        monkeypatch.setattr(fp_mod, "build_functional_product", lambda refset, **kw: None)
        calls = []

        def fake_report(atlas_path, **kw):
            calls.append(Path(atlas_path))
            report = Path(atlas_path) / "report.html"
            report.write_text("<html></html>")
            return report

        monkeypatch.setattr(viz_mod, "build_ntatlas_report", fake_report)
        rc = run_prepare_profiling_cli(
            _args(ntatlas_dir=atlas_dir, func_connectome_path=tmp_path / "conn")
        )
        assert rc == 0
        assert calls == [atlas_dir]

    def test_everything_present_computes_nothing(self, atlas_dir, tmp_path, monkeypatch, capsys):
        """Both products + report already on disk: the invocation is a
        cheap no-op that says so, per product and for the report."""
        import lacuna.prepare.profiling as fp_mod
        import lacuna.viz.ntatlas as viz_mod

        (atlas_dir / FUNCTIONAL_PRODUCT_FILENAME).write_bytes(b"stub")
        (atlas_dir / STRUCTURAL_PRODUCT_FILENAME).write_bytes(b"stub")
        (atlas_dir / "report.html").write_text("<html></html>")
        # The diversity maps are products too, and are cached like the rest.
        for lens in ("focal", "structural"):
            (atlas_dir / f"lens-{lens}_desc-diversity_map.nii.gz").write_bytes(b"stub")

        def fail_if_called(*_a, **_kw):
            raise AssertionError("nothing should be recomputed")

        monkeypatch.setattr(fp_mod, "build_functional_product", fail_if_called)
        monkeypatch.setattr(fp_mod, "build_structural_product", fail_if_called)
        monkeypatch.setattr(fp_mod, "write_diversity_map", fail_if_called)
        monkeypatch.setattr(viz_mod, "build_ntatlas_report", fail_if_called)

        rc = run_prepare_profiling_cli(
            _args(
                ntatlas_dir=atlas_dir,
                func_connectome_path=tmp_path / "conn",
                struct_connectome_path=tmp_path / "trk.tck",
            )
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert out.count("already exists") == 3  # both products + report

    def test_report_built_when_missing_even_if_products_skipped(
        self, atlas_dir, tmp_path, monkeypatch
    ):
        import lacuna.prepare.profiling as fp_mod
        import lacuna.viz.ntatlas as viz_mod

        (atlas_dir / FUNCTIONAL_PRODUCT_FILENAME).write_bytes(b"stub")

        def fail_if_called(*_a, **_kw):
            raise AssertionError("product must not be rebuilt")

        monkeypatch.setattr(fp_mod, "build_functional_product", fail_if_called)
        calls = []
        monkeypatch.setattr(viz_mod, "build_ntatlas_report", lambda p, **kw: calls.append(Path(p)))

        rc = run_prepare_profiling_cli(
            _args(ntatlas_dir=atlas_dir, func_connectome_path=tmp_path / "conn")
        )
        assert rc == 0
        assert calls == [atlas_dir]

    def test_overwrite_rebuilds_existing_product(self, atlas_dir, tmp_path, monkeypatch):
        import lacuna.prepare.profiling as fp_mod

        (atlas_dir / STRUCTURAL_PRODUCT_FILENAME).write_bytes(b"stub")
        calls = {"n": 0}

        def counting_build(refset, **kw):
            calls["n"] += 1

        monkeypatch.setattr(fp_mod, "build_structural_product", counting_build)
        rc = run_prepare_profiling_cli(
            _args(
                ntatlas_dir=atlas_dir,
                struct_connectome_path=tmp_path / "trk.tck",
                overwrite=True,
            )
        )
        assert rc == 0
        assert calls["n"] == 1


class TestPrepareSources:
    """The bundled atlas holds one set per source (pet/, mrna/)."""

    @pytest.fixture
    def sourced_atlas(self, tmp_path):
        out = tmp_path / "ntatlas"
        for source in ("pet", "mrna"):
            src = tmp_path / f"maps_{source}"
            src.mkdir()
            for mid in _dopamine_map_ids():
                _write_nt_map(src, mid)
            save_set(build_reference_set(src, name=source, domain="neurotransmitter"), out / source)
        return out

    def _record_functional(self, monkeypatch):
        import lacuna.prepare.profiling as fp_mod
        import lacuna.viz.ntatlas as viz_mod

        built, reports = [], []
        monkeypatch.setattr(
            fp_mod,
            "build_functional_product",
            lambda refset, *, output_dir, **kw: built.append((refset.name, output_dir)),
        )
        monkeypatch.setattr(
            viz_mod, "build_ntatlas_report", lambda p, **kw: reports.append(Path(p))
        )
        return built, reports

    def test_every_source_present_is_prepared(self, sourced_atlas, tmp_path, monkeypatch):
        built, reports = self._record_functional(monkeypatch)
        rc = run_prepare_profiling_cli(
            _args(ntatlas_dir=sourced_atlas, func_connectome_path=tmp_path / "conn", source=None)
        )
        assert rc == 0
        assert built == [("pet", sourced_atlas / "pet"), ("mrna", sourced_atlas / "mrna")]
        assert reports == [sourced_atlas / "pet", sourced_atlas / "mrna"]

    def test_source_restricts_to_one(self, sourced_atlas, tmp_path, monkeypatch):
        built, _reports = self._record_functional(monkeypatch)
        rc = run_prepare_profiling_cli(
            _args(ntatlas_dir=sourced_atlas, func_connectome_path=tmp_path / "conn", source="mrna")
        )
        assert rc == 0
        assert built == [("mrna", sourced_atlas / "mrna")]

    def test_missing_source_is_an_error(self, sourced_atlas, tmp_path, monkeypatch, capsys):
        import shutil

        shutil.rmtree(sourced_atlas / "mrna")
        rc = run_prepare_profiling_cli(
            _args(ntatlas_dir=sourced_atlas, func_connectome_path=tmp_path / "conn", source="mrna")
        )
        assert rc == 1
        assert "fetch ntatlas" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# `lacuna fetch ntatlas`: download the bundled collection and build the
# maps-only atlas in one step.
# ---------------------------------------------------------------------------


class TestFetchNtatlas:
    def _monkeypatch_nt_download(self, monkeypatch, cache_dir):
        """Stand in for both downloads: the PET collection and the AHBA
        tables the mRNA source is painted from."""
        import lacuna.prepare.profiling as fp_mod
        from lacuna.reference.mrna import build as mrna_build
        from lacuna.reference.mrna import fetch as mrna_fetch

        def fake_ensure(cache_dir_arg, **_kw):
            cache_dir_arg = Path(cache_dir_arg)
            cache_dir_arg.mkdir(parents=True, exist_ok=True)
            for mid in _dopamine_map_ids():
                _write_nt_map(cache_dir_arg, mid)
            return cache_dir_arg

        self.mrna_calls = []

        def fake_mrna_build(inputs, *, name, output_dir, bundled_collection, domain, **_kw):
            self.mrna_calls.append((name, bundled_collection, domain))
            src = Path(output_dir).parent / "_mrna_src"
            src.mkdir(exist_ok=True)
            for mid in _dopamine_map_ids():
                _write_nt_map(src, mid)
            refset = build_reference_set(src, name=name, domain=domain)
            save_set(refset, output_dir)
            return refset

        monkeypatch.setattr(fp_mod, "default_bundled_cache_dir", lambda name: cache_dir)
        monkeypatch.setattr(fp_mod, "ensure_nt_collection", fake_ensure)
        monkeypatch.setattr(mrna_fetch, "ensure_mrna_inputs", lambda *a, **kw: {})
        monkeypatch.setattr(mrna_build, "build_mrna_set", fake_mrna_build)

    @staticmethod
    def _fetch_args(out, **overrides):
        defaults = {
            "connectome": "ntatlas",
            "output_dir": out,
            "force": False,
            "list": False,
            "interactive": False,
            "clean": False,
            "clean_all": False,
        }
        defaults.update(overrides)
        return Namespace(**defaults)

    def test_fetch_list_includes_ntatlas(self, capsys):
        from lacuna.cli.fetch_cmd import handle_fetch_command

        args = Namespace(list=True, interactive=False, clean=False, clean_all=False)
        assert handle_fetch_command(args) == 0
        out = capsys.readouterr().out
        assert "ntatlas" in out
        assert "neurotransmitter" in out.lower()

    def test_parser_accepts_ntatlas_target(self, tmp_path):
        parser = build_parser()
        args = parser.parse_args(["fetch", "ntatlas", "--output-dir", str(tmp_path / "atlas")])
        assert args.connectome == "ntatlas"
        assert args.output_dir == tmp_path / "atlas"

    def test_fetch_builds_a_pet_and_an_mrna_source(self, tmp_path, monkeypatch, capsys):
        from lacuna.cli.fetch_cmd import handle_fetch_command

        self._monkeypatch_nt_download(monkeypatch, tmp_path / "cache" / "nt")
        out = tmp_path / "atlas"
        assert handle_fetch_command(self._fetch_args(out)) == 0
        assert "Next steps" not in capsys.readouterr().out
        for source in ("pet", "mrna"):
            loaded = load_set(out / source)
            assert loaded.name == source
            # Both sources are neurotransmitter data, so `run ntp` takes both.
            assert loaded.domain == "neurotransmitter"
            # Maps only: no products were built.
            assert not (out / source / FUNCTIONAL_PRODUCT_FILENAME).exists()
            assert not (out / source / STRUCTURAL_PRODUCT_FILENAME).exists()
        assert not (out / PROVENANCE_FILENAME).exists()
        assert self.mrna_calls == [("mrna", "nt-genes", "neurotransmitter")]

    def test_fetch_skips_existing_sources_without_force(self, tmp_path, monkeypatch, capsys):
        from lacuna.cli.fetch_cmd import handle_fetch_command

        self._monkeypatch_nt_download(monkeypatch, tmp_path / "cache" / "nt")
        out = tmp_path / "atlas"
        assert handle_fetch_command(self._fetch_args(out)) == 0
        before = {s: (out / s / PROVENANCE_FILENAME).stat().st_mtime_ns for s in ("pet", "mrna")}
        assert handle_fetch_command(self._fetch_args(out)) == 0
        after = {s: (out / s / PROVENANCE_FILENAME).stat().st_mtime_ns for s in ("pet", "mrna")}
        assert after == before
        assert "--force" in capsys.readouterr().out
