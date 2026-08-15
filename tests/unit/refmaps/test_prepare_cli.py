"""Tests for `lacuna prepare fp`: parser wiring + prepare/fingerprint.py handler.

Adapted from the CLI-shape ideas in the 010-nt-mapping branch's
``tests/unit/cli/test_prepare_ace.py`` (``Namespace``-driven handler calls,
synthetic fixtures written directly to disk) -- the CLI shape itself differs
substantially (multi-source ``--reference-maps``, ROI-table + parcellation
support, bundled-name download) since this branch's ``lacuna prepare fp``
has no ``ace``-style positional ``ntatlas_dir``/two-stage cache.
"""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from lacuna.cli.parser import build_parser
from lacuna.data.ntatlas import load_collection, parse_target
from lacuna.prepare.fingerprint import run_prepare_fingerprint_cli
from lacuna.refmaps.products import FUNCTIONAL_PRODUCT_FILENAME, STRUCTURAL_PRODUCT_FILENAME
from lacuna.refmaps.store import PROVENANCE_FILENAME, load_set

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
def dir_source(tmp_path):
    """A directory shaped like the bundled NT collection (D1 + D23 targets)."""
    src = tmp_path / "my_maps"
    src.mkdir()
    for mid in _dopamine_map_ids():
        _write_nt_map(src, mid)
    return src


def _write_generic_map(src: Path, filename: str, shape=(6, 6, 6)) -> None:
    """A plain-named map with no NT convention and no 'space-<X>' entity."""
    affine = np.eye(4) * 2
    affine[3, 3] = 1
    rng = np.random.default_rng(hash(filename) % 2**32)
    data = rng.random(shape).astype(np.float32) + 0.1
    nib.save(nib.Nifti1Image(data, affine), str(src / filename))


@pytest.fixture
def generic_dir_source(tmp_path):
    """A directory of plain-named maps with no detectable coordinate space."""
    src = tmp_path / "generic_maps"
    src.mkdir()
    _write_generic_map(src, "dopamine.nii.gz")
    _write_generic_map(src, "serotonin.nii.gz")
    return src


@pytest.fixture
def custom_parcellation(tmp_path):
    data = np.zeros((4, 4, 4), dtype="int16")
    data[0] = 1
    data[1] = 2
    data[2] = 3
    img = nib.Nifti1Image(data, np.diag([2.0, 2.0, 2.0, 1.0]))
    nii = tmp_path / "parc.nii.gz"
    nib.save(img, nii)
    labels = tmp_path / "labels.txt"
    labels.write_text("1 regionA\n2 regionB\n3 regionC\n")
    return nii, labels


@pytest.fixture
def table_source(tmp_path):
    path = tmp_path / "expression.tsv"
    pd.DataFrame(
        {
            "region": ["regionA", "regionB", "regionC"],
            "GENE1": [1.0, 2.0, 3.0],
        }
    ).to_csv(path, sep="\t", index=False)
    return path


def _args(**overrides) -> Namespace:
    defaults = {
        "reference_maps": None,
        "output": None,
        "connectome_path": None,
        "tractogram_path": None,
        "parcellation": None,
        "space": None,
        "no_zscore": False,
        "overwrite": False,
        "verbose_count": 0,
    }
    defaults.update(overrides)
    return Namespace(**defaults)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


class TestParser:
    def test_accepts_basic_invocation(self, tmp_path):
        d = tmp_path / "maps"
        d.mkdir()
        out = tmp_path / "out"
        parser = build_parser()
        args = parser.parse_args(
            ["prepare", "fp", "--reference-maps", str(d), "--output", str(out)]
        )
        assert args.prepare_target == "fp"
        assert args.reference_maps == [str(d)]
        assert args.output == out

    def test_reference_maps_repeatable(self, tmp_path):
        parser = build_parser()
        args = parser.parse_args(
            [
                "prepare",
                "fp",
                "--reference-maps",
                "nt",
                "--reference-maps",
                "expr.tsv",
                "--output",
                str(tmp_path / "out"),
            ]
        )
        assert args.reference_maps == ["nt", "expr.tsv"]

    def test_reference_maps_required(self):
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["prepare", "fp", "--output", "/tmp/out"])

    def test_output_required(self):
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["prepare", "fp", "--reference-maps", "nt"])

    def test_parcellation_and_options_parsed(self, tmp_path):
        parser = build_parser()
        args = parser.parse_args(
            [
                "prepare",
                "fp",
                "--reference-maps",
                "expr.tsv",
                "--parcellation",
                "atlas.nii.gz",
                "labels.txt",
                "MNI152NLin6Asym",
                "--output",
                str(tmp_path / "out"),
                "--connectome-path",
                str(tmp_path / "conn"),
                "--tractogram-path",
                str(tmp_path / "trk.tck"),
                "--no-zscore",
                "--overwrite",
                "-v",
            ]
        )
        assert args.parcellation == ["atlas.nii.gz", "labels.txt", "MNI152NLin6Asym"]
        assert args.connectome_path == tmp_path / "conn"
        assert args.tractogram_path == tmp_path / "trk.tck"
        assert args.no_zscore is True
        assert args.overwrite is True
        assert args.verbose_count == 1


# ---------------------------------------------------------------------------
# Handler: base sets
# ---------------------------------------------------------------------------


class TestBaseSets:
    def test_dir_source_builds_and_saves_set_named_by_basename(self, dir_source, tmp_path):
        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(_args(reference_maps=[str(dir_source)], output=out))
        assert rc == 0
        set_dir = out / "sets" / dir_source.name
        assert (set_dir / PROVENANCE_FILENAME).exists()
        loaded = load_set(set_dir)
        assert set(loaded.targets) == {"D1", "D23"}

    def test_base_sets_always_built_without_any_product(self, dir_source, tmp_path):
        """No --connectome-path / --tractogram-path: only the base set is built."""
        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(_args(reference_maps=[str(dir_source)], output=out))
        assert rc == 0
        set_dir = out / "sets" / dir_source.name
        assert (set_dir / PROVENANCE_FILENAME).exists()
        assert not (set_dir / FUNCTIONAL_PRODUCT_FILENAME).exists()
        assert not (set_dir / STRUCTURAL_PRODUCT_FILENAME).exists()

    def test_generic_dir_source_requires_space(self, generic_dir_source, tmp_path, capsys):
        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(
            _args(reference_maps=[str(generic_dir_source)], output=out)
        )
        assert rc == 1
        assert "--space" in capsys.readouterr().err
        assert not (out / "sets" / generic_dir_source.name / PROVENANCE_FILENAME).exists()

    def test_generic_dir_source_with_space_builds_plain_target_names(
        self, generic_dir_source, tmp_path
    ):
        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(
            _args(
                reference_maps=[str(generic_dir_source)],
                output=out,
                space="MNI152NLin6Asym",
            )
        )
        assert rc == 0
        set_dir = out / "sets" / generic_dir_source.name
        loaded = load_set(set_dir)
        assert set(loaded.targets) == {"dopamine", "serotonin"}
        assert loaded.space == "MNI152NLin6Asym"

    def test_table_source_without_parcellation_errors(self, table_source, tmp_path, capsys):
        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(_args(reference_maps=[str(table_source)], output=out))
        assert rc == 1
        assert "--parcellation" in capsys.readouterr().err
        assert not (out / "sets").exists()

    def test_table_source_with_parcellation_builds_named_by_stem(
        self, table_source, custom_parcellation, tmp_path
    ):
        nii, labels = custom_parcellation
        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(
            _args(
                reference_maps=[str(table_source)],
                parcellation=[str(nii), str(labels), "MNI152NLin6Asym"],
                output=out,
            )
        )
        assert rc == 0
        set_dir = out / "sets" / "expression"
        assert (set_dir / PROVENANCE_FILENAME).exists()
        loaded = load_set(set_dir)
        assert loaded.targets == ["GENE1"]
        assert loaded.space == "MNI152NLin6Asym"

    def test_duplicate_set_names_error(self, dir_source, tmp_path):
        # Two distinct directories that share a basename collide.
        other = tmp_path / "other_parent" / dir_source.name
        other.parent.mkdir()
        other.mkdir()
        for f in dir_source.glob("*.nii.gz"):
            (other / f.name).write_bytes(f.read_bytes())
        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(
            _args(reference_maps=[str(dir_source), str(other)], output=out)
        )
        assert rc == 1

    def test_overwrite_false_skips_existing_set(self, dir_source, tmp_path, monkeypatch):
        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(_args(reference_maps=[str(dir_source)], output=out))
        assert rc == 0

        calls = {"n": 0}
        import lacuna.prepare.fingerprint as fp_mod

        real_build = fp_mod.build_reference_set

        def counting_build(*a, **kw):
            calls["n"] += 1
            return real_build(*a, **kw)

        monkeypatch.setattr(fp_mod, "build_reference_set", counting_build)
        rc2 = run_prepare_fingerprint_cli(_args(reference_maps=[str(dir_source)], output=out))
        assert rc2 == 0
        assert calls["n"] == 0  # skipped, not rebuilt

    def test_overwrite_true_rebuilds_existing_set(self, dir_source, tmp_path, monkeypatch):
        out = tmp_path / "out"
        run_prepare_fingerprint_cli(_args(reference_maps=[str(dir_source)], output=out))

        calls = {"n": 0}
        import lacuna.prepare.fingerprint as fp_mod

        real_build = fp_mod.build_reference_set

        def counting_build(*a, **kw):
            calls["n"] += 1
            return real_build(*a, **kw)

        monkeypatch.setattr(fp_mod, "build_reference_set", counting_build)
        rc = run_prepare_fingerprint_cli(
            _args(reference_maps=[str(dir_source)], output=out, overwrite=True)
        )
        assert rc == 0
        assert calls["n"] == 1


# ---------------------------------------------------------------------------
# Handler: bundled name resolution (download monkeypatched)
# ---------------------------------------------------------------------------


class TestBundledResolution:
    def test_nt_resolves_via_monkeypatched_download(self, tmp_path, monkeypatch):
        import lacuna.prepare.fingerprint as fp_mod

        cache_dir = tmp_path / "cache" / "nt"

        def fake_ensure(cache_dir_arg, **_kw):
            cache_dir_arg = Path(cache_dir_arg)
            cache_dir_arg.mkdir(parents=True, exist_ok=True)
            for mid in _dopamine_map_ids():
                _write_nt_map(cache_dir_arg, mid)
            return cache_dir_arg

        monkeypatch.setattr(fp_mod, "default_bundled_cache_dir", lambda name: cache_dir)
        monkeypatch.setattr(fp_mod, "ensure_nt_collection", fake_ensure)

        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(_args(reference_maps=["nt"], output=out))
        assert rc == 0

        set_dir = out / "sets" / "nt"
        loaded = load_set(set_dir)
        assert loaded.domain == "neurotransmitter"
        assert set(loaded.targets) == {"D1", "D23"}


# ---------------------------------------------------------------------------
# Handler: products (build_functional_product / build_structural_product
# monkeypatched to record calls, per the plan's test list)
# ---------------------------------------------------------------------------


class TestProducts:
    def test_connectome_path_builds_functional_product(self, dir_source, tmp_path, monkeypatch):
        import lacuna.prepare.fingerprint as fp_mod

        recorded = []

        def fake_build_functional(sets, *, connectome_path, output_dir, overwrite, verbose):
            recorded.append((list(sets), connectome_path, output_dir))

        monkeypatch.setattr(fp_mod, "build_functional_product", fake_build_functional)

        out = tmp_path / "out"
        conn = tmp_path / "connectome"
        rc = run_prepare_fingerprint_cli(
            _args(reference_maps=[str(dir_source)], output=out, connectome_path=conn)
        )
        assert rc == 0
        assert len(recorded) == 1
        sets, connectome_path, output_dir = recorded[0]
        assert [s.name for s in sets] == [dir_source.name]
        assert connectome_path == conn
        assert output_dir == out

    def test_tractogram_path_builds_structural_product(self, dir_source, tmp_path, monkeypatch):
        import lacuna.prepare.fingerprint as fp_mod

        recorded = []

        def fake_build_structural(sets, *, tractogram_path, output_dir, overwrite):
            recorded.append((list(sets), tractogram_path, output_dir))

        monkeypatch.setattr(fp_mod, "build_structural_product", fake_build_structural)

        out = tmp_path / "out"
        trk = tmp_path / "tracks.tck"
        rc = run_prepare_fingerprint_cli(
            _args(reference_maps=[str(dir_source)], output=out, tractogram_path=trk)
        )
        assert rc == 0
        assert len(recorded) == 1
        sets, tractogram_path, output_dir = recorded[0]
        assert [s.name for s in sets] == [dir_source.name]
        assert tractogram_path == trk
        assert output_dir == out

    def test_neither_path_given_builds_no_products(self, dir_source, tmp_path, monkeypatch):
        import lacuna.prepare.fingerprint as fp_mod

        def fail_if_called(*_a, **_kw):
            raise AssertionError("should not be called without --connectome-path")

        monkeypatch.setattr(fp_mod, "build_functional_product", fail_if_called)
        monkeypatch.setattr(fp_mod, "build_structural_product", fail_if_called)

        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(_args(reference_maps=[str(dir_source)], output=out))
        assert rc == 0

    def test_product_skipped_when_already_exists_without_overwrite(
        self, dir_source, tmp_path, monkeypatch
    ):
        import lacuna.prepare.fingerprint as fp_mod

        out = tmp_path / "out"
        set_dir = out / "sets" / dir_source.name
        set_dir.mkdir(parents=True)
        (set_dir / FUNCTIONAL_PRODUCT_FILENAME).write_bytes(b"stub")

        def fail_if_called(*_a, **_kw):
            raise AssertionError("must not rebuild an existing product without --overwrite")

        monkeypatch.setattr(fp_mod, "build_functional_product", fail_if_called)

        rc = run_prepare_fingerprint_cli(
            _args(
                reference_maps=[str(dir_source)],
                output=out,
                connectome_path=tmp_path / "connectome",
            )
        )
        assert rc == 0
