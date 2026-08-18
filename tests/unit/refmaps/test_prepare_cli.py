"""Tests for `lacuna prepare ntf`: parser wiring + prepare/fingerprint.py handler.

Adapted from the CLI-shape ideas in the 010-nt-mapping branch's
``tests/unit/cli/test_prepare_ace.py`` (``Namespace``-driven handler calls,
synthetic fixtures written directly to disk) -- the CLI shape itself differs
substantially (single-source ``--reference-maps``, ROI-table + parcellation
support, bundled-name download) since this branch's ``lacuna prepare ntf``
has no ``ace``-style positional ``ntatlas_dir``/two-stage cache.
"""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from lacuna.assets.parcellations.loader import Parcellation
from lacuna.assets.parcellations.registry import ParcellationMetadata
from lacuna.cli.parser import build_parser
from lacuna.data.ntatlas import load_collection, parse_target
from lacuna.prepare.fingerprint import _resolve_parcellation, run_prepare_fingerprint_cli
from lacuna.refmaps.products import FUNCTIONAL_PRODUCT_FILENAME, STRUCTURAL_PRODUCT_FILENAME
from lacuna.refmaps.roi import build_set_from_roi_table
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
    src = tmp_path / "mymaps"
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
    src = tmp_path / "genericmaps"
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
        "atlas_name": None,
        "ntatlas_dir": None,
        "func_connectome_path": None,
        "struct_connectome_path": None,
        "parcellation": None,
        "space": None,
        "normalize": "common-support",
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
            ["prepare", "ntf", "--reference-maps", str(d), "--ntatlas-dir", str(out)]
        )
        assert args.prepare_target == "ntf"
        assert args.reference_maps == str(d)
        assert args.ntatlas_dir == out

    def test_reference_maps_is_single_valued(self, tmp_path):
        """One atlas per invocation: a repeated flag follows argparse's
        last-wins convention rather than accumulating sources."""
        parser = build_parser()
        args = parser.parse_args(
            [
                "prepare",
                "ntf",
                "--reference-maps",
                "nt",
                "--reference-maps",
                "expr.tsv",
                "--ntatlas-dir",
                str(tmp_path / "out"),
            ]
        )
        assert args.reference_maps == "expr.tsv"

    def test_reference_maps_is_optional(self):
        """Products-only mode: an existing atlas needs no source (the
        handler validates the directory instead)."""
        parser = build_parser()
        args = parser.parse_args(["prepare", "ntf", "--ntatlas-dir", "/tmp/out"])
        assert args.reference_maps is None

    def test_ntatlas_dir_required(self):
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["prepare", "ntf", "--reference-maps", "nt"])

    def test_parcellation_and_options_parsed(self, tmp_path):
        parser = build_parser()
        args = parser.parse_args(
            [
                "prepare",
                "ntf",
                "--reference-maps",
                "expr.tsv",
                "--parcellation",
                "atlas.nii.gz",
                "labels.txt",
                "MNI152NLin6Asym",
                "--ntatlas-dir",
                str(tmp_path / "out"),
                "--func-connectome-path",
                str(tmp_path / "conn"),
                "--struct-connectome-path",
                str(tmp_path / "trk.tck"),
                "--normalize",
                "own-support",
                "--overwrite",
                "-v",
            ]
        )
        assert args.parcellation == ["atlas.nii.gz", "labels.txt", "MNI152NLin6Asym"]
        assert args.func_connectome_path == tmp_path / "conn"
        assert args.struct_connectome_path == tmp_path / "trk.tck"
        assert args.normalize == "own-support"
        assert args.overwrite is True
        assert args.verbose_count == 1

    def test_atlas_name_is_single_valued(self, tmp_path):
        parser = build_parser()
        args = parser.parse_args(
            [
                "prepare",
                "ntf",
                "--reference-maps",
                "nt",
                "--atlas-name",
                "ntset",
                "--ntatlas-dir",
                str(tmp_path / "out"),
            ]
        )
        assert args.atlas_name == "ntset"


# ---------------------------------------------------------------------------
# _resolve_parcellation: bundled-name branch
# ---------------------------------------------------------------------------


class TestResolveParcellationBundled:
    def test_bundled_name_writes_index_labels_that_feed_roi_py(self, tmp_path, monkeypatch):
        """Mock load_parcellation (real bundled atlases are slow to load) and
        verify _resolve_parcellation writes an '<id> <name>' label file that
        build_set_from_roi_table's stricter parser actually accepts -- the
        registry's own on-disk label files use a different, incompatible
        one-name-per-line format (see the module docstring)."""
        import lacuna.prepare.fingerprint as fp_mod

        data = np.zeros((4, 4, 4), dtype="int16")
        data[0] = 1
        data[1] = 2
        img = nib.Nifti1Image(data, np.diag([2.0, 2.0, 2.0, 1.0]))
        fake_parc = Parcellation(
            image=img,
            labels={1: "regionA", 2: "regionB"},
            metadata=ParcellationMetadata(
                name="toy_atlas",
                description="toy",
                space="MNI152NLin6Asym",
                resolution=2.0,
            ),
        )
        monkeypatch.setattr(fp_mod, "load_parcellation", lambda name: fake_parc)

        work_dir = tmp_path / "work"
        work_dir.mkdir()
        img_path, labels_path, space, resolution = _resolve_parcellation(
            ["toy_atlas"], work_dir=work_dir
        )

        assert space == "MNI152NLin6Asym"
        assert resolution == 2.0
        assert labels_path.read_text().splitlines() == ["1 regionA", "2 regionB"]

        table = tmp_path / "expr.tsv"
        pd.DataFrame({"region": ["regionA", "regionB"], "GENE1": [1.0, 2.0]}).to_csv(
            table, sep="\t", index=False
        )
        refset = build_set_from_roi_table(
            table,
            parcellation_img=img_path,
            parcellation_labels=labels_path,
            name="t",
            space=space,
            resolution=resolution,
            normalize="none",
        )
        assert refset.targets == ["GENE1"]
        painted = np.asarray(refset.get_map("GENE1").dataobj)
        assert np.all(painted[0] == 1.0)
        assert np.all(painted[1] == 2.0)

    def test_bundled_name_unknown_raises_refmap_error(self, tmp_path, monkeypatch):
        import lacuna.prepare.fingerprint as fp_mod

        def fake_load(name):
            raise KeyError(f"Parcellation '{name}' not found in registry.")

        monkeypatch.setattr(fp_mod, "load_parcellation", fake_load)

        from lacuna.refmaps.errors import RefmapError

        with pytest.raises(RefmapError, match="not found in registry"):
            _resolve_parcellation(["nonexistent"], work_dir=tmp_path)


# ---------------------------------------------------------------------------
# Handler: base sets
# ---------------------------------------------------------------------------


class TestBaseSets:
    def test_dir_source_builds_and_saves_set_named_by_basename(self, dir_source, tmp_path):
        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(_args(reference_maps=str(dir_source), ntatlas_dir=out))
        assert rc == 0
        set_dir = out
        assert (set_dir / PROVENANCE_FILENAME).exists()
        loaded = load_set(set_dir)
        assert set(loaded.targets) == {"D1", "D23"}

    def test_base_sets_always_built_without_any_product(self, dir_source, tmp_path):
        """No --connectome-path / --tractogram-path: only the base set is built."""
        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(_args(reference_maps=str(dir_source), ntatlas_dir=out))
        assert rc == 0
        set_dir = out
        assert (set_dir / PROVENANCE_FILENAME).exists()
        assert not (set_dir / FUNCTIONAL_PRODUCT_FILENAME).exists()
        assert not (set_dir / STRUCTURAL_PRODUCT_FILENAME).exists()

    def test_generic_dir_source_requires_space(self, generic_dir_source, tmp_path, capsys):
        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(
            _args(reference_maps=str(generic_dir_source), ntatlas_dir=out)
        )
        assert rc == 1
        assert "--space" in capsys.readouterr().err
        assert not (out / PROVENANCE_FILENAME).exists()

    def test_generic_dir_source_with_space_builds_plain_target_names(
        self, generic_dir_source, tmp_path
    ):
        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(
            _args(
                reference_maps=str(generic_dir_source),
                ntatlas_dir=out,
                space="MNI152NLin6Asym",
            )
        )
        assert rc == 0
        set_dir = out
        loaded = load_set(set_dir)
        assert set(loaded.targets) == {"dopamine", "serotonin"}
        assert loaded.space == "MNI152NLin6Asym"

    def test_table_source_without_parcellation_errors(self, table_source, tmp_path, capsys):
        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(_args(reference_maps=str(table_source), ntatlas_dir=out))
        assert rc == 1
        assert "--parcellation" in capsys.readouterr().err
        assert not (out / PROVENANCE_FILENAME).exists()

    def test_table_source_with_parcellation_builds_named_by_stem(
        self, table_source, custom_parcellation, tmp_path
    ):
        nii, labels = custom_parcellation
        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(
            _args(
                reference_maps=str(table_source),
                parcellation=[str(nii), str(labels), "MNI152NLin6Asym"],
                ntatlas_dir=out,
            )
        )
        assert rc == 0
        set_dir = out
        assert (set_dir / PROVENANCE_FILENAME).exists()
        loaded = load_set(set_dir)
        assert loaded.targets == ["GENE1"]
        assert loaded.space == "MNI152NLin6Asym"

    def test_overwrite_false_skips_existing_set(self, dir_source, tmp_path, monkeypatch):
        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(_args(reference_maps=str(dir_source), ntatlas_dir=out))
        assert rc == 0

        calls = {"n": 0}
        import lacuna.prepare.fingerprint as fp_mod

        real_build = fp_mod.build_reference_set

        def counting_build(*a, **kw):
            calls["n"] += 1
            return real_build(*a, **kw)

        monkeypatch.setattr(fp_mod, "build_reference_set", counting_build)
        rc2 = run_prepare_fingerprint_cli(_args(reference_maps=str(dir_source), ntatlas_dir=out))
        assert rc2 == 0
        assert calls["n"] == 0  # skipped, not rebuilt

    def test_overwrite_true_rebuilds_existing_set(self, dir_source, tmp_path, monkeypatch):
        out = tmp_path / "out"
        run_prepare_fingerprint_cli(_args(reference_maps=str(dir_source), ntatlas_dir=out))

        calls = {"n": 0}
        import lacuna.prepare.fingerprint as fp_mod

        real_build = fp_mod.build_reference_set

        def counting_build(*a, **kw):
            calls["n"] += 1
            return real_build(*a, **kw)

        monkeypatch.setattr(fp_mod, "build_reference_set", counting_build)
        rc = run_prepare_fingerprint_cli(
            _args(reference_maps=str(dir_source), ntatlas_dir=out, overwrite=True)
        )
        assert rc == 0
        assert calls["n"] == 1

    def test_normalize_mismatch_on_reuse_warns(self, dir_source, tmp_path, capsys):
        """Reusing a set built with a different --normalize must not pass silently."""
        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(
            _args(reference_maps=str(dir_source), ntatlas_dir=out, normalize="own-support")
        )
        assert rc == 0
        capsys.readouterr()

        rc2 = run_prepare_fingerprint_cli(
            _args(reference_maps=str(dir_source), ntatlas_dir=out, normalize="common-support")
        )
        assert rc2 == 0
        captured = capsys.readouterr()
        message = captured.err + captured.out
        assert "WARNING" in message
        assert "own-support" in message  # the stored domain
        assert "common-support" in message  # the requested domain
        assert "--overwrite" in message

        # And the set on disk really is still the domain it was built with.
        assert load_set(out).metadata["normalize"] == "own-support"

    def test_normalize_match_on_reuse_is_silent(self, dir_source, tmp_path, capsys):
        out = tmp_path / "out"
        run_prepare_fingerprint_cli(
            _args(reference_maps=str(dir_source), ntatlas_dir=out, normalize="common-support")
        )
        capsys.readouterr()
        run_prepare_fingerprint_cli(
            _args(reference_maps=str(dir_source), ntatlas_dir=out, normalize="common-support")
        )
        captured = capsys.readouterr()
        assert "WARNING" not in captured.err + captured.out


# ---------------------------------------------------------------------------
# Set-name validation: the resolved set name must be a plain alphanumeric
# slug, since it becomes the 'refmap-<name>' BIDS entity in 'lacuna run ntf'
# output filenames -- '_'/'-'/'.' get truncated or misparsed by filename
# entity parsing downstream.
# ---------------------------------------------------------------------------


@pytest.fixture
def underscorey_dir_source(tmp_path):
    """A directory whose default (basename-derived) set name is invalid."""
    src = tmp_path / "my_pet_maps"
    src.mkdir()
    for mid in _dopamine_map_ids():
        _write_nt_map(src, mid)
    return src


class TestSetNameValidation:
    def test_underscorey_dir_name_errors_without_override(
        self, underscorey_dir_source, tmp_path, capsys
    ):
        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(
            _args(reference_maps=str(underscorey_dir_source), ntatlas_dir=out)
        )
        assert rc == 1
        err = capsys.readouterr().err
        assert "my_pet_maps" in err
        assert "--atlas-name" in err
        assert not (out / PROVENANCE_FILENAME).exists()

    def test_set_name_override_allows_underscorey_source(self, underscorey_dir_source, tmp_path):
        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(
            _args(
                reference_maps=str(underscorey_dir_source),
                atlas_name="petmaps",
                ntatlas_dir=out,
            )
        )
        assert rc == 0
        assert (out / PROVENANCE_FILENAME).exists()
        assert load_set(out).name == "petmaps"

    def test_set_name_override_itself_invalid_still_rejected(self, dir_source, tmp_path, capsys):
        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(
            _args(
                reference_maps=str(dir_source),
                atlas_name="not_a_slug",
                ntatlas_dir=out,
            )
        )
        assert rc == 1
        assert "not_a_slug" in capsys.readouterr().err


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
        rc = run_prepare_fingerprint_cli(_args(reference_maps="nt", ntatlas_dir=out))
        assert rc == 0

        loaded = load_set(out)
        assert loaded.domain == "neurotransmitter"
        assert set(loaded.targets) == {"D1", "D23"}

    def _monkeypatch_nt_download(self, monkeypatch, cache_dir):
        import lacuna.prepare.fingerprint as fp_mod

        def fake_ensure(cache_dir_arg, **_kw):
            cache_dir_arg = Path(cache_dir_arg)
            cache_dir_arg.mkdir(parents=True, exist_ok=True)
            for mid in _dopamine_map_ids():
                _write_nt_map(cache_dir_arg, mid)
            return cache_dir_arg

        monkeypatch.setattr(fp_mod, "default_bundled_cache_dir", lambda name: cache_dir)
        monkeypatch.setattr(fp_mod, "ensure_nt_collection", fake_ensure)

    def test_matching_space_override_accepted_for_bundled_source(self, tmp_path, monkeypatch):
        """--space threaded into build_reference_set for the bundled branch:
        NT filenames carry 'space-MNI152NLin6Asym', so a matching override
        is accepted (and the build succeeds) rather than being ignored."""
        cache_dir = tmp_path / "cache" / "nt"
        self._monkeypatch_nt_download(monkeypatch, cache_dir)

        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(
            _args(reference_maps="nt", ntatlas_dir=out, space="MNI152NLin6Asym")
        )
        assert rc == 0
        loaded = load_set(out)
        assert loaded.space == "MNI152NLin6Asym"

    def test_mismatching_space_override_errors_for_bundled_source(self, tmp_path, monkeypatch):
        """A mismatching --space now errors 'for free' via build_reference_set's
        own space_override validation against the NT filenames' entity."""
        cache_dir = tmp_path / "cache" / "nt"
        self._monkeypatch_nt_download(monkeypatch, cache_dir)

        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(
            _args(reference_maps="nt", ntatlas_dir=out, space="MNI152NLin2009cAsym")
        )
        assert rc == 1
        assert not (out / PROVENANCE_FILENAME).exists()


# ---------------------------------------------------------------------------
# Handler: --space is meaningless for table-only invocations
# ---------------------------------------------------------------------------


class TestSpaceUnusedForTableOnly:
    def test_table_only_with_space_errors(self, table_source, custom_parcellation, tmp_path):
        nii, labels = custom_parcellation
        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(
            _args(
                reference_maps=str(table_source),
                parcellation=[str(nii), str(labels), "MNI152NLin6Asym"],
                ntatlas_dir=out,
                space="MNI152NLin6Asym",
            )
        )
        assert rc == 1
        assert not (out / PROVENANCE_FILENAME).exists()

    def test_table_only_with_space_error_message_mentions_space(
        self, table_source, custom_parcellation, tmp_path, capsys
    ):
        nii, labels = custom_parcellation
        out = tmp_path / "out"
        run_prepare_fingerprint_cli(
            _args(
                reference_maps=str(table_source),
                parcellation=[str(nii), str(labels), "MNI152NLin6Asym"],
                ntatlas_dir=out,
                space="MNI152NLin6Asym",
            )
        )
        assert "--space" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Handler: products (build_functional_product / build_structural_product
# monkeypatched to record calls, per the plan's test list)
# ---------------------------------------------------------------------------


class TestProducts:
    def test_connectome_path_builds_functional_product(self, dir_source, tmp_path, monkeypatch):
        import lacuna.prepare.fingerprint as fp_mod

        recorded = []

        def fake_build_functional(refset, *, connectome_path, output_dir, overwrite, verbose):
            recorded.append((refset, connectome_path, output_dir))

        monkeypatch.setattr(fp_mod, "build_functional_product", fake_build_functional)

        out = tmp_path / "out"
        conn = tmp_path / "connectome"
        rc = run_prepare_fingerprint_cli(
            _args(reference_maps=str(dir_source), ntatlas_dir=out, func_connectome_path=conn)
        )
        assert rc == 0
        assert len(recorded) == 1
        refset, connectome_path, output_dir = recorded[0]
        assert refset.name == dir_source.name
        assert connectome_path == conn
        assert output_dir == out

    def test_tractogram_path_builds_structural_product(self, dir_source, tmp_path, monkeypatch):
        import lacuna.prepare.fingerprint as fp_mod

        recorded = []

        def fake_build_structural(refset, *, tractogram_path, output_dir, overwrite):
            recorded.append((refset, tractogram_path, output_dir))

        monkeypatch.setattr(fp_mod, "build_structural_product", fake_build_structural)

        out = tmp_path / "out"
        trk = tmp_path / "tracks.tck"
        rc = run_prepare_fingerprint_cli(
            _args(reference_maps=str(dir_source), ntatlas_dir=out, struct_connectome_path=trk)
        )
        assert rc == 0
        assert len(recorded) == 1
        refset, tractogram_path, output_dir = recorded[0]
        assert refset.name == dir_source.name
        assert tractogram_path == trk
        assert output_dir == out

    def test_neither_path_given_builds_no_products(self, dir_source, tmp_path, monkeypatch):
        import lacuna.prepare.fingerprint as fp_mod

        def fail_if_called(*_a, **_kw):
            raise AssertionError("should not be called without --connectome-path")

        monkeypatch.setattr(fp_mod, "build_functional_product", fail_if_called)
        monkeypatch.setattr(fp_mod, "build_structural_product", fail_if_called)

        out = tmp_path / "out"
        rc = run_prepare_fingerprint_cli(_args(reference_maps=str(dir_source), ntatlas_dir=out))
        assert rc == 0

    def test_product_skipped_when_already_exists_without_overwrite(
        self, dir_source, tmp_path, monkeypatch
    ):
        import lacuna.prepare.fingerprint as fp_mod

        out = tmp_path / "out"
        set_dir = out
        set_dir.mkdir(parents=True)
        (set_dir / FUNCTIONAL_PRODUCT_FILENAME).write_bytes(b"stub")

        def fail_if_called(*_a, **_kw):
            raise AssertionError("must not rebuild an existing product without --overwrite")

        monkeypatch.setattr(fp_mod, "build_functional_product", fail_if_called)

        rc = run_prepare_fingerprint_cli(
            _args(
                reference_maps=str(dir_source),
                ntatlas_dir=out,
                func_func_connectome_path=tmp_path / "connectome",
            )
        )
        assert rc == 0


# ---------------------------------------------------------------------------
# `lacuna fetch ntatlas`: download the bundled collection and build the
# maps-only atlas in one step. Products stay with `lacuna prepare ntf`.
# ---------------------------------------------------------------------------


class TestFetchNtatlas:
    def _monkeypatch_nt_download(self, monkeypatch, cache_dir):
        import lacuna.prepare.fingerprint as fp_mod

        def fake_ensure(cache_dir_arg, **_kw):
            cache_dir_arg = Path(cache_dir_arg)
            cache_dir_arg.mkdir(parents=True, exist_ok=True)
            for mid in _dopamine_map_ids():
                _write_nt_map(cache_dir_arg, mid)
            return cache_dir_arg

        monkeypatch.setattr(fp_mod, "default_bundled_cache_dir", lambda name: cache_dir)
        monkeypatch.setattr(fp_mod, "ensure_nt_collection", fake_ensure)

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

    def test_fetch_builds_flat_maps_only_atlas(self, tmp_path, monkeypatch, capsys):
        from lacuna.cli.fetch_cmd import handle_fetch_command

        self._monkeypatch_nt_download(monkeypatch, tmp_path / "cache" / "nt")
        out = tmp_path / "atlas"
        args = Namespace(
            connectome="ntatlas",
            output_dir=out,
            force=False,
            list=False,
            interactive=False,
            clean=False,
            clean_all=False,
        )
        assert handle_fetch_command(args) == 0
        assert (out / PROVENANCE_FILENAME).exists()
        assert "Next steps" not in capsys.readouterr().out
        loaded = load_set(out)
        assert loaded.name == "nt"
        assert loaded.domain == "neurotransmitter"
        # Maps only: no products were built.
        assert not (out / FUNCTIONAL_PRODUCT_FILENAME).exists()
        assert not (out / STRUCTURAL_PRODUCT_FILENAME).exists()

    def test_fetch_skips_existing_atlas_without_force(self, tmp_path, monkeypatch, capsys):
        from lacuna.cli.fetch_cmd import handle_fetch_command

        self._monkeypatch_nt_download(monkeypatch, tmp_path / "cache" / "nt")
        out = tmp_path / "atlas"
        base = Namespace(
            connectome="ntatlas",
            output_dir=out,
            force=False,
            list=False,
            interactive=False,
            clean=False,
            clean_all=False,
        )
        assert handle_fetch_command(base) == 0
        before = (out / PROVENANCE_FILENAME).stat().st_mtime_ns
        assert handle_fetch_command(base) == 0
        assert (out / PROVENANCE_FILENAME).stat().st_mtime_ns == before
        assert "--force" in capsys.readouterr().out


class TestPrepareProductsOnly:
    """--reference-maps becomes optional: pointing --output at an existing
    atlas just adds products (fetch = network, prepare = compute)."""

    def test_products_only_on_existing_atlas(self, dir_source, tmp_path, monkeypatch):
        import lacuna.prepare.fingerprint as fp_mod

        out = tmp_path / "atlas"
        rc = run_prepare_fingerprint_cli(_args(reference_maps=str(dir_source), ntatlas_dir=out))
        assert rc == 0

        recorded = []

        def fake_build_functional(refset, **kw):
            recorded.append(refset.name)

        monkeypatch.setattr(fp_mod, "build_functional_product", fake_build_functional)
        rc = run_prepare_fingerprint_cli(
            _args(reference_maps=None, ntatlas_dir=out, func_connectome_path=tmp_path / "conn")
        )
        assert rc == 0
        assert recorded == [dir_source.name]

    def test_build_only_flags_without_source_error(self, dir_source, tmp_path, capsys):
        """--atlas-name/--parcellation/--space only mean something when
        building an atlas from --reference-maps; silently ignoring them in
        products-only mode would hide a user mistake."""
        out = tmp_path / "atlas"
        rc = run_prepare_fingerprint_cli(_args(reference_maps=str(dir_source), ntatlas_dir=out))
        assert rc == 0

        rc = run_prepare_fingerprint_cli(
            _args(reference_maps=None, ntatlas_dir=out, atlas_name="other")
        )
        assert rc == 1
        err = capsys.readouterr().err
        assert "--atlas-name" in err
        assert "--reference-maps" in err

    def test_no_source_and_no_atlas_is_an_actionable_error(self, tmp_path, capsys):
        out = tmp_path / "nothing_here"
        rc = run_prepare_fingerprint_cli(
            _args(reference_maps=None, ntatlas_dir=out, func_connectome_path=tmp_path / "conn")
        )
        assert rc == 1
        err = capsys.readouterr().err
        assert "--reference-maps" in err
        assert "fetch ntatlas" in err
