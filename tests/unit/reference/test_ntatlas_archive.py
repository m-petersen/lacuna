"""The prepared ntatlas as OSF archives: what is packaged, and fetching it."""

from __future__ import annotations

import shutil
import zipfile
from argparse import Namespace
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from lacuna.reference import ntatlas_archive as na
from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.products import (
    FUNCTIONAL_PRODUCT_FILENAME,
    STRUCTURAL_PRODUCT_FILENAME,
    diversity_map_path,
)
from lacuna.reference.store import PROVENANCE_FILENAME, load_set, save_set
from lacuna.reference.types import ReferenceMapSet

AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])
TARGETS = ("D1", "SERT")


def _img(seed: int) -> nib.Nifti1Image:
    rng = np.random.default_rng(seed)
    return nib.Nifti1Image(rng.standard_normal((5, 5, 5)).astype(np.float32), AFFINE)


def _prepared_source(set_dir: Path, name: str) -> Path:
    """A source as 'prepare ntp --func-connectome-path' leaves it, plus the
    clutter that must not ship."""
    refset = ReferenceMapSet(
        name=name,
        maps={t: _img(i) for i, t in enumerate(TARGETS)},
        space="MNI152NLin6Asym",
        resolution=2.0,
        domain="neurotransmitter",
    )
    save_set(refset, set_dir)
    for i, t in enumerate(TARGETS):
        nib.save(_img(10 + i), set_dir / f"target-{t}_lens-functional_networkmap.nii.gz")
    for lens in ("focal", "functional"):
        nib.save(_img(20), diversity_map_path(set_dir, lens))
    (set_dir / FUNCTIONAL_PRODUCT_FILENAME).write_bytes(b"h5")
    (set_dir / "report.html").write_text("<html></html>")
    # must not ship: tractogram-bound product, raw AHBA download
    (set_dir / STRUCTURAL_PRODUCT_FILENAME).write_bytes(b"h5")
    (set_dir / "cortical_table.csv.gz").write_bytes(b"x")
    return set_dir


def _maps_only_source(set_dir: Path, name: str, seed_offset: int = 0) -> Path:
    """A source as build_bundled_ntatlas leaves it: the input maps only."""
    refset = ReferenceMapSet(
        name=name,
        maps={t: _img(i + seed_offset) for i, t in enumerate(TARGETS)},
        space="MNI152NLin6Asym",
        resolution=2.0,
        domain="neurotransmitter",
    )
    save_set(refset, set_dir)
    return set_dir


class TestArchiveMembers:
    def test_ships_the_network_maps_only(self, tmp_path):
        set_dir = _prepared_source(tmp_path / "pet", "pet")
        names = {p.name for p in na.archive_members(set_dir)}
        assert names == {
            "target-D1_lens-functional_networkmap.nii.gz",
            "target-SERT_lens-functional_networkmap.nii.gz",
            "lens-functional_desc-diversity_map.nii.gz",
        }

    def test_the_archive_holds_no_input_maps(self, tmp_path):
        set_dir = _prepared_source(tmp_path / "pet", "pet")
        archive = na.write_archive(set_dir, tmp_path / "pet.zip")
        with zipfile.ZipFile(archive) as zf:
            names = set(zf.namelist())
        assert na.INPUTS_FILENAME in names
        assert not names & {
            PROVENANCE_FILENAME,
            "D1.nii.gz",
            "SERT.nii.gz",
            FUNCTIONAL_PRODUCT_FILENAME,
            STRUCTURAL_PRODUCT_FILENAME,
            "report.html",
            "lens-focal_desc-diversity_map.nii.gz",
        }

    def test_a_missing_network_map_is_refused(self, tmp_path):
        set_dir = _prepared_source(tmp_path / "pet", "pet")
        (set_dir / "target-D1_lens-functional_networkmap.nii.gz").unlink()
        with pytest.raises(ReferenceSetError, match="target-D1_lens-functional_networkmap"):
            na.archive_members(set_dir)


@pytest.fixture
def published(tmp_path, monkeypatch):
    """Both archives 'on OSF': pooch.retrieve copies them from a local dir."""
    remote = tmp_path / "osf"
    registry = {}
    for source in na.BUNDLED_NT_SOURCES:
        set_dir = _prepared_source(tmp_path / "build" / source, source)
        archive = na.write_archive(set_dir, remote / f"ntatlas-{source}.zip")
        registry[source] = na.NtatlasArchive(
            source=source,
            url=f"https://osf.io/{source}/download",
            sha256=na.sha256_of(archive),
            size_bytes=archive.stat().st_size,
        )
    monkeypatch.setattr(na, "NTATLAS_ARCHIVES", registry)

    import lacuna.prepare.profiling as prep

    def fake_build(output_dir, *, sources, overwrite=False, **_kw):
        for source in sources:
            set_dir = Path(output_dir) / source
            if overwrite or not (set_dir / PROVENANCE_FILENAME).exists():
                _maps_only_source(set_dir, source, seed_offset=build_seed["offset"])
        return Path(output_dir)

    build_seed = {"offset": 0}
    monkeypatch.setattr(prep, "build_bundled_ntatlas", fake_build)

    calls = []

    def fake_retrieve(*, url, known_hash, fname, path, progressbar):
        calls.append(url)
        source = url.split("/")[-2]
        assert known_hash == f"sha256:{registry[source].sha256}"
        dest = Path(path) / fname
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(remote / f"ntatlas-{source}.zip", dest)
        return str(dest)

    import pooch

    monkeypatch.setattr(pooch, "retrieve", fake_retrieve)
    return Namespace(calls=calls, build_seed=build_seed)


class TestFetch:
    def test_fetch_unpacks_one_set_per_source(self, tmp_path, published):
        out = tmp_path / "ntatlas"
        na.fetch_ntatlas(out)
        for source in na.BUNDLED_NT_SOURCES:
            assert load_set(out / source).name == source
            assert (out / source / "target-D1_lens-functional_networkmap.nii.gz").exists()
            assert diversity_map_path(out / source, "focal").exists()
            assert diversity_map_path(out / source, "functional").exists()
            assert not (out / source / na.INPUTS_FILENAME).exists()
        # the downloaded zips and staging dirs are removed after unpacking
        assert sorted(p.name for p in out.iterdir()) == sorted(na.BUNDLED_NT_SOURCES)

    def test_network_maps_from_other_inputs_are_refused(self, tmp_path, published):
        published.build_seed["offset"] = 7  # the local build differs
        out = tmp_path / "ntatlas"
        with pytest.raises(ReferenceSetError, match="D1: different values"):
            na.fetch_ntatlas(out, sources=["pet"])
        assert not (out / "pet" / "target-D1_lens-functional_networkmap.nii.gz").exists()

    def test_existing_sources_are_kept_without_force(self, tmp_path, published, capsys):
        out = tmp_path / "ntatlas"
        na.fetch_ntatlas(out)
        na.fetch_ntatlas(out)
        assert len(published.calls) == 2
        assert "--force" in capsys.readouterr().out
        na.fetch_ntatlas(out, force=True)
        assert len(published.calls) == 4

    def test_the_fetched_atlas_runs_the_functional_lens(self, tmp_path, published):
        from lacuna.analysis.profiling import Profiling

        out = tmp_path / "ntatlas"
        na.fetch_ntatlas(out)
        analysis = Profiling(refset_dir=out, sources=["mrna"])
        assert analysis._lenses_by_set == {"mrna": ["focal", "functional"]}

    def test_cli_fetch_ntatlas(self, tmp_path, published):
        from lacuna.cli.fetch_cmd import handle_fetch_command

        out = tmp_path / "ntatlas"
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
        assert (out / "pet" / PROVENANCE_FILENAME).exists()

    def test_an_archive_with_paths_is_refused(self, tmp_path):
        bad = tmp_path / "bad.zip"
        with zipfile.ZipFile(bad, "w") as zf:
            zf.writestr("../evil.txt", "x")
        with pytest.raises(ReferenceSetError, match="unexpected member"):
            na._safe_extract(bad, tmp_path / "dest")
        assert not (tmp_path / "evil.txt").exists()


def test_every_source_has_a_published_archive():
    assert set(na.NTATLAS_ARCHIVES) == set(na.BUNDLED_NT_SOURCES)


def test_registry_entries_are_pinned():
    for source, archive in na.NTATLAS_ARCHIVES.items():
        assert archive.source == source
        assert archive.url.startswith("https://osf.io/")
        assert len(archive.sha256) == 64
        assert archive.size_bytes > 0


@pytest.mark.slow
@pytest.mark.requires_network
@pytest.mark.parametrize("source", sorted(na.NTATLAS_ARCHIVES))
def test_published_archive_downloads_and_loads(tmp_path, source):
    """Upstream-drift canary: the OSF file still exists, still hashes right,
    and still unpacks into a loadable set. Opt-in (--run-network)."""
    out = tmp_path / "ntatlas"
    na.fetch_ntatlas(out, sources=[source])
    assert load_set(out / source).domain == "neurotransmitter"


def test_package_script_writes_archives_and_manifest(tmp_path, monkeypatch):
    """tools/package_ntatlas.py with the build and the GSP1000 step stubbed:
    the manifest's hashes must match the archives it wrote."""
    import importlib.util
    import json

    script = Path(__file__).parents[3] / "tools" / "package_ntatlas.py"
    spec = importlib.util.spec_from_file_location("package_ntatlas", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def fake_build(work_dir, **_kw):
        for source in na.BUNDLED_NT_SOURCES:
            _prepared_source(Path(work_dir) / source, source)

    monkeypatch.setattr(module, "build_bundled_ntatlas", fake_build)
    monkeypatch.setattr(module, "lacuna_main", lambda argv: 0)

    work, out = tmp_path / "work", tmp_path / "upload"
    code = module.main(
        [
            "--func-connectome-path",
            str(tmp_path / "gsp1000"),
            "--work-dir",
            str(work),
            "--out-dir",
            str(out),
        ]
    )
    assert code == 0
    manifest = json.loads((out / "ntatlas_manifest.json").read_text())
    for source in na.BUNDLED_NT_SOURCES:
        entry = manifest["archives"][source]
        archive = out / entry["filename"]
        assert entry["sha256"] == na.sha256_of(archive)
        assert entry["size_bytes"] == archive.stat().st_size
        assert entry["targets"] == list(TARGETS)
