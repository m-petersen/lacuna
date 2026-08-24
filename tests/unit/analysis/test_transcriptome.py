"""The transcriptomic fingerprinting analysis.

Fixture pattern mirrors ``tests/unit/reference/test_fingerprint_analysis.py``
(a tiny synthetic reference-map set) and ``tests/unit/reference/mrna/test_build.py``
(a gene set carries both a pattern map and a non-negative density map). The
export assertion follows ``tests/unit/reference/test_cli_run_ntf.py``'s
``TestEndToEndExport``, which checks the real written filename rather than
inferring it.
"""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest

from lacuna.analysis.fingerprint import Fingerprint
from lacuna.analysis.transcriptome import Transcriptome
from lacuna.core.subject_data import SubjectData
from lacuna.reference.pipelines import get_pipeline
from lacuna.reference.store import save_set
from lacuna.reference.types import ReferenceMapSet

MASK_SHAPE = (4, 4, 4)
MASK_AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])
SPACE = "MNI152NLin6Asym"
# 8 in-mask voxels: a 2x2x2 corner block.
VOXEL_COORDS = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
# The lesion covers the first four in-mask voxels (x == 0).
LESION_COORDS = VOXEL_COORDS[:4]


def _make_gene_set() -> ReferenceMapSet:
    """A tiny painted gene-set-like reference set: pattern + density maps."""
    rng = np.random.default_rng(1)
    maps = {}
    density_maps = {}
    for target in ("SetA", "SetB"):
        pattern = np.zeros(MASK_SHAPE, dtype=np.float32)
        density = np.zeros(MASK_SHAPE, dtype=np.float32)
        for (x, y, z), v in zip(VOXEL_COORDS, rng.standard_normal(len(VOXEL_COORDS)), strict=True):
            pattern[x, y, z] = v
            density[x, y, z] = abs(v)
        maps[target] = nib.Nifti1Image(pattern, MASK_AFFINE)
        density_maps[target] = nib.Nifti1Image(density, MASK_AFFINE)
    return ReferenceMapSet(
        name="mrna",
        maps=maps,
        space=SPACE,
        resolution=2.0,
        domain="transcriptomic",
        metadata={"normalize": "none"},
        density_maps=density_maps,
    )


def _lesion_subject() -> SubjectData:
    data = np.zeros(MASK_SHAPE, dtype=np.float32)
    for x, y, z in LESION_COORDS:
        data[x, y, z] = 1.0
    img = nib.Nifti1Image(data, MASK_AFFINE)
    return SubjectData(mask_img=img, space=SPACE, resolution=2.0, metadata={"subject_id": "sub-01"})


@pytest.fixture
def gene_set_dir(tmp_path):
    root = tmp_path / "gene_set"
    save_set(_make_gene_set(), root)
    return root


class TestRegistration:
    def test_tf_is_a_registered_pipeline(self):
        pipeline = get_pipeline("tf")
        assert pipeline.method == "tf"
        assert pipeline.display_name == "Transcriptomic fingerprinting"
        assert pipeline.analysis_class == "Transcriptome"
        assert pipeline.dir_flag == "--mrna-dir"
        assert pipeline.fetch_command == "lacuna fetch mrna"
        assert pipeline.prepare_command == "lacuna prepare tf"

    def test_it_reuses_the_fingerprint_lenses(self):
        assert issubclass(Transcriptome, Fingerprint)
        assert Transcriptome.pipeline_method == "tf"

    def test_its_vocabulary_follows_its_own_pipeline(self):
        """The inherited descriptor must resolve on the SUBCLASS."""
        assert Transcriptome.display_name == "Transcriptomic fingerprinting"
        assert Fingerprint.display_name == "Neurotransmitter fingerprinting"

    def test_its_errors_name_its_own_commands(self, tmp_path):
        from lacuna.reference.errors import ReferenceSetError

        with pytest.raises(ReferenceSetError) as excinfo:
            Transcriptome(refset_dir=tmp_path / "absent")
        message = str(excinfo.value)
        assert "lacuna fetch mrna" in message
        assert "--mrna-dir" in message
        assert "ntatlas" not in message


class TestMethodEntity:
    def test_outputs_are_written_as_method_tf(self, gene_set_dir, tmp_path):
        """NOT method-ntf, and following ntf's own fingerprint naming
        convention exactly: a lens-<lens> entity and a dedicated
        'fingerprint' suffix (see TestEndToEndExport in
        test_cli_run_ntf.py), not the generic atlas/parcelstats naming a
        non-fingerprint ParcelData gets. METHOD_ABBREVIATIONS falls back to
        'ntf', so this also is the assertion that catches tf outputs being
        filed as ntf."""
        from lacuna.io.bids import export_bids_derivatives

        analysis = Transcriptome(refset_dir=gene_set_dir, lenses=["focal"])
        result = analysis.run(_lesion_subject())

        output_dir = tmp_path / "output"
        export_bids_derivatives(result, output_dir)

        expected = (
            output_dir
            / "sub-01"
            / "anat"
            / "sub-01_label-lesion_method-tf_lens-focal_desc-mean_fingerprint.tsv"
        )
        assert expected.exists(), sorted(p.name for p in output_dir.rglob("*"))
        assert "method-ntf" not in expected.name
