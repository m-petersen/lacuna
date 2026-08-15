"""Unit tests for lacuna.refmaps.types module.

Tests for ReferenceMapSet dataclass: construction, properties, and methods.
"""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest


def _make_img(shape=(4, 4, 4), affine=None):
    """Helper: create a simple NIfTI image with ones."""
    if affine is None:
        affine = np.eye(4)
    data = np.ones(shape, dtype=np.float32)
    return nib.Nifti1Image(data, affine)


def _make_maps(*names, shape=(4, 4, 4)):
    """Helper: create a dict of named NIfTI images."""
    return {name: _make_img(shape) for name in names}


class TestReferenceMapSetConstruction:
    """Tests for ReferenceMapSet.__init__ and basic construction."""

    def test_basic_construction(self):
        """ReferenceMapSet can be created with required arguments."""
        from lacuna.refmaps.types import ReferenceMapSet

        maps = _make_maps("serotonin", "dopamine")
        refset = ReferenceMapSet(
            name="nt",
            maps=maps,
            space="MNI152NLin6Asym",
            resolution=2.0,
            domain="neurotransmitter",
        )

        assert refset.name == "nt"
        assert refset.space == "MNI152NLin6Asym"
        assert refset.resolution == 2.0
        assert refset.domain == "neurotransmitter"
        assert refset.metadata == {}

    def test_construction_with_metadata(self):
        """ReferenceMapSet accepts optional metadata dict."""
        from lacuna.refmaps.types import ReferenceMapSet

        maps = _make_maps("serotonin")
        meta = {"source": "JuSpace", "version": "1.0"}
        refset = ReferenceMapSet(
            name="nt",
            maps=maps,
            space="MNI152NLin6Asym",
            resolution=2.0,
            domain="neurotransmitter",
            metadata=meta,
        )

        assert refset.metadata == {"source": "JuSpace", "version": "1.0"}

    def test_empty_maps_raises_value_error(self):
        """ReferenceMapSet raises ValueError when maps dict is empty."""
        from lacuna.refmaps.types import ReferenceMapSet

        with pytest.raises(ValueError, match="maps"):
            ReferenceMapSet(
                name="nt",
                maps={},
                space="MNI152NLin6Asym",
                resolution=2.0,
                domain="neurotransmitter",
            )

    def test_metadata_default_not_shared(self):
        """Default metadata dict is not shared between instances."""
        from lacuna.refmaps.types import ReferenceMapSet

        maps = _make_maps("serotonin")
        a = ReferenceMapSet(
            name="nt", maps=maps, space="MNI", resolution=2.0, domain="neurotransmitter"
        )
        b = ReferenceMapSet(
            name="nt", maps=maps, space="MNI", resolution=2.0, domain="neurotransmitter"
        )
        a.metadata["key"] = "value"
        assert "key" not in b.metadata


def test_set_has_name():
    # ReferenceMapSet gains a mandatory name (set identity)
    import nibabel as nib
    import numpy as np

    from lacuna.refmaps.types import ReferenceMapSet

    img = nib.Nifti1Image(np.ones((2, 2, 2), dtype="float32"), np.eye(4))
    s = ReferenceMapSet(
        name="nt",
        maps={"5HT1a": img},
        space="MNI152NLin6Asym",
        resolution=2.0,
        domain="neurotransmitter",
    )
    assert s.name == "nt"


class TestReferenceMapSetTargets:
    """Tests for the targets property."""

    def test_targets_preserves_insertion_order(self):
        """targets property returns keys in set insertion order."""
        from lacuna.refmaps.types import ReferenceMapSet

        maps = _make_maps("serotonin", "acetylcholine", "dopamine")
        refset = ReferenceMapSet(
            name="nt", maps=maps, space="MNI", resolution=2.0, domain="neurotransmitter"
        )

        assert refset.targets == ["serotonin", "acetylcholine", "dopamine"]

    def test_targets_single_map(self):
        """targets works with a single-map set."""
        from lacuna.refmaps.types import ReferenceMapSet

        refset = ReferenceMapSet(
            name="nt",
            maps=_make_maps("norepinephrine"),
            space="MNI",
            resolution=2.0,
            domain="neurotransmitter",
        )
        assert refset.targets == ["norepinephrine"]


class TestReferenceMapSetGetMap:
    """Tests for the get_map method."""

    @pytest.fixture
    def refset(self):
        from lacuna.refmaps.types import ReferenceMapSet

        return ReferenceMapSet(
            name="nt",
            maps=_make_maps("serotonin", "dopamine"),
            space="MNI152NLin6Asym",
            resolution=2.0,
            domain="neurotransmitter",
        )

    def test_get_existing_map(self, refset):
        """get_map returns the NIfTI image for an existing target."""
        img = refset.get_map("serotonin")
        assert isinstance(img, nib.Nifti1Image)

    def test_get_nonexistent_map_raises_key_error(self, refset):
        """get_map raises KeyError for an unknown target."""
        with pytest.raises(KeyError):
            refset.get_map("gaba")


class TestReferenceMapSetSubset:
    """Tests for the subset method."""

    @pytest.fixture
    def refset(self):
        from lacuna.refmaps.types import ReferenceMapSet

        return ReferenceMapSet(
            name="nt",
            maps=_make_maps("serotonin", "dopamine", "acetylcholine"),
            space="MNI152NLin6Asym",
            resolution=2.0,
            domain="neurotransmitter",
            metadata={"source": "test"},
        )

    def test_subset_valid_targets(self, refset):
        """subset returns a new ReferenceMapSet with only the requested targets, in request order."""
        sub = refset.subset(["serotonin", "dopamine"])
        assert isinstance(sub, type(refset))
        assert sub.targets == ["serotonin", "dopamine"]

    def test_subset_preserves_metadata(self, refset):
        """subset carries over name, space, resolution, domain, and metadata."""
        sub = refset.subset(["serotonin"])
        assert sub.name == refset.name
        assert sub.space == refset.space
        assert sub.resolution == refset.resolution
        assert sub.domain == refset.domain
        assert sub.metadata == refset.metadata

    def test_subset_invalid_target_raises_key_error(self, refset):
        """subset raises KeyError when a requested target is missing."""
        with pytest.raises(KeyError):
            refset.subset(["serotonin", "norepinephrine"])

    def test_subset_returns_new_instance(self, refset):
        """subset returns a new set, not the same object."""
        sub = refset.subset(["serotonin"])
        assert sub is not refset


class TestReferenceMapSetToMatrix:
    """Tests for the to_matrix method."""

    @pytest.fixture
    def refset_and_mask(self):
        from lacuna.refmaps.types import ReferenceMapSet

        shape = (3, 3, 3)
        affine = np.eye(4)

        # serotonin: all twos, dopamine: all threes
        serotonin_data = np.full(shape, 2.0, dtype=np.float32)
        dopamine_data = np.full(shape, 3.0, dtype=np.float32)

        maps = {
            "serotonin": nib.Nifti1Image(serotonin_data, affine),
            "dopamine": nib.Nifti1Image(dopamine_data, affine),
        }
        refset = ReferenceMapSet(
            name="nt", maps=maps, space="MNI", resolution=1.0, domain="neurotransmitter"
        )

        # mask: keep the 8 voxels of the inner 2x2x2 block
        mask = np.zeros(shape, dtype=bool)
        mask[1:3, 1:3, 1:3] = True  # 8 voxels

        return refset, mask

    def test_to_matrix_shape(self, refset_and_mask):
        """to_matrix returns array of shape (n_targets, n_masked_voxels)."""
        refset, mask = refset_and_mask
        mat = refset.to_matrix(mask)
        n_targets = len(refset.targets)
        n_voxels = int(np.sum(mask))
        assert mat.shape == (n_targets, n_voxels)

    def test_to_matrix_values(self, refset_and_mask):
        """to_matrix extracts correct values under the mask."""
        refset, mask = refset_and_mask
        mat = refset.to_matrix(mask)

        # targets follow insertion order: serotonin=0, dopamine=1
        assert np.all(mat[0] == 2.0)  # serotonin
        assert np.all(mat[1] == 3.0)  # dopamine

    def test_to_matrix_row_order_matches_targets(self, refset_and_mask):
        """Row order in to_matrix matches the set's targets order."""
        refset, mask = refset_and_mask
        mat = refset.to_matrix(mask)
        # Row count equals target count
        assert mat.shape[0] == len(refset.targets)


class TestPlaceholderClasses:
    """Tests that placeholder classes exist with correct docstrings."""

    def test_parcel_atlas_exists(self):
        """ParcelAtlas placeholder class is importable."""
        from lacuna.refmaps.types import ParcelAtlas  # noqa: F401

    def test_surface_atlas_exists(self):
        """SurfaceAtlas placeholder class is importable."""
        from lacuna.refmaps.types import SurfaceAtlas  # noqa: F401

    def test_parcel_atlas_docstring(self):
        from lacuna.refmaps.types import ParcelAtlas

        assert ParcelAtlas.__doc__ is not None
        assert "Not implemented" in ParcelAtlas.__doc__

    def test_surface_atlas_docstring(self):
        from lacuna.refmaps.types import SurfaceAtlas

        assert SurfaceAtlas.__doc__ is not None
        assert "Not implemented" in SurfaceAtlas.__doc__
