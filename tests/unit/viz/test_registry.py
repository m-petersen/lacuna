"""Tests for the renderer registry."""

import pytest

from lacuna.core.data_types import ParcelData, VoxelMap
from lacuna.viz.errors import VizError
from lacuna.viz.registry import iter_kinds, register, render
from lacuna.viz.style import Style


@pytest.fixture(autouse=True)
def _isolated_registry(monkeypatch):
    # tests must not pollute the global registry
    from lacuna.viz import registry

    monkeypatch.setattr(registry, "_REGISTRY", dict(registry._REGISTRY))


def _parcel(**kw):
    return ParcelData(name="p", data={"a": 1.0}, **kw)


class TestRegistry:
    def test_register_and_render(self):
        @register(ParcelData, "dummy")
        def _dummy(container, style, **kwargs):
            return f"rendered:{container.name}:{style.theme}"

        assert render(_parcel(), "dummy", Style()) == "rendered:p:light"

    def test_iter_kinds_sorted(self):
        @register(ParcelData, "zzz")
        def _z(container, style, **kwargs):
            return 1

        @register(ParcelData, "aaa")
        def _a(container, style, **kwargs):
            return 2

        kinds = iter_kinds(ParcelData)
        assert kinds.index("aaa") < kinds.index("zzz")

    def test_unknown_kind_raises_vizerror(self):
        with pytest.raises(VizError, match="dummy2"):
            render(_parcel(), "dummy2", Style())

    def test_duplicate_registration_raises(self):
        @register(ParcelData, "once")
        def _one(container, style, **kwargs):
            return 1

        with pytest.raises(ValueError, match="once"):

            @register(ParcelData, "once")
            def _two(container, style, **kwargs):
                return 2

    def test_kwargs_forwarded(self):
        @register(VoxelMap, "kw")
        def _kw(container, style, output_path=None, **kwargs):
            return output_path

        import nibabel as nib
        import numpy as np

        vm = VoxelMap(
            name="v",
            data=nib.Nifti1Image(np.zeros((2, 2, 2), dtype="float32"), np.eye(4)),
            space="MNI152NLin6Asym",
            resolution=2.0,
        )
        assert render(vm, "kw", Style(), output_path="x.png") == "x.png"
