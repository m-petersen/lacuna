"""Renderers for Tractogram containers.

- "niivue": pure config dict for an embedded interactive viewer that
  loads the ``.tck`` file as a niivue mesh over the MNI T1 underlay.
  The vendored niivue 0.45 bundle ships a TCK mesh loader
  (``NVMeshLoaders.readTCK``; ``TCK`` is in its ``MESH_EXTENSIONS``),
  dispatched from the mesh name/url extension by ``nv.loadMeshes``.
"""

from __future__ import annotations

from pathlib import Path

from lacuna.core.data_types import Tractogram
from lacuna.viz.registry import register
from lacuna.viz.style import Style


@register(Tractogram, "niivue")
def render_niivue(
    container: Tractogram,
    style: Style,
    *,
    data_ref: str,
    bg_ref: str | None = None,
) -> dict:
    """Config for an embedded niivue viewer. Pure — writes nothing.

    ``data_ref`` is the URL the report will use for the ``.tck`` file
    (reference mode only — streamlines are never embedded as data URIs).
    ``bg_ref``, if given, is the MNI T1 anatomical underlay volume. The
    mesh name keeps the ``.tck`` extension: niivue sniffs the loader
    from ``getFileExt(name || url)`` and the NAME wins.
    """
    volumes = []
    if bg_ref:
        volumes.append(
            {
                "url": bg_ref,
                "name": "mni_t1_brain.nii.gz",
                "colormap": "gray",
                "opacity": 1.0,
            }
        )
    mesh_name = Path(container.tractogram_path).name
    if not mesh_name.endswith(".tck"):
        mesh_name = f"{mesh_name}.tck"
    return {
        "volumes": volumes,
        "meshes": [{"url": data_ref, "name": mesh_name}],
        "semantic": "tractogram",
    }
