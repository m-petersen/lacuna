"""Map lacuna atlas names/labels onto yabplot's atlas vocabulary.

Only mapped atlases get 3-D parcel surfaces; everything else degrades
to table views (UnsupportedAtlas is caught by the report builder and
turned into a note). Custom cortical atlases additionally require
Connectome Workbench (yabplot constraint) — out of v1 scope.

Investigated mappings (yabplot 0.5.1):

* Schaefer 7-network variants (100/200/400/1000 parcels): lacuna's
  region labels (``7Networks_LH_Vis_1`` ...) are byte-identical to
  yabplot's ``schaefer{N}`` cortical region names, so the transform is
  the identity.
* Tian 2020 scale S1 (16 parcels): lacuna's labels (``HIP-rh`` ...)
  match yabplot's ``tian2020_s1`` subcortical region names exactly
  (ordering differs, which is irrelevant for dict-keyed data).

Deliberately unmapped:

* Schaefer 17-network variants — yabplot only ships the 7-network
  labels; ``17Networks_*`` names do not exist in its region lists.
* Tian scales S2–S4 (32/50/54 parcels) — yabplot only ships S1.
* Combined Schaefer+Tian parcellations — no single yabplot atlas
  covers cortex and subcortex together.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from lacuna.viz.errors import RendererUnavailable


class UnsupportedAtlas(RendererUnavailable):
    """No yabplot mapping for this lacuna atlas."""


@dataclass(frozen=True)
class AtlasMapping:
    """How one lacuna atlas maps onto yabplot's vocabulary.

    Attributes
    ----------
    yabplot_atlas:
        Token accepted by yabplot (e.g. ``plot_cortical(atlas=...)``).
    category:
        yabplot resource category: ``"cortical"`` (plot_cortical) or
        ``"subcortical"`` (plot_subcortical).
    transform:
        Maps a lacuna region label to the corresponding yabplot region
        name.
    """

    yabplot_atlas: str
    category: Literal["cortical", "subcortical"]
    transform: Callable[[str], str]


def _identity(label: str) -> str:
    return label


_MAPPINGS: dict[str, AtlasMapping] = {
    "schaefer2018parcels100networks7": AtlasMapping("schaefer100", "cortical", _identity),
    "schaefer2018parcels200networks7": AtlasMapping("schaefer200", "cortical", _identity),
    "schaefer2018parcels400networks7": AtlasMapping("schaefer400", "cortical", _identity),
    "schaefer2018parcels1000networks7": AtlasMapping("schaefer1000", "cortical", _identity),
    "tian2020parcels16": AtlasMapping("tian2020_s1", "subcortical", _identity),
}


def supported_atlases() -> list[str]:
    """Lacuna atlas names that have a yabplot surface mapping."""
    return sorted(_MAPPINGS)


def resolve(atlas_name: str) -> AtlasMapping:
    """Return the yabplot mapping for a lacuna atlas name.

    Raises
    ------
    UnsupportedAtlas
        If the atlas has no yabplot equivalent; the report builder
        catches this and degrades to a table view.
    """
    try:
        return _MAPPINGS[atlas_name]
    except KeyError:
        raise UnsupportedAtlas(
            f"No yabplot mapping for atlas '{atlas_name}' "
            f"(supported: {', '.join(supported_atlases()) or 'none'}); "
            f"parcel figures degrade to table view."
        ) from None
