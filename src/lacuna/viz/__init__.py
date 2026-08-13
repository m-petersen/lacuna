"""Visualization layer: renderer registry, style, and report building.

Heavy dependencies (yabplot/PyVista) are imported lazily inside
renderers; importing ``lacuna.viz`` itself must stay cheap and work
without the ``lacuna[viz]`` extra installed. ``lacuna.viz.renderers`` is
imported for its side effect (registering every renderer), but the
renderer modules themselves only import yabplot/PyVista inside function
bodies, so this stays cheap.
"""

import lacuna.viz.renderers  # noqa: F401  (registers all renderers)
from lacuna.viz.errors import RendererUnavailable, VizError
from lacuna.viz.registry import iter_kinds, render
from lacuna.viz.style import Style

__all__ = ["VizError", "RendererUnavailable", "Style", "render", "iter_kinds"]
