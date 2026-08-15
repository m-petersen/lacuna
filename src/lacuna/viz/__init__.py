"""Visualization layer: renderer registry, style, and report building.

Every renderer runs on the core dependency set — nilearn/matplotlib for
static figures, the vendored niivue bundle for interactive panels — so
there is no optional extra to install. ``lacuna.viz.renderers`` is
imported for its side effect (registering every renderer); the renderer
modules import matplotlib/nilearn inside function bodies, so importing
``lacuna.viz`` stays cheap.
"""

import lacuna.viz.renderers  # noqa: F401  (registers all renderers)
from lacuna.viz.errors import RendererUnavailable, VizError
from lacuna.viz.registry import iter_kinds, render
from lacuna.viz.style import Style

__all__ = ["VizError", "RendererUnavailable", "Style", "render", "iter_kinds"]
