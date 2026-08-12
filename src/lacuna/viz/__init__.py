"""Visualization layer: renderer registry, style, and report building.

Heavy dependencies (yabplot/PyVista) are imported lazily inside
renderers; importing ``lacuna.viz`` itself must stay cheap and work
without the ``lacuna[viz]`` extra installed.
"""

from lacuna.viz.errors import RendererUnavailable, VizError

__all__ = ["VizError", "RendererUnavailable"]
