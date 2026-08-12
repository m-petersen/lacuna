"""Renderer registry keyed on (data container type, view kind).

Renderers are functions ``fn(container, style, **kwargs)``. Static
renderers take ``output_path`` and return the written Path; HTML
renderers return strings; niivue renderers return config dicts. The
registry does not care — the report builder knows what it asked for.
"""

from __future__ import annotations

from collections.abc import Callable

from lacuna.viz.errors import VizError

RendererFn = Callable[..., object]

_REGISTRY: dict[tuple[type, str], RendererFn] = {}


def register(container_type: type, kind: str) -> Callable[[RendererFn], RendererFn]:
    """Register a renderer for a container type under a view kind."""

    def decorator(fn: RendererFn) -> RendererFn:
        key = (container_type, kind)
        if key in _REGISTRY:
            raise ValueError(f"Renderer already registered: {container_type.__name__}/{kind}")
        _REGISTRY[key] = fn
        return fn

    return decorator


def iter_kinds(container_type: type) -> list[str]:
    """Sorted view kinds registered for a container type."""
    return sorted(kind for (t, kind) in _REGISTRY if t is container_type)


def render(container: object, kind: str, style, **kwargs):
    """Dispatch to the renderer for ``type(container)`` and ``kind``."""
    key = (type(container), kind)
    if key not in _REGISTRY:
        available = ", ".join(iter_kinds(type(container))) or "none"
        raise VizError(
            f"No renderer '{kind}' for {type(container).__name__} (available: {available})"
        )
    return _REGISTRY[key](container, style, **kwargs)
