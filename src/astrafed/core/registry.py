"""Plug-in registry.

Every swappable component registers under a *kind* and a *name*::

    @register("strategy", "fedasync")
    class FedAsync: ...

    get("strategy", "fedasync")      # -> FedAsync
    available("strategy")            # -> ["fedasync", ...]

Scenarios refer to components by name, so users can add their own without touching the core.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")

KINDS: tuple[str, ...] = (
    "constellation",
    "ground",
    "link",
    "energy",
    "compute",
    "dataset",
    "partitioner",
    "model",
    "strategy",
    "aircomp",
    "reproduction",
)

_REGISTRY: dict[str, dict[str, Any]] = {k: {} for k in KINDS}


def _check_kind(kind: str) -> None:
    if kind not in _REGISTRY:
        raise KeyError(f"unknown component kind {kind!r}; expected one of {', '.join(KINDS)}")


def register(kind: str, name: str, *, overwrite: bool = False) -> Callable[[T], T]:
    """Class/function decorator that registers a component under ``kind``/``name``."""
    _check_kind(kind)
    key = name.lower()

    def deco(obj: T) -> T:
        if key in _REGISTRY[kind] and not overwrite and _REGISTRY[kind][key] is not obj:
            raise ValueError(f"{kind} {name!r} is already registered")
        _REGISTRY[kind][key] = obj
        return obj

    return deco


def get(kind: str, name: str) -> Any:
    """Return the component registered under ``kind``/``name`` (case-insensitive)."""
    _check_kind(kind)
    try:
        return _REGISTRY[kind][name.lower()]
    except KeyError:
        opts = ", ".join(sorted(_REGISTRY[kind])) or "none registered"
        raise KeyError(f"no {kind} named {name!r} (available: {opts})") from None


def available(kind: str | None = None) -> list[str] | dict[str, list[str]]:
    """Names registered for one kind, or a ``{kind: names}`` map for all kinds."""
    if kind is None:
        return {k: sorted(v) for k, v in _REGISTRY.items()}
    _check_kind(kind)
    return sorted(_REGISTRY[kind])


def build(kind: str, spec: Any, **extra: Any) -> Any:
    """Turn a config spec into a component instance.

    ``spec`` may be an instance already, a name (``"walker_delta"``) or a dict
    ``{"name": "walker_delta", "n_sats": 24, ...}``. ``extra`` keyword arguments are passed to
    the constructor in addition to the spec's own parameters.
    """
    if isinstance(spec, str):
        return get(kind, spec)(**extra)
    if isinstance(spec, dict):
        params = dict(spec)
        try:
            name = params.pop("name")
        except KeyError:
            raise KeyError(f"{kind} spec needs a 'name' key: {spec!r}") from None
        return get(kind, name)(**params, **extra)
    return spec


def unregister(kind: str, name: str) -> None:
    """Remove a component (mainly for tests)."""
    _check_kind(kind)
    _REGISTRY[kind].pop(name.lower(), None)
