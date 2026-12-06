"""Results container: arrays plus the exact config and versions that made them."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class Result:
    config: dict[str, Any]
    arrays: dict[str, np.ndarray]
    meta: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> np.ndarray:
        return self.arrays[key]

    def __contains__(self, key: str) -> bool:
        return key in self.arrays

    def save(self, path: str | Path) -> tuple[Path, Path]:
        """Write ``<path>.npz`` (arrays) and ``<path>.json`` (config + meta)."""
        npz, js = _paths(path)
        npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(npz, **self.arrays)  # type: ignore[arg-type]
        js.write_text(json.dumps({"config": self.config, "meta": self.meta}, indent=2, default=_plain))
        return npz, js

    @classmethod
    def load(cls, path: str | Path) -> Result:
        npz, js = _paths(path)
        with np.load(npz) as z:
            arrays = {k: z[k] for k in z.files}
        info = json.loads(js.read_text())
        return cls(config=info["config"], arrays=arrays, meta=info.get("meta", {}))


def _paths(path: str | Path) -> tuple[Path, Path]:
    """``.npz`` and ``.json`` paths for a stem; dots inside the name (``aircomp_0.1ppm``) are kept."""
    p = Path(path)
    name = p.name[: -len(p.suffix)] if p.suffix in {".npz", ".json"} else p.name
    return p.with_name(name + ".npz"), p.with_name(name + ".json")


def _plain(x: Any) -> Any:
    """JSON fallback for NumPy scalars and arrays."""
    if hasattr(x, "tolist"):
        return x.tolist()
    raise TypeError(f"cannot serialise {type(x).__name__}")
