"""Ground sites: ground stations (gateways to the parameter server) and device clusters."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from astrafed.core.registry import register
from astrafed.orbits.constants import R_E
from astrafed.orbits.frames import geodetic_to_ecef

#: A few well-spread sites for examples; any (lat, lon) can be given instead.
PRESETS: dict[str, tuple[float, float]] = {
    "svalbard": (78.23, 15.41),
    "bremen": (53.08, 8.80),
    "fairbanks": (64.84, -147.72),
    "singapore": (1.35, 103.82),
    "santiago": (-33.45, -70.67),
    "hartebeesthoek": (-25.89, 27.69),
    "perth": (-31.95, 115.86),
    "khulna": (22.85, 89.54),
    "mcmurdo": (-77.85, 166.67),
    "hawaii": (19.82, -155.47),
    "kiruna": (67.86, 20.96),
    "punta_arenas": (-53.16, -70.91),
}


@dataclass
class GroundSites:
    """Named sites on the spherical Earth with a per-site minimum elevation (deg)."""

    names: list[str]
    lat_deg: np.ndarray
    lon_deg: np.ndarray
    alt_km: np.ndarray
    min_elev_deg: np.ndarray
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.names)
        self.lat_deg, self.lon_deg, self.alt_km, self.min_elev_deg = (
            np.broadcast_to(np.asarray(x, float), (n,)).copy()
            for x in (self.lat_deg, self.lon_deg, self.alt_km, self.min_elev_deg))

    def __len__(self) -> int:
        return len(self.names)

    @property
    def ecef(self) -> np.ndarray:
        return geodetic_to_ecef(self.lat_deg, self.lon_deg, self.alt_km)


@register("ground", "stations")
def stations(sites: list, min_elev_deg: float = 10.0) -> GroundSites:
    """Ground stations from preset names or ``[name, lat, lon]`` / ``{name, lat, lon}`` entries."""
    names, lat, lon = [], [], []
    for s in sites:
        if isinstance(s, str):
            la, lo = PRESETS[s.lower()]
            names.append(s.lower())
        elif isinstance(s, dict):
            names.append(s.get("name", f"gs{len(names)}"))
            la, lo = s["lat"], s["lon"]
        else:
            nm, la, lo = s
            names.append(nm)
        lat.append(la)
        lon.append(lo)
    return GroundSites(names, np.array(lat), np.array(lon), 0.0, min_elev_deg)


@register("ground", "clusters")
def clusters(centers: list, devices_per_cluster: int | list[int] = 20, radius_km: float = 50.0,
             min_elev_deg: float = 20.0, seed: int = 0) -> GroundSites:
    """Clusters of ground devices around centre sites.

    The returned sites are the cluster centres (they define the satellite passes). The device
    positions, uniform in a disc of ``radius_km`` around each centre, are kept in
    ``meta["devices"]`` as a list of ``(lat_deg, lon_deg)`` arrays and give each device its own
    range, elevation and Doppler during a pass.
    """
    base = stations(centers, min_elev_deg)
    counts = np.broadcast_to(np.asarray(devices_per_cluster, int), (len(base),))
    rng = np.random.default_rng(seed)
    devs = []
    for la, lo, k in zip(base.lat_deg, base.lon_deg, counts):
        rr = radius_km * np.sqrt(rng.random(k))
        th = 2 * np.pi * rng.random(k)
        dlat = np.rad2deg(rr * np.cos(th) / R_E)
        dlon = np.rad2deg(rr * np.sin(th) / (R_E * np.cos(np.deg2rad(la))))
        devs.append((la + dlat, lo + dlon))
    base.meta["devices"] = devs
    base.meta["radius_km"] = radius_km
    return base
