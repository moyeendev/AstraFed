"""Orbits, constellations, reference frames and the Sun.

Units: kilometres, seconds and radians unless a name says otherwise (``_deg``, ``_m``).
"""

from astrafed.orbits.constants import C_KM_S, J2, MU, OMEGA_E, R_E
from astrafed.orbits.constellation import Constellation, Shell, TLEConstellation
from astrafed.orbits.frames import Epoch, elevation, geodetic_to_ecef
from astrafed.orbits.kepler import KeplerOrbits, sun_synchronous_inclination

__all__ = [
    "C_KM_S", "J2", "MU", "OMEGA_E", "R_E", "Constellation", "Shell", "TLEConstellation",
    "Epoch", "elevation", "geodetic_to_ecef", "KeplerOrbits", "sun_synchronous_inclination",
]
