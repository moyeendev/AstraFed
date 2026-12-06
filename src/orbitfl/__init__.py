"""OrbitFL: orbit-aware simulation of federated learning and over-the-air computation in
satellite constellations."""

__version__ = "1.0.0"

from orbitfl import contact, energy, learning, link, orbits, ota, reproduce, strategies  # noqa: E402,F401
from orbitfl.core.registry import available, build, get, register  # noqa: E402
from orbitfl.core.result import Result  # noqa: E402
from orbitfl.core.scenario import Scenario, World  # noqa: E402
from orbitfl.learning.runtime import FLConfig, train  # noqa: E402

__all__ = ["Scenario", "World", "FLConfig", "train", "Result", "register", "get", "build",
           "available", "__version__"]
