"""AstraFed: orbit-aware simulation of federated learning and over-the-air computation in
satellite constellations."""

__version__ = "1.1.0"

from astrafed import contact, energy, learning, link, orbits, ota, reproduce, strategies  # noqa: E402,F401
from astrafed.core.registry import available, build, get, register  # noqa: E402
from astrafed.core.result import Result  # noqa: E402
from astrafed.core.scenario import Scenario, World  # noqa: E402
from astrafed.learning.runtime import FLConfig, train  # noqa: E402

__all__ = ["Scenario", "World", "FLConfig", "train", "Result", "register", "get", "build",
           "available", "__version__"]
