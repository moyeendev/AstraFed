"""Learning: datasets, partitioners, NumPy models and the federated training runtime."""

from astrafed.learning import data, models, partition  # noqa: F401  (registers components)
from astrafed.learning.data import Dataset

__all__ = ["Dataset"]
