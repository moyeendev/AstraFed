"""Splitting a training set across devices. Each partitioner is called as
``part(labels, K, rng) -> list of K index arrays``."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from astrafed.core.registry import register


@register("partitioner", "iid")
@dataclass
class IID:
    """Random equal shares (Zhu et al.: 60000 MNIST samples into 200 shares)."""

    def __call__(self, labels, K, rng, groups=None):
        return [np.sort(s) for s in np.array_split(rng.permutation(len(labels)), K)]


@register("partitioner", "shards")
@dataclass
class Shards:
    """Sort by label, cut into ``K * shards_per_device`` shards, give each device that many
    (McMahan et al.; Zhu et al. use 400 shards of 150 for 200 devices)."""

    shards_per_device: int = 2

    def __call__(self, labels, K, rng, groups=None):
        order = np.argsort(labels, kind="stable")
        shards = np.array_split(order, K * self.shards_per_device)
        pick = rng.permutation(len(shards))
        return [np.sort(np.concatenate([shards[j] for j in
                                        pick[k * self.shards_per_device:(k + 1) * self.shards_per_device]]))
                for k in range(K)]


@register("partitioner", "dirichlet")
@dataclass
class Dirichlet:
    """Label-Dirichlet(alpha) non-IID split; resamples until every device has ``min_size``."""

    alpha: float = 0.5
    min_size: int = 10

    def __call__(self, labels, K, rng, groups=None):
        classes = np.unique(labels)
        for _ in range(1000):
            idx: list[list[int]] = [[] for _ in range(K)]
            for c in classes:
                ic = rng.permutation(np.flatnonzero(labels == c))
                cuts = (np.cumsum(rng.dirichlet(self.alpha * np.ones(K))) * len(ic)).astype(int)[:-1]
                for k, part in enumerate(np.split(ic, cuts)):
                    idx[k].extend(part.tolist())
            if min(len(i) for i in idx) >= self.min_size:
                return [np.sort(np.asarray(i, dtype=np.int64)) for i in idx]
        raise RuntimeError("Dirichlet split: could not satisfy min_size; lower it or raise alpha")


@register("partitioner", "grouped")
@dataclass
class Grouped:
    """Label skew shared within groups: a Dirichlet(alpha) split across groups (e.g. orbital
    planes or ground clusters), then an IID split inside each group. Clients of one group see the
    same label mix, as satellites of one plane image similar regions."""

    alpha: float = 0.5
    min_size: int = 10

    def __call__(self, labels, K, rng, groups=None):
        if groups is None:
            return Dirichlet(self.alpha, self.min_size)(labels, K, rng)
        groups = np.asarray(groups)
        gids = np.unique(groups)
        per_group = Dirichlet(self.alpha, self.min_size * 2)(labels, len(gids), rng)
        out: list[np.ndarray] = [np.zeros(0, np.int64)] * K
        for g, idx in zip(gids, per_group):
            members = np.flatnonzero(groups == g)
            for k, part in zip(members, np.array_split(rng.permutation(idx), len(members))):
                out[k] = np.sort(part)
        return out
