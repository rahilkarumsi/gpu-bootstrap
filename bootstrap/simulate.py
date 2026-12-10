"""Simulated data. Every number in this project comes from here."""
import numpy as np


def data(rng, groups=200, per_group=50, slope=1.0, group_effect=0.5):
    """(x, y, group): y is 0 or 1, and a random shift shared by each group makes its rows related."""
    group = np.repeat(np.arange(groups), per_group)
    x = rng.normal(size=len(group)) + rng.normal(size=groups)[group]
    z = -0.5 + slope * x + group_effect * rng.normal(size=groups)[group]
    y = (rng.random(len(group)) < 1 / (1 + np.exp(-z))).astype(float)
    return x, y, group


def resample(rng, groups, resamples):
    """Each row is one bootstrap resample: how many times each group was drawn."""
    return rng.multinomial(groups, np.full(groups, 1 / groups), size=resamples)
