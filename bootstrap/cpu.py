"""Batched NumPy, with one thread per core."""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.special import expit

from bootstrap.newton import chunks, newton


def available():
    return True


def solve(x, y, group, weights):
    with np.errstate(all="ignore"):  # a fit that fails becomes NaN. Set here because each thread has its own setting
        return newton(np, expit, x, y, group, weights)


def slopes(x, y, group, weights, batch=500_000):
    x, y, weights = (v.astype(np.float32) for v in (x, y, weights))
    with ThreadPoolExecutor(os.cpu_count()) as pool:  # numpy releases Python's lock, so threads run together
        return np.concatenate(list(pool.map(lambda w: solve(x, y, group, w), chunks(weights, len(x), batch))))
