"""Batched on an NVIDIA GPU with CUDA. NOT WRITTEN YET.

To add it: write `slopes`, then make `available` return True when a CUDA GPU is present.
The tests and the benchmark pick it up from there.

slopes(x, y, group, weights, batch)
    x        rows             float64
    y        rows             float64, 0 or 1
    group    rows             int64, from 0 to groups - 1
    weights  resamples x groups, int64
    batch    the most numbers (resamples x rows) to work on at once
    returns  one float32 slope per resample, NaN where the fit did not converge
"""


def available():
    return False


def slopes(x, y, group, weights, batch=500_000):
    raise NotImplementedError("the CUDA kernel is not written yet")
