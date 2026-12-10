"""Batched on an Apple GPU, using Metal through the MLX library."""
import numpy as np

from bootstrap.newton import chunks, newton

try:
    import mlx.core as mx
except ImportError:
    mx = None
else:
    compiled = mx.compile(lambda *arrays: newton(mx, mx.sigmoid, *arrays))  # merges steps into fewer GPU kernels


def available():
    return mx is not None and mx.metal.is_available()


def slopes(x, y, group, weights, batch=500_000):
    with mx.stream(mx.gpu):
        data = mx.array(x.astype(np.float32)), mx.array(y.astype(np.float32)), mx.array(group.astype(np.int32))
        return np.concatenate([np.array(compiled(*data, mx.array(w)))  # np.array waits for the GPU to finish
                               for w in chunks(weights.astype(np.float32), len(x), batch)])
