"""The batched algorithm. The same code runs on the CPU (xp = numpy) and on Metal (xp = mlx.core)."""
STEPS = 8
TOLERANCE = 1e-3  # if the last step is larger than this, the fit did not converge


def newton(xp, sigmoid, x, y, group, weights):
    """Slope for every row of weights at once, in 32-bit numbers. NaN where it did not converge."""
    w = xp.take(weights, group, axis=1)  # resamples x rows
    a = b = xp.zeros(len(weights), dtype=xp.float32)
    for _ in range(STEPS):
        p = sigmoid(a[:, None] + b[:, None] * x[None, :])
        error, curve = w * (p - y), w * p * (1 - p)
        g0, g1 = error.sum(axis=1), error @ x                             # gradient
        h00, h01, h11 = curve.sum(axis=1), curve @ x, curve @ (x * x)     # 2 x 2 Hessian
        det = h00 * h11 - h01 * h01
        step_a, step_b = (h11 * g0 - h01 * g1) / det, (h00 * g1 - h01 * g0) / det
        a, b = a - step_a, b - step_b
    converged = xp.maximum(xp.abs(step_a), xp.abs(step_b)) < TOLERANCE  # False for NaN too
    return xp.where(converged, b, xp.full(b.shape, float("nan"), dtype=xp.float32))


def chunks(weights, per_resample, batch):
    """Split the resamples so that each piece has at most `batch` numbers (resamples x per_resample).

    The CPU and Metal versions pass the number of rows, because they build a resamples x rows array.
    The CUDA version passes the number of groups, because it only copies the resamples x groups weights.
    """
    size = max(1, batch // per_resample)
    return [weights[i:i + size] for i in range(0, len(weights), size)]
