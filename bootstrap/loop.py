"""NumPy, one resample at a time, in 64-bit numbers. Slow and simple: the other versions must match it."""
import numpy as np
from scipy.special import expit


def available():
    return True


def fit(x, y, w, max_steps=50):
    """Slope of P(y = 1) = sigmoid(a + b * x), with row weights w, by Newton's method. NaN if it does not converge."""
    X = np.column_stack([np.ones(len(x)), x])
    theta = np.zeros(2)
    for _ in range(max_steps):
        p = expit(X @ theta)
        gradient = X.T @ (w * (p - y))
        hessian = (X * (w * p * (1 - p))[:, None]).T @ X
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            return np.nan
        theta = theta - step
        if np.abs(step).max() < 1e-10:
            return theta[1]
    return np.nan


def slopes(x, y, group, weights, batch=None):
    return np.array([fit(x, y, w[group]) for w in weights])
