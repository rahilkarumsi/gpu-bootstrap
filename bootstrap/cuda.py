"""Batched on an NVIDIA GPU with CUDA, through CuPy. Written with AI help.

One GPU thread fits one resample. Each thread runs the same 8 Newton steps as newton.py, in 32-bit
numbers, and adds up the five sums over every row by itself. Thousands of threads run at once.
"""
import numpy as np

from bootstrap.newton import STEPS, TOLERANCE, chunks

try:
    import cupy as cp
except ImportError:
    cp = None

# The kernel is CUDA C. CuPy compiles it the first time it runs, which is why the first call is slow.
SOURCE = r"""
extern "C" __global__ void newton(
    const float* x, const float* y, const int* group,  // one number per row
    const float* weights,  // groups x resamples: the weight of group g in resample r is weights[g * resamples + r]
    int rows, int resamples, int steps, float tolerance,
    float* slope)          // output: one number per resample
{
    // Which resample this thread fits. Threads come in blocks, so count the blocks before ours.
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= resamples) return;  // the last block can have spare threads

    float a = 0.0f, b = 0.0f, step_a = 0.0f, step_b = 0.0f;
    for (int s = 0; s < steps; s++) {
        // The gradient (g0, g1) and the 2 x 2 Hessian (h00, h01, h11), summed over every row.
        float g0 = 0.0f, g1 = 0.0f, h00 = 0.0f, h01 = 0.0f, h11 = 0.0f;
        for (int i = 0; i < rows; i++) {
            // Neighbouring threads read neighbouring numbers here, which is the fast way to read GPU memory.
            float w = weights[(long long)group[i] * resamples + r];
            if (w == 0.0f) continue;  // this row's group was not drawn in this resample
            float p = 1.0f / (1.0f + expf(-(a + b * x[i])));  // sigmoid
            float error = w * (p - y[i]), curve = w * p * (1.0f - p);
            g0 += error;  g1 += error * x[i];
            h00 += curve; h01 += curve * x[i]; h11 += curve * x[i] * x[i];
        }
        // Solve the 2 x 2 system by hand, exactly as newton.py does.
        float det = h00 * h11 - h01 * h01;
        step_a = (h11 * g0 - h01 * g1) / det;
        step_b = (h00 * g1 - h01 * g0) / det;
        a -= step_a;
        b -= step_b;
    }
    // A comparison with NaN is false, so a fit that broke down also counts as not converged.
    bool converged = fabsf(step_a) < tolerance && fabsf(step_b) < tolerance;
    slope[r] = converged ? b : nanf("");
}
"""
THREADS = 128  # threads per block. Any multiple of 32 works

kernel = cp.RawKernel(SOURCE, "newton") if cp is not None else None


def available():
    """True only if CuPy is installed and finds an NVIDIA GPU."""
    if cp is None:
        return False
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # CuPy is installed, but there is no driver or no GPU
        return False


def name():
    return cp.cuda.runtime.getDeviceProperties(0)["name"].decode()


def slopes(x, y, group, weights, batch=500_000):
    """The same inputs and output as the other versions: one float32 slope per resample, NaN if not converged."""
    x, y, group = cp.asarray(x, dtype=cp.float32), cp.asarray(y, dtype=cp.float32), cp.asarray(group, dtype=cp.int32)
    results = []
    # The GPU holds only the weights, groups x resamples, so size the pieces by groups, not rows.
    # Sizing them by rows, as the CPU does, sent as few as 200 resamples per launch at 20,000 rows.
    for w in chunks(weights, weights.shape[1], batch):
        resamples = len(w)
        w = cp.asarray(np.ascontiguousarray(w.T, dtype=np.float32))  # turned to groups x resamples, as the kernel reads it
        slope = cp.empty(resamples, dtype=cp.float32)
        blocks = (resamples + THREADS - 1) // THREADS  # enough blocks for one thread per resample
        kernel((blocks,), (THREADS,), (x, y, group, w, np.int32(len(x)), np.int32(resamples),
                                       np.int32(STEPS), np.float32(TOLERANCE), slope))
        results.append(cp.asnumpy(slope))  # copies the answer back, which waits for the GPU to finish
    return np.concatenate(results)
