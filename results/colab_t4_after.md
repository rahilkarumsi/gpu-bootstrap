# Colab results: "after" run (CUDA batches sized by resamples × groups)

Run on 12 December 2026 in Google Colab. Code version 2fca2b1. Same GPU type as the "before" run (Tesla T4).

Tests: 22 passed, 8 skipped (the Metal tests, which are Apple only). All CUDA tests passed, including the new uneven-batch test.

<!-- table -->
| Rows | Resamples | NumPy loop | Batched CPU | CUDA GPU | Batched CPU against loop | CUDA GPU against batched CPU |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | 10 | 3.2 ms | 1.2 ms | 1.6 ms | 2.5× | 0.8× |
| 500 | 1,000 | 495 ms | 57 ms | 2.7 ms | 8.7× | 21.0× |
| 5,000 | 10 | 11 ms | 6.5 ms | 15 ms | 1.7× | 0.4× |
| 5,000 | 1,000 | 1,169 ms | 951 ms | 13 ms | 1.2× | 75.1× |
| 20,000 | 10 | 65 ms | 23 ms | 43 ms | 2.9× | 0.5× |
| 20,000 | 100 | 415 ms | 378 ms | 42 ms | 1.1× | 8.9× |
| 20,000 | 1,000 | 4,146 ms | 2,074 ms | 46 ms | 2.0× | 45.5× |
| 20,000 | 5,000 | 22,394 ms | 12,048 ms | 68 ms | 1.9× | 177.0× |

CPU: Intel(R) Xeon(R) CPU @ 2.00GHz, 2 threads. GPU: Tesla T4 (CUDA GPU). Simulated data. Below 1× means slower. Largest difference from the 64-bit loop: 2.1e-07.
<!-- end table -->

## CUDA time, before and after the fix (same GPU type)

| Rows | Resamples | Before (8401ac1) | After (2fca2b1) | Change |
| --- | --- | --- | --- | --- |
| 500 | 10 | 1.8 ms | 1.6 ms | about the same |
| 500 | 1,000 | 2.7 ms | 2.7 ms | same |
| 5,000 | 10 | 11 ms | 15 ms | about the same (small job; noise) |
| 5,000 | 1,000 | 22 ms | 13 ms | 1.7× faster |
| 20,000 | 10 | 43 ms | 43 ms | same |
| 20,000 | 100 | 42 ms | 42 ms | same |
| 20,000 | 1,000 | 216 ms | 46 ms | 4.7× faster |
| 20,000 | 5,000 | 1,077 ms | 68 ms | 15.8× faster |

The fix matters only when a launch used to be limited to a few hundred resamples: many rows and many resamples. Small jobs are unchanged, as expected.

Batch sizes CUDA chose after the fix: 500,000 at 500 × 10 and 5,000 × 10; 100,000 at 500 × 1,000 and 20,000 × 10; 4,000,000 elsewhere.
CUDA first call (includes compiling the kernel): 0.19 s at 500 × 10; later first calls 0.003 to 0.15 s.
