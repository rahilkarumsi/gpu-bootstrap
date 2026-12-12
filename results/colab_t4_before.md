# Colab results: "before" run (one thread per resample, original batching)

Run on 12 December 2026 in Google Colab. Code version 8401ac1.

Tests: 20 passed, 7 skipped (the Metal tests, which are Apple only). All CUDA tests passed.

<!-- table -->
| Rows | Resamples | NumPy loop | Batched CPU | CUDA GPU | Batched CPU against loop | CUDA GPU against batched CPU |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | 10 | 3.5 ms | 1.3 ms | 1.8 ms | 2.7× | 0.7× |
| 500 | 1,000 | 386 ms | 65 ms | 2.7 ms | 5.9× | 24.4× |
| 5,000 | 10 | 12 ms | 6.5 ms | 11 ms | 1.8× | 0.6× |
| 5,000 | 1,000 | 1,199 ms | 769 ms | 22 ms | 1.6× | 34.7× |
| 20,000 | 10 | 41 ms | 23 ms | 43 ms | 1.7× | 0.5× |
| 20,000 | 100 | 419 ms | 218 ms | 42 ms | 1.9× | 5.1× |
| 20,000 | 1,000 | 5,507 ms | 2,101 ms | 216 ms | 2.6× | 9.7× |
| 20,000 | 5,000 | 23,522 ms | 12,132 ms | 1,077 ms | 1.9× | 11.3× |

CPU: Intel(R) Xeon(R) CPU @ 2.00GHz, 2 threads. GPU: Tesla T4 (CUDA GPU). Simulated data. Below 1× means slower. Largest difference from the 64-bit loop: 2.1e-07.
<!-- end table -->

Extra details from benchmark.json:
- NumPy 2.4.6
- The CUDA version chose batch 4,000,000 at every size except 500 × 10 (500,000).
- CUDA first call (includes compiling the kernel): 0.20 s at 500 × 10; later first calls 0.003 to 1.26 s.
- Largest CUDA difference from the loop: 2.1e-07. Largest batched CPU difference: 1.3e-07.
