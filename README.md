# Bootstrap on a GPU

**On an Apple M3, the GPU is about 1.5 to 3 times as fast as a tuned CPU version once the problem is large enough. For tiny problems it is slower.**

A bootstrap estimates uncertainty by refitting a model on thousands of random resamples. Each refit is independent, so the work suits a GPU. This project compares ways to do it. All data is simulated.

## The problem

- **Model:** P(y = 1) = sigmoid(a + b × x). We want the uncertainty in b.
- **Related rows:** rows come in groups that share a random shift, so whole groups are resampled, not single rows.
- **Method:** Newton's method. With two parameters, each step needs only five sums over the rows and a 2 × 2 solve.

## Versions

| Version | File | How it works |
|---|---|---|
| NumPy loop | [loop.py](bootstrap/loop.py) | One resample at a time, 64-bit. The reference the others must match |
| Batched CPU | [cpu.py](bootstrap/cpu.py) | Many resamples at once, 32-bit, one thread per core |
| Metal GPU | [metal.py](bootstrap/metal.py) | The same batched code on an Apple GPU, through MLX |
| CUDA GPU | [cuda.py](bootstrap/cuda.py) | One NVIDIA GPU thread per resample, through CuPy. Run on a Colab T4: see [CUDA on a T4](#cuda-on-a-t4) |

The batched CPU and Metal versions share one function, [newton.py](bootstrap/newton.py), so they do the same work. The CUDA kernel does the same 8 Newton steps by hand, with the same rule for marking a fit that did not converge.

**The CUDA version was written with AI help.** On a Mac it is skipped. Its kernel code was checked on a Mac by compiling it as ordinary C++ and running the same tests, and it has since passed every test on a Colab T4.

## Results

These are from one Mac. Results from different machines are not directly comparable: the chips, memory and software all differ, and so does what else is running.

<!-- table -->
| Rows | Resamples | NumPy loop | Batched CPU | Metal GPU | Batched CPU against loop | Metal GPU against batched CPU |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | 10 | 0.87 ms | 0.28 ms | 0.77 ms | 3.1× | 0.4× |
| 500 | 1,000 | 84 ms | 5.4 ms | 2.4 ms | 15.5× | 2.3× |
| 5,000 | 10 | 3.6 ms | 1.5 ms | 1 ms | 2.4× | 1.5× |
| 5,000 | 1,000 | 359 ms | 47 ms | 20 ms | 7.6× | 2.3× |
| 20,000 | 10 | 12 ms | 3.3 ms | 1.1 ms | 3.7× | 3.1× |
| 20,000 | 100 | 123 ms | 19 ms | 7.4 ms | 6.3× | 2.6× |
| 20,000 | 1,000 | 1,240 ms | 179 ms | 76 ms | 6.9× | 2.4× |
| 20,000 | 5,000 | 6,180 ms | 960 ms | 549 ms | 6.4× | 1.7× |

CPU: Apple M3, 8 threads. GPU: Apple M3 (Metal GPU). Simulated data. Below 1× means slower. Largest difference from the 64-bit loop: 1.4e-07.
<!-- end table -->

- **The CPU gain has three causes:** batching, 32-bit numbers and 8 threads. It is not from batching alone.
- **Timings vary between runs.** In two full runs, the GPU's advantage was 1.6× and 2.4× at 20,000 × 1,000, and 2.5× and 1.7× at 20,000 × 5,000. The table shows the second run.
- **Comparing the GPU only with the loop would mislead,** because most of that gap closes without a GPU.

## CUDA on a T4

**After a batching fix, the CUDA version is up to 15.8× faster on the same T4, at 20,000 rows × 5,000 resamples.**

- **The problem:** CUDA batches were sized by resamples × rows, as the CPU's are. But the GPU holds only the resamples × groups weights, not a resamples × rows array. So at 20,000 rows, a launch got at most 200 resamples, one thread each, on a GPU with thousands of cores.
- **The fix:** CUDA now sizes batches by resamples × groups. At 20,000 rows (800 groups), a launch can take up to 5,000 resamples. The CPU and Metal batching are unchanged.

CUDA times on a Tesla T4 in Google Colab, before ([8401ac1](results/colab_t4_before.md)) and after ([2fca2b1](results/colab_t4_after.md)) the fix:

| Rows | Resamples | Before | After | Change |
| --- | --- | --- | --- | --- |
| 500 | 10 | 1.8 ms | 1.6 ms | about the same |
| 500 | 1,000 | 2.7 ms | 2.7 ms | same |
| 5,000 | 10 | 11 ms | 15 ms | slower, but a small job, so likely noise |
| 5,000 | 1,000 | 22 ms | 13 ms | 1.7× faster |
| 20,000 | 10 | 43 ms | 43 ms | same |
| 20,000 | 100 | 42 ms | 42 ms | same |
| 20,000 | 1,000 | 216 ms | 46 ms | 4.7× faster |
| 20,000 | 5,000 | 1,077 ms | 68 ms | 15.8× faster |

- **The fix matters only for large jobs.** It helps only where the old sizing split the resamples across several launches, which takes many rows and many resamples.
- **One run each.** These are single runs on two Colab sessions with the same GPU type, so small differences are noise.
- **Do not compare the CUDA speedup with the Mac's.** In Colab the GPU's lead over the batched CPU reaches 177× at 20,000 × 5,000, but Colab's CPU has only 2 threads, against the M3's 8. The full Colab tables, including the CPU times, are in the two results files.

## What makes it fair

- Both batched versions try the same three batch sizes and keep the fastest, which is then timed again.
- GPU times include copying data in and results out. They leave out the first call, which compiles the code. All first calls are in [benchmark.json](results/benchmark.json).
- Times are medians of 7 runs, or a single run for the loop at the largest sizes.

This is one laptop whose CPU and GPU share memory. A separate graphics card has different copying costs.

## Limits

- The CUDA results come from one GPU type, a T4 in Colab. Other NVIDIA GPUs will differ.
- The batched versions always take 8 Newton steps. A fit that has not converged by then returns NaN, not a wrong number.
- Only one x variable is supported.

## Run it on an NVIDIA GPU

Open [run_cuda.ipynb](run_cuda.ipynb) in [Google Colab](https://colab.research.google.com/github/rahilkarumsi/gpu-bootstrap/blob/main/run_cuda.ipynb), choose a GPU runtime, and run all cells. It installs CuPy if needed, runs the tests and the benchmark, and prints the results.

## Run it on a Mac or any computer

Needs Python 3.10 or later. The Metal version needs an Apple silicon Mac, and the CUDA version needs an NVIDIA GPU and CuPy. Each is skipped where it cannot run.

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest
.venv/bin/python benchmark.py    # about a minute or two; rewrites the table above
```
