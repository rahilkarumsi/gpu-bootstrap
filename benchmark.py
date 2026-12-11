"""Time every available version on simulated data, save the results and update the table in README.md.

Run: python benchmark.py            time, save and update (a few minutes)
     python benchmark.py --table    only rebuild the table from the saved results

Batched versions try the same batch sizes and keep the fastest, which is then timed again.
GPU times include copying data in and results out, but not the first call, which compiles the code.
Drawing the resamples is not timed, because every version needs it.
"""
import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from bootstrap import cpu, cuda, loop, metal, simulate

OUT, README = Path("results/benchmark.json"), Path("README.md")
VERSIONS = {"loop": loop, "cpu": cpu, "metal": metal, "cuda": cuda}
NAMES = {"loop": "NumPy loop", "cpu": "Batched CPU", "metal": "Metal GPU", "cuda": "CUDA GPU"}
BATCHES = [100_000, 500_000, 4_000_000]
SIZES = [(500, 10), (500, 1000), (5000, 10), (5000, 1000), (20000, 10), (20000, 100), (20000, 1000), (20000, 5000)]
PER_GROUP = 25
REPEATS = 7
START, END = "<!-- table -->", "<!-- end table -->"


def timed(f, repeats):
    """(median seconds, last result)"""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = f()
        times.append(time.perf_counter() - start)
    return float(np.median(times)), result


def measure(rows, resamples):
    rng = np.random.default_rng(0)
    x, y, group = simulate.data(rng, groups=rows // PER_GROUP, per_group=PER_GROUP)
    args = x, y, group, simulate.resample(rng, rows // PER_GROUP, resamples)
    seconds, exact = timed(lambda: loop.slopes(*args), 1 if rows * resamples > 1e7 else REPEATS)
    out = {"rows": rows, "resamples": resamples, "loop": {"seconds": seconds}}
    for name in ("cpu", "metal", "cuda"):
        version = VERSIONS[name]
        if not version.available():
            continue
        first, _ = timed(lambda: version.slopes(*args, batch=BATCHES[-1]), 1)
        trials = {}
        for batch in BATCHES:
            version.slopes(*args, batch=batch)  # warm-up
            trials[batch] = timed(lambda: version.slopes(*args, batch=batch), 3)[0]
        best = min(trials, key=trials.get)
        seconds, b = timed(lambda: version.slopes(*args, batch=best), REPEATS)
        out[name] = {"seconds": seconds, "first_call": first, "batch": best, "max_error": float(np.abs(b - exact).max())}
    return out


def cpu_name():
    if platform.system() == "Darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    if Path("/proc/cpuinfo").exists():  # Linux, including Colab
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def gpu_names():
    names = {}
    if metal.available():
        names["metal"] = metal.mx.device_info()["device_name"]
    if cuda.available():
        names["cuda"] = cuda.name()
    return names


def ms(seconds):
    return f"{1000 * seconds:,.0f} ms" if seconds >= 0.01 else f"{1000 * seconds:.2g} ms"


def table(result):
    used = [n for n in VERSIONS if n in result["sizes"][0]]
    gpus = [n for n in used if n in ("metal", "cuda")]
    head = ["Rows", "Resamples"] + [NAMES[n] for n in used] + ["Batched CPU against loop"] + [f"{NAMES[g]} against batched CPU" for g in gpus]
    lines = [head, ["---"] * len(head)]
    for s in result["sizes"]:
        t = {n: s[n]["seconds"] for n in used}
        lines.append([f"{s['rows']:,}", f"{s['resamples']:,}"] + [ms(t[n]) for n in used]
                     + [f"{t['loop'] / t['cpu']:.1f}×"] + [f"{t['cpu'] / t[g]:.1f}×" for g in gpus])
    error = max(s[n]["max_error"] for s in result["sizes"] for n in used if n != "loop")
    gpu = ", ".join(f"{name} ({NAMES[key]})" for key, name in result["gpus"].items()) or "none"
    note = (f"CPU: {result['cpu']}, {result['threads']} threads. GPU: {gpu}. Simulated data. Below 1× means slower. "
            f"Largest difference from the 64-bit loop: {error:.1e}.")
    return "\n".join("| " + " | ".join(line) + " |" for line in lines) + "\n\n" + note


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", action="store_true")
    if not parser.parse_args().table:
        sizes = []
        for size in SIZES:
            sizes.append(measure(*size))
            print({k: v if isinstance(v, int) else ms(v["seconds"]) for k, v in sizes[-1].items()}, flush=True)
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps({"cpu": cpu_name(), "gpus": gpu_names(), "threads": os.cpu_count(), "numpy": np.__version__, "sizes": sizes}, indent=1))
    text = README.read_text()
    before, after = text.split(START)[0], text.split(END)[1]
    README.write_text(before + START + "\n" + table(json.loads(OUT.read_text())) + "\n" + END + after)
