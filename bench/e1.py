import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import csv, sys, time, statistics, math
import numpy as np
from sweep import run

rng = np.random.default_rng(42)


def ceiling(n):
    a, b = rng.standard_normal((2, n, n), dtype=np.float32)
    c = a @ b
    for attempt in [1, 2]:
        samples = []
        for _ in range(11):
            start = time.perf_counter_ns()
            np.matmul(a, b, out=c)
            samples.append((time.perf_counter_ns() - start) / 1000)
        cv = statistics.pstdev(samples) / statistics.mean(samples) * 100
        if cv <= 5:
            break
    median = statistics.median(samples)
    return [
        n,
        "NumPy",
        1,
        11,
        median,
        max(samples),
        round(cv, 2),
        attempt,
        round(2 * n**3 / median / 1000, 4),
    ]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(run(2, 8).keys())
    for n in (8, 16, 32, 64, 128, 256, 512):
        for v in range(1, 6):
            writer.writerow(run(v, n).values())
        writer.writerow(ceiling(n))
