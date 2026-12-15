"""Burst admission, continuous decode and independent-branch latency."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from _astrart import cpu_budget
from astrart import Runtime
from astrart_export import export
from astrart_export.gpt import export_gpt
from astrart_gpt import load_server
from models.gpt import GPT


class Branches(nn.Module):
    def __init__(self):
        super().__init__()
        self.left = nn.Linear(512, 512)
        self.right = nn.Linear(512, 512)

    def forward(self, x):
        return self.left(x) + self.right(x)


def measure(fn, key, samples, count):
    for _ in range(3):
        fn()
    samples[key] = []
    for attempt in (1, 2):
        trials = [fn() for _ in range(count)]
        samples[key].append(trials)
        times = [t[0] for t in trials]
        cv = np.std(times) / np.mean(times) * 100
        if cv <= 5:
            break
    latency = [ms for _, values in trials for ms in values]
    return dict(
        median_ms=np.median(times),
        p95_ms=np.percentile(times, 95),
        cv_pct=cv,
        attempts=attempt,
        p50_request_ms=np.median(latency),
        p95_request_ms=np.percentile(latency, 95),
    )


def plot(folder):
    with (folder / "timing.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["workload"] == "serve"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    x = [r["width"] for r in rows]
    for ax in axes:
        ax.set_xlabel("Maximum decode batch")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].plot(x, [float(r["tokens_s"]) for r in rows], "o-", color="#116c68")
    axes[0].set_ylabel("Generated tokens/s")
    for k, color in [("p50", "#245797"), ("p95", "#ba5420")]:
        axes[1].plot(
            x, [float(r[k + "_request_ms"]) for r in rows], "o-", label=k, color=color
        )
    axes[1].legend()
    axes[1].set_ylabel("Request latency (ms)")
    fig.savefig(folder / "serving.png", dpi=150)


def run(folder, tmp):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    folder.mkdir(parents=True, exist_ok=True)
    host = json.loads(
        subprocess.check_output(
            [sys.executable, "tools/hwchar/run.py", "build/release/hwchar"]
        )
    )
    host.update(
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        budget=cpu_budget(),
        torch=torch.__version__,
        numpy=np.__version__,
    )
    (folder / "host.json").write_text(json.dumps(host, indent=2) + "\n")
    path = tmp / "gpt.npz"
    export_gpt(GPT(context=64, width=128, heads=4, layers=2).eval(), path)
    requests = [(list(range(4 + i % 9)), 8 + i % 9) for i in range(32)]
    total = sum(n for _, n in requests)
    samples, rows = {}, []
    reference = None
    for size in [1, 2, 4, 8, 16]:
        server = load_server(
            path,
            blocks=128,
            block_tokens=8,
            max_batch=size,
            max_outstanding=32,
            precision="int8",
        )

        def burst():
            nonlocal reference
            start = perf_counter_ns()
            tickets = [server.submit(ids, n) for ids, n in requests]
            replies = [t.result() for t in tickets]
            ms = (perf_counter_ns() - start) / 1e6
            outputs = [tokens for tokens, _ in replies]
            if reference is None:
                reference = outputs
            if outputs != reference:
                raise RuntimeError("batch output drift")
            return ms, [elapsed for _, elapsed in replies]

        stats = measure(burst, f"serve-{size}", samples, 11)
        rows.append(
            dict(
                workload="serve",
                width=size,
                peak=server.peak_batch,
                tokens_s=total * 1000 / stats["median_ms"],
                **stats,
            )
        )
        del server
    x = torch.randn(128, 512)
    export(Branches().eval(), x, tmp / "graph")
    data = x.numpy()
    expected = None
    for workers in range(1, min(2, cpu_budget()) + 1):
        rt = Runtime.load(tmp / "graph", prepack=True, inter_op=workers)

        def graph():
            start = perf_counter_ns()
            out = rt.run(data)
            ms = (perf_counter_ns() - start) / 1e6
            if expected is not None:
                np.testing.assert_array_equal(out, expected)
            return ms, [ms]

        if expected is None:
            expected = rt.run(data).copy()
        stats = measure(graph, f"graph-{workers}", samples, 101)
        rows.append(dict(workload="graph", width=workers, **stats))
    with (folder / "timing.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (folder / "samples.json").write_text(json.dumps(samples) + "\n")
    plot(folder)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path("build/results/v4"), Path(tmp))
