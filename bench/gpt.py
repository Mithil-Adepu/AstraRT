"""Single-sequence teacher-forced v2A measurements. Run from repo root."""

import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter_ns
import numpy as np
import torch
from astrart_gpt import load
from astrart_export.gpt import export_gpt
from models.gpt import GPT

PROMPT, STEPS, N = 32, 16, 11


def measure(engine, ids, phase):
    prefix = ids[:PROMPT]
    stream = ids[PROMPT:]

    def trial():
        if phase == "decode":
            engine.prefill(prefix)
            start = perf_counter_ns()
            for token in stream:
                engine.decode(token)
        else:
            start = perf_counter_ns()
            engine.prefill(prefix)
        return (perf_counter_ns() - start) / 1e6

    for _ in range(3):
        trial()
    for attempt in (1, 2):
        times = [trial() for _ in range(N)]
        cv = statistics.pstdev(times) / statistics.mean(times) * 100
        if cv <= 5:
            break
    return times, cv, attempt


def estimate(d, l, phase):
    # Compulsory logical traffic for dense projections, vocabulary and attention.
    rows = PROMPT if phase == "prefill" else STEPS
    weights = 12 * l * d * d
    vocab = 256 * d
    if phase == "prefill":
        pairs = rows * (rows + 1) // 2
        reads = weights + vocab + 2 * l * d * rows
    else:
        pairs = sum(range(PROMPT + 1, PROMPT + rows + 1))
        reads = rows * (weights + vocab) + 2 * l * d * pairs
    ops = (
        2 * (rows * weights + vocab * (1 if phase == "prefill" else rows))
        + 4 * l * d * pairs
    )
    return ops, 4 * reads


@torch.inference_mode()
def run(folder):
    torch.set_num_threads(1)
    folder.mkdir(parents=True, exist_ok=True)
    hw = json.loads(
        subprocess.check_output(
            [sys.executable, "tools/hwchar/run.py", "build/release/hwchar"]
        )
    )
    hw.update(
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        torch=torch.__version__,
        numpy=np.__version__,
    )
    (folder / "host.json").write_text(json.dumps(hw, indent=2) + "\n")
    rows = []
    for name, d, h, l in [("tiny", 128, 4, 2), ("stream", 896, 14, 8)]:
        torch.manual_seed(42)
        model = GPT(context=64, width=d, heads=h, layers=l).eval()
        tokens = torch.randint(0, 256, (PROMPT + STEPS,))
        ids = tokens.tolist()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.npz"
            export_gpt(model, path)
            engine = load(path)
        error = 0
        for n in range(PROMPT, PROMPT + STEPS + 1):
            actual = (
                engine.prefill(ids[:n]) if n == PROMPT else engine.decode(ids[n - 1])
            )
            ref = model(tokens[:n], torch.arange(n))[-1].numpy()
            np.testing.assert_allclose(actual, ref, atol=1e-5, rtol=1e-4)
            error = max(error, float(np.max(np.abs(actual - ref))))
        del model
        for phase, count in [("prefill", PROMPT), ("decode", STEPS)]:
            times, cv, attempts = measure(engine, ids, phase)
            med = statistics.median(times)
            ops, traffic = estimate(d, l, phase)
            row = dict(
                model=name,
                width=d,
                layers=l,
                heads=h,
                phase=phase,
                tokens=count,
                median_ms=med,
                p95_ms=sorted(times)[math.ceil(0.95 * N) - 1],
                cv_pct=round(cv, 2),
                attempts=attempts,
                tokens_s=round(count * 1000 / med, 2),
                kv_bytes=engine.stats()["kv_bytes"],
                workspace_bytes=engine.stats()["workspace_bytes"],
                max_error=error,
                flops=ops,
                logical_bytes=traffic,
                intensity=ops / traffic,
                gflops=ops / med / 1e6,
                logical_GBs=traffic / med / 1e6,
            )
            print(name, phase, row["tokens_s"], "tokens/s", flush=True)
            rows.append(row)
            (folder / f"{name}-{phase}.json").write_text(json.dumps(times) + "\n")
        del engine
    with (folder / "gpt.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot(folder, hw, rows)


def plot(folder, hw, rows):
    import matplotlib.pyplot as plt

    peak = hw["median"]["fma_1"]
    bandwidth = hw["median"]["triad"]
    x = np.geomspace(0.15, 80, 100)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.loglog(
        x,
        np.minimum(peak, x * bandwidth),
        color="#183653",
        label="Measured AVX2 / triad roof",
    )
    ax.axvline(peak / bandwidth, color="gray", ls=":", label="Ridge point")
    for row in rows:
        if row["model"] != "stream":
            continue
        ax.scatter(
            row["intensity"],
            row["gflops"],
            s=80,
            zorder=3,
            label=row["phase"].capitalize(),
        )
    ax.set(
        xlabel="Modeled FLOP / logical byte",
        ylabel="GFLOP/s",
        title="Single-sequence GPT · 8 layers · width 896",
    )
    ax.legend()
    ax.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(folder / "roofline.png", dpi=150)


if __name__ == "__main__":
    run(Path("build/results/v2a"))
