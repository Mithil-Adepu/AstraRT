"""Fit a two-location cost model, then measure unseen emulated chains."""

import csv
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from _astrart import EmulatedChain, cpu_budget, gemm_row_tile
from astrart_export import export
from placement import CostModel

RATE = 4.0
WORKERS = min(cpu_budget(), 2)
TRAIN = [
    (m, k, n)
    for m in (16, 64, 128, 256)
    for k, n in ((64, 64), (64, 256), (256, 64), (256, 256), (512, 512), (768, 384))
]
TEST = {
    "small": (24, [64, 96, 96, 32]),
    "narrow": (96, [64, 192, 128, 64]),
    "wide": (128, [384, 704, 704, 384]),
    "bottleneck": (192, [512, 64, 64, 512]),
    "mixed": (256, [16, 32, 48, 640, 640, 48, 32, 16]),
    "deep": (256, [384, 512, 384, 512, 384, 512, 384]),
}


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def table(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def workload(path, rows, widths):
    model = nn.Sequential(*(nn.Linear(k, n) for k, n in zip(widths, widths[1:]))).eval()
    x = torch.randn(rows, widths[0])
    export(model, x, path)
    engine = EmulatedChain(str(path), RATE, WORKERS)
    return engine, x.numpy(), model(x).detach().numpy()


def measure(case, masks, raw):
    engine, x, ref = case
    masks = list(dict.fromkeys(masks))
    raw.clear()

    def sample(mask):
        y, s = engine.run(x, mask)
        np.testing.assert_allclose(y, ref, atol=1e-5, rtol=1e-4)
        return s

    for _ in range(3):
        for mask in masks:
            sample(mask)
    for attempt in (1, 2):
        trials = {mask: [] for mask in masks}
        raw.append(trials)
        for i in range(21):
            for mask in masks[i % len(masks) :] + masks[: i % len(masks)]:
                trials[mask].append(sample(mask))
        results = {}
        for mask, trace in trials.items():
            times = [r["elapsed_ns"] for r in trace]
            results[mask] = dict(
                median_ns=float(np.median(times)),
                p95_ns=float(np.percentile(times, 95)),
                cv_pct=float(100 * np.std(times) / np.mean(times)),
                attempt=attempt,
                copy_bytes=trace[0]["bytes"],
                copy_ns=float(np.median([r["transfer_ns"] for r in trace])),
                compute_ns=float(np.median([sum(r["node_ns"]) for r in trace])),
            )
        if max(r["cv_pct"] for r in results.values()) <= 5:
            break
    return results


def plot(folder):
    with (folder / "placements.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    colors = ["#526577", "#d17c30", "#845597", "#147965"]
    for policy, color in zip(("host", "device", "alternating", "selected"), colors):
        part = [r for r in rows if r["policy"] == policy]
        times = [float(r["median_ns"]) / 1e6 for r in part]
        axes[0].scatter(
            times,
            [float(r["predicted_ns"]) / 1e6 for r in part],
            edgecolors=color,
            facecolors="none",
            s=65 if policy == "selected" else 22,
            label=policy,
        )
        if policy == "selected":
            axes[1].barh(
                [r["case"] for r in part],
                [float(r["vs_host"]) for r in part],
                color=color,
            )
    axes[0].set_xscale("log")
    limits = axes[0].get_xlim()
    axes[0].plot(limits, limits, "--", color="#87929c", linewidth=1)
    axes[0].set(
        xscale="log",
        yscale="log",
        xlabel="Measured emulated latency (ms)",
        ylabel="Modeled latency (ms)",
    )
    axes[0].legend()
    axes[1].axvline(1, color="#263441", linestyle="--")
    axes[1].set_xlabel("Measured host / selected emulated latency")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(folder / "placement.png", dpi=150)


def validate_split():
    held_out = {
        (m, k, n) for m, widths in TEST.values() for k, n in zip(widths, widths[1:])
    }
    overlap = held_out.intersection(TRAIN)
    if overlap:
        raise ValueError(f"calibration overlap {sorted(overlap)}")


def run(folder, tmp):
    validate_split()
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
        link_gb_s=RATE,
        device_threads=WORKERS,
        row_tile=gemm_row_tile(),
    )
    dump(folder / "host.json", host)
    calibration, raw = [], {}
    for i, shape in enumerate(TRAIN):
        key = f"train-{i}"
        case = workload(tmp / key, shape[0], shape[1:])
        r = measure(case, ["H", "D"], raw.setdefault(key, []))
        calibration.append(
            dict(
                shape=shape,
                host_ns=r["H"]["compute_ns"],
                device_ns=r["D"]["compute_ns"],
                copy_ns=r["D"]["copy_ns"],
                copy_bytes=r["D"]["copy_bytes"],
                host_p95_ns=r["H"]["p95_ns"],
                device_p95_ns=r["D"]["p95_ns"],
                host_cv=r["H"]["cv_pct"],
                device_cv=r["D"]["cv_pct"],
                attempt=r["D"]["attempt"],
            )
        )
    table(folder / "calibration.csv", calibration)
    model = CostModel.calibrate(calibration, WORKERS, gemm_row_tile())
    dump(folder / "model.json", asdict(model))
    rows = []
    for name, (m, widths) in TEST.items():
        case = workload(tmp / name, m, widths)
        shapes = case[0].shapes
        if any(tuple(s) in TRAIN for s in shapes):
            raise ValueError("calibration overlap")
        depth = len(shapes)
        policies = dict(
            host="H" * depth,
            device="D" * depth,
            alternating=("HD" * depth)[:depth],
            selected=model.plan(shapes)[0],
        )
        times = measure(case, policies.values(), raw.setdefault(name, []))
        for policy, mask in policies.items():
            observed = times[mask]
            predicted = model.plan(shapes, mask)[1]
            measured = observed["median_ns"]
            rows.append(
                dict(
                    case=name,
                    rows=m,
                    widths=widths,
                    policy=policy,
                    mask=mask,
                    predicted_ns=predicted,
                    **observed,
                    ape_pct=100 * abs(predicted - measured) / measured,
                    vs_host=times[policies["host"]]["median_ns"] / measured,
                    vs_device=times[policies["device"]]["median_ns"] / measured,
                )
            )
    table(folder / "placements.csv", rows)
    unique = {(r["case"], r["mask"]): r["ape_pct"] for r in rows}
    summary = {
        p: float(np.mean([r["ape_pct"] for r in rows if r["policy"] == p]))
        for p in policies
    }
    summary["unique_routes"] = float(np.mean(list(unique.values())))
    dump(folder / "mape_pct.json", summary)
    with (folder / "trials.jsonl").open("w") as f:
        for key, trials in raw.items():
            for attempt, trial in enumerate(trials, 1):
                for mask, trace in trial.items():
                    f.write(json.dumps([key, attempt, mask, trace]) + "\n")
    plot(folder)
    print(summary)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        run(Path("build/results/v5"), Path(tmp))
