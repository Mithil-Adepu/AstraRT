"""Compare v3 projection formats with the v2A workloads and fixed FP32 KV."""

import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
import torch
from astrart_gpt import load, projection_simd
from astrart_export.gpt import export_gpt
from models.gpt import GPT
from precision_eval import MODES, score, predict
from gpt import PROMPT, STEPS, N, measure, estimate


@torch.inference_mode()
def run(folder):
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
        torch=torch.__version__,
        numpy=np.__version__,
        projection_simd=projection_simd(),
    )
    (folder / "host.json").write_text(json.dumps(host, indent=2) + "\n")
    timings = []
    errors = []
    samples = {}
    for name, d, h, l in [("tiny", 128, 4, 2), ("stream", 896, 14, 8)]:
        torch.manual_seed(42)
        model = GPT(context=64, width=d, heads=h, layers=l).eval()
        tokens = torch.randint(0, 256, (PROMPT + STEPS + 1,))
        ids = tokens.tolist()
        oracle = model(tokens[:-1], torch.arange(len(ids) - 1))[PROMPT - 1 :].numpy()
        baseline = {}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gpt.npz"
            export_gpt(model, path)
            del model
            for mode in MODES:
                start = perf_counter()
                engine = load(path, precision=mode)
                setup = perf_counter() - start
                actual = predict(engine, ids, PROMPT)
                if mode == "fp32":
                    np.testing.assert_allclose(actual, oracle, atol=1e-5, rtol=1e-4)
                    reference = actual
                errors.append(
                    dict(
                        model=name,
                        precision=mode,
                        **score(actual, reference, ids[PROMPT:]),
                    )
                )
                storage = engine.stats()["projection_bytes"]
                for phase, count in [("prefill", PROMPT), ("decode", STEPS)]:
                    times, cv, attempts = measure(engine, ids[:-1], phase)
                    med = statistics.median(times)
                    if mode == "fp32":
                        baseline[phase] = med
                    samples[f"{name}-{mode}-{phase}"] = times
                    ops, original = estimate(d, l, phase)
                    traffic = original - (4 * 12 * l * d * d - storage) * (
                        STEPS if phase == "decode" else 1
                    )
                    roof = min(
                        host["median"]["fma_1"], ops / traffic * host["median"]["triad"]
                    )
                    row = dict(
                        model=name,
                        precision=mode,
                        phase=phase,
                        load_ms=setup * 1000,
                        projection_bytes=storage,
                        logical_bytes=traffic,
                        byte_ratio=original / traffic,
                        roof_gflops=roof,
                        gflops=ops / med / 1e6,
                        median_ms=med,
                        p95_ms=sorted(times)[math.ceil(0.95 * N) - 1],
                        tokens_s=count * 1000 / med,
                        speedup=baseline[phase] / med,
                        cv_pct=cv,
                        attempts=attempts,
                    )
                    print(name, mode, phase, round(row["tokens_s"], 2), flush=True)
                    timings.append(row)
                del engine
    for filename, rows in [("timing", timings), ("accuracy", errors)]:
        with (folder / (filename + ".csv")).open("w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    (folder / "samples.json").write_text(json.dumps(samples, indent=2) + "\n")


if __name__ == "__main__":
    run(Path("build/results/v3"))
