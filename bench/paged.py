"""Replay identical sequence lifecycles. Report KV payload independently of RSS."""

import csv
import json
import statistics
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from astrart_export.gpt import export_gpt
from astrart_gpt import load, load_paged
from models.gpt import GPT

CASES = {"mixed": [8, 12, 16, 24, 40, 56, 88, 120], "full": [128] * 8}
CAPACITY, DEPTH, WIDTH, STEPS = 128, 2, 64, 4
ROW_BYTES = 2 * DEPTH * WIDTH * 4


def replay(path, case, span):
    lengths = CASES[case]
    # Fixed budgets shared by every page size. Include unused pool capacity.
    budget = 512 if case == "mixed" else 1024
    prompts = [
        [(i * 17 + j) % 256 for j in range(n - STEPS)] for i, n in enumerate(lengths)
    ]
    if span:
        pool = load_paged(path, blocks=budget // span, block_tokens=span)
        reserved = pool.stats()["kv_bytes"]

        def create(i):
            return pool.create(prompts[i])

        def append(handle, token):
            return pool.append(handle, token)

        def free(handle):
            pool.free(handle)

    else:
        engines = [load(path) for _ in lengths]
        reserved = sum(d.stats()["kv_bytes"] for d in engines)

        def create(i):
            return i, engines[i].prefill(prompts[i])

        def append(handle, token):
            return engines[handle].decode(token)

        def free(handle):
            engines[handle].reset()

    def trial(check=False):
        handles = {}
        outputs = []
        for group in (range(len(lengths)), range(0, len(lengths), 2)):
            for i in group:
                if i in handles:
                    free(handles.pop(i))
            for i in group:
                handles[i], logits = create(i)
                if check:
                    outputs.append(logits)
            for step in range(STEPS):
                for i in group:
                    logits = append(handles[i], step + i)
                    if check:
                        outputs.append(logits)
            if span and check:
                stats = pool.stats()
                assert pool.check() and stats["tokens"] == sum(lengths)
                assert stats["active"] == len(lengths)
                assert stats["tail_tokens"] == sum(-n % span for n in lengths)
        for handle in handles.values():
            free(handle)
        if span and check:
            assert pool.check() and pool.stats()["free_blocks"] == budget // span
        return outputs

    outputs = trial(True)
    for _ in range(3):
        trial()
    for attempt in (1, 2):
        times = []
        for _ in range(21):
            start = perf_counter_ns()
            trial()
            times.append((perf_counter_ns() - start) / 1e6)
        cv = statistics.pstdev(times) / statistics.mean(times) * 100
        if cv <= 5:
            break
    live = sum(lengths) * ROW_BYTES
    tail = sum(-n % span for n in lengths) * ROW_BYTES if span else reserved - live
    occupied = live + tail
    return (
        dict(
            case=case,
            engine="paged" if span else "v2a",
            block_tokens=span,
            reserved_bytes=reserved,
            live_bytes=live,
            tail_bytes=tail,
            free_bytes=reserved - occupied,
            internal_pct=round(100 * tail / occupied, 2),
            median_ms=statistics.median(times),
            p95_ms=sorted(times)[19],
            cv_pct=round(cv, 2),
            attempts=attempt,
        ),
        times,
        outputs,
    )


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    folder = Path("build/results/v2b")
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    samples = {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "gpt.npz"
        export_gpt(GPT(context=CAPACITY, width=WIDTH, layers=DEPTH).eval(), path)
        for case in CASES:
            for span in (0, 4, 8, 16, 32):
                row, times, output = replay(path, case, span)
                if not span:
                    baseline = output
                else:
                    np.testing.assert_allclose(output, baseline, atol=1e-5, rtol=1e-4)
                rows.append(row)
                samples[f"{case}-{span}"] = times
    with (folder / "paging.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (folder / "samples.json").write_text(json.dumps(samples, indent=2) + "\n")


if __name__ == "__main__":
    main()
