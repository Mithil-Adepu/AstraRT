"""Render a complete M1 sweep. Refuse incomplete or duplicate samples."""

import csv
import json
import sys
from pathlib import Path

hardware = json.loads(Path("hw.json").read_text())
with open(sys.argv[1]) as stream:
    rows = list(csv.DictReader(stream))
by_key = {(int(r["n"]), r["version"]): r for r in rows}
sizes = [64, 128, 256, 512, 1024, 2048]
if len(rows) != 12 or set(by_key) != {(n, v) for n in sizes for v in ("V1", "V2")}:
    raise ValueError("expected one V1 and one V2 sample per size")
print("# CPU benchmark results\n")
print("## M1 · Single-thread square GEMM\n")
print(
    f"Revision `{sys.argv[2]}` · {hardware['model']} · {hardware['compiler']} · release"
)
print(
    "\n[Host and raw probe data](../hw.json) · [Timing CSV](results/m1.csv) · [Methodology](METHODOLOGY.md)\n"
)
print(
    "One warmup, 11 samples through 512, three thereafter. A star marks CV above 5% after retry. The VM exposes three vCPUs with a two-CPU quota. The scalar reference accesses B by column, which is especially expensive at large power-of-two strides. Use V2 for optimization comparisons.\n"
)
print("| n | V1 GFLOP/s | V2 GFLOP/s |")
print("|---:|---:|---:|")
for n in sizes:
    values = []
    for v in ("V1", "V2"):
        r = by_key[n, v]
        values.append(r["gflops"] + (" ★" if float(r["cv"]) > 5 else ""))
    print("|", n, "|", values[0], "|", values[1], "|")
