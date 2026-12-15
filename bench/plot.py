import csv, json
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict

hw = json.load(open("hw.json"))["median"]
peak = hw["fma_1"]
data = defaultdict(dict)
for r in csv.DictReader(open("docs/results/e1.csv")):
    data[int(r["n"])][r["version"]] = float(r["gflops"])
versions = list(data[8])
x = [n / 6 for n in data]
plt.figure(figsize=(9, 5))
plt.loglog(x, [min(peak, i * hw["triad"]) for i in x], "k--", label="Measured roof")
for v in versions:
    plt.loglog(x, [row[v] for row in data.values()], "o-", label=v)
plt.legend(ncol=4)
plt.xlabel("Compulsory arithmetic intensity (FLOP/byte)")
plt.ylabel("Single-thread GFLOP/s")
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("docs/roofline.png", dpi=135)
print("\n## E1 · Square GEMM\n")
print(
    "Revision `30ffb53`, same VM and flags as M1. Values show GFLOP/s and percent of measured single-thread FMA. NumPy 2.5.5 uses OpenBLAS with one thread. [Timings](results/e1.csv) · [Tile sweep](results/tiles.csv)\n"
)
print("| n |", " | ".join(versions), "|")
print("|---:" * (len(versions) + 1) + "|")
for n, row in data.items():
    print("|", n, "|", " | ".join(f"{v:.2f} ({v/peak:.0%})" for v in row.values()), "|")
print("\n![Measured roofline](roofline.png)")
