"""Compare two native benchmark builds on one runner, with paired samples."""

import argparse
import csv
import io
import json
import math
from pathlib import Path
import statistics
import subprocess

CASES = [(2, 128, 1), (5, 256, 1), (5, 512, 1), (6, 512, 2)]
ROUNDS = 9
LIMIT = 1.30


def median_us(binary, case):
    data = subprocess.check_output([str(binary), *map(str, case)], text=True)
    (row,) = csv.DictReader(io.StringIO(data))
    if (row["version"], int(row["n"]), int(row["threads"])) != (
        f"V{case[0]}",
        case[1],
        case[2],
    ):
        raise ValueError("unexpected workload")
    value = float(row["median_us"])
    if not math.isfinite(value) or value <= 0:
        raise ValueError("invalid latency")
    return value


def sample(base, head, case):
    pairs = []
    for i in range(ROUNDS):
        binaries = [base, head] if i % 2 == 0 else [head, base]
        pair = [median_us(exe, case) for exe in binaries]
        pairs.append(pair if i % 2 == 0 else pair[::-1])
    ratios = [b / a for a, b in pairs]
    return dict(
        base_head_us=pairs,
        median_ratio=statistics.median(ratios),
        suspect=sum(v > LIMIT for v in ratios) >= 7,
    )


def compare(base, head, case):
    attempts = [sample(base, head, case)]
    if attempts[0]["suspect"]:
        attempts.append(sample(base, head, case))
    return dict(case=case, attempts=attempts, regression=attempts[-1]["suspect"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [compare(args.base, args.head, case) for case in CASES]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    for r in rows:
        ratio = r["attempts"][-1]["median_ratio"]
        print(f"{r['case']} candidate / baseline latency {ratio:.3f}")
    if any(r["regression"] for r in rows):
        raise SystemExit("Repeated GEMM regression above 30%")


if __name__ == "__main__":
    main()
