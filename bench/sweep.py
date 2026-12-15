import csv, itertools, json, subprocess, sys


def run(v, n, *tile):
    command = ["build/release/gemm_bench", str(v), str(n), *map(str, tile)]
    return next(
        csv.DictReader(subprocess.check_output(command, text=True).splitlines())
    )


if __name__ == "__main__":
    hw = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "hw.json"))
    if not hw["isa"]["avx2"]:
        sys.exit("AVX2 sweep requires AVX2")
    rows = []
    for tile in itertools.product([48, 64], [64, 128], [96, 128], [4, 6], [8, 16]):
        mc, kc, nc, mr, nr = tile
        if (
            kc * (mr + nr) * 4 > hw["L1"]
            or mc * kc * 8 > hw["L2"]
            or nc * kc * 8 > hw["L3"]
        ):
            continue
        rows.append(
            dict(zip(["MC", "KC", "NC", "MR", "NR"], tile), **run(5, 256, *tile))
        )
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
