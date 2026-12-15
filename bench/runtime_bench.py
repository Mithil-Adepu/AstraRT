import csv, math, statistics, sys, tempfile, time, resource
import torch
from models.mlp import MLP
from astrart_export import export
from astrart import Runtime

torch.set_num_threads(1)
torch.manual_seed(42)


def sample(fn, count=51):
    for _ in range(5):
        fn()
    for attempt in [1, 2]:
        values = []
        for i in range(count):
            start = time.perf_counter_ns()
            fn()
            values.append((time.perf_counter_ns() - start) / 1e3)
        cv = statistics.pstdev(values) / statistics.mean(values) * 100
        if cv <= 5:
            break
    return [
        statistics.median(values),
        sorted(values)[math.ceil(0.95 * count) - 1],
        round(cv, 2),
        attempt,
    ]


@torch.no_grad()
def study():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        "batch,fused,prepack,pack_us,nodes,arena_bytes,raw,aligned,median_us,p95_us,cv,attempts".split(
            ","
        )
    )
    with tempfile.TemporaryDirectory() as path:
        model = MLP().eval()
        for batch in [1, 8, 32, 128, 512]:
            x = torch.randn(batch, 64)
            export(model, x, path)
            for fuse in [False, True]:
                for pack in [False, True]:
                    rt = Runtime.load(path, fuse=fuse, prepack=pack)
                    meta = rt.native.stats()
                    data = x.numpy()
                    writer.writerow(
                        [
                            batch,
                            int(fuse),
                            int(pack),
                            *[
                                meta[k]
                                for k in ("pack_us", "nodes", "arena", "raw", "aligned")
                            ],
                            *sample(lambda: rt.run(data)),
                        ]
                    )


if __name__ == "__main__":
    study()
