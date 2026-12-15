"""Run each model/engine in a fresh process to isolate high-water RSS."""

import csv, json, resource, subprocess, sys, tempfile
from pathlib import Path


def worker(name, engine):
    from runtime_bench import sample
    import torch
    import numpy as np
    from astrart import Runtime
    from astrart_export import export
    from models.mlp import MLP
    from models.transformer_block import TransformerBlock

    torch.set_num_threads(1)
    torch.manual_seed(42)
    with torch.inference_mode(), tempfile.TemporaryDirectory() as path:
        model = (MLP() if name == "mlp" else TransformerBlock(True)).eval()
        x = torch.randn(*((8, 64) if name == "mlp" else model.shape))
        data = x.numpy()
        metrics = {}
        if engine == "torch":
            fn = lambda: model(x)
        else:
            export(model, x, path)
            rt = Runtime.load(path, prepack=True, fuse=True)
            metrics = rt.native.stats()
            fn = lambda: rt.run(data)
            np.testing.assert_allclose(fn(), model(x).numpy(), rtol=1e-4, atol=1e-5)
        timing = sample(fn, 51)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        pack = ""
        if engine != "torch":
            traced = Runtime.load(path, prepack=True, fuse=True, profile=True)
            traced.run(data)
            trace = Path(path) / "trace.json"
            traced.native.trace(str(trace))
            pack = (
                sum(e["args"]["pack_ns"] for e in json.loads(trace.read_text())) / 1000
            )
        print(
            json.dumps(
                [
                    name,
                    engine,
                    *timing,
                    rss,
                    metrics.get("arena", ""),
                    metrics.get("scratch", ""),
                    metrics.get("pack_us", ""),
                    pack,
                ]
            )
        )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(*sys.argv[1:])
    else:
        out = csv.writer(sys.stdout, lineterminator="\n")
        out.writerow(
            "model,engine,median_us,p95_us,cv,attempts,rss_KiB,arena_bytes,scratch_bytes,weight_pack_us,attention_pack_us".split(
                ","
            )
        )
        for name in ["mlp", "transformer"]:
            for engine in ["torch", "astra"]:
                out.writerow(
                    json.loads(
                        subprocess.check_output(
                            [sys.executable, __file__, name, engine], text=True
                        )
                    )
                )
