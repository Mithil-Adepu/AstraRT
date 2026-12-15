"""One-thread CPU comparisons with fixed inputs and checked outputs."""

import csv
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import torch
from torch import nn

import _references as native
from astrart import Runtime
from astrart_export import export
from astrart_export.gpt import export_gpt
from astrart_export.model import GPT
from astrart_gpt import load
from gguf_fixture import export_gguf


def onnx_linear(x, w):
    info = lambda name, shape: helper.make_tensor_value_info(
        name, TensorProto.FLOAT, shape
    )
    graph = helper.make_graph(
        [helper.make_node("Gemm", ["x", "w"], ["y"], transB=1)],
        "linear",
        [info("x", x.shape)],
        [info("y", [x.shape[0], w.shape[0]])],
        [numpy_helper.from_array(w, "w")],
    )
    proto = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
    )
    onnx.checker.check_model(proto)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(
        proto.SerializeToString(), opts, providers=["CPUExecutionProvider"]
    )
    return lambda: session.run(["y"], {"x": x})[0]


def measure(label, calls, raw, prepare=None):
    names = list(calls)

    def sample(name):
        if prepare:
            prepare(name)
        start = perf_counter_ns()
        output = calls[name]()
        elapsed = (perf_counter_ns() - start) / 1000
        if output is None:
            raise RuntimeError("missing result")
        return elapsed

    for _ in range(5):
        for name in names:
            sample(name)
    raw[label] = []
    for attempt in (1, 2):
        trials = {name: [] for name in names}
        for i in range(51):
            j = i % len(names)
            for name in names[j:] + names[:j]:
                trials[name].append(sample(name))
        raw[label].append(trials)
        rows = []
        for name, t in trials.items():
            rows.append(
                dict(
                    task=label,
                    engine=name,
                    median_us=float(np.median(t)),
                    p95_us=float(np.percentile(t, 95)),
                    cv_pct=float(np.std(t) / np.mean(t) * 100),
                    attempt=attempt,
                )
            )
        if max(r["cv_pct"] for r in rows) <= 5:
            break
    return rows


def dense(tmp, raw, m, k, n):
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(k, n, bias=False)).eval()
    tx = torch.randn(m, k)
    x = tx.numpy()
    w = model[0].weight.detach().numpy()
    label = f"linear-{m}x{k}x{n}"
    export(model, tx, tmp / label)
    rt = Runtime.load(tmp / label, prepack=True)
    calls = {
        "AstraRT": lambda: rt.run(x),
        "PyTorch": lambda: model[0](tx).numpy(),
        "Eigen": lambda: native.linear(x, w),
        "ONNX Runtime": onnx_linear(x, w),
    }
    reference = (x.astype(np.float64) @ w.astype(np.float64).T).astype(np.float32)
    errors = {}
    for name, fn in calls.items():
        result = fn()
        np.testing.assert_allclose(result, reference, atol=1e-5, rtol=1e-4)
        errors[name] = float(np.max(abs(result - reference)))
    rows = measure(label, calls, raw)
    for r in rows:
        r["max_abs"] = errors[r["engine"]]
        r["gflops"] = 2 * m * k * n / 1000 / r["median_us"]
    return rows


def decoder(tmp, raw):
    torch.manual_seed(42)
    model = GPT(context=64, width=128, heads=4, layers=2).eval()
    tokens = torch.randint(0, 256, (48,))
    prompt = tokens[:32].tolist()
    steps = tokens[32:].tolist()
    expected = model(tokens, torch.arange(48)).numpy()[31:]
    export_gpt(model, tmp / "model.npz")
    export_gguf(model, tmp / "model.gguf")
    engines = {
        "AstraRT": load(tmp / "model.npz"),
        "llama.cpp": native.Llama(str(tmp / "model.gguf")),
    }
    errors = {}
    for name, engine in engines.items():
        values = np.stack([engine.prefill(prompt)] + [engine.decode(i) for i in steps])
        # GGML uses a different GELU approximation in its GPT-2 graph.
        tol = 5e-4 if name == "llama.cpp" else 1e-5
        np.testing.assert_allclose(values, expected, atol=tol, rtol=1e-4)
        np.testing.assert_array_equal(values.argmax(1), expected.argmax(1))
        errors[name] = abs(values - expected)

    def advance(engine):
        for token in steps:
            logits = engine.decode(token)
        return logits

    prefill = {name: lambda e=e: e.prefill(prompt) for name, e in engines.items()}
    decode = {name: lambda e=e: advance(e) for name, e in engines.items()}
    rows = measure("prefill", prefill, raw)
    rows += measure("decode", decode, raw, lambda name: prefill[name]())
    for r in rows:
        pre = r["task"] == "prefill"
        diff = errors[r["engine"]]
        r["max_abs"] = float((diff[0] if pre else diff[1:]).max())
        r["tokens_s"] = (32 if pre else 16) * 1e6 / r["median_us"]
    return rows


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    folder = Path("build/results/release")
    folder.mkdir(exist_ok=True, parents=True)
    host = json.loads(
        subprocess.check_output(
            [sys.executable, "tools/hwchar/run.py", "build/release/hwchar"]
        )
    )
    host["packages"] = {
        k: version(k)
        for k in [
            "numpy",
            "torch",
            "cmeel-eigen",
            "pybind11",
            "onnx",
            "onnxruntime",
            "gguf",
        ]
    }
    for name, path in [("revision", "."), ("llama.cpp", "build/llama.cpp")]:
        host[name] = subprocess.check_output(
            ["git", "-C", path, "rev-parse", "HEAD"], text=True
        ).strip()
    samples, rows = {}, []
    with tempfile.TemporaryDirectory() as tmp:
        for m, k, n in [(1, 512, 512), (32, 512, 512), (256, 512, 512)]:
            rows.extend(dense(Path(tmp), samples, m, k, n))
        rows.extend(decoder(Path(tmp), samples))
    for name, value in [("host", host), ("samples", samples)]:
        (folder / f"{name}.json").write_text(
            json.dumps(value, indent=2, allow_nan=False) + "\n"
        )
    with (folder / "timing.csv").open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=[*rows[0], "tokens_s"], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    print((folder / "timing.csv").read_text())


if __name__ == "__main__":
    main()
