"""Run in a fresh environment without torch or the source tree."""

from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
import sys

import numpy as np
from astrart import Runtime
from astrart_gpt import load, load_server
from astrart_tools.placement import CostModel

assert find_spec("torch") is None
assert version("astrart") == "1.0.0"
fixtures = Path(sys.argv[1])
mlp = fixtures / "mlp"
x = np.fromfile(mlp / "input.bin", dtype=np.float32).reshape(8, 64)
expected = np.fromfile(mlp / "expected.bin", dtype=np.float32).reshape(8, 16)
y = Runtime.load(mlp, fuse=True, prepack=True).run(x)
np.testing.assert_allclose(y, expected, atol=1e-5, rtol=1e-4)
path = fixtures / "gpt.npz"
engine = load(path, precision="int8")
token = engine.prefill([1, 2, 3]).argmax()
server = load_server(
    path, blocks=8, block_tokens=8, max_batch=2, max_outstanding=4, precision="int8"
)
assert server.submit([1, 2, 3], 2).result()[0][0] == token
print("Wheel passed graph, GPT and queue checks without PyTorch")
