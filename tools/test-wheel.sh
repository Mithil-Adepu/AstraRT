#!/usr/bin/env bash
set -euo pipefail
unset PYTHONPATH
version=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)
wheel=(dist/astrart-"$version"-*.whl)
# Test the packaged exporter in the build environment with its CPU Torch.
python -m pip install --no-deps --upgrade --target build/wheel-export "${wheel[@]}"
export PYTHONPATH="$PWD/build/wheel-export"
python - <<'PY'
from pathlib import Path
import torch
from astrart_export import export
from astrart_export.gpt import export_gpt
from astrart_export.model import GPT

torch.manual_seed(42)
torch.set_num_threads(1)
root = Path("build/wheel-fixtures")
mlp = torch.nn.Sequential(torch.nn.Linear(64,128),torch.nn.ReLU(),torch.nn.Linear(128,16)).eval()
x = torch.randn(8,64)
export(mlp, x, root / "mlp")
x.numpy().tofile(root / "mlp/input.bin")
mlp(x).detach().numpy().tofile(root / "mlp/expected.bin")
export_gpt(GPT().eval(), root / "gpt.npz")
PY
# Inference must work without access to the build environment or source path.
unset PYTHONPATH
python -m venv build/wheel-test
build/wheel-test/bin/python -m pip install --force-reinstall "${wheel[@]}"
build/wheel-test/bin/python -I tests/wheel_smoke.py build/wheel-fixtures
build/wheel-test/bin/astrart-generate "Astra" --tokens 4 --checkpoint build/wheel-fixtures/gpt.npz
build/wheel-test/bin/astrart-eval build/wheel-fixtures/gpt.npz README.md >build/precision-smoke.json
