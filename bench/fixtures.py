"""Generate local single-input fixtures for native sanitized inference tests."""

from pathlib import Path
import sys
import torch
from astrart_export import export
from models.transformer_block import TransformerBlock
from models.mlp import MLP

torch.manual_seed(42)
torch.set_num_threads(1)
for name, model in [("mlp", MLP()), ("transformer", TransformerBlock())]:
    path = Path(sys.argv[1]) / name
    x = torch.randn(*(model.shape if name == "transformer" else (8, 64)))
    export(model, x, path)
    x.numpy().tofile(path / "input.bin")
    model(x).detach().numpy().tofile(path / "expected.bin")
