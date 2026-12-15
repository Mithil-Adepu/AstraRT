"""Export a seeded CPU model and validate one inference with diagnostics."""

import argparse
from pathlib import Path
import numpy as np
import torch
from astrart import Runtime
from astrart_export import export
from models.transformer_block import TransformerBlock
from models.mlp import MLP


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["mlp", "unit", "transformer"])
    parser.add_argument("--out", type=Path, default=Path("build/demo"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = (
        MLP() if args.model == "mlp" else TransformerBlock(args.model == "transformer")
    ).eval()
    x = torch.randn(*(model.shape if args.model != "mlp" else (8, 64)))
    folder = args.out / args.model
    export(model, x, folder)
    rt = Runtime.load(folder, fuse=True, prepack=True, profile=True, capture=True)
    actual = rt.run(x.numpy())
    expected = model(x).numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
    rt.native.trace(str(folder / "trace.json"))
    np.savez(folder / "activations.npz", **rt.native.activations())
    print(args.model, "max absolute error", np.max(np.abs(expected - actual)))
    print(rt.native.stats())
    print("Wrote model, trace and activations to", folder)


if __name__ == "__main__":
    main()
