import numpy as np
import torch
from models.gpt import GPT
from astrart_export.gpt import export_gpt


def test_fx_causal(tmp_path):
    torch.manual_seed(7)
    model = GPT()
    ids = torch.arange(13)
    graph = torch.fx.symbolic_trace(model)
    torch.testing.assert_close(graph(ids, ids)[:7], model(ids[:7], ids[:7]))
    export_gpt(model, tmp_path / "gpt.npz")
    with np.load(tmp_path / "gpt.npz", allow_pickle=False) as weights:
        assert weights["blocks.0.qkv.weight"].shape == (64, 192)
        assert weights["config"].tolist() == [2, 128, 64, 4, 2, 256]
