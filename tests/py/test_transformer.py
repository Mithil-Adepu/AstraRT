import pytest, torch, numpy as np
from astrart import Runtime
from astrart_export import export

torch.set_num_threads(1)
from models.transformer_block import TransformerBlock


@pytest.mark.parametrize("bench", [False, True])
def test_transformer(tmp_path, bench):
    torch.manual_seed(42)
    model = TransformerBlock(bench).eval()
    x = torch.randn(*model.shape)
    export(model, x, tmp_path)
    expected = model(x).detach().numpy()
    for fused in (False, True):
        rt = Runtime.load(tmp_path, fuse=fused, prepack=fused)
        np.testing.assert_allclose(rt.run(x.numpy()), expected, atol=1e-5, rtol=1e-4)


def test_trace(tmp_path):
    import json

    model = TransformerBlock()
    x = torch.randn(*model.shape)
    graph = export(model, x, tmp_path)
    rt = Runtime.load(tmp_path, profile=True, capture=True)
    output = rt.run(x.numpy())
    path = tmp_path / "trace.json"
    rt.native.trace(str(path))
    events = json.loads(path.read_text())
    assert all(e["ph"] == "X" and e["dur"] >= 0 for e in events)
    assert any(e["args"]["pack_ns"] > 0 for e in events if e["name"] == "MatMul")
    acts = rt.native.activations()
    assert len(acts) == len(events)
    np.testing.assert_array_equal(list(acts.values())[-1], output)
    np.testing.assert_allclose(
        list(acts.values())[0], model.ln1(x).detach().numpy(), rtol=1e-4, atol=1e-5
    )
