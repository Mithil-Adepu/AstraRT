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
