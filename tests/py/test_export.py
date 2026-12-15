import torch, pytest
from models.mlp import MLP
from astrart_export import export


def test_wire(tmp_path):
    g = export(MLP(), torch.randn(8, 64), tmp_path)
    assert all(t.get("w_off", 0) % 64 == 0 for t in g["tensors"])
    assert (tmp_path / "weights.bin").read_bytes()[:4] == b"ASTW"
    assert [n["op"] for n in g["nodes"]] == ["Gemm", "Add", "Relu", "Gemm", "Add"]
    with pytest.raises(ValueError, match="sin"):
        export(lambda x: x.sin(), torch.ones(1), tmp_path)
