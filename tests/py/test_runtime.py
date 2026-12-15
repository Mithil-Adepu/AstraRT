import torch, pytest, json, numpy as np
from torch import nn
from models.mlp import MLP
from astrart_export import export
from astrart import Runtime

torch.set_num_threads(1)
torch.manual_seed(42)


class Add(nn.Module):
    def forward(self, x, y):
        return x + y


@pytest.mark.parametrize(
    "model,shapes",
    [
        (MLP(), [(8, 64)]),
        (nn.Sequential(nn.Linear(7, 3, bias=False)), [(9, 7)]),
        (nn.ReLU(), [(3, 4)]),
        (Add(), [(2, 3, 4), (3, 4)]),
    ],
)
def test_golden(model, shapes, tmp_path):
    inputs = tuple(torch.randn(*s) for s in shapes)
    export(model, inputs, tmp_path)
    rt = Runtime.load(tmp_path)
    for _ in range(3):
        inputs = tuple(torch.randn(*s) for s in shapes)
        np.testing.assert_allclose(
            rt.run(*(x.numpy() for x in inputs)),
            model(*inputs).detach().numpy(),
            atol=1e-5,
            rtol=1e-4,
        )


def test_corruption(tmp_path):
    export(MLP(), torch.ones(8, 64), tmp_path)
    path = tmp_path / "weights.bin"
    original = path.read_bytes()
    for offset in (0, 4, 8, 12, 16, 20, 24, 32, 40, len(original) - 1):
        b = bytearray(original)
        b[offset] ^= 1
        path.write_bytes(b)
        with pytest.raises(ValueError):
            Runtime.load(tmp_path)
    for data in (b"", original[:-1]):
        path.write_bytes(data)
        with pytest.raises(ValueError):
            Runtime.load(tmp_path)
    path.write_bytes(original)
    graph = tmp_path / "graph.json"
    raw = graph.read_text()
    for corrupt in [
        lambda g: g.update(version=3),
        lambda g: g["nodes"][0]["attrs"].pop("alpha"),
        lambda g: g["nodes"][0]["attrs"].update(beta=1.0),
        lambda g: g["nodes"][0].update(op="Unknown"),
        lambda g: g["nodes"][0].update(**{"in": [99, 1]}),
        lambda g: g["nodes"].reverse(),
        lambda g: g["tensors"][0].update(shape=[1, 0]),
        lambda g: g["tensors"][0].update(shape=[8, 5]),
        lambda g: g["tensors"][0].update(dtype="fp16"),
    ]:
        g = json.loads(raw)
        corrupt(g)
        graph.write_text(json.dumps(g))
        with pytest.raises(ValueError):
            Runtime.load(tmp_path)


def test_fuse(tmp_path):
    x = torch.randn(17, 64)
    export(MLP(), x, tmp_path)
    a = Runtime.load(tmp_path, fuse=False)
    b = Runtime.load(tmp_path, fuse=True)
    assert a.native.stats()["nodes"] == 5 and b.native.stats()["nodes"] == 2
    np.testing.assert_allclose(a.run(x.numpy()), b.run(x.numpy()), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("threads", [1, 2])
def test_pack(tmp_path, threads):
    model = MLP(65, 137, 31)
    x = torch.randn(71, 65)
    export(model, x, tmp_path)
    rt = Runtime.load(tmp_path, fuse=True, prepack=True, threads=threads)
    np.testing.assert_allclose(
        rt.run(x.numpy()), model(x).detach().numpy(), atol=1e-5, rtol=1e-4
    )


def test_fold(tmp_path):
    model = MLP()
    x = torch.randn(8, 64)
    g = export(model, x, tmp_path)
    i = g["nodes"][1]["in"][1]
    j = len(g["tensors"])
    g["tensors"].append(
        dict(id=j, name="constant", kind="activation", dtype="f32", shape=[128])
    )
    g["nodes"][1]["in"][1] = j
    g["nodes"].insert(0, {"id": 0, "op": "Relu", "in": [i], "out": [j], "attrs": {}})
    for index, node in enumerate(g["nodes"]):
        node["id"] = index
    (tmp_path / "graph.json").write_text(json.dumps(g))
    rt = Runtime.load(tmp_path)
    assert rt.native.stats()["nodes"] == 5
    model.fc1.bias.data.relu_()
    np.testing.assert_allclose(
        rt.run(x.numpy()), model(x).detach().numpy(), atol=1e-5, rtol=1e-4
    )


@pytest.mark.parametrize(
    "layer",
    [nn.LayerNorm(32), nn.GELU(), nn.GELU(approximate="tanh"), nn.Softmax(dim=-1)],
)
def test_rows(layer, tmp_path):
    x = torch.randn(1, 8, 32)
    model = nn.Sequential(layer)
    export(model, x, tmp_path)
    np.testing.assert_allclose(
        Runtime.load(tmp_path).run(x.numpy()),
        model(x).detach().numpy(),
        atol=1e-5,
        rtol=1e-4,
    )


class AttentionProduct(nn.Module):
    def forward(self, x, y):
        a = x.transpose(1, 2)
        b = y.transpose(1, 2)
        return ((a @ b.transpose(-2, -1)) * 0.25).transpose(1, 2)


def test_attention_strides(tmp_path):
    x = torch.randn(2, 7, 3, 9)
    y = torch.randn(2, 5, 3, 9)
    model = AttentionProduct()
    g = export(model, (x, y), tmp_path)
    assert g["nodes"][-1]["op"] == "Contiguous"
    assert any(n["attrs"].get("transB") for n in g["nodes"])
    rt = Runtime.load(tmp_path)
    assert rt.native.stats()["scratch"] == (7 + 5) * 9 * 4
    np.testing.assert_allclose(
        rt.run(x.numpy(), y.numpy()), model(x, y).numpy(), atol=1e-5, rtol=1e-4
    )
    g["nodes"][0]["attrs"]["perm"] = [0, 0, 0, 1]
    (tmp_path / "graph.json").write_text(json.dumps(g))
    with pytest.raises(ValueError):
        Runtime.load(tmp_path)


def test_inter_op(tmp_path):
    import _astrart

    class Branches(nn.Module):
        def __init__(self):
            super().__init__()
            self.left = nn.Linear(64, 64)
            self.right = nn.Linear(64, 64)

        def forward(self, x):
            return self.left(x) + self.right(x)

    model = Branches().eval()
    x = torch.randn(32, 64)
    export(model, x, tmp_path)
    with pytest.raises(ValueError):
        Runtime.load(tmp_path, inter_op=2, threads=_astrart.cpu_budget())
    if _astrart.cpu_budget() < 2:
        pytest.skip("requires two CPUs")
    serial = Runtime.load(tmp_path, prepack=True)
    parallel = Runtime.load(tmp_path, prepack=True, inter_op=2, capture=True)
    for _ in range(20):
        a = torch.randn_like(x).numpy()
        np.testing.assert_array_equal(serial.run(a), parallel.run(a))
