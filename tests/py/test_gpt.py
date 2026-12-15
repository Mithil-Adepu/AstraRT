from astrart_gpt import byte_tokenizer, generate, sample
from astrart_gpt import load
import pytest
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


@torch.inference_mode()
def test_prefix_equivalence(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = GPT(context=67, width=48, heads=4, layers=3).eval()
    path = tmp_path / "gpt.npz"
    export_gpt(model, path)
    ids = torch.randint(0, 256, (67,))
    engine = load(path, [8, 16, 32, 64, 67])
    exact = load(path, list(range(1, 68)))
    initial = engine.stats()
    assert initial["plans"] == 10
    for length in (1, 7, 9, 31, 33, 65):
        prefix = ids[:length].tolist()
        expected = exact.prefill(prefix)
        for pad in (0, 255):
            np.testing.assert_allclose(
                engine.prefill(prefix, pad), expected, atol=1e-5, rtol=1e-4
            )
            np.testing.assert_allclose(
                engine.decode(int(ids[length])),
                exact.prefill(ids[: length + 1].tolist()),
                atol=1e-5,
                rtol=1e-4,
            )
    result = engine.prefill(ids[:5].tolist(), 255)
    for n in range(5, 68):
        expected = model(ids[:n], torch.arange(n))[-1].numpy()
        np.testing.assert_allclose(result, expected, atol=1e-5, rtol=1e-4)
        assert engine.stats()["position"] == n
        if n < 67:
            result = engine.decode(int(ids[n]))
    with pytest.raises(ValueError):
        engine.decode(0)
    engine.reset()
    assert engine.stats() == initial
    with pytest.raises(ValueError):
        engine.prefill([])
    with pytest.raises(ValueError):
        engine.prefill([256])


def test_bad_checkpoint(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, config=[2, 8, 4, 2, 1, 8], wrong=np.zeros(3))
    with pytest.raises(ValueError):
        load(path)


def test_sampling():
    x = [1000, 999, 990, -8]
    assert sample(x) == 0
    rng = np.random.default_rng(45)
    assert {sample(x, temperature=2, top_k=2, rng=rng) for _ in range(100)} == {0, 1}
    for kwargs in [dict(temperature=-1), dict(top_k=5), dict(temperature=float("nan"))]:
        with pytest.raises(ValueError):
            sample(x, **kwargs)


def test_generation(tmp_path):
    tok = byte_tokenizer()
    text = "Astra ✓ नमस्ते"
    ids = tok.encode(text).ids
    assert tok.decode(ids) == text
    assert len(ids) == len(text.encode())
    path = tmp_path / "tiny"
    export_gpt(GPT(), path)
    engine = load(path)

    def run():
        return generate(engine, ids, 12, temperature=0.9, top_k=5, seed=17)

    a = run()
    assert len(a) == 12 and run() == a


def test_generation_bounds(tmp_path):
    path = tmp_path / "model.npz"
    export_gpt(GPT(context=8), path)
    engine = load(path)
    engine.prefill([1, 2])
    before = engine.stats()
    with pytest.raises(ValueError):
        generate(engine, [3], 9)
    with pytest.raises(ValueError):
        generate(engine, [3], 3, temperature=-1)
    with pytest.raises(ValueError):
        load(path, [-1, 8])
    assert engine.stats() == before
    assert len(generate(engine, [3], 8)) == 8
