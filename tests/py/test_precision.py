import pytest
import numpy as np
import torch
from astrart_export.gpt import export_gpt
from astrart_gpt import load, load_paged, projection_simd
from models.gpt import GPT


@torch.no_grad()
def convert_reference(model, mode):
    for block in model.blocks:
        for linear in (block.qkv, block.proj, block.up, block.down):
            w = linear.weight
            if mode == "int8":
                scale = w.abs().amax(1, keepdim=True) / 127
                scale[scale == 0] = 1
                q = w / scale
                w.copy_(q.sign() * (q.abs() + 0.5).floor().clamp(max=127) * scale)
            else:
                w.copy_(
                    w.to({"fp16": torch.float16, "bf16": torch.bfloat16}[mode]).float()
                )


@pytest.mark.parametrize("mode", ["fp16", "bf16", "int8"])
@pytest.mark.parametrize("isa", ["scalar", "avx2"])
@torch.inference_mode()
def test_low_precision(tmp_path, monkeypatch, mode, isa):
    torch.set_num_threads(1)
    monkeypatch.setenv("ASTRA_FORCE_ISA", isa)
    if isa == "scalar":
        assert not projection_simd()
    torch.manual_seed(42)
    model = GPT(width=30, layers=2, heads=3, context=43)
    model.blocks[0].qkv.weight[0].zero_()
    path = tmp_path / "gpt"
    export_gpt(model, path)
    plain = load(path, precision=mode)
    pool = load_paged(path, blocks=8, block_tokens=7, precision=mode)
    expected_bytes = 2 * (12 * 30 * 30 + 4 * 9 * 30 if mode == "int8" else 24 * 30 * 30)
    assert (
        plain.stats()["projection_bytes"]
        == pool.stats()["projection_bytes"]
        == expected_bytes
    )
    convert_reference(model, mode)
    ids = torch.randint(0, 256, (43,))
    prefix = ids[:9].tolist()
    handle, y = pool.create(prefix)
    x = plain.prefill(prefix)
    for n in range(9, 44):
        ref = model(ids[:n], torch.arange(n))[-1].numpy()
        for actual in (x, y):
            np.testing.assert_allclose(actual, ref, rtol=1e-4, atol=1e-5)
        if n < 43:
            token = int(ids[n])
            x = plain.decode(token)
            y = pool.append(handle, token)
    pool.free(handle)


def test_default_and_rejection(tmp_path):
    model = GPT()
    path = tmp_path / "gpt"
    export_gpt(model, path)
    assert load(path).stats()["projection_bytes"] == 2 * 12 * 64 * 64 * 4
    with pytest.raises(ValueError):
        load(path, precision="bad")


def test_metrics_and_context_rollover(tmp_path):
    from precision_eval import score, evaluate

    logits = np.array([[10000.0, 10000.0], [-1e4, -1e4]])
    metrics = score(logits, logits, [0, 1])
    assert metrics["perplexity"] == pytest.approx(2)
    assert metrics["max_abs"] == 0
    path = tmp_path / "tiny"
    export_gpt(GPT(context=4), path)
    results = evaluate(path, list(range(10)))
    assert all(
        v["tokens"] == 9 and np.isfinite(v["perplexity"]) for v in results.values()
    )
    assert results["fp32"]["rmse"] == 0 and results["int8"]["rmse"] > 0
