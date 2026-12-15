import numpy as np
import pytest
import torch
from astrart_export.gpt import export_gpt
from astrart_gpt import load, load_paged
from models.gpt import GPT


@pytest.fixture
def checkpoint(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(123)
    model = GPT(context=67, width=48, heads=4, layers=2).eval()
    path = tmp_path / "weights"
    export_gpt(model, path)
    return model, path


@pytest.mark.parametrize("span", [1, 7, 16, 33, 67])
@torch.inference_mode()
def test_recycled_pages(checkpoint, span):
    model, path = checkpoint
    pool = load_paged(path, block_tokens=span, blocks=3 * ((67 + span - 1) // span))
    baseline = load(path)
    initial = pool.stats()
    live = {}

    def verify(ids, logits):
        reference = model(torch.tensor(ids), torch.arange(len(ids)))[-1].numpy()
        for expected in (reference, baseline.prefill(ids)):
            np.testing.assert_allclose(logits, expected, atol=1e-5, rtol=1e-4)
        assert pool.check()
        stats = pool.stats()
        tokens = sum(map(len, live.values()))
        assert stats["tokens"] == tokens
        assert (stats["blocks"] - stats["free_blocks"]) * span == tokens + stats[
            "tail_tokens"
        ]

    def start(ids):
        handle, out = pool.create(ids, pad=255)
        live[handle] = ids
        verify(ids, out)
        return handle

    a = start([1, 2, 3])
    b = start(list(range(21)))
    c = start([5, 9, 23, 1, 0])
    for i in range(62):
        if i == 10:
            pool.free(b)
            del live[b]
            old = b
            b = start([41, 9])
            with pytest.raises(ValueError):
                pool.append(old, 3)
            with pytest.raises(ValueError):
                pool.free(old)
        for handle in (a, b, c):
            token = (handle * 13 + i) % 256
            live[handle].append(token)
            verify(live[handle], pool.append(handle, token))
    with pytest.raises(ValueError):
        pool.append(c, 0)
    for handle in live:
        pool.free(handle)
    assert pool.stats() == initial and pool.check()


def test_failed_growth_can_retry(checkpoint):
    _, path = checkpoint
    pool = load_paged(path, block_tokens=4, blocks=2)
    a, _ = pool.create([1, 2, 3, 4])
    b, _ = pool.create([6])
    before = pool.stats()
    with pytest.raises(MemoryError):
        pool.append(a, 5)
    with pytest.raises(MemoryError):
        pool.create([7])
    with pytest.raises(ValueError):
        pool.append(b, -1)
    with pytest.raises(ValueError):
        pool.create([])
    assert pool.stats() == before
    pool.free(b)
    np.testing.assert_allclose(
        pool.append(a, 5), load(path).prefill([1, 2, 3, 4, 5]), atol=1e-5, rtol=1e-4
    )
    assert pool.check()


@pytest.mark.parametrize("mode", ["fp32", "bf16", "fp16", "int8"])
def test_mixed_batch(checkpoint, mode):
    _, path = checkpoint
    pool = load_paged(path, block_tokens=4, blocks=120, precision=mode)
    serial = load_paged(path, block_tokens=4, blocks=120, precision=mode)
    prefix = [1, 2, 3, 4]
    root, _ = pool.create(prefix)
    handles = [pool.fork(root) for _ in range(4)]
    pool.free(root)
    prompts = [prefix] * 4 + [list(range(i)) for i in (1, 7, 31, 32, 33)]
    handles += [pool.create(x)[0] for x in prompts[4:]]
    refs = [serial.create(x)[0] for x in prompts]
    before = pool.stats()
    with pytest.raises(ValueError):
        pool.append_batch(handles + handles[:1], [0] * 10)
    assert pool.stats() == before
    for step in range(20):
        tokens = list(range(step, step + len(handles)))
        got = pool.append_batch(handles, tokens)
        expected = [serial.append(i, t) for i, t in zip(refs, tokens)]
        np.testing.assert_array_equal(got, expected)
        assert pool.check()
    for h in handles:
        pool.free(h)
    assert pool.stats()["free_blocks"] == 120


def test_batch_exhaustion_is_atomic(checkpoint):
    _, path = checkpoint
    pool = load_paged(path, block_tokens=1, blocks=3)
    ids = [pool.create([i])[0] for i in range(2)]
    with pytest.raises(MemoryError):
        pool.append_batch(ids, [3, 4])
    assert pool.stats()["tokens"] == 2
    assert pool.check()


@pytest.mark.parametrize("mode", ["fp32", "int8"])
def test_serving(checkpoint, mode):
    from astrart_gpt import load_server

    _, path = checkpoint
    server = load_server(
        path, blocks=24, block_tokens=4, max_batch=8, max_outstanding=64, precision=mode
    )
    single = load(path, precision=mode)
    requests = [(list(range(1 + i % 11)), i % 12 + 1) for i in range(64)]
    tickets = [server.submit(prompt, n) for prompt, n in requests]
    for (prompt, n), ticket in zip(requests, tickets):
        result, ms = ticket.result()
        assert ms > 0
        expected = [single.prefill(prompt).argmax()]
        for _ in range(n - 1):
            expected.append(single.decode(int(expected[-1])).argmax())
        assert expected == result
        with pytest.raises(ValueError):
            ticket.result()
    assert 1 <= server.peak_batch <= 8
