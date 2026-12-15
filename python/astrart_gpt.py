"""Torch-free GPT inference with contiguous or paged KV storage."""

import numpy as np
from _astra_gpt import Decoder, PagedDecoder, projection_simd


def load(path, buckets=None, *, precision="fp32"):
    return _load(path, buckets, Decoder.load, precision)


def load_paged(path, *, blocks, block_tokens=16, buckets=None, precision="fp32"):
    """One fixed pool for independently advancing sequences."""
    if any(
        not isinstance(x, (int, np.integer)) or x < 1 for x in (blocks, block_tokens)
    ):
        raise ValueError("positive integer block count and size required")
    return _load(path, buckets, PagedDecoder.load, block_tokens, blocks, precision)


def _load(path, buckets, loader, *options):
    with np.load(path, allow_pickle=False) as archive:
        if "config" not in archive.files:
            raise ValueError("missing GPT configuration")
        config = archive["config"]
        if config.shape != (6,) or config.dtype != np.int64 or np.any(config <= 0):
            raise ValueError("invalid GPT configuration")
        limit = int(config[1])
        if buckets is None:
            buckets = [
                2**i for i in range(3, limit.bit_length()) if 2**i < limit
            ] + [limit]
        buckets = list(buckets)
        if not buckets or any(
            not isinstance(n, (int, np.integer)) or not 0 < n <= limit for n in buckets
        ):
            raise ValueError(
                "bucket sizes must be positive integers within the context"
            )
        return loader(config.tolist(), archive, buckets, *options)


def byte_tokenizer():
    """Stable 256-token UTF-8 byte vocabulary with no network downloads."""
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tokenizer = Tokenizer(models.BPE({ch: i for i, ch in enumerate(alphabet)}, []))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


def sample(logits, *, temperature=0.0, top_k=0, rng=None):
    """Zero temperature is greedy. Zero top_k uses all logits."""
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim != 1 or not x.size or not np.all(np.isfinite(x)):
        raise ValueError("expected a finite logit vector")
    if not isinstance(top_k, (int, np.integer)) or not 0 <= top_k <= x.size:
        raise ValueError("invalid top_k")
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("invalid temperature")
    if temperature == 0 or top_k == 1:
        return int(np.argmax(x))
    indices = np.argsort(-x, kind="stable")[: top_k or x.size]
    with np.errstate(over="ignore"):
        probs = np.exp((x[indices] - x[indices[0]]) / temperature)
    if rng is None:
        rng = np.random.default_rng()
    return int(rng.choice(indices, p=probs / probs.sum()))


def generate(engine, prompt, steps, *, seed=42, temperature=0.0, top_k=0):
    if steps < 0:
        raise ValueError("negative token count")
    if not steps:
        return []
    # The final sample needs no subsequent forward pass.
    if not len(prompt) or len(prompt) + steps - 1 > engine.capacity:
        raise ValueError(
            f"prompt and requested steps exceed context or prompt is empty (capacity {engine.capacity})"
        )
    if (
        not 0 <= top_k <= engine.vocab
        or not np.isfinite(temperature)
        or temperature < 0
    ):
        raise ValueError("invalid sampling settings")
    rng = np.random.default_rng(seed)
    logits = engine.prefill(prompt)
    result = []
    for i in range(steps):
        token = sample(logits, temperature=temperature, top_k=top_k, rng=rng)
        result.append(token)
        if i + 1 < steps:
            logits = engine.decode(token)
    return result


def load_server(
    path,
    *,
    blocks,
    max_batch,
    max_outstanding,
    block_tokens=16,
    buckets=None,
    precision="fp32",
):
    """Create an in-process greedy generation queue with bounded admission."""
    from _astra_gpt import Server

    return _load(
        path,
        buckets,
        Server.load,
        block_tokens,
        blocks,
        precision,
        max_batch,
        max_outstanding,
    )
