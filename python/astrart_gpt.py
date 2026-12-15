"""Torch-free GPT inference for a single sequence."""

import numpy as np
from _astra_gpt import Decoder


def load(path, buckets=None):
    with np.load(path, allow_pickle=False) as archive:
        config = archive["config"]
        if config.shape != (6,) or config.dtype != np.int64 or np.any(config <= 0):
            raise ValueError("invalid GPT configuration")
        limit = int(config[1])
        if buckets is None:
            buckets = [
                2**i for i in range(3, limit.bit_length()) if 2**i < limit
            ] + [limit]
        return Decoder.load(config.tolist(), archive, buckets)
