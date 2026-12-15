import numpy as np
import torch
from astrart_export.model import GPT


def export_gpt(model, path):
    """Validate FX traceability and write contiguous input-major projections."""
    if type(model) is not GPT:
        raise TypeError("expected models.gpt.GPT")
    torch.fx.symbolic_trace(model)
    tensors = {}
    for name, value in model.state_dict().items():
        if value.dtype != torch.float32:
            raise TypeError("GPT requires float32")
        a = value.detach().cpu().numpy()
        if name.startswith("blocks.") and a.ndim == 2:
            a = a.T
        tensors[name] = np.ascontiguousarray(a)
    config = [
        2,
        model.position.num_embeddings,
        model.token.embedding_dim,
        model.heads,
        len(model.blocks),
        model.token.num_embeddings,
    ]
    with open(path, "wb") as f:
        np.savez(f, config=np.array(config, dtype=np.int64), **tensors)
