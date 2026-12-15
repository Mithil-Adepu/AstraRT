import itertools

import numpy as np
import pytest
import torch
from torch import nn

from _astrart import EmulatedChain, cpu_budget
from astrart_export import export


@pytest.mark.parametrize("rows", [3, 129])
def test_all_placements(tmp_path, rows):
    torch.manual_seed(13)
    torch.set_num_threads(1)
    model = nn.Sequential(
        nn.Linear(17, 131),
        nn.ReLU(),
        nn.Linear(131, 48),
        nn.GELU(),
        nn.Linear(48, 9, bias=False),
    ).eval()
    x = torch.randn(rows, 17)
    export(model, x, tmp_path)
    chain = EmulatedChain(str(tmp_path), 3.0, min(2, cpu_budget()))
    dims = [17, 131, 48, 9]
    assert chain.shapes == [[rows, a, b] for a, b in zip(dims, dims[1:])]
    for parts in itertools.product("HD", repeat=3):
        mask = "".join(parts)
        data = torch.randn_like(x)
        y, stats = chain.run(data.numpy(), mask)
        np.testing.assert_allclose(
            y, model(data).detach().numpy(), atol=1e-5, rtol=1e-4
        )
        changes = [a != b for a, b in zip("H" + mask, mask + "H")]
        assert stats["copies"] == sum(changes)
        assert stats["bytes"] == 4 * rows * sum(d for d, c in zip(dims, changes) if c)
        assert stats["elapsed_ns"] >= stats["transfer_ns"] + sum(stats["node_ns"])
        assert stats["transfer_ns"] >= stats["bytes"] / 3.0
    with pytest.raises(ValueError):
        chain.run(x.numpy().reshape(17, rows), "HHH")
    with pytest.raises(ValueError):
        chain.run(x.numpy(), "H?")
    with pytest.raises(ValueError):
        EmulatedChain(str(tmp_path), 1.0, cpu_budget() + 1)


def test_reject_non_chain(tmp_path):
    class Branch(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(8, 8)
            self.b = nn.Linear(8, 8)

        def forward(self, x):
            return self.a(x) + self.b(x)

    export(Branch(), torch.randn(5, 8), tmp_path)
    with pytest.raises(ValueError):
        EmulatedChain(str(tmp_path), 1.0, 1)
