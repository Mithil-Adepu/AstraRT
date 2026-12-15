import _astrart
import numpy as np
import pytest


@pytest.mark.parametrize("isa", ["scalar", "avx2", "avx512"])
@pytest.mark.parametrize("trans", [True, False])
def test_all_kernels(monkeypatch, isa, trans):
    monkeypatch.setenv("ASTRA_FORCE_ISA", isa)
    rng = np.random.default_rng(42)
    for n in (1, 7, 63, 65, 127):
        a = rng.uniform(-0.2, 0.2, (n + 2, n + 4)).astype("f")
        b = rng.uniform(-0.2, 0.2, (n + 4, n)).astype("f")
        expected = a @ b
        operand = np.ascontiguousarray(b.T if trans else b)
        for version in range(1, 7):
            np.testing.assert_allclose(
                _astrart._gemm(a, operand, version, trans),
                expected,
                atol=1e-5,
                rtol=1e-4,
            )
