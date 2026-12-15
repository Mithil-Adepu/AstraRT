from itertools import product
import pytest
from placement import CostModel


def test_calibration():
    rows = []
    for k, n in [(8, 16), (64, 16), (16, 32), (128, 64)]:
        t = 200 + 2 * 8 * k * n + 4 * 8 * n
        rows.append(
            dict(shape=(8, k, n), host_ns=t, device_ns=t * 2, copy_ns=10, copy_bytes=40)
        )
    model = CostModel.calibrate(rows, 1, 64)
    assert model.ns_per_byte == 0.25
    assert model.compute((8, 32, 8), "D") == pytest.approx(
        2 * (200 + 2 * 8 * 32 * 8 + 4 * 8 * 8)
    )
    with pytest.raises(ValueError):
        CostModel.calibrate([rows[0]] * 3, 1, 64)


def test_minimum_with_residency():
    model = CostModel([1, 100, 0], [100, 1, 0], 0.001, 2, 64)
    widths = [8, 8, 512, 512, 16, 8]
    shapes = [(128, a, b) for a, b in zip(widths, widths[1:])]
    mask, ns = model.plan(shapes)
    assert set(mask) == set("HD")
    scores = []
    for p in product("HD", repeat=len(shapes)):
        route = "".join(p)
        transfers = sum(
            4 * 128 * w for w, a, b in zip(widths, "H" + route, route + "H") if a != b
        )
        score = (
            sum(model.compute(s, d) for s, d in zip(shapes, p))
            + transfers * model.ns_per_byte
        )
        assert model.plan(shapes, route)[1] == pytest.approx(score)
        scores.append(score)
    assert ns == pytest.approx(min(scores))
    with pytest.raises(ValueError):
        model.plan(shapes, "D")
    with pytest.raises(ValueError):
        model.plan([(1, 8, 4), (1, 8, 2)])
