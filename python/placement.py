"""Measured calibration and exact placement for emulated dense chains."""

from dataclasses import dataclass
from math import isfinite
import numpy as np


def _features(shape, workers, tile):
    m, k, n = shape
    # V6 statically distributes contiguous row tiles. Estimate work on
    # the busiest thread, accounting for a partially occupied last team.
    tiles = (m + tile - 1) // tile
    rows = min(m, ((tiles + workers - 1) // workers) * tile)
    return (1.0, 2.0 * rows * k * n / 1e6, rows * n / 1e3)


def _fit(features, latency):
    """Nonnegative least squares on relative errors, three coefficients."""
    y = np.asarray(latency, dtype=float)
    if len(y) < 3 or not np.all(np.isfinite(y) & (y > 0)):
        raise ValueError("need at least three positive timings")
    a = np.asarray(features, dtype=float) / y[:, None]
    if np.linalg.matrix_rank(a) < 3:
        raise ValueError("calibration shapes do not identify the cost terms")
    best = np.inf
    # Each possible active set is tiny. Check all faces, including axes.
    for mask in range(1, 8):
        cols = [i for i in range(3) if mask & (1 << i)]
        v = np.zeros(3)
        v[cols] = np.linalg.lstsq(a[:, cols], np.ones(len(y)), rcond=None)[0]
        error = np.linalg.norm(a @ v - 1)
        if min(v) >= 0 and error < best:
            best, coeffs = error, v.tolist()
    return coeffs


@dataclass(frozen=True)
class CostModel:
    host: list
    device: list
    ns_per_byte: float
    workers: int
    tile: int

    def __post_init__(self):
        if (
            len(self.host) != 3
            or len(self.device) != 3
            or not all(
                isfinite(v) and v >= 0
                for v in [*self.host, *self.device, self.ns_per_byte]
            )
            or self.ns_per_byte == 0
            or any(type(v) is not int or v < 1 for v in (self.workers, self.tile))
        ):
            raise ValueError("invalid cost model")

    @classmethod
    def calibrate(cls, samples, workers, tile):
        """Rows contain shape, host_ns, device_ns, copy_ns and copy_bytes."""
        if workers < 1 or tile < 1 or not samples:
            raise ValueError("missing calibration or invalid geometry")

        def compute(place, threads):
            return _fit(
                [_features(r["shape"], threads, tile) for r in samples],
                [r[place + "_ns"] for r in samples],
            )

        ratios = []
        for r in samples:
            if r["copy_bytes"] <= 0 or r["copy_ns"] <= 0:
                raise ValueError("invalid transfer sample")
            ratios.append(r["copy_ns"] / r["copy_bytes"])
        return cls(
            compute("host", 1),
            compute("device", workers),
            float(np.median(ratios)),
            workers,
            tile,
        )

    def compute(self, shape, place):
        remote = place == "D"
        f = _features(shape, self.workers if remote else 1, self.tile)
        return float(np.dot(f, self.device if remote else self.host))

    def plan(self, shapes, fixed=None):
        """Return (mask, predicted nanoseconds), including final readback."""
        if not shapes or (
            fixed is not None and (len(fixed) != len(shapes) or set(fixed) - set("HD"))
        ):
            raise ValueError("empty chain or invalid placement")
        cost = {"H": 0.0}
        parents = []
        for i, shape in enumerate(shapes):
            m, k, n = shape
            if min(shape) < 1 or (i and (m, k) != (shapes[i - 1][0], shapes[i - 1][2])):
                raise ValueError("incompatible dense shapes")
            step, pred = {}, {}
            for target in ("HD" if fixed is None else fixed[i]):
                incoming = 4 * m * k * self.ns_per_byte
                parent = min(cost, key=lambda p: cost[p] + (p != target) * incoming)
                step[target] = (
                    cost[parent]
                    + (parent != target) * incoming
                    + self.compute(shape, target)
                )
                pred[target] = parent
            cost = step
            parents.append(pred)
        if "D" in cost:
            cost["D"] += 4 * m * n * self.ns_per_byte
        place = min(cost, key=cost.get)
        latency = cost[place]
        path = []
        for pred in reversed(parents):
            path.append(place)
            place = pred[place]
        return "".join(reversed(path)), latency
