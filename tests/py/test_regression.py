import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location(
    "regression", Path(__file__).parents[2] / "bench/regression.py"
)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


@pytest.mark.parametrize(
    "times,fail,repeats",
    [
        ([131] * 18, True, 2),
        ([150] * 9 + [100] * 9, False, 2),
        ([200] * 6 + [100] * 3, False, 1),
        ([130] * 9, False, 1),
        ([90] * 9, False, 1),
    ],
)
def test_paired_gate(monkeypatch, times, fail, repeats):
    stream = iter(times)
    monkeypatch.setattr(
        gate, "median_us", lambda exe, _: 100 if exe == "base" else next(stream)
    )
    result = gate.compare("base", "head", gate.CASES[0])
    assert result["regression"] is fail
    assert len(result["attempts"]) == repeats
