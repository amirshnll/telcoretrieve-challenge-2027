import pytest
import torch

from telco.reliability import Distribution, Record, calibrate


def test_restricted_softmax_is_stable_and_ties_are_deterministic() -> None:
    x = Distribution.make(("TRUE", "FALSE"), torch.tensor([1001.0, 1000.0]))
    assert (
        x.label == "TRUE"
        and 0.73 < x.probability < 0.74
        and x.margin == pytest.approx(0.462117, abs=0.00001)
    )
    assert Distribution.make(("A", "B", "C", "D"), torch.ones(4)).margin == 0
    for bad in ([float("nan"), 1.0], [2.0], [1.0, float("inf")]):
        with pytest.raises(ValueError):
            Distribution.make(("TRUE", "FALSE"), torch.tensor(bad))


def test_calibration_and_record_order() -> None:
    a = Record("abc", "TRUE", 0.8, 0.6)
    b = Record("def", "FALSE", 0.6, 0.2)
    result = calibrate([a, b], [True, False])
    assert result["brier"] == pytest.approx(0.2)
    assert result["ece"] == pytest.approx(0.4)
    for data in ([a, a], [], [Record("abc", "A", 2.0, 0.0), b]):
        with pytest.raises(ValueError):
            calibrate(data, [True, False])
