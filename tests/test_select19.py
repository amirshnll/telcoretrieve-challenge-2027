from dataclasses import replace
from pathlib import Path

import pytest

from telco.select19 import evaluate_option, freeze
from telco.validation import Result


def test_evaluate(tmp_path: Path) -> None:
    a = Result("1", "23", "actor", "mc", "A", "A", 85, 1, 1, True, "correct")
    group = [replace(a, key=str(i), kind="tf" if i % 2 else "mc") for i in range(200)]
    b = evaluate_option("native", [group, group], 9810)
    assert b.correct == 400 and b.tf == 200 and b.floor == 200
    assert freeze(tmp_path, [b], {}) == "native"
    with pytest.raises(FileExistsError):
        freeze(tmp_path, [b], {})
    with pytest.raises(ValueError):
        evaluate_option("native", [group], 9810)
    with pytest.raises(ValueError):
        evaluate_option("native", [group, group[:10]], 9810)
    with pytest.raises(ValueError):
        evaluate_option("invalid", [group, group], 9810)
