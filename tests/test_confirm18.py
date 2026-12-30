from pathlib import Path

import pytest

from telco.confirm18 import check_policy, reserve, validate_prior
from telco.synthesis import Fact


def test_freeze(tmp_path: Path) -> None:
    reserve(tmp_path)
    check_policy(tmp_path)
    with pytest.raises(FileExistsError):
        reserve(tmp_path)
    (tmp_path / "policy.json").write_text("{}")
    with pytest.raises(ValueError):
        check_policy(tmp_path)


def test_reservations() -> None:
    old = {Fact("d", "23.501", "actor", "a", "A", "line")}
    x = Fact("e", "23.501", "actor", "b", "B", "new")
    validate_prior(old, [x], [1])
    with pytest.raises(ValueError):
        validate_prior(old, [x], [0])
    with pytest.raises(ValueError):
        validate_prior(old, list(old), [1])
    with pytest.raises(ValueError):
        validate_prior(old, [x], [])
