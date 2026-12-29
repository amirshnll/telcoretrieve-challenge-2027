from pathlib import Path

import pytest

from telco.ablation import isolate, plot
from telco.ranking import Profile
from telco.sweep import Result


def test_comparison_changes_only_one_parameter(tmp_path: Path) -> None:
    selected = Profile(0.65, 5, 1)
    profiles = [
        selected,
        Profile(0.5, 5, 1),
        Profile(0.65, 12, 1),
        Profile(0.65, 5, 0),
        Profile(0.5, 12, 0),
    ]
    rows = [Result(p, 10, 7, 9, 0.78, 10 * p.limit) for p in profiles]
    groups = isolate(rows, selected)
    assert [r.profile.dense for r in groups["dense"]] == [0.5, 0.65]
    assert [r.profile.limit for r in groups["limit"]] == [5, 12]
    assert [r.profile.boost for r in groups["boost"]] == [0, 1]
    plot(groups, selected, tmp_path / "comparison.png")
    assert (tmp_path / "comparison.png").read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError):
        isolate(rows[1:], selected)
    with pytest.raises(ValueError):
        isolate(rows + rows, selected)
