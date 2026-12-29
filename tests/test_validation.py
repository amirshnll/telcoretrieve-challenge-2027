from dataclasses import replace
from pathlib import Path

import pytest

from telco.validation import Result, chart, compare, exact, intervals


def sample(key: str, answer: str) -> Result:
    return Result(
        key,
        key,
        "field",
        "mc",
        "B",
        answer,
        100,
        1,
        1,
        True,
        "correct" if answer == "B" else "generator",
    )


def test_paired_score_and_discordance() -> None:
    old = [sample("a", "A"), sample("b", "B")]
    new = [sample("a", "B"), replace(old[1], tokens=80)]
    pair = compare(old, new)
    assert pair.gained == 1 and pair.lost == 0 and pair.changed == 1
    assert pair.accuracy_pp == 50 and pair.new.tokens == 180
    assert pair.new.score == pytest.approx(70 + 30 * 1700 / 1880)
    assert pair.old.correct == 1 and pair.old.retained == 2
    assert exact(6, 0) == pytest.approx(0.03125)
    assert exact(2, 1) == exact(0, 0) == 1
    for invalid in [new[::-1], new[:1], [new[0], replace(new[1], truth="D")]]:
        with pytest.raises(ValueError):
            compare(old, invalid)
    with pytest.raises(ValueError):
        compare(old * 2, new * 2)


def test_sampling_by_family_is_paired_and_repeatable(tmp_path: Path) -> None:
    old = [sample("a", "A"), replace(sample("b", "B"), family="a")]
    new = [sample("a", "B"), old[1]]
    summary = intervals(old, new, 100)
    assert summary["accuracy_pp"] == (50, 50)
    assert intervals(old, old, 100)["score"] == (0, 0)
    assert summary == intervals(old, new, 100)
    chart(
        {"main": compare(old, new), "close": compare(old, old), "rewrite": compare(new, old)},
        tmp_path / "view.png",
    )
    assert (tmp_path / "view.png").stat().st_size > 1000
