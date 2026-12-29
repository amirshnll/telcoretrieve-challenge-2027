from pathlib import Path

import pytest

from telco.tradeoff import Evaluation, Tradeoff


def example(name: str, correct: int, tokens: int) -> Evaluation:
    return Evaluation(
        name, "a", 300, correct, tokens, correct / 3 * 0.7 + 30 * 850 / (850 + tokens / 300)
    )


def test_keep_accuracy_before_reducing_tokens(tmp_path: Path) -> None:
    base = example("Packed", 275, 120000)
    selected = example("Focused", 275, 55000)
    report = Tradeoff(base, selected)
    assert report.choice == selected
    assert Tradeoff(base, example("Loss", 274, 30000)).choice == base
    assert Tradeoff(base, example("Large", 275, 140000)).choice == base
    path = tmp_path / "report.png"
    report.draw(path)
    assert path.read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError):
        Tradeoff(base, Evaluation("Holdout", "b", 200, 199, 30000, 90))


def test_incomplete_measurements_are_rejected(tmp_path: Path) -> None:
    (tmp_path / "score.json").write_text('{"questions_sha256":"a","count":300,"calls":250}')
    with pytest.raises(ValueError):
        Evaluation.read(tmp_path)
