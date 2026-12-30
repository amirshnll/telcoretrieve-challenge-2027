from hashlib import sha256
from pathlib import Path

import pytest

from telco.final30 import ASSETS, CHOICES, receipt, stage, verify


def test_reproduction_stages_no_previous_answers(tmp_path: Path) -> None:
    base = tmp_path / "app"
    base.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    for name in ASSETS:
        (data / name).touch()
    for part in [*CHOICES.values(), "benchmarks/tuning/profile.json", "telco/final30.py"]:
        p = base / part
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}")
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs/submission.csv").write_text("private")
    (base / "tests").mkdir()
    dest = tmp_path / "isolated"
    stage(base, dest)
    assert sorted(p.name for p in (dest / "runs").iterdir()) == sorted(CHOICES)
    assert not list(dest.rglob("submission.csv"))
    assert not (dest / "app/tests").exists()
    assert (dest / "data/Test.csv").resolve() == (data / "Test.csv").resolve()
    verify(dest)
    with pytest.raises(FileExistsError):
        stage(base, dest)
    (dest / "runs/p30choice.json").write_text("changed")
    with pytest.raises(ValueError):
        verify(dest)


def test_refuse_missing_input_before_writing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        stage(tmp_path, tmp_path / "unused")
    assert not (tmp_path / "unused").exists()


def test_receipt_requires_strict_budget_and_complete_calls() -> None:
    digest = sha256(b"ok").hexdigest()
    a: dict[str, int | str] = {
        "calls": 100,
        "rows": 100,
        "tokens": 9999,
        "submission_sha256": digest,
    }
    assert receipt(a, 9999)["submission_sha256"] == digest
    for bad in ({"calls": 99}, {"rows": 101}, {"tokens": 10000}, {"tokens": 9998}):
        with pytest.raises(ValueError):
            receipt({**a, **bad}, 9999)
