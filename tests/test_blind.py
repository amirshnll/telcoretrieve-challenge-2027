from pathlib import Path
from random import Random

import pytest

from telco.blind import QuestionSet, alternatives, audit_digest, permitted, rows
from telco.synthesis import Fact


def test_independent_units_and_distractors() -> None:
    assert alternatives("32 bits")[0] == "4 octets"
    assert alternatives("2 seconds")[0] == "2000 ms"
    assert alternatives("0.5 MHz")[0] == "500 kHz"
    assert alternatives("1 ms")[0] == "1000 us"
    assert alternatives("3 dB") == []
    assert alternatives("0 ms") == []
    for value in ("8 bits", "20 bytes", "350 kHz", "12 minutes"):
        assert len(set(alternatives(value))) == 4


def test_table_is_self_contained() -> None:
    text = (
        "**Table 4.1-2: Client requests**\n| Action | Code |\n|---|---|\n| Login | 10 |\n| Write |"
        " 11 |\n| Send | 15 |\n| Read | 14 |"
    )
    found = list(rows("doc", "12.345", "TS", text))
    assert found[0][0].value == "10"
    assert set(found[0][1]) == {"11", "15", "14"}
    assert "Login" in found[0][0].stem and "4.1-2" in found[0][0].stem
    assert not list(rows("doc", "12.345", "TS", text.replace("Read", "Login")))
    assert not list(rows("doc", "12.345", "TS", text.split("\n", 1)[1]))


def test_source_restrictions() -> None:
    assert not permitted("23.012-1", set())
    assert not permitted("29.789-3", {"29.789"})
    assert permitted("29.789", {"29.780"})


def test_seal_rejects_tampering(tmp_path: Path) -> None:
    path = tmp_path / "questions.csv"
    path.write_text("ID")
    import hashlib

    seal = {path.name: hashlib.sha256(b"ID").hexdigest()}
    audit_digest(tmp_path, seal)
    path.write_text("changed")
    with pytest.raises(ValueError):
        audit_digest(tmp_path, seal)


def test_false_and_true_choices_not_swapped() -> None:
    fact = Fact(
        "doc",
        "12.345",
        "quantity",
        "The duration shall be ____.",
        "2 seconds",
        "The duration shall be 2 seconds.",
    )
    bank = QuestionSet(Random(3))
    for label in ("TRUE", "FALSE", "A", "B", "C", "D"):
        q = bank.create(fact, alternatives(fact.value), label)
        if q.options:
            assert q.options[label] == "2000 ms"
        else:
            assert ("2000 ms" in q.question) == (label == "TRUE")
