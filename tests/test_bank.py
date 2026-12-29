from pathlib import Path
from random import Random

import pytest

from telco.bank import Bank, author, statement_matches, validate
from telco.synthesis import Fact, Registry, compose


class Writer:
    def render(self, text: str) -> str:
        return text

    def generate(self, rendered: str, labels: tuple[str, ...] = ()) -> str:
        assert "12 bits" in rendered and len(labels) >= 3
        return labels[1]


def quantity(value: str) -> Fact:
    return Fact(
        "doc", "23.123", "quantity", "The length is ____.", value, f"The length is {value}."
    )


def test_unit_and_source_constraints(tmp_path: Path) -> None:
    bank = Bank()
    for v in ("12 bits", "16 bits", "32 bits", "48 bits", "12 ms"):
        bank.add(quantity(v))
    rng = Random(2)
    fact = quantity("12 bits")
    options = bank.choices(fact, rng)
    assert set(options) == {"16 bits", "32 bits", "48 bits"}
    with (tmp_path / "calls").open("x") as log:
        item = author(fact, "FALSE", options, rng, Writer(), log)
    assert options[1] in item.question
    assert "12 bits" in (tmp_path / "calls").read_text()
    with pytest.raises(ValueError):
        validate([item], "dev", 300)


def test_conflicting_keys_excluded() -> None:
    bank = Bank()
    for v in ("12 bits", "16 bits", "32 bits", "48 bits"):
        bank.add(quantity(v))
    with pytest.raises(ValueError):
        bank.select([("quantity", "A")], Registry(), Random(3))
    item = compose(quantity("12 bits"), "TRUE", [], Random(1))
    with pytest.raises(ValueError):
        validate([item, item], "holdout", 2)


def test_citation_cannot_supply_the_missing_actor() -> None:

    fact = Fact(
        "doc",
        "23.123",
        "actor",
        "check every reported measurement within the time window",
        "TS",
        "The TS shall check every reported measurement within the time window.",
    )
    wrong = compose(fact, "FALSE", ["UE"], Random(5))
    assert not statement_matches(wrong)
    assert statement_matches(compose(fact, "TRUE", [], Random(5)))
