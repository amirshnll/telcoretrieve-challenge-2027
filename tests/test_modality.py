from collections import Counter
from random import Random

import pytest

from telco.modality import Rule, design, formulate, parse_rule, split


def example() -> Rule:
    rule = parse_rule("The UE shall transmit the requested data on the uplink.")
    assert rule
    return rule


def test_single_operator_only() -> None:
    assert example().word == "shall"
    assert example().subject == "The UE"
    for text in (
        "The UE shall not transmit the requested data on the uplink.",
        "The UE may transmit if the network is ready.",
        "The UE shall activate and must release the requested signal.",
        "The UE shall transmit this data to other cells.",
    ):
        assert not parse_rule(text)


def test_balance_and_no_distractor_leakage() -> None:
    for size in (80, 200):
        rows = design(size)
        assert len(rows) == size
        assert Counter(label for _, _, _, label in rows) == Counter(
            {"TRUE": size * 2 // 5, "FALSE": size * 2 // 5, **dict.fromkeys("ABCD", size // 20)}
        )
        assert Counter((k, v) for k, _, v, a in rows if a == "TRUE") == Counter(
            (k, v) for k, _, v, a in rows if a == "FALSE"
        )
    with pytest.raises(ValueError):
        design(17)


def test_negation_polarity_and_mc() -> None:
    f = example().fact("source", "22.100", "TS")
    for kind, word in (
        ("direct", "shall"),
        ("single", "may"),
        ("double", "shall"),
        ("force", "must"),
    ):
        x = formulate(f, kind, word, "TRUE", Random(2))
        assert not x.options and x.answer == "TRUE"
        with pytest.raises(ValueError):
            formulate(f, kind, word, "FALSE", Random(2))
    item = formulate(f, "choice", "shall", "C", Random(2))
    assert item.options["C"] == "shall"
    assert len(set(item.options.values())) == 4


def test_family_and_document_exclusions() -> None:
    assert split("22.100", {"22.100"}, {"22.100"}) == "practice"
    assert split("22.200", {"22.200"}, set()) is None
    assert split("22.300", {"22.200"}, set()) == "blind"
