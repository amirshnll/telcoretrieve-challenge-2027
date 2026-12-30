from dataclasses import replace

import pytest

from telco.bank30 import eligible, paths
from telco.synthesis import Fact


def test_never_reuse_development_family_or_historical_chunks() -> None:
    a = Fact("a", "23.501", "rule", "First", "AMF", "The first.")
    b = Fact("b", "23.501-1", "rule", "Second", "AMF", "The next.")
    c = replace(b, spec="38.211", doc="c", stem="Third", evidence="A third.")
    assert eligible([a, b, c], {a}, {a.family}) == [c]
    assert eligible([replace(c, doc="a"), replace(c, evidence="The first.")], {a}, set()) == []


def test_control_retrieval_cannot_use_another_wording() -> None:
    for key in ("original", "rewrite"):
        first, next_run = paths(key)
        assert first.name == next_run.old == "p30" + key + "18a"
        assert first.bank == next_run.bank == "p30bank/" + key
    with pytest.raises(ValueError):
        paths("official")


def test_all_prior_fresh_panels_are_excluded() -> None:
    from telco.bank30 import BANKS_TO_SKIP

    assert {
        "p29bank/original",
        "p28bank/original",
        "p27bank/original",
        "p25bank/original",
        "p26bank/original",
    } <= set(BANKS_TO_SKIP)


def test_exclude_generic_headings_from_definition_questions() -> None:
    base = Fact(
        "doc", "23.501", "gloss", "The duration of the procedure", "Timer", "This is an example."
    )
    assert eligible([base], set(), set()) == [base]
    assert not eligible([replace(base, value="NOTE")], set(), set())
    assert not eligible([replace(base, value="Description")], set(), set())


def test_reject_incomplete_gaps_and_empty_evidence() -> None:
    base = Fact(
        "doc",
        "23.501",
        "number",
        "A timer expires after @.",
        "10 ms",
        "A timer expires after 10 ms.",
    )
    assert eligible([base], set(), set()) == [base]
    for bad in (
        replace(base, stem="The @ is set to @"),
        replace(base, evidence=" "),
        replace(base, stem="A timer expires after ten milliseconds."),
    ):
        assert not eligible([bad], set(), set())


def test_guard_against_conflicting_values_in_same_source() -> None:
    base = Fact(
        "doc",
        "23.501",
        "rule",
        "The @ shall start the procedure.",
        "AMF",
        "The AMF shall start the procedure.",
    )
    conflict = replace(base, value="UE", evidence="The UE shall start the procedure.")
    assert not eligible([base, conflict], set(), set())
    assert not eligible([base, replace(conflict, doc="other")], set(), set())
    assert eligible([base, replace(conflict, doc="other", spec="38.211")], set(), set())
