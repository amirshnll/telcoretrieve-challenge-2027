import pytest

from telco.coverage16 import Usage, overlap, summarize


def test_overlap_is_single_line_and_case_insensitive() -> None:
    assert overlap("How long?", ["text"]) is None
    assert (
        overlap(
            "The UE must transmit release notifications via radio.",
            ["The UE shall send release notifications via radio."],
        )
        == 1
    )
    assert overlap("alpha beta gamma delta", ["alpha beta\ngamma delta"]) == 0.5
    assert overlap("alpha beta gamma delta", ["alpha beta", "gamma delta"]) == 0.5


def test_no_label_or_text_in_aggregate() -> None:
    a = Usage("mc", "entity", "direct_entity", 1.0, True)
    b = Usage("tf", "numeric", "fallback", None, False)
    r = summarize([a, b])
    assert r["eligible"] == 1 and r["specialized"] == 1 and r["normalized"] == 1
    assert r["full_overlap"] == 1
    with pytest.raises(ValueError):
        summarize([])
    with pytest.raises(ValueError):
        summarize([Usage("mc", "other", "fallback", 1.01, True)])
