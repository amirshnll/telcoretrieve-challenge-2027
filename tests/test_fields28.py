from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.fields28 import field, slot


def test_anchor_multiple_quantities_and_reject_conflicts_outside_choices() -> None:
    opts = {"A": "1 bit", "B": "2 bits"}
    source = "During step 3 the value is 1 bit per 20 ms."
    q = Question("x", "Which value applies here? During step 3 the value is … per 20 ms.", opts)
    result = field(q, (source, source))
    assert result and result.expected == "1 bit" and result.body == source
    assert not field(q, (source, source.replace("1 bit", "7 bits")))
    for text in ("Not " + source, source.replace("20", "30"), source.replace("step 3", "step 2")):
        assert not slot(q, (text,))


def test_guard_ambiguous_gap_or_dependent_options() -> None:
    for phrase in ("…", "The value … or …", "The value is not …"):
        q = Question("x", phrase, {"A": "1 bit", "B": "2 bits"})
        assert not field(q, (phrase.replace("…", "1 bit"),))
    q = Question("x", "The value for the field is ….", {"A": "1 bit", "B": "All of the above"})
    assert not field(q, ("The value for the field is 1 bit.",))


def test_rows_are_line_aligned_in_query_order() -> None:
    src = "| Name | Rx |\n|---|---|\n| Alpha | 12 |\n| Beta | 34 |"
    q = Question(
        "x",
        "In column Rx, list entries for Beta and Alpha respectively?",
        {"A": "12 / 34", "B": "34 / 12"},
    )
    result = field(q, (src,))
    assert result and result.body == "Rx\nBeta: 34\nAlpha: 12"
    assert not field(q, (src, src.replace("12", "22")))


def test_same_definition_requires_unique_label() -> None:
    src = "**Timer:** the time allowed for a reply in active mode."
    q = Question("x", "Clock means the time allowed for a reply in active mode.", {})
    result = field(q, (src,))
    assert result and result.claimed == "Clock" and result.expected == "Timer"
    assert not field(q, (src, src.replace("Timer", "Other")))
