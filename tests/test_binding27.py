from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.binding27 import bind, glossary, numeric_gap


def test_bind_definition_only_when_complete_and_unique() -> None:
    meaning = "the time allowed for a reply in active mode"
    source = f"**Timer:** {meaning}."
    claim = f'The expression "Clock" denotes {meaning}.'
    pair = glossary(claim, (source,))
    assert pair and pair.expected == "Timer" and pair.claimed == "Clock"
    assert not glossary(claim, (source, source.replace("Timer", "Other")))
    assert not glossary(claim, (source.replace("active", "idle"),))
    assert not glossary("Clock does not mean " + meaning, (source,))
    assert not bind(Question("x", "It is false that " + claim, {}), (source,))


def test_keep_conditions_and_do_not_vote_on_polarity() -> None:
    src = "When active, the timer shall expire after 20 ms."
    q = Question("1", "When active, the timer must expire after 0.03 s.", {})
    assert not bind(q, (src.replace("active", "idle"),))
    assert not bind(q, (src, src.replace("20 ms", "50 ms")))
    b = bind(q, (src,))
    assert b and b.role == "quantity" and b.expected == "0.02 s" and b.claimed == "0.03 s"


def test_rephrased_quantity_uses_source_units_and_preserves_ambiguity() -> None:
    opts = {"A": "10 ms", "B": "20 ms", "C": "30 ms"}
    q = Question(
        "x", "Select the missing quantity. The timer shall expire after … when active.", opts
    )
    source = "The timer shall expire after 20 ms when active."
    b = numeric_gap(q, (source,))
    assert b and b.body == source and b.expected == "20 ms" and not b.claimed
    assert not numeric_gap(q, (source, source.replace("20", "30")))
    assert not numeric_gap(q, (source.replace("active", "idle"),))


def test_pair_order_is_explicit_and_contradiction_rejected() -> None:
    q = Question(
        "x",
        "In column Rx, list entries for Beta and Alpha respectively?",
        {"A": "12 / 34", "B": "34 / 12"},
    )
    src = "| Name | Rx |\n|---|---|\n| Alpha | 12 |\n| Beta | 34 |"
    b = bind(q, (src,))
    assert b and b.expected == "34 / 12" and b.body.index("Beta") < b.body.index("Alpha")
    assert not bind(q, (src, src.replace("12", "11")))
