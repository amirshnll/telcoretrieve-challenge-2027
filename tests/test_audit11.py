import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion

from telco.audit11 import paired_body, truth, validate_pair
from telco.junction import Source, pair
from telco.synthesis import Fact


def test_recover_semantics_without_answer_metadata() -> None:
    f = Fact(
        "doc",
        "22.100",
        "actor",
        "The UE ____ transmit to the network.",
        "may",
        "The UE may transmit to the network.",
    )

    def ask(text: str, group: str) -> str:
        return truth(ChallengeQuestion("ID", text.replace("GAP", f.stem), {}), f, group)

    assert ask('The missing modal in "GAP" expresses a recommendation.', "force") == "FALSE"
    assert (
        ask('It is incorrect to say that "may" does not fill the blank in "GAP"', "double")
        == "TRUE"
    )
    assert ask('The omitted word in "GAP" is not "may".', "single") == "FALSE"
    with pytest.raises(ValueError):
        ask('The omitted word in "GAP" is not "may".', "double")
    with pytest.raises(ValueError):
        ask("The UE may transmit.", "force")


def test_second_source_cannot_be_ignored() -> None:
    a = Source(
        Fact(
            "a", "23.123", "field", 'Table 1, key "Owner", column "Size"', "low", "| Owner | low |"
        ),
        "1",
        "high",
    )
    b = Source(
        Fact(
            "b",
            "23.123",
            "field",
            'Table 2, key "Client", column "Size"',
            "fast",
            "| Client | fast |",
        ),
        "2",
        "slow",
    )
    item = pair(a, b, 1)
    validate_pair(item.question, "FALSE", a, b)
    with pytest.raises(ValueError):
        validate_pair(item.question, "TRUE", a, b)
    assert not paired_body(a, b, a.fact.evidence)
    assert paired_body(a, b, a.fact.evidence + "\n" + b.fact.evidence)
