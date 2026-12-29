import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.denial import normalize, quotient, sentence
from telco.synthesis import Fact


def test_strict_scope_for_equivalence() -> None:
    assert quotient('It is not correct that "shall" is not present.') == "shall"
    assert not quotient('It is not correct that "shall" is present.')
    assert not quotient('It is not true that "shall" is not used unless authorized.')
    assert not quotient('It is not true that "shall" and "may" are not used.')
    assert not quotient('It is not true that "shall" must not be used.')


def test_literal_witness_and_unmodified_input() -> None:
    f = Fact(
        "doc",
        "22.100",
        "actor",
        "The UE ____ transmit to the network.",
        "may",
        "The UE may transmit to the network.",
    )
    hits = [SearchResult(f.evidence, 0, {}, "source")]
    for i in range(6):
        for correct in (True, False):
            item = sentence(f, i, correct)
            assert item.answer == ("TRUE" if correct else "FALSE")
            assert quotient(item.question) == ("may" if correct else "shall")
            q = ChallengeQuestion("ID", item.question, {})
            p = normalize(q, hits, 4096)
            assert q.question in p.input_prompt and f.evidence in p.input_prompt
            assert "Source" in p.input_prompt
            with pytest.raises(ValueError):
                normalize(q, hits, 5)
    with pytest.raises(ValueError):
        sentence(f, 9, False)
