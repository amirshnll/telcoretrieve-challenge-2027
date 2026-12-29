import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.balanced import prompt
from telco.eleven import clarify, keep, modal, policy, render


def test_retrieval_and_table_switches_are_independent() -> None:
    q = ChallengeQuestion(
        "xx",
        'Which code applies to "Release" in Table 1?',
        dict(zip("ABCD", ("12", "13", "14", "15"), strict=True)),
    )
    table = (
        "Table 1: Rules\n| Procedure | Reference |\n|---|---|\n| Release | Table 4 |\nTable 4:"
        " Codes\n| Procedure | Code |\n|---|---|\n| Release | 12 |\n| Other | 13 |"
    )
    hits = [SearchResult(table, 0, {}, "Rel-19/file::1")]
    assert policy("cost")(q, hits, 4096) == prompt(q, hits, 4096)
    assert "| Release | 12 |" in policy("link")(q, hits, 4096).input_prompt
    assert policy("link")(q, hits, 4096) == policy("focus")(q, hits, 4096)
    with pytest.raises(ValueError):
        policy("invalid")


def test_polarity_excludes_quoted_denial_and_preserves_prohibitions() -> None:
    assert not clarify('The value is "not available".')
    assert not clarify("The device must not start.")
    assert "differ" in clarify('It is incorrect to give "A" as the name.')
    assert "match" in clarify('It is not true that the term is not "A".')
    assert modal('Which modal fits "The UE ____ transmit to the network."?', {})
    assert not modal('What is the missing quantity "The UE shall use ____ bits"?', {})
    assert modal(
        'Fill "The UE ____ accept the message."',
        dict(zip("ABCD", ["shall", "may", "must", "should"], strict=True)),
    )


def test_limited_hits_and_cap() -> None:
    hits = [SearchResult("row", 0, {}, str(i)) for i in range(8)]
    assert len(keep('What is "[value]"?', hits)) == 5
    assert len(keep("How long is a frame during a rate change?", hits)) == 8
    q = ChallengeQuestion("ID", "A test?", {})
    with pytest.raises(ValueError):
        render(q, "evidence", "TRUE or FALSE?", 4)
