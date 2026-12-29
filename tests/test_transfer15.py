from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.fifteen import Policy
from telco.thirteen import Policy as Previous
from telco.transfer15 import Conservative


def test_conservative_only_for_open() -> None:
    h = SearchResult(
        "The AMF shall send a release notification to the UE.", 0, {}, "Rel-19/file::1"
    )
    a = ChallengeQuestion("qid", "The SMF shall send a release notification to the UE.", {})
    b = ChallengeQuestion(
        "qid",
        'It is incorrect to give "SMF" as the entity required to send a release notification to'
        " the UE.",
        {},
    )
    guard = Conservative("compact")
    assert guard(a, [h], 4096) == Policy("compact")(a, [h], 4096)
    assert guard(b, [h], 4096) == Previous("focus")(b, [h], 4096)
    assert guard(a, [h], 4096) != Previous("focus")(a, [h], 4096)
