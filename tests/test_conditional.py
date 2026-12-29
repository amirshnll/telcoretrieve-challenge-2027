from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.budget import guarded
from telco.conditional import conditional, reference_only


def test_do_not_confuse_reference_with_applicable_scope() -> None:
    q = ChallengeQuestion(
        "q",
        "The UE shall send packets to the gateway as specified in subclause 5.3.2. (According to"
        " 3GPP TS 24.101)",
        {},
    )
    docs = [
        SearchResult(
            "### 5.3.2 Gateway discovery\nThe gateway is discovered using DNS.", 0, {}, "1"
        ),
        SearchResult(
            "The UE shall send packets to the gateway as specified in subclause 5.3.2.", 0, {}, "2"
        ),
    ]
    assert reference_only(q.question)
    assert not reference_only("In clause 5.3.2, which timer is used?")
    assert conditional(q, docs, 4096) == guarded(150)(q, docs, 4096)


def test_retain_exact_comparisons_and_normalize_only_compatible_units() -> None:
    a = ChallengeQuestion("q", "The buffer shall contain 32 bits.", {})
    b = ChallengeQuestion("r", "The buffer shall contain four octets.", {})
    hits = [SearchResult("The buffer shall contain 32 bits.", 0, {}, "1")]
    assert conditional(a, hits, 4096) == guarded(150)(a, hits, 4096)
    assert "32 bits = 4 octets" in conditional(b, hits, 4096).input_prompt


def test_metadata_is_not_dropped() -> None:
    q = ChallengeQuestion(
        "q",
        'Which term is defined as "the entity requesting service"?',
        {"A": "Customer", "B": "Supplier"},
    )
    hits = [
        SearchResult("The entity requesting service shall register.", 0, {}, "1"),
        SearchResult("**Customer:** the entity requesting service.", 0, {}, "2"),
    ]
    assert "**Customer:**" in conditional(q, hits, 4096).input_prompt
