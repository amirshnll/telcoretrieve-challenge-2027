from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.units23 import convert, transform


def test_lossless_conversions_only() -> None:
    assert convert("100 ms") == "0.1 s"
    assert convert("12 MHz") == "12000 kHz"
    assert convert("2 octets") == "16 bits"
    assert not convert("3 dB")
    assert not convert("3 bits")
    assert not convert("20 ms or 1 s")


def test_same_claim_and_reversible_answer_key() -> None:
    q = Question("a", "The delay is 10 ms. (according to 3GPP Rel-19, TS 23.501)", {})
    new = transform(q)
    assert new and new.question == q.question.replace("10 ms", "0.01 s")
    mc = Question("b", "Delay?", {"A": "50 ms", "B": "200 ms"})
    revised = transform(mc)
    assert revised and revised.options == {"A": "0.05 s", "B": "0.2 s"}
    assert transform(Question("c", "Delay?", {"A": "100 ms", "B": "unknown"})) is None
