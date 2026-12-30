from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.anchor24 import locate_amount, portion, sentence


def test_keep_measurement_in_complete_clause() -> None:
    q = Question(
        "q",
        "What is the specified value? The maximum reporting delay shall be … .",
        {"A": "100 ms", "B": "200 ms", "C": "300 ms"},
    )
    s = "The maximum reporting delay shall be 100 ms."
    assert locate_amount(q, (s,)) == s
    assert not locate_amount(q, (s, s.replace("100", "300")))
    assert not locate_amount(q, (s.replace("maximum", "minimum"),))
    assert not locate_amount(q, (s.replace("100 ms", "100 MHz"),))
    assert not locate_amount(q, (s.replace("shall", "shall not"),))


def test_quote_remains_contiguous_and_preserves_numbers() -> None:
    s = "The maximum permitted reporting delay for the receiver is 100 ms."
    out = portion(s, "100 ms")
    assert out in s and "100 ms" in out
    assert portion("A negative -20 dBm figure.", "20 dBm") == "A negative -20 dBm figure."


def test_retain_exact_condition_before_actor() -> None:
    s = "If the service is available, the AMF shall send a notification to the UE."
    text = sentence(s, "AMF")
    assert text in s and "If the service is available" in text and "AMF" in text
    assert sentence(s, "X") == s
