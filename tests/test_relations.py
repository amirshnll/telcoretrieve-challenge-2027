from open_telco_rag.types import SearchResult

from telco.relations import gloss, logic, roles, secondary, table


def hit(text: str) -> SearchResult:
    return SearchResult(text, 0, {}, "Rel-19/file::1")


def test_transposed_frequency_and_ambiguity() -> None:
    t = (
        "Table B.2: Sample count\n| Sampling rate | 8000 Hz | 16000 Hz |\n| --- | --- | --- |\n|"
        " Offset (samples) | 5 | 12 |"
    )
    q = "What is the offset in samples at 16 kHz according to Table B.2?"
    assert "16000 Hz" in table(q, [hit(t)]) and "12" in table(q, [hit(t)])
    assert not table(q, [hit(t), hit(t.replace("12", "13"))])
    assert not table(q, [hit(t.replace("B.2", "B.3"))])


def test_follow_one_explicit_link_only() -> None:
    s = (
        "Table 1: Rules\n| Procedure | Reference |\n|---|---|\n| Release | Table 4 |\nTable 4:"
        " Codes\n| Procedure | Code |\n|---|---|\n| Release | 110 |\n| Other | 101 |"
    )
    body = table('Which code applies to "Release" in Table 1?', [hit(s)])
    assert "110" in body and "Table 4" in body and "101" not in body
    assert "110" not in table(
        'Which code applies to "Release" in Table 1?', [hit(s.replace("Table 4:", "Table 8:"))]
    )


def test_frame_binding_and_glossary() -> None:
    q = "How often can a codec change rate per frame?"
    good = "The mobile codec can switch its bit rate every 30 ms speech frame on command."
    distractor = "The codec calculates voice activity for a 20 ms frame."
    assert good in roles(q, [hit(distractor), hit(good)])
    assert "30 ms" not in roles("How long is a subframe?", [hit(good)])
    assert secondary(q) and not secondary("How is the session started?")
    assert gloss(
        "An uplink grant authorizes a transmission.",
        [hit("**uplink grant:** permission for transmission.")],
    ).startswith("**uplink")
    assert not gloss("This message concerns allocation.", [hit("**uplink grant:** a message.")])


def test_polarity_scope_and_conditions() -> None:
    assert "invert" in logic("X does not denote Y.").lower()
    assert "invert" not in logic("The UE must not notify X.").lower()
    assert "exception" in logic("Optional unless the peer requests it.").lower()
    assert "<=" in logic("At most 5 are allowed.")
    assert "invert" not in logic("It is not impossible to do so.").lower()
