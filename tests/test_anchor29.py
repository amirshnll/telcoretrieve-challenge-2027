from telco.anchor29 import action, anchors, restore


def test_restore_clipped_statement_without_dropping_exception() -> None:
    stem = "The relay node must send a channel report before expiry."
    raw = "The relay node shall send a channel"
    line = "The relay node shall send a channel report before expiry unless barred."
    assert restore(stem, raw, (line,)) == line
    assert not restore(stem, line, (line,))
    assert not restore(stem, raw, (line, line.replace("barred", "enabled")))
    assert not restore(stem, raw, (line.replace("node", "gateway"),))


def test_keep_other_numbers_acronyms_and_negation() -> None:
    target = "The UE shall transmit the uplink channel report after 12 ms."
    for raw in (
        "The UE shall not transmit",
        "The UE shall transmit after 20 ms",
        "The UE and AMF shall transmit",
        "| The UE | shall transmit |",
    ):
        assert not restore(target, raw, (target,))
    assert not restore(target, "The UE shall transmit", ("| " + target + " |",))
    assert "12" in anchors(target) and "UE" in anchors(target)


def test_require_distinctive_terms_and_full_sentence() -> None:
    assert not restore("The node is active.", "The node", ("The node is active.",))
    assert not restore(
        "The uplink timer expires after 10 ms.",
        "uplink timer",
        ("The uplink timer expires after 10 ms",),
    )


def check_temporal_scope(lead: str) -> None:
    stem = lead + "after the timer expires, the UE must report the channel state."
    src = "After the timer expires, the AMF shall report the channel state."
    b = action(stem, (src,))
    assert b and b.expected == "AMF" and b.claimed == "UE" and b.body == src
    assert not action(stem, (src.replace("After", "Before"),))
    assert not action(stem, (src, src.replace("AMF", "UE")))
    assert not action(stem.replace("must", "must not"), (src,))


def test_match_temporal_scope_before_comparing_actor() -> None:
    for lead in ("In this procedure step, ", "During this step, "):
        check_temporal_scope(lead)
