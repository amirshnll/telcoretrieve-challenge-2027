from telco.match23 import actor, quantity

BODY = "If the service is active, the AMF shall send the notice to the UE."


def test_scoped_actor() -> None:
    for modal in ("must", "is required to", "has to", "has an obligation to"):
        claim = BODY.replace("AMF shall", "SMF " + modal)
        assert actor(claim, (BODY,)) == (BODY, "AMF", "SMF")


def test_actor_scope_polarity_and_conflicts() -> None:
    assert actor(BODY, (BODY, BODY)) == (BODY, "AMF", "AMF")
    assert actor(BODY, (BODY, BODY.replace("AMF", "SMF"))) is None
    for claim in (
        BODY.replace("active", "inactive"),
        BODY.replace("to the UE", "to the AF"),
        BODY.replace("shall", "shall not"),
        BODY.replace("shall", "may"),
        BODY.replace("If", "Unless"),
    ):
        assert actor(claim, (BODY,)) is None


def test_recast_actor_and_unsupported_identity() -> None:
    text = "The UE shall transmit the final request."
    s = "The entity responsible for this action is the AMF. Action: transmit the final request."
    assert actor(s, (text,)) == (text, "UE", "AMF")
    assert actor(text, (text.replace("UE", "UE and AMF"),)) is None


def test_single_quantity_normalization() -> None:
    s = "The maximum reporting delay shall be 0.1 s."
    q = "The maximum reporting delay must be 110 ms."
    assert quantity(q, (s,)) == (s, "100 ms", "110 ms")
    assert quantity(q, (s, s.replace("0.1", "0.2"))) is None
    assert quantity(q.replace("ms", "MHz"), (s,)) is None
    assert quantity(q.replace("maximum", "minimum"), (s,)) is None
    assert quantity(q.replace("110", "10 - 110"), (s,)) is None
    assert quantity(q, (s.replace("0.1", "0.1 s or 0.2"),)) is None


def test_respect_unit_case_and_sign() -> None:
    text = "The specified output power level is -43 dBm."
    assert quantity(text, (text,)) == (text, "-43 dBm", "-43 dBm")
    assert quantity(text.replace("dBm", "dB"), (text,)) is None
