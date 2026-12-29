import pytest

from telco.meaning import Measure, equivalents, expand, features, measures, mentions


def test_equal() -> None:
    for a, b in [
        ("four octets", "32 bits"),
        ("1.5 s", "1500 ms"),
        ("2 minutes", "120 s"),
        ("1 MHz", "1000 kHz"),
        ("2.50 ms", "2500 µs"),
        ("16 bytes", "128 bits"),
        ("1 km", "1000 m"),
        ("2 hours", "7200 seconds"),
    ]:
        assert measures(a) == measures(b) and measures(a)
        assert equivalents(b, a)


def test_distinct() -> None:
    for a, b in [
        ("4 bits", "4 octets"),
        ("1 kHz", "1 ms"),
        ("1 dB", "1 dBm"),
        ("10 ms", "-10 ms"),
        ("1 MHz", "1 mHz"),
        ("1 ms", "1 m/s"),
    ]:
        assert not measures(a) & measures(b)


def test_invalid_or_unrelated_units() -> None:
    assert not measures("TS 24.102 v2.4.3 s 20 MB/s 2 kbps")
    assert equivalents("32 bits", "Time is 2 ms") == ""
    assert equivalents("1.5 s", "5 ms") == "1.5 s = 1500 ms"
    assert equivalents("32 bits", "four octets") == "32 bits = 4 octets"
    assert equivalents("20 ms and 20 ms", "0.1 s") == "20 ms = 0.02 s"
    assert Measure.parse("0.5", "seconds").render("ms") == "500 ms"
    with pytest.raises(ValueError):
        Measure.parse("1", "ms").render("bits")


def test_semantic_queries_preserve_qualifiers() -> None:
    q = "When the user equipment has no connection, the base station must not increase latency."
    new = expand(q)
    assert "UE" in new and "delay" in new and "not" in new
    assert features("delay limit") & features("Maximum latency")
    assert "delay" not in expand("delayed acknowledgements").split()
    assert "MME" in mentions("mobility management entity") and "UE" in mentions("UE")
    assert expand("What is the sessionId?") == "What is the sessionId?"
