from open_telco_rag.types import SearchResult

from telco.meaning import measures
from telco.reason import choose, contrast, expand_units, frame_clue, needs_help, rewrite


def test_explicit_and_fractional_time() -> None:
    assert measures(expand_units("twenty milliseconds")) == measures("20 ms")
    assert measures(expand_units("one fiftieth of a second")) == measures("20 ms")
    assert "two frames" in expand_units("two frames last twenty milliseconds.")
    assert expand_units("twenty-one ms") == "twenty-one ms"
    assert "5 ms" in expand_units("five milliseconds")


def test_preserve_negative_and_comparators() -> None:
    assert contrast("The UE must not send a report.")
    assert contrast("No more than three retries are possible.")
    assert contrast("The timer cannot be lower than 3 s.")
    assert not contrast("A normal handset requests access.")
    assert "not" in rewrite(
        "A terminal may not change rate once per frame lasting one fiftieth of a second."
    )
    assert "20 ms" in rewrite(
        "A terminal may not change rate once per frame lasting one fiftieth of a second."
    )
    assert "TTI" in rewrite("transmission time intervals in each direction")


def test_numeric_anchor_and_different_frame_roles() -> None:
    short = "The encoder uses two 10 ms subframes per decision."
    long = "Each 20 ms frame contains a block of encoded speech."
    assert frame_clue("How long is a subframe?", short + " " + long) == "subframe = 10 ms"
    assert frame_clue("Each frame lasts 10 ms.", short + " " + long) == "frame = 20 ms"
    assert not frame_clue("Check a subframe.", short + " Another 12 ms subframe is optional.")
    assert not frame_clue("The frame has ten subframes.", short)
    assert not frame_clue("The frame rate is fixed.", short)


def test_second_pass_uses_relevant_measurement_and_keeps_exception() -> None:
    target = (
        "The uplink and downlink transmission time interval shall be at least 20 ms for enhanced"
        " DCH unless disabled."
    )
    hits = [
        SearchResult("Enhanced DCH options are listed.", 0, {}, "1"),
        SearchResult(target, 0, {}, "2"),
    ]
    q = "What is the minimum transmission time interval for enhanced DCH?"
    assert needs_help(q, "Enhanced DCH options are listed.")
    assert choose(q, hits, "Enhanced DCH options are listed.", ["40 ms", "20 ms"]) == target
    assert not needs_help(
        "The encoder shall produce a report.", "The encoder shall produce a report."
    )
    assert not choose("Unrelated question", [], "", [])
