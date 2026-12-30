from dataclasses import replace
from random import Random

import pytest

from telco.bank17 import citations, prioritize, source_pair, suitable, verify_source
from telco.fresh import Example
from telco.synthesis import Fact


def test_citation_roundtrip() -> None:
    title = "Mobility support in public mobile radio networks"
    text = f'[2] 3GPP TS 23.001: "{title}".'
    (fact,) = citations("doc", "22.100", "TS", text)
    assert fact.value == "TS 23.001" and fact.stem == title and fact.evidence in text
    values = [f"TS 23.00{i}" for i in range(1, 7)]
    for n, key in [(0, "FALSE"), (0, "TRUE"), (5, "C")]:
        a, b = source_pair(fact, n, key, values, Random(1))
        verify_source(a, b)
        with pytest.raises(ValueError):
            verify_source(a, replace(b, question="broken"))
        with pytest.raises(ValueError):
            verify_source(replace(a, answer="FALSE" if key != "FALSE" else "TRUE"), b)
    assert not citations("doc", "23.001", "TS", text)


def test_quality_filter_and_priorities() -> None:
    f = Fact("1", "23.123", "actor", "send the release message to the UE", "AMF", "a")
    assert suitable(Example(f, ()), 4)
    assert not suitable(Example(replace(f, value="AND"), ()), 4)
    assert not suitable(Example(replace(f, stem="restart @"), ()), 0)
    assert prioritize(f, {}) < prioritize(f, {f.family: 5})
