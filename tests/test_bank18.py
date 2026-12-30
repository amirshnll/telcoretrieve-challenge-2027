from collections import Counter

import pytest

from telco.bank18 import stratify, validate_evidence, validate_mix
from telco.synthesis import Fact


def test_mix() -> None:
    labels = ["quantity", "actor", "field", "dual", "reference"]
    kinds = [k for k in labels for _ in range(40)]
    sizes = ([0] * 20 + [3] * 4 + [4] * 10 + [5] * 6) * 5
    validate_mix(kinds, sizes)
    with pytest.raises(ValueError):
        validate_mix(kinds[:-1], sizes)
    with pytest.raises(ValueError):
        validate_mix(["actor", *kinds[1:]], sizes)
    with pytest.raises(ValueError):
        validate_mix(kinds, [4, *sizes[1:]])


def test_source_checks() -> None:
    x = Fact("1", "23.501", "actor", "send data", "SMF", "The SMF shall send data.")
    validate_evidence([x], [x.evidence], [{x.value}])
    for text, values in (("", {x.value}), (x.evidence, {"SMF", "AMF"}), (None, {x.value})):
        with pytest.raises(ValueError):
            validate_evidence([x], [text], [values])
    with pytest.raises(ValueError):
        validate_evidence([x], [], [])


def test_stratify() -> None:
    assert stratify(Counter({"a": 3, "b": 1}), ["a", "b", "c"]) == {
        "frequent": 1,
        "rare": 1,
        "new": 1,
    }
