from dataclasses import replace

import pytest

from telco.integrity26 import check, measures_found
from telco.reconcile import Snapshot


def test_no_document_substitution_or_truncation() -> None:
    a = Snapshot("x", ["a", "b"], ["one", "two"], "test", "FALSE")
    assert check(a, ["one", "two"]) == 2
    for bad in (["one", "wrong"], ["one"], [None, "two"]):
        with pytest.raises(ValueError):
            check(a, list(bad))
    with pytest.raises(ValueError):
        check(replace(a, ids=["a"]), ["one", "two"])


def test_unit_overlap_is_dimension_sensitive() -> None:
    assert measures_found("20 ms", ["duration 0.02 s"]) == "equivalent"
    assert measures_found("20 ms", ["after 10 ms"]) == "dimension"
    assert measures_found("20 ms", ["20 octets"]) == "absent"
    assert measures_found("when", ["20 ms"]) == "unmeasured"
