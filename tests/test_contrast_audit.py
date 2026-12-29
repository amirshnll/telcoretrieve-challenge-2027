import pytest

from telco.contrast_audit import extract, overlap, unique
from telco.synthesis import Fact


def test_repeated_definition_with_same_name_is_allowed() -> None:
    f = Fact(
        "doc",
        "12.345",
        "definition",
        "example fact",
        "Service Mode",
        "**Service Mode:** example fact",
    )
    assert extract(f, f.evidence + ".\n**second:** example facts") == {"Service Mode"}
    assert extract(f, "**Other:** example fact\n" + f.evidence) == {"Other", "Service Mode"}
    assert overlap("user link", "radio link") > overlap("user link", "other thing")


def test_overlap_rejected_across_all_splits() -> None:
    unique({"a", "b"}, {"c"})
    with pytest.raises(ValueError):
        unique({"a", "b"}, {"b"})


def test_rate_denominator_is_part_of_the_reference() -> None:
    f = Fact(
        "doc",
        "12.345",
        "quantity",
        "The capacity is ____/interval.",
        "20 bits",
        "The capacity is 20 bits/interval.",
    )
    assert extract(f, f.evidence + " The capacity is 8 bits/s.") == {"20 bits"}
    assert extract(f, f.evidence + " The capacity is 8 bits/interval.") == {"20 bits", "8 bits"}
