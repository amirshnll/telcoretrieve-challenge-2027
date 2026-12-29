from dataclasses import replace
from pathlib import Path

import pytest

from telco.assessment import compare_retrieval, decide, group, validate_label
from telco.synthesis import Fact
from telco.validation import Result, compare


def test_label_audit_also_checks_false_and_converted_options() -> None:
    f = Fact("doc", "12.345", "quantity", "Data field ____", "16 bits", "Data field 16 bits")
    validate_label(f, "A", {"A": "2 octets", "B": "4 octets"}, "Question")
    validate_label(
        f, "FALSE", {}, "The exact figure is equivalent to 4 octets. (According to 3GPP TS 12.345)"
    )
    with pytest.raises(ValueError):
        validate_label(f, "B", {"A": "2 octets", "B": "4 octets"}, "Question")
    with pytest.raises(ValueError):
        validate_label(
            f,
            "TRUE",
            {},
            "The exact figure is equivalent to 4 octets. (According to 3GPP TS 12.345)",
        )
    table = Fact(
        "doc", "12.345", "field", 'Table 1, Key "Item", column "Size"', "40", "| Item | 40 |"
    )
    validate_label(table, "FALSE", {}, 'In Table 1, the entry reads "8".')
    with pytest.raises(ValueError):
        validate_label(table, "FALSE", {}, 'In Table 1, the entry reads "40".')


def test_compare_and_decide() -> None:
    a = Result("1", "12.345", "field", "mc", "A", "B", 140, 0, 0, False, "retrieval")
    b = replace(a, answer="A", outcome="correct", tokens=120)
    assert group([a], [b])["field"].gained == 1
    assert decide(compare([a], [b]), compare([b], [b]))
    assert not decide(compare([b], [a]), compare([a], [b]))
    assert not decide(compare([a], [b]), compare([b], [a]))


def test_replay_fails_on_changed_text(tmp_path: Path) -> None:
    before = tmp_path / "a"
    after = tmp_path / "b"
    line = '{"id":"q","evidence":["doc"],"retrieved_texts":["same"]}'
    before.write_text(line)
    after.write_text(line)
    compare_retrieval(before, after)
    after.write_text(line.replace("same", "other"))
    with pytest.raises(ValueError):
        compare_retrieval(before, after)
