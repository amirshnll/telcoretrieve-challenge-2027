import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from telco.stress import Pair, overlap, resolve, validate_pairs


def test_questions_keep_one_key_and_require_unique_evidence(tmp_path: Path) -> None:
    pair = Pair.parse(
        "1~quantity~time is measured~How long is local time measured in seconds?~How many bits"
        " encode the local clock?~B~16 bits^32 bits^48 bits^64 bits"
    )
    with sqlite3.connect(tmp_path / "db") as db:
        db.execute("create table bm25_index(doc_id text,text text)")
        db.execute(
            "insert into bm25_index values(?,?)",
            (
                "Rel-19/24_series/24294-j00.md::otel-0.6b::0",
                "3GPP TS 24.294\nThe local time is measured in seconds and it is 32 bits long.",
            ),
        )
        a, b = resolve(db, pair)
        assert a.fact == b.fact and a.fact.value == "32 bits"
        assert a.answer == b.answer == "B" and b.options["B"] == "32 bits"
        assert b.question.endswith("(According to 3GPP TS 24.294)")
        assert overlap(a.question, a.fact.evidence) > overlap(b.question, b.fact.evidence)
        with pytest.raises(ValueError):
            resolve(db, replace(pair, key="A"))
        with pytest.raises(ValueError):
            resolve(db, replace(pair, anchor="No matching evidence"))
        with pytest.raises(ValueError):
            validate_pairs([(a, b)], {"24.294"})
        with pytest.raises(ValueError):
            validate_pairs([(a, b), (a, b)], set())


def test_no_ambiguous_format_or_duplicate_choices() -> None:
    for s in ("5~field~x~a~b~A~a^b^c^a", "1~field~x~a~a~TRUE~", "1~field~x~a~b~D~", "wrong"):
        with pytest.raises(ValueError):
            Pair.parse(s)
    assert Pair.parse("1~field~x~a~b~FALSE~").key == "FALSE"
