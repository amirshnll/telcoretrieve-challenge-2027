from dataclasses import replace

import pytest

from telco.bank25 import candidates, paths, unseen
from telco.synthesis import Fact


def test_new_bank_blocks_old_families_docs_evidence_and_keys() -> None:
    old = Fact("a", "23.501", "rule", "The @ shall reply.", "UE", "sentence")
    fresh = Fact("b", "38.211", "rule", "The @ shall send.", "UE", "another")
    pool = [
        fresh,
        replace(fresh, doc="a"),
        replace(fresh, spec="23.501"),
        replace(fresh, evidence="Sentence"),
        replace(fresh, spec="24.301"),
        replace(old, spec="38.211", doc="c", evidence="other"),
        replace(fresh, stem="The @ shall wait."),
        replace(fresh, stem="The @ shall wait.", value="AMF"),
    ]
    assert candidates(pool, {old}, {old.family, pool[4].family}) == [fresh]


def test_new_run_names_and_retrieval_parent() -> None:
    a, b = paths("original")
    assert a.name == b.old == "p25original18a"
    assert b.name == "p25original20c"
    assert a.bank == b.bank == "p25bank/original"
    assert paths("rewrite")[0].name == "p25rewrite18a"
    with pytest.raises(ValueError):
        paths("official")


def test_identify_families_never_used_for_evaluation() -> None:
    a = Fact("a", "23.501-1", "rule", "The @ shall reply.", "UE", "sentence")
    b = replace(a, spec="23.501-2")
    c = replace(a, spec="38.211")
    assert unseen([b, c], {a}) == [False, True]
