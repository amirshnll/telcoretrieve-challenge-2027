from pathlib import Path

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion

from telco.diagnose import Dataset
from telco.reconcile import Snapshot
from telco.trial20 import grade, subset, unpack, write_set

Q = ChallengeQuestion("R", "Select one?", {"A": "first", "B": "second", "C": "third"})
T = ChallengeQuestion("S", "True?", {})


def test_subsets(tmp_path: Path) -> None:
    qs = [Q, T]
    assert subset(qs, "tf", 1) == [T] and subset(qs, "mc", 1) == [Q]
    with pytest.raises(ValueError):
        subset(qs, "tf", 2)
    a = subset(qs, "rotate", 1)[0]
    assert a.question == Q.question and a.options["A"] != "first"
    path = tmp_path / "in.csv"
    write_set(path, [a])
    assert Dataset.load(path).questions == [a]
    with pytest.raises(FileExistsError):
        write_set(path, [a])


def test_change_key() -> None:
    a = subset([Q], "rotate", 1)[0]
    row = Snapshot("R", ["d"], ["t"], "body", "C")
    assert unpack(a, row) == "first"
    assert grade([Q], {"R": "A"}, [a], [row]) == ["first"]
    assert grade([T], {"S": "FALSE"}, [T], [Snapshot("S", [], [], "in", "TRUE")]) == [""]
    with pytest.raises(ValueError):
        grade([Q], {"R": "A"}, [T], [row])
    with pytest.raises(ValueError):
        unpack(T, row)
