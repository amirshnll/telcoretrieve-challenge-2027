from dataclasses import replace
from pathlib import Path

import pytest

from telco.audit20 import combined, counts, folders, paired, view
from telco.run20 import plan
from telco.synthesis import Fact, Item
from telco.validation import Result

F = Fact("d", "23.001", "actor", "send", "UE", "The UE shall send.")
T = Item(F, "The UE shall send.", {}, "TRUE")
M = Item(F, "Who sends?", {"A": "UE", "B": "AMF", "C": "gNB"}, "A")
A = Result("1", "23", "actor", "tf", "TRUE", "TRUE", 80, 1, 1, True, "correct")
B = replace(A, key="2", kind="mc", truth="A", answer="B")


def test_folders() -> None:
    assert folders(plan("primary", "a")[0])[:3] == [
        "p20primary18a",
        "p20primary19b",
        "p20primary19c",
    ]
    assert folders(plan("history", "a")[0])[1] == "b19prev9"
    assert folders(plan("transfer", "a")[0])[1] == "b19transfer"
    assert folders(plan("main", "a")[0])[-2:] == ["b20main", "c20main"]
    with pytest.raises(ValueError):
        view(Path("missing"), "wrong")


def test_robust() -> None:
    a = replace(T, question="It is not the case that " + T.question, answer="FALSE")
    b = replace(M, options={"A": "AMF", "B": "gNB", "C": "UE"}, answer="C")
    x = replace(A, answer="FALSE", truth="FALSE")
    y = replace(B, answer="A", truth="C")
    result = paired([T, M], [a, b], [A, B], [x, y])
    assert result["mc_same"] == 1 and result["tf_both"] == 1 and result["mc_both"] == 0
    with pytest.raises(ValueError):
        paired([T], [a], [A], [A])
    assert counts([A, B])["tf"] == 1
    assert len(combined({"one": [A], "two": [B]})) == 2
    with pytest.raises(ValueError):
        combined({})


def test_third_archive() -> None:
    from telco.audit20 import Archive
    from telco.support20 import Support

    a = Archive(Path("x"), "c20", Support("20"), 9900)
    assert a.jobs("primary")[0].name == "c20primary"
    assert "c20primary" in folders(a.jobs("primary")[0])
