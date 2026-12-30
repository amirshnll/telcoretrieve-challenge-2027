import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens

from telco.audit20 import LABELS
from telco.reconcile import Snapshot
from telco.study20 import blind, check_controls, costs, history_ok
from telco.validation import Result

Q = ChallengeQuestion("R", "Is it true?", {})
T = Snapshot("R", ["d"], ["t"], "body\n\nIs it true?\nTRUE or FALSE?", "TRUE")


def test_costs() -> None:
    m = ChallengeQuestion("S", "Node?", {"A": "UE", "B": "AMF"})
    y = Snapshot("S", ["d"], ["t"], "body\n\nNode?\nA. UE\nB. AMF\nLetter only.", "A")
    total = count_tokens(T.prompt) + count_tokens(y.prompt)
    info = costs([Q, m], [T, y], total)
    assert info["max"] == count_tokens(y.prompt)
    assert info["mean"] == total / 2
    with pytest.raises(ValueError):
        costs([Q, m], [T, T], total)
    with pytest.raises(ValueError):
        costs([Q, m], [T, y], total + 1)


def test_confirm() -> None:
    a = Result("A", "23", "actor", "tf", "TRUE", "TRUE", 80, 1, 1, True, "correct")
    index = {k: {"correct": v} for k, v in zip(LABELS, (1635, 1629, 1633, 0, 0, 0), strict=True)}
    history_ok(index)
    with pytest.raises(ValueError):
        history_ok({})
    with pytest.raises(ValueError):
        check_controls({k: [a] for k in LABELS})
    with pytest.raises(ValueError):
        blind({"18a": [a]})
