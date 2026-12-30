from telco.coverage22 import classify


def test_effect() -> None:
    assert classify(False, False, False) == "unchanged"
    assert classify(True, False, False) == "retrieval_only"
    assert classify(False, True, False) == "prompt"
    assert classify(True, True, True) == "answer"
