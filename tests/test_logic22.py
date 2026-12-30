import pytest

from telco.logic22 import flip, strand


def test_flip() -> None:
    for s, k in [
        ("Unless busy, the UE shall release resources.", "exception"),
        ("When active, the UE shall not request access.", "prohibition"),
        ("If active, the UE must stop transmission.", "condition"),
    ]:
        assert strand(s) == k
        assert flip(flip(s)) == s and flip(s) != s
    for bad in ("A may send.", "A shall not only send.", "A must send and B shall stop."):
        with pytest.raises(ValueError):
            flip(bad)
