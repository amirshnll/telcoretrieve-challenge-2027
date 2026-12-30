from dataclasses import replace

import pytest
from open_telco_rag.types import SearchResult

from telco.semantic17 import Decision, Encoder, concepts, cosine, eligible, segments, signals


class Fake:
    def embed(
        self, texts: list[str], is_query: bool = False, apply_prefix: bool = True
    ) -> list[list[float]]:
        return [[1.0, 0.0] if "node" in s else [0.0, 1.0] for s in texts]


def test_vectors() -> None:
    assert cosine([1.0, 0.0], [2.0, 0.0]) == pytest.approx(1)
    for v in ([0.0, 0.0], [float("nan"), 1.0], [1.0]):
        with pytest.raises(ValueError):
            cosine([1.0, 0.0], v)
    enc = Encoder(Fake())
    d = enc.score("Which node is responsible?", ["the node in question", "other"])
    assert d.semantic == (1.0, 0.0) and d.intent in concepts()
    assert Decision.read(d.store()) == d
    with pytest.raises(ValueError):
        replace(d, semantic=(2.0,))
    with pytest.raises(ValueError):
        signals("Which node?", ["one"], d)


def test_passages_and_scope() -> None:
    a = "The AMF shall send a release notification to the UE."
    hits = [SearchResult(a + "\n" + a, 0, {}, "doc")]
    assert segments(hits) == [a]
    assert eligible("Which entity has to receive the radio connection message?")
    for text in ("Which node must not transmit it?", "Release ____", "Only if allowed."):
        assert not eligible(text)
