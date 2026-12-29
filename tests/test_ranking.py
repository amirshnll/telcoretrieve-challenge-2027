from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from open_telco_rag.types import SearchResult

from telco.candidates import Branches, Candidate
from telco.ranking import Profile, RankedSearch, Signals, measurements


def test_keep_sign_and_unit_and_match_whole_clause() -> None:
    assert measurements("SNR −9.5 dB at 5 MHz; 2 ms") == {"-9.5db", "5mhz", "2ms"}
    assert measurements("TS 38.101-4, 10ms or 10 MHz") == {"10ms", "10mhz"}
    s = Signals.parse("What applies at -9.5 dB in Table 5.2-1?")
    good = "Table 5.2-1\n| SNR | value |\n| -9.5 dB | A |"
    assert s.score(good) > s.score(good.replace("-9.5", "+9.5"))
    assert s.score(good) > s.score(good.replace("5.2-1", "5.2-10"))
    assert Signals.parse("Clause A.2").score("A.2 Test") > Signals.parse("Clause A.2").score(
        "A.20 Test"
    )


def test_field_and_exact_phrase() -> None:
    s = Signals.parse("What is the data type of dlVolume?")
    assert s.score("| dlVolume | integer | 0..1 |") > s.score("| ulVolume | integer | 0..1 |")
    q = Signals.parse('Which term means "remote access over wireless networks"?')
    assert q.score("remote access over wireless networks") > q.score(
        "networks over wireless remote access"
    )


def test_grid_and_production_share_order_and_budget() -> None:
    pool = [Candidate("Rel-19/" + str(i), f"row {i}", i + 1, 8 - i, 0.2 + i / 10) for i in range(8)]
    profile = Profile(0.75, 5, 0.0)
    assert [h.doc for h in profile.rank(pool, {c.doc: 0.0 for c in pool})] == [
        pool[i].doc for i in (4, 3, 2, 1, 0)
    ]
    with pytest.raises(ValueError):
        Profile(0.5, 2, 0)
    base = Mock()

    def rerank(q: str, hits: list[SearchResult], top_k: int) -> list[SearchResult]:
        assert len(hits) == 5 and top_k == 5
        for h in hits:
            h.metadata["rerank_score"] = pool[int(h.doc_id[-1])].score
        return hits[::-1]

    base.reranker.rerank.side_effect = rerank
    dense = [SearchResult(c.text, 0, {}, c.doc) for c in pool]
    engine = RankedSearch(base, Path("."), profile)
    with patch("telco.ranking.Branches.search", return_value=Branches("query", dense, dense[::-1])):
        assert [x.doc_id for x in engine("query")] == [pool[i].doc for i in (4, 3, 2, 1, 0)]
    with patch("telco.ranking.Branches.search", return_value=None):
        assert engine("no citation") == base.return_value
