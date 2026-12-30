from telco.candidates import Candidate
from telco.rank26 import Ranking, plan
from telco.signals26 import Need


def candidate(i: int, body: str, score: float = 0.1) -> Candidate:
    return Candidate(str(i), body, i, 8 - i, score)


def test_weights_depth_and_fixed_controls() -> None:
    a = Need.parse("Explain the architecture")
    b = Need.parse("What is in clause 4.1?")
    c = [Candidate("a", "x", 1, 1, 1)]
    assert plan(a, c, "balanced").depth == 5
    assert plan(a, [], "balanced").depth == 10
    assert plan(b, [], "balanced").depth == 15
    assert plan(b, [], "balanced").weight < plan(a, [], "balanced").weight
    assert plan(b, [], "fixed_weight").weight == 0.65
    assert plan(b, [], "fixed_depth").depth == 5


def test_conflicting_witness_is_preserved_without_changing_leader() -> None:
    stem = "When active, the timer shall expire after 20 ms."
    entries = [candidate(i, f"Noise {i}", 0.99) for i in range(2, 7)]
    entries += [candidate(1, stem, 0.99), candidate(7, stem.replace("20", "30"), 0.01)]
    rank = Ranking(Need.parse(stem), entries)
    assert rank.conflicts(entries) == {"1", "7"}
    chosen = rank.finish(entries, "balanced")
    assert len(chosen) == 5 and chosen[0].doc == "1" and chosen[-1].doc == "7"
    assert chosen != rank.finish(entries, "no_conflicts")


def test_table_and_clause_promoted_once() -> None:
    stem = "In Table A.1-1 column Rx find Alpha and Beta"
    body = "Table A.1-1\n| Name | Rx |\n|---|---|\n| Alpha | 12 |\n| Beta | 34 |"
    entries = [candidate(1, "Table A.1-10", 0.5), candidate(7, body), candidate(6, body)]
    rank = Ranking(Need.parse(stem), entries)
    assert rank.shortlist("balanced")[0].text == body
    result = rank.finish(entries, "balanced")
    assert len(result) == 2 and result[0].text == body
    assert rank.finish(entries, "pure")[0].doc == "1"
