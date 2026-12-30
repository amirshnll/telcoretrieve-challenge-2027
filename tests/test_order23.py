from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.order23 import approved, layouts


def test_reverse_and_complete_order_condition() -> None:
    assert approved(9985, 155, 50, True, 2460, 0)
    assert not approved(10000, 155, 50, True, 2460, 0)
    assert not approved(9999, 155, 50, True, 2460, 1)
    assert not approved(9999, 155, 49, True, 2460, 0)
    assert not approved(9999, 155, 50, False, 2460, 0)


def test_all_placements_keep_id_and_wording() -> None:
    q = Question("x", "Which protocol?", {"A": "TCP", "B": "UDP", "C": "SCTP"})
    variants = list(layouts(q))
    assert len({tuple(x.options.values()) for x in variants}) == 6
    assert all(x.id == q.id and x.question == q.question for x in variants)
