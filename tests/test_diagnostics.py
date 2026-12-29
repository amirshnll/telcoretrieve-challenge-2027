from dataclasses import replace

import pytest

from telco.diagnostics import Case, Evidence, Outcome, paired, summarize

GOLD = "The UE shall wait 10 ms."
KEY = Evidence("Rel-19/spec", GOLD)


def case() -> Case:
    return Case("q", "tf", "FALSE", "TRUE", 85, 0.4, 0.2, 1, 1, True)


def test_reference_must_be_in_context_and_not_only_the_question() -> None:
    result = KEY.locate(GOLD, f"Passages:\nOther\n\nQuestion: {GOLD}", ["other"], ["Other"])
    assert result == (0, 0, False)
    alt = KEY.locate(
        GOLD, f"Passages:\nThe UE shall  wait\n10 ms.\n\nQuestion: {GOLD}", ["other"], [GOLD]
    )
    assert alt == (0, 1, True)
    assert KEY.locate("Why?", "Unknown template Why?", [KEY.doc], [GOLD]) == (1, 1, None)
    assert KEY.locate("Why?", "Other\n\nWhy?\nA. " + GOLD, ["other"], [None]) == (0, None, False)
    assert KEY.locate("Why?", "Other\n\nWhy?", [KEY.doc], [None]) == (1, 1, False)


def test_failure_attribution() -> None:
    samples: list[tuple[int | None, bool | None, str]] = [
        (1, True, "generator"),
        (0, False, "retrieval"),
        (2, False, "compression"),
        (None, False, "unknown"),
        (0, None, "unknown"),
        (None, True, "generator"),
    ]
    for rank, retained, expected in samples:
        check_failure(rank, retained, expected)


def check_failure(rank: int | None, retained: bool | None, expected: str) -> None:
    row = replace(case(), support_rank=rank, retained=retained)
    assert row.outcome.value == expected
    assert replace(row, answer="TRUE").outcome == Outcome.CORRECT
    assert replace(row, label=None).outcome == Outcome.UNSCORED


def test_separate_formats_and_denominators() -> None:
    cases = [
        case(),
        replace(case(), id="r", answer="TRUE", source_rank=2),
        replace(
            case(),
            id="s",
            kind="mc",
            label="B",
            answer="A",
            source_rank=0,
            support_rank=0,
            retained=False,
        ),
        replace(case(), id="t", kind="mc", label="B", answer="A", retained=False),
    ]
    total = summarize(cases)
    assert total["all"]["accuracy_pct"] == 25
    assert total["tf"]["confusion"] == {"TRUE": {"FALSE": 1, "TRUE": 1}}
    assert total["tf"]["source_hit_at_1_pct"] == 50
    assert total["mc"]["errors"] == 2
    assert total["mc"]["error_share_pct"]["retrieval"] == 50
    assert total["mc"]["error_count"]["compression"] == 1
    assert total["all"]["error_share_pct"]["generator"] == pytest.approx(100 / 3)
    assert total["tf"]["mean_tokens"] == 85
    assert total["mc"]["token_efficiency_pct"] == pytest.approx(1000 / 11)


def test_missing_labels_and_empty_groups_are_not_zero_accuracy() -> None:
    group = summarize(
        [replace(case(), label=None, source_rank=None, support_rank=None, retained=None)]
    )
    assert group["tf"]["accuracy_pct"] is None and group["tf"]["errors"] is None
    assert group["tf"]["source_hit_at_1_pct"] is None
    assert group["mc"]["count"] == 0 and group["mc"]["mean_tokens"] is None
    clean = summarize([replace(case(), answer="TRUE")])["tf"]
    assert clean["errors"] == 0 and clean["error_share_pct"]["generator"] is None


def test_paired_runs_are_joined_by_id_and_checked() -> None:
    a = case()
    b = replace(a, id="b", answer="TRUE")
    change = paired([a, b], [replace(b, answer="FALSE"), replace(a, answer="TRUE")])
    assert change["tf"]["gained"] == 1 and change["tf"]["lost"] == 1
    assert change["tf"]["changed"] == 2
    with pytest.raises(ValueError):
        paired([a], [b])
    with pytest.raises(ValueError):
        paired([a], [replace(a, label="FALSE")])
    public = replace(a, label=None)
    assert paired([public], [public])["tf"]["gained"] is None


def test_embedded_sentence_preserves_case_sensitive_values() -> None:
    def retained(body: str) -> bool | None:
        return KEY.locate("Why?", body + "\n\nQuestion: Why?", [KEY.doc], [GOLD])[2]

    assert retained("If available, the UE shall wait 10 ms.")
    assert not retained("If available, the UE shall wait 10 Ms.")
    assert not retained("If available, the ue shall wait 10 ms.")
    assert not retained("Breathe UE shall wait 10 ms.")
    assert not retained("If available, the UE shall wait 11 ms.")
    assert not KEY.contains("If available, the UE shall wait 10 ms.")
