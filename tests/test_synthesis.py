from pathlib import Path
from random import Random

import pytest

from telco.synthesis import Fact, Partition, Registry, allocate, compose, export, extract

DOC = "Rel-19/23_series/23123-j10.md::otel-0.6b::45"
LINE = "The AMF shall forward the complete registration request to the serving node."


def fact() -> Fact:
    return next(extract(DOC, LINE))


def test_grounded_extraction() -> None:
    items = list(
        extract(
            DOC,
            f"{LINE}\n**Serving network:** the network that provides the user with access to local"
            " services.\nThe maximum size of the tracking area identity field shall be 12 bits.\n|"
            " sessionId | StringId | M | 1 | Identifier assigned to the active media session. |",
        )
    )
    assert [(f.kind, f.value) for f in items] == [
        ("actor", "AMF"),
        ("definition", "Serving network"),
        ("quantity", "12 bits"),
        ("field", "StringId"),
    ]
    assert items[0].spec == "23.123" and items[0].evidence == LINE
    assert items[-1].value not in items[-1].stem
    assert next(extract(DOC.replace("23123-j10", "23123-2"), LINE)).spec == "23.123-2"


def test_reject_ambiguous_or_unapproved_sources() -> None:
    assert not list(extract(DOC.replace("19/", "18/"), LINE))
    assert not list(extract(DOC, "The AMF shall not receive messages from the serving entity."))
    assert not list(extract(DOC, "The interval should be between 15 ms and 20 ms."))
    assert not list(extract(DOC, "| key | Id | M | 1 | |"))
    assert not list(
        extract(DOC, "**shall:** indicates an absolute requirement in the specification.")
    )


def test_family_isolation_and_duplicates() -> None:
    assert Partition.of("23.123") == Partition.of("23.123-1")
    assert Partition.of("23.012") is None
    registry = Registry()
    assert registry.accept(fact())
    assert not registry.accept(fact())
    assert not registry.accept(next(extract(DOC.replace("23123", "23124"), LINE)))


def test_composition_and_export(tmp_path: Path) -> None:
    rng = Random(5)
    wrong = ["SMF", "UPF", "PCF"]
    mc = compose(fact(), "C", wrong, rng)
    assert mc.options["C"] == "AMF" and len(set(mc.options.values())) == 4
    assert "AMF" not in mc.question and "23.123" in mc.question
    assert "AMF" in compose(fact(), "TRUE", [], rng).question
    negative = compose(fact(), "FALSE", wrong, rng)
    assert "SMF" in negative.question and not negative.options
    with pytest.raises(ValueError):
        compose(fact(), "A", ["AMF", "PCF", "PCF"], rng)
    export(tmp_path / "out", [mc])
    assert "AMF" in (tmp_path / "out/questions.csv").read_text()
    assert LINE in (tmp_path / "out/provenance.jsonl").read_text()
    with pytest.raises(FileExistsError):
        export(tmp_path / "out", [mc])


def test_balanced_design() -> None:
    for size in (300, 200):
        plan = allocate(size, Random(42))
        assert len(plan) == size
        assert sum(label in ("TRUE", "FALSE") for _, label in plan) == size // 2
        for label in ("TRUE", "FALSE"):
            assert sum(v == label for _, v in plan) == size // 4
        for kind in ("quantity", "actor", "field", "definition"):
            assert sum(k == kind for k, _ in plan) == size // 4


def test_preserve_complete_sentence_inside_paragraph() -> None:
    claim = "The maximum size of the tracking area identity field shall be 12 bits."
    facts = list(extract(DOC, "General information. " + claim + " This rule applies."))
    assert [f.evidence for f in facts] == [claim]
    assert not list(extract(DOC, "It is mandatory to send the request within 10 ms."))


def test_reject_headings_and_incomplete_context() -> None:
    for text in (
        (
            "**Enhancement Aspect 2:** Add a description of how to identify PLMN by using PLMNId as"
            " the value of jobid."
        ),
        "**Input parameters (Required):** Subscription information provided by the service user.",
        "**23) Close CDR:** a function that closes the current charging record.",
        (
            "The BER of the class 2 bits at the output of the receiver shall be assessed using"
            " suitable test equipment."
        ),
        (
            "Otherwise the default 5 ms packetisation time shall be used for PCM encoded speech"
            " over Nb."
        ),
    ):
        assert not list(extract(DOC, text))


def test_report_type_is_taken_from_the_document() -> None:
    source = next(extract(DOC, LINE, "TR"))
    assert "3GPP TR 23.123" in compose(source, "TRUE", [], Random(1)).question
