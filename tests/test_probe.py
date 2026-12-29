from pathlib import Path

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.diagnose import Dataset
from telco.diagnostics import Evidence
from telco.probe import ReferenceProbe, prior_prompt


def test_dev_only_experiment_without_key_access() -> None:
    q = ChallengeQuestion("practice-001", "Statement", {})
    ref = Evidence("Rel-19/file", "Source fact.")
    data = Dataset(Path("practice/questions.csv"), [q], {}, {q.id: ref}, {})
    probe = ReferenceProbe(data)
    assert probe(q.question)[0].text == "Source fact."
    with pytest.raises(ValueError):
        probe("Different question")
    with pytest.raises(ValueError):
        ReferenceProbe(Dataset(Path("blind/questions.csv"), [q], {}, {q.id: ref}, {}))
    with pytest.raises(ValueError):
        ReferenceProbe(Dataset(Path("practice/questions.csv"), [q, q], {}, {q.id: ref}, {}))


def test_reference_does_not_import_neighbour_answers() -> None:
    q = ChallengeQuestion("practice-002", "Select a value", {"A": "4 bits", "B": "8 bits"})
    p = prior_prompt(q, [SearchResult("A symbol contains 1 octet.", 0, {}, "Rel-19/x")], 4096)
    assert "1 octet = 8 bits" in p.input_prompt and "4 bits" in p.input_prompt
