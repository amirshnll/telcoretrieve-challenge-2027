import re
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from telco.audit import audit
from telco.balanced import prompt
from telco.candidates import Reference
from telco.conditional import conditional
from telco.diagnose import Dataset
from telco.meaning import measures
from telco.reason import FRAME, expand_units
from telco.reconcile import Snapshot, verify_prompt
from telco.selective import boundary
from telco.tabular import TABLE


@dataclass(frozen=True)
class Prefix:
    preserved: bool
    appended: int
    changed_prompt: bool
    changed_answer: bool

    @classmethod
    def check(cls, a: Snapshot, b: Snapshot) -> Self:
        if a.key != b.key or any(
            len(set(x.ids)) != len(x.ids) or len(x.ids) != len(x.texts) or not x.ids for x in (a, b)
        ):
            raise ValueError("Invalid pair")
        n = len(a.ids)
        same = a.ids == b.ids[:n] and a.texts == b.texts[:n]
        return cls(same, max(0, len(b.ids) - n), a.prompt != b.prompt, a.answer != b.answer)


def tags(question: str, reference: str) -> set[str]:
    stem = Reference.parse(question).stem
    names = set()
    if FRAME.search(stem):
        names.add("frames")
    if boundary(stem) or re.search(r"\b(?:upper|lower) bound\b|[<>]", stem, re.IGNORECASE):
        names.add("comparison")
    if re.search(
        r"\b(?:not|no|never|cannot|except|unless|neither|without|prohibited|forbidden)\b",
        stem,
        re.IGNORECASE,
    ):
        names.add("negation")
    if TABLE.search(stem):
        names.add("tables")
    if len(measures(expand_units(reference))) > 1:
        names.add("multiple_quantities")
    return names


def audit_pair(data: Dataset, left: Path, right: Path) -> dict[str, object]:
    journals = [audit(data.source, p) for p in (left, right)]
    pairs = []
    max_before = max_after = 0
    evidence_changes = 0
    for q, a, b in zip(data.questions, Snapshot.load(left), Snapshot.load(right), strict=True):
        pairs.append(Prefix.check(a, b))
        max_before = max(max_before, verify_prompt(q, a, conditional))
        max_after = max(max_after, verify_prompt(q, b, prompt))
        bodies = [
            row.prompt.partition("Passages:\n")[2].rpartition("\n\nQuestion: " + q.question)[0]
            for row in (a, b)
        ]
        evidence_changes += int(bodies[0] != bodies[1])
    return {
        "journals": journals,
        "count": len(pairs),
        "reference_labels": len(data.labels),
        "peak_context": [max_before, max_after],
        "answer_changes": sum(p.changed_answer for p in pairs),
        "prompt_changes": sum(p.changed_prompt for p in pairs),
        "context_changes": evidence_changes,
        "prefix_mismatch": sum(not p.preserved for p in pairs),
        "supplemented": sum(p.appended > 0 for p in pairs),
        "extra_documents": sum(p.appended for p in pairs),
        "max_appended": max(p.appended for p in pairs),
    }
