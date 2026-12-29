import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from open_telco_rag.types import SearchResult

from telco.adaptive12 import conflicts
from telco.bank12 import exclusions, separate, verify_modal
from telco.challenging import verify
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.reliability import Record, calibrate
from telco.synthesis import Fact, Item
from telco.validation import Result


def perturb(f: Fact) -> str:
    if f.stem.count("____") != 1 or f.stem.replace("____", f.value) != f.evidence:
        raise ValueError("Unbound term")
    return f.stem.replace("____", "may" if f.value != "may" else "shall")


def stress(question: str, f: Fact) -> tuple[bool, bool]:
    a = SearchResult(f.evidence, 0, {}, f.doc)
    b = SearchResult(perturb(f), 0, {}, f.doc + "-counterfactual")
    return conflicts(question, [a, b]), conflicts(question, [a, a])


def verify_order(
    ids: list[str], logged: list[str], records: list[Record], rows: list[Result]
) -> None:
    if (
        ids != logged
        or len(ids) != len(set(ids))
        or len(ids) != len(records)
        or any(r.label != x.answer for r, x in zip(records, rows, strict=True))
    ):
        raise ValueError("Journal mismatch")


def quality(records: list[Record], rows: list[Result]) -> dict[str, object]:
    results = calibrate(records, [x.correct for x in rows])
    high = [x for r, x in zip(records, rows, strict=True) if r.probability >= 0.9]
    results.update(
        high_confidence=len(high),
        high_confidence_errors=sum(not x.correct for x in high),
        mean_probability=mean(x.probability for x in records),
        mean_margin=mean(x.margin for x in records),
    )
    return results


def check(root: Path) -> dict[str, object]:
    folder = root / "p12blind"
    data = Dataset.load(folder)
    dev, old = exclusions(root)
    kinds = json.loads((folder / "strata.json").read_text())
    lines = (folder / "provenance.jsonl").read_text().splitlines()
    facts = []
    probes = []
    for q, k, line in zip(data.questions, kinds, lines, strict=True):
        raw = json.loads(line)
        if raw.pop("ID") != q.id:
            raise ValueError("Row order")
        f = Fact(**raw)
        item = Item(f, q.question, q.options, data.labels[q.id])
        if k in {"force", "double", "choice", "single"}:
            verify_modal(item, k)
            probes.append(stress(q.question, f))
        elif k == f.kind:
            verify(item)
        else:
            raise ValueError("Stratum")
        facts.append(f)
    separate(facts, dev, old)
    previous = {q.question for q in Dataset.load(root.parent / "data/Test.csv").questions}
    questions = {q.question for q in data.questions}
    if questions & previous or len(questions) != 300 or len(probes) != 100:
        raise ValueError("Overlap or missing cases")
    for f, body in zip(facts, Documents(DATABASE).read([f.doc for f in facts]), strict=True):
        if not body or f.evidence not in body:
            raise ValueError("Unknown source")
    return {
        "size": len(facts),
        "families": len({f.family for f in facts}),
        "unique_evidence": len({f.evidence for f in facts}),
        "prior_facts_checked": len(old),
        "development_families": len(dev),
        "exact_test_overlap": len(questions & previous),
        "labels": Counter(data.labels.values()),
        "strata": Counter(kinds),
        "modal_stress": {
            "n": len(probes),
            "detected": sum(a for a, b in probes),
            "duplicate_false_alarms": sum(b for a, b in probes),
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    result = check(root)
    print(result)
    (root / "p12quality.json").write_text(json.dumps(result, indent=2) + "\n")
