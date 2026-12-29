import argparse
import json
import re
from collections import Counter
from pathlib import Path

from open_telco_rag.challenge.questions import ChallengeQuestion

from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.junction import Source
from telco.modality import history
from telco.synthesis import Fact


def truth(q: ChallengeQuestion, f: Fact, kind: str) -> str:
    if f.stem not in q.question or f.evidence != f.stem.replace("____", f.value):
        raise ValueError("Invalid source")
    if kind == "choice":
        if sorted(q.options.values()) != ["may", "must", "shall", "should"]:
            raise ValueError("Invalid options")
        return next(str(k) for k, v in q.options.items() if v == f.value)
    text = q.question.replace(f.stem, "")
    markers = re.findall(r"\b(?:not|incorrect)\b", text, re.IGNORECASE)
    if len(markers) != {"direct": 0, "single": 1, "double": 2, "force": 0}[kind] or q.options:
        raise ValueError("Wrong scope")
    if kind == "force":
        labels = re.findall(r"\b(?:recommendation|permission|requirement)\b", text)
        if len(labels) != 1:
            raise ValueError("Ambiguous force")
        same = (
            f.value
            in {
                "recommendation": {"should"},
                "permission": {"may"},
                "requirement": {"shall", "must"},
            }[labels[0]]
        )
    else:
        words = re.findall(r'"(must|shall|may|should)"', text)
        if len(words) != 1:
            raise ValueError("Ambiguous word")
        same = words[0] == f.value
    return "TRUE" if same != (len(markers) % 2 == 1) else "FALSE"


def validate_pair(question: str, expected: str, a: Source, b: Source) -> None:
    if a.fact.doc == b.fact.doc or a.number == b.number or a.fact.spec != b.fact.spec:
        raise ValueError("Duplicate reference")
    matches = []
    for src in (a, b):
        fact = src.fact
        if fact.kind == "field":
            pattern = re.escape(fact.stem) + r' reads "([^"]+)"'
        else:
            pattern = (
                r"clause "
                + re.escape(src.number)
                + r' uses "([^"]+)" in "'
                + re.escape(fact.stem)
                + r'"'
            )
        values = re.findall(pattern, question)
        if (
            len(values) != 1
            or values[0] not in {fact.value, src.other}
            or fact.value not in fact.evidence
        ):
            raise ValueError("Invalid source")
        matches.append(values[0] == fact.value)
    if ("TRUE" if all(matches) else "FALSE") != expected:
        raise ValueError("Incorrect pair label")


def paired_body(a: Source, b: Source, text: str) -> bool:
    return all(x.fact.evidence in text for x in (a, b))


def sources(folder: Path) -> list[tuple[Source, Source]]:
    pairs = []
    for row in json.loads((folder / "pairs.json").read_text()):
        a, b = [Source(Fact(**x["fact"]), x["number"], x["other"]) for x in row]
        pairs.append((a, b))
    return pairs


def check(root: Path) -> dict[str, object]:
    used, dev, prior = history(root)
    chunks = {x.doc for x in prior}
    keys = {x.key for x in prior}
    chosen: list[Fact] = []
    results: dict[str, object] = {}
    for name in ("practice", "blind"):
        d = root / "p11set" / name
        dataset = Dataset.load(d)
        kinds = json.loads((d / "strata.json").read_text())
        lines = (d / "provenance.jsonl").read_text().splitlines()
        families = set()
        balance: Counter[tuple[str, str]] = Counter()
        for q, line, kind in zip(dataset.questions, lines, kinds, strict=True):
            raw = json.loads(line)
            if raw.pop("ID") != q.id:
                raise ValueError("Wrong question")
            f = Fact(**raw)
            if (name == "blind" and f.family in used) or (
                name == "practice" and f.family not in dev
            ):
                raise ValueError("Family leak")
            answer = truth(q, f, kind)
            if answer != dataset.labels[q.id]:
                raise ValueError("Label mismatch")
            balance[kind, answer] += 1
            families.add(f.family)
            chosen.append(f)
        for k in ("direct", "force", "single", "double"):
            if not balance[k, "TRUE"] == balance[k, "FALSE"] > 0:
                raise ValueError("Unbalanced labels")
        results[name] = {"n": len(lines), "families": len(families), "strata": dict(Counter(kinds))}
    folder = root / "p11multi"
    dataset = Dataset.load(folder)
    for q, (a, b) in zip(dataset.questions, sources(folder), strict=True):
        validate_pair(q.question, dataset.labels[q.id], a, b)
        if a.fact.family not in dev:
            raise ValueError("Unexpected diagnostic family")
        chosen.extend([a.fact, b.fact])
    docs = Documents(DATABASE).read([f.doc for f in chosen])
    for f, body in zip(chosen, docs, strict=True):
        if not body or f.evidence not in body or f.doc in chunks or f.key in keys:
            raise ValueError("Source overlap or missing evidence")
        chunks.add(f.doc)
        keys.add(f.key)
    results["unique_verified_chunks"] = len(chosen)
    results["paired_tasks"] = len(dataset.questions)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    summary = check(args.root)
    with args.out.open("x") as stream:
        print(json.dumps(summary, indent=2), file=stream)
    print(summary)
