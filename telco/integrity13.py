import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from telco.audit11 import validate_pair
from telco.bank12 import exclusions, separate, verify_modal
from telco.bank13 import check_conversion
from telco.challenging import verify
from telco.contrast_audit import extract
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.junction import Source
from telco.reconcile import Snapshot
from telco.synthesis import DOCUMENT, Fact, Item
from telco.validation import Result


def alternatives(f: Fact, text: str) -> set[str]:
    if f.kind == "actor" and f.stem.count("____") == 1:
        left, right = f.stem.split("____")
        return set(
            re.findall(re.escape(left) + r"(shall|should|may|must)" + re.escape(right), text)
        )
    return extract(f, text)


def decode(raw: list[dict[str, object]]) -> list[Source]:
    if len(raw) not in (0, 2):
        raise ValueError("Invalid pair count")
    result = []
    for entry in raw:
        values = entry.get("fact")
        if not isinstance(values, dict):
            raise TypeError("Invalid fact")
        result.append(Source(Fact(**values), str(entry["number"]), str(entry["other"])))
    return result


def evidence_status(row: Result, snap: Snapshot, refs: list[Fact], question: str) -> Result:
    if not refs:
        return row
    if len(refs) != 2:
        raise ValueError("Incomplete references")
    body = snap.prompt.partition("Passages:\n")[2].rpartition("\n\nQuestion: " + question)[0]
    ranks = [snap.ids.index(f.doc) + 1 if f.doc in snap.ids else 0 for f in refs]
    supports = [next((i for i, t in enumerate(snap.texts, 1) if f.evidence in t), 0) for f in refs]
    retained = all(f.evidence in body for f in refs)
    stage = (
        "correct"
        if row.correct
        else "generator"
        if retained
        else "compression"
        if all(supports)
        else "retrieval"
    )
    return replace(
        row,
        rank=max(ranks) if all(ranks) else 0,
        support=max(supports) if all(supports) else 0,
        retained=retained,
        outcome=stage,
    )


def inspect(root: Path) -> dict[str, object]:
    folder = root / "p13blind"
    data = Dataset.load(folder)
    dev, prior = exclusions(root)
    for line in (root / "p12blind/provenance.jsonl").read_text().splitlines():
        raw = json.loads(line)
        raw.pop("ID")
        prior.add(Fact(**raw))
    kinds = json.loads((folder / "strata.json").read_text())
    lines = (folder / "provenance.jsonl").read_text().splitlines()
    pairs = json.loads((folder / "pairs.json").read_text())
    facts = []
    ids = []
    for q, line, raw_pair, kind in zip(data.questions, lines, pairs, kinds, strict=True):
        raw = json.loads(line)
        if q.id != raw.pop("ID"):
            raise ValueError("Wrong ID")
        f = Fact(**raw)
        row = Item(f, q.question, q.options, data.labels[q.id])
        refs = decode(raw_pair)
        if refs:
            if refs[0].fact != f or kind not in {"clauses", "tables"}:
                raise ValueError("Invalid pair")
            validate_pair(q.question, row.answer, refs[0], refs[1])
            facts.append(refs[1].fact)
            ids.append(q.id)
        elif kind == "conversion":
            check_conversion(row)
        elif kind in {"double", "single", "choice", "force"}:
            verify_modal(row, kind)
        elif kind == f.kind:
            verify(row)
        else:
            raise ValueError("Wrong stratum")
        facts.append(f)
        ids.append(q.id)
    separate(facts, dev, prior)
    by_spec: dict[str, list[int]] = defaultdict(list)
    for i, (fact, text) in enumerate(
        zip(facts, Documents(DATABASE).read([f.doc for f in facts]), strict=True)
    ):
        if not text or fact.evidence not in text:
            raise ValueError("Unverified source")
        by_spec[fact.spec].append(i)
    db = next(Path("../data/db").glob("*fts.db"))
    values: dict[int, set[str]] = defaultdict(set)
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for doc, body in conn.execute("select doc_id,text from bm25_index"):
            m = DOCUMENT.fullmatch(doc)
            if not m:
                continue
            for i in by_spec.get(m[1] + "." + m[2] + (m[3] or ""), []):
                values[i].update(alternatives(facts[i], body))
    flags = sorted({ids[i] for i, fact in enumerate(facts) if values[i] != {fact.value}})
    if len(set(ids)) != 320 or len(facts) != 360:
        raise ValueError("Incomplete bank")
    return {
        "size": len(set(ids)),
        "independent_evidence": len(facts),
        "flagged": flags,
        "counts": Counter(kinds),
        "dev_family_overlap": len({f.family for f in facts} & dev),
        "prior_facts": len(prior),
        "unique_specs": len(by_spec),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    result = inspect(root)
    print(result)
    (root / "p13quality.json").write_text(json.dumps(result, indent=2) + "\n")
