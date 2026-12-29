import argparse
import json
import re
from collections import Counter
from pathlib import Path

from open_telco_rag.types import SearchResult

from telco.diagnose import Dataset
from telco.reconcile import Snapshot
from telco.rowmatch import canonical, resolve
from telco.spans import cells


def classify(stem: str, sections: list[str]) -> str:
    target = re.findall(r'"([^"]+)", column "([^"]+)"', stem)
    target.extend(
        (key, column)
        for column, key in re.findall(r'"([^"]+)" entry for "([^"]+)"', stem, re.IGNORECASE)
    )
    if len(target) != 1 or len(sections) < 2:
        return "unresolved"
    key, column = map(canonical, target[0])
    observed = set()
    for block in sections:
        lines = block.splitlines()
        if len(lines) < 2:
            return "unresolved"
        header = [canonical(v) for v in cells(lines[-2])]
        row = cells(lines[-1])
        if (
            not row
            or canonical(row[0]) != key
            or len(header) != len(row)
            or header.count(column) != 1
        ):
            return "unresolved"
        observed.add(row[header.index(column)])
    return "different_values" if len(observed) > 1 else "same_value"


def distribution(root: Path) -> dict[str, int]:
    result: Counter[str] = Counter()
    folder = root / "p12ref12"
    bank = root / "p12blind"
    questions = Dataset.load(bank / "questions.csv").questions
    routes = (folder / "routes.jsonl").read_text().splitlines()
    for q, snap, line in zip(questions, Snapshot.load(folder), routes, strict=True):
        entry = json.loads(line)
        if q.id != snap.key or q.id != entry["id"]:
            raise ValueError("Wrong question")
        if entry["route"] == "conflict":
            rows = [
                resolve(q.question, [SearchResult(t, 0, {}, d)])
                for t, d in zip(snap.texts, snap.ids, strict=True)
            ]
            result[classify(q.question, [s for s in rows if s])] += 1
    return dict(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    counts = distribution(root)
    print(counts)
    (root / "p12warnings.json").write_text(json.dumps(counts, indent=2) + "\n")
