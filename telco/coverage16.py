import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from open_telco_rag.challenge.questions import load_questions

from telco.audit import audit
from telco.compression import terms
from telco.evidence16 import FILLER, canonical, query
from telco.language14 import intent, parse
from telco.reconcile import Snapshot


@dataclass(frozen=True)
class Usage:
    kind: str
    intent: str
    route: str
    fraction: float | None
    normalized: bool


def overlap(stem: str, texts: list[str]) -> float | None:
    target = {t for t in terms(canonical(stem)) - FILLER if not t.isdigit()}
    if len(target) < 4:
        return None
    groups = (terms(canonical(line)) for text in texts for line in re.split(r"(?<=\.)\s+|\n", text))
    return max((len(target & words) / len(target) for words in groups), default=0.0)


def summarize(rows: list[Usage]) -> dict[str, object]:
    values = [r.fraction for r in rows if r.fraction is not None]
    if not rows or any(not 0 <= f <= 1 for f in values):
        raise ValueError("Invalid coverage")
    return {
        "count": len(rows),
        "eligible": len(values),
        "specialized": sum(x.route.startswith(("direct_", "align_")) for x in rows),
        "normalized": sum(x.normalized for x in rows),
        "median_fraction": median(values) if values else None,
        "full_overlap": values.count(1.0),
        "above_86_pct": sum(x >= 0.86 for x in values),
        "routes": Counter(x.route for x in rows),
    }


def analyze(file: Path, folder: Path) -> dict[str, object]:
    audit(file, folder)
    log = [json.loads(line) for line in (folder / "routes.jsonl").read_text().splitlines()]
    rows = []
    for q, s, event in zip(load_questions(file), Snapshot.load(folder), log, strict=True):
        if q.id != s.key or q.id != event["id"]:
            raise ValueError("Unmatched input")
        stem = parse(q.question).stem
        rows.append(
            Usage(
                "mc" if q.options else "tf",
                intent(stem, q.options),
                event["route"],
                overlap(stem, s.texts),
                query(q.question) != q.question,
            )
        )
    return {
        "overall": summarize(rows),
        "format": {kind: summarize([x for x in rows if x.kind == kind]) for kind in ("mc", "tf")},
        "intent": {
            label: summarize([x for x in rows if x.intent == label])
            for label in sorted({x.intent for x in rows})
        },
    }


if __name__ == "__main__":
    root = Path("../runs")
    info = {
        name: analyze(root / file, root / folder)
        for name, file, folder in (
            ("primary", "p16blind/questions.csv", "p16ref16"),
            ("paired", "p16rewrite/questions.csv", "p16alternate16"),
            ("official", "../data/Test.csv", "p16public"),
        )
    }
    for k, item in info.items():
        print(k, item["overall"])
    (root / "p16coverage.json").write_text(json.dumps(info, indent=2) + "\n")
