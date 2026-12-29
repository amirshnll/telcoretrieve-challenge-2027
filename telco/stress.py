import argparse
import json
import re
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from statistics import mean
from typing import Self

from telco.synthesis import KINDS, OLD, Fact, Item, export, extract


@dataclass(frozen=True)
class Pair:
    row: int
    kind: str
    anchor: str
    close: str
    rewrite: str
    key: str
    options: tuple[str, ...]

    @classmethod
    def parse(cls, line: str) -> Self:
        number, kind, anchor, a, b, key, raw = line.split("~")
        options = tuple(raw.split("^")) if raw else ()
        valid = (key in ("TRUE", "FALSE") and not options) or (
            key in tuple("ABCD") and len(options) == 4 and len(set(options)) == 4 and all(options)
        )
        if not valid or kind not in KINDS or a == b or not all((a, b, anchor)):
            raise ValueError(f"Invalid pair {number}")
        return cls(int(number), kind, anchor, a, b, key, options)


def overlap(question: str, text: str) -> float:
    def words(body: str) -> set[str]:
        return set(re.findall(r"\w+", body.casefold()))

    a, b = words(question.split(" (According to 3GPP")[0]), words(text)
    return len(a & b) / max(1, len(a | b))


def resolve(
    db: sqlite3.Connection, pair: Pair, titles: dict[str, str] | None = None
) -> tuple[Item, Item]:
    record = db.execute("SELECT doc_id,text FROM bm25_index WHERE rowid=?", (pair.row,)).fetchone()
    if not record:
        raise ValueError("Missing source")
    doc, body = record
    first = doc.rsplit("::", 1)[0] + "::0"
    title = body if first == doc else (titles or {}).get(first, "")
    standard = re.search(r"3GPP (TS|TR) (\d{2}\.\d{3}(?:-\d+)?)\b", title[:120])
    if not standard or not doc.startswith("Rel-19/"):
        raise ValueError(f"Missing title {pair.row}")
    opts = dict(zip("ABCD", pair.options))
    if pair.kind == "field":
        matches = [s for s in body.splitlines() if pair.anchor in s and s.startswith("|")]
        if len(matches) != 1:
            raise ValueError(f"Ambiguous table row {pair.row}")
        fact = Fact(
            doc,
            standard[2],
            pair.kind,
            pair.anchor,
            opts.get(pair.key, pair.key),
            matches[0],
            standard[1],
        )
    else:
        facts = [
            f
            for f in extract(doc, body, standard[1])
            if f.kind == pair.kind and pair.anchor in f.evidence
        ]
        if len(facts) != 1 or facts[0].spec != standard[2]:
            raise ValueError(f"Ambiguous source {pair.row}")
        fact = facts[0]
    if opts and (opts[pair.key] != fact.value or fact.value not in fact.evidence):
        raise ValueError(f"Answer mismatch {pair.row}")

    def item(stem: str) -> Item:
        return Item(
            fact, stem + f" (According to 3GPP {fact.standard} {fact.spec})", opts, pair.key
        )

    return item(pair.close), item(pair.rewrite)


def validate_pairs(pairs: list[tuple[Item, Item]], excluded: set[str]) -> None:
    families = set(excluded)
    for a, b in pairs:
        if (
            a.fact.family in families
            or a.fact != b.fact
            or a.options != b.options
            or a.answer != b.answer
        ):
            raise ValueError("Overlapping family or inconsistent pair")
        families.add(a.fact.family)


def create(bank: Path, db: Path, recipe: Path, out: Path) -> None:
    excluded = set(OLD)
    for part in ("dev", "holdout"):
        for line in (bank / part / "provenance.jsonl").read_text().splitlines():
            excluded.add(json.loads(line)["spec"].split("-")[0])
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        titles = dict(
            conn.execute(
                "SELECT doc_id,substr(text,1,120) FROM bm25_index WHERE doc_id LIKE '%::0'"
            )
        )
        pairs = [
            resolve(conn, Pair.parse(line), titles) for line in recipe.read_text().splitlines()
        ]
    validate_pairs(pairs, excluded)
    labels = Counter(a.answer for a, b in pairs)
    if labels != {"TRUE": 8, "FALSE": 8, "A": 4, "B": 4, "C": 4, "D": 4} or any(
        sum(a.fact.kind == kind for a, b in pairs) != 8 for kind in KINDS
    ):
        raise ValueError("Unbalanced test")
    out.mkdir()
    report: dict[str, object] = {}
    for idx, mode in enumerate(("close", "rewrite")):
        items = [p[idx] for p in pairs]
        folder = out / mode
        export(folder, items)
        report[mode] = {
            "n": len(items),
            "mean_jaccard": mean(overlap(a.question, a.fact.evidence) for a in items),
            "hashes": {
                f.name: sha256(f.read_bytes()).hexdigest() for f in sorted(folder.iterdir())
            },
        }
    (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bank", type=Path)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    create(args.bank, next(Path("../data/db").glob("*fts.db")), args.recipe, args.out)
