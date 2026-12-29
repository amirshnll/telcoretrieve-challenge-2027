import argparse
import json
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random

from telco.fresh import tabular
from telco.modality import history, parse_rule
from telco.synthesis import DOCUMENT, Fact, Item, export
from telco.tabular import TABLE


@dataclass(frozen=True)
class Source:
    fact: Fact
    number: str
    other: str

    def claim(self, wrong: bool) -> str:
        f = self.fact
        value = self.other if wrong else f.value
        if f.kind == "field":
            return f'{f.stem} reads "{value}"'
        return f'clause {self.number} uses "{value}" in "{f.stem}"'


def pair(a: Source, b: Source, mode: int) -> Item:
    f, g = a.fact, b.fact
    if (
        mode not in range(4)
        or a.number == b.number
        or f.doc == g.doc
        or (f.spec, f.kind, f.standard) != (g.spec, g.kind, g.standard)
    ):
        raise ValueError("Non-distinct sources")
    if a.other == f.value or b.other == g.value:
        raise ValueError("Identical alternatives")
    x, y = a.claim(mode == 2), b.claim(mode == 1)
    text = f"Both entries are exact: {x} and {y}. (According to 3GPP {f.standard} {f.spec})"
    return Item(f, text, {}, "TRUE" if mode in (0, 3) else "FALSE")


def alternatives(doc: str, spec: str, standard: str, text: str) -> list[Source]:
    found = []
    clause = ""
    for line in text.splitlines():
        if line.startswith("#"):
            m = re.match(r"^#+\s+(\d+(?:\.\d+)+)\s+", line)
            clause = m[1] if m else ""
            continue
        if clause:
            for part in re.split(r"(?<=\.) ", line):
                rule = parse_rule(part.strip())
                if rule and len(part) < 105:
                    f = rule.fact(doc, spec, standard)
                    found.append(Source(f, clause, "may" if rule.word == "shall" else "shall"))
    return found


def fields(doc: str, spec: str, standard: str, text: str) -> list[Source]:
    result = []
    for ex in tabular(doc, text, standard, spec):
        f = ex.fact
        matches = TABLE.findall(f.stem)
        if len(matches) != 1 or len(f.evidence) > 115 or len(f.stem) > 118 or len(f.value) > 24:
            continue
        if not re.match(r"Table [\d.-]+:", f.stem) or not re.fullmatch(
            r"[a-zA-Z][\w -]{1,23}", f.value
        ):
            continue
        if not re.search(r'"[a-zA-Z][\w -]{2,28}", column', f.stem):
            continue
        opts = [
            v
            for v in ex.local
            if re.fullmatch(r"[a-zA-Z][\w -]{1,23}", v) and v.casefold() != f.value.casefold()
        ]
        if opts:
            result.append(Source(f, matches[0], opts[0]))
    return result


def make(out: Path) -> None:
    root = out.parent
    _, dev, old = history(root)
    seen = {x.doc for x in old}
    keys = {x.key for x in old}
    for path in (root / "p11set").glob("*/provenance.jsonl"):
        for line in path.read_text().splitlines():
            raw = json.loads(line)
            raw.pop("ID")
            f = Fact(**raw)
            seen.add(f.doc)
            keys.add(f.key)
    pool: dict[tuple[str, str], list[Source]] = defaultdict(list)
    values: dict[tuple[str, str], set[str]] = defaultdict(set)
    titles = {}
    db = next(Path("../data/db").glob("*fts.db"))
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for doc, text in conn.execute("select doc_id,text from bm25_index order by rowid"):
            fn = doc.split("::")[0]
            if doc.endswith("::0"):
                m = re.search(r"3GPP (TS|TR) (\d{2}\.\d{3}(?:-\d+)?)\b", text[:120])
                if m:
                    titles[fn] = (m[1], m[2])
            if fn not in titles:
                continue
            standard, spec = titles[fn]
            match = DOCUMENT.fullmatch(doc)
            if (
                spec.split("-")[0] not in dev
                or not match
                or spec != match[1] + "." + match[2] + (match[3] or "")
            ):
                continue
            for row in [
                *alternatives(doc, spec, standard, text),
                *fields(doc, spec, standard, text),
            ]:
                f = row.fact
                values[spec, f.key].add(f.value)
                if f.doc not in seen and f.key not in keys:
                    pool[f.kind, spec].append(row)
    rng = Random(3112027)
    selected: list[tuple[Item, Source, Source]] = []
    for kind in ("field", "actor"):
        groups = [v for (k, _), v in pool.items() if k == kind]
        rng.shuffle(groups)
        count = 0
        for _ in range(4):
            for rows in groups:
                rng.shuffle(rows)
                choices = [
                    x
                    for x in rows
                    if x.fact.doc not in seen
                    and x.fact.key not in keys
                    and len(values[x.fact.spec, x.fact.key]) == 1
                ]
                if not choices:
                    continue
                a = choices[0]
                b = next(
                    (
                        x
                        for x in choices[1:]
                        if x.number != a.number
                        and x.fact.doc != a.fact.doc
                        and x.fact.key != a.fact.key
                    ),
                    None,
                )
                if not b:
                    continue
                selected.append((pair(a, b, count % 4), a, b))
                seen.update((a.fact.doc, b.fact.doc))
                keys.update((a.fact.key, b.fact.key))
                count += 1
                if count == 16:
                    break
            if count == 16:
                break
        print(kind, count, len(groups))
        if count != 16:
            raise ValueError("Insufficient independent references")
    rng.shuffle(selected)
    export(out, [i for i, _, _ in selected])
    (out / "pairs.json").write_text(
        json.dumps([[asdict(a), asdict(b)] for _, a, b in selected], indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    make(parser.parse_args().out)
