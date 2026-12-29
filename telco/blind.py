import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from random import Random

from telco.integrity import flags
from telco.spans import cells, parse
from telco.synthesis import OLD, Fact, Item, Registry, export, extract, sentences
from telco.tabular import TABLE

Entry = tuple[Fact, list[str]]


def allocation(size: int) -> list[list[str]]:
    if size % 8:
        raise ValueError("Unbalanced size")
    return [
        ["TRUE" if (k * size // 8 + i) % 2 else "FALSE" for i in range(size // 8)]
        + ["ABCD"[(k * size // 8 + i) % 4] for i in range(size // 8)]
        for k in range(4)
    ]


def numeric_facts(doc: str, spec: str, standard: str, text: str) -> Iterator[Fact]:
    if not re.search(
        r"\d\s*(?:ms|bits|octets|MHz|seconds|bytes|kHz|s|Hz|minutes|hours|km)\b", text
    ):
        return
    for line in sentences(text):
        line = line.strip()
        if not 44 <= len(line) <= 215 or not line.endswith(".") or not line[0].isupper():
            continue
        if re.search(
            r'[*|<>;{}$\\#"\[\]\u2014]|\.\.\.|\b(?:this|those|these|either|previous|here|below|'
            r"above|thereof|following|it|otherwise|they|example|each"
            r" of|such)\b",
            line,
            re.IGNORECASE,
        ):
            continue
        if not re.search(
            r"\b(?:shall|be|must|is|are|has|contains|equals|length|duration|maximum|minimum|"
            r"delay|time|set)\b",
            line,
            re.IGNORECASE,
        ):
            continue
        m = list(
            re.finditer(
                r"(?<![\w.+/,\-\u2212])\d+(?:\.\d+)?\s*(?:ms|bits|octets|MHz|seconds|bytes|kHz|s|"
                r"Hz|minutes|hours|km)\b(?!/)",
                line,
            )
        )
        if len(m) != 1:
            continue
        raw = m[0].group()
        value = re.sub(r"(?<=\d)\s*(?=[a-zA-Z])", " ", raw)
        yield Fact(doc, spec, "quantity", line.replace(raw, "____"), value, line, standard)


UNITS = {
    "bits": ("octets", Decimal("0.125")),
    "octets": ("bits", 8),
    "bytes": ("bits", 8),
    "kHz": ("Hz", 1000),
    "MHz": ("kHz", 1000),
    "Hz": ("kHz", Decimal("0.001")),
    "s": ("ms", 1000),
    "seconds": ("ms", 1000),
    "ms": ("us", 1000),
    "minutes": ("seconds", 60),
    "hours": ("minutes", 60),
    "km": ("m", 1000),
}


def alternatives(value: str) -> list[str]:
    raw, unit = value.split()
    if unit not in UNITS or Decimal(raw) <= 0:
        return []
    target, factor = UNITS[unit]
    n = Decimal(raw) * Decimal(str(factor))
    if target == "octets" and n % 1:
        return []
    return [f"{format((n * i).normalize(), 'f')} {target}" for i in (1, Decimal("0.5"), 2, 4)]


def permitted(spec: str, excluded: set[str]) -> bool:
    return spec.split("-")[0] not in OLD.union(excluded)


def audit_digest(folder: Path, seal: dict[str, str]) -> None:
    if not seal or any(
        sha256((folder / name).read_bytes()).hexdigest() != digest for name, digest in seal.items()
    ):
        raise ValueError("Invalid benchmark checksum")


def rows(doc: str, spec: str, standard: str, text: str) -> Iterator[Entry]:
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    if "|" not in text or not TABLE.search(text):
        return
    for span in parse(text):
        if span.header and TABLE.search(span.caption) and len(span.caption) < 120:
            groups[span.caption, span.header].append(span.body)
    for (title, header), lines in groups.items():
        labels = cells(header)
        if not 2 <= len(labels) <= 7 or not re.fullmatch(r"[a-zA-Z][\w /()-]{0,34}", labels[0]):
            continue
        keys = [cells(line)[0].casefold() for line in lines]
        if len(set(keys)) != len(keys):
            continue
        for i, col in enumerate(labels[1:], 1):
            if not re.fullmatch(r"[a-zA-Z][\w /()-]{0,38}", col) or labels.count(col) != 1:
                continue
            entries = [(cells(line)[0], cells(line)[i], line) for line in lines]
            valid = [
                (k, v, line)
                for k, v, line in entries
                if 1 <= len(k) <= 45
                and 1 <= len(v) <= 40
                and len(line) < 190
                and not re.search(
                    r'[*\\<>{}"$;]|\u2014|reserved|n/a|note\b|\.{3}', k + v, re.IGNORECASE
                )
                and re.search(r"\w", v)
                and re.search(r"\w", k)
            ]
            for k, v, line in valid:
                choices = sorted({w for _, w, _ in valid if w.lower() != v.lower() and w not in k})
                if len(choices) < 3 or len({w.lower() for w in choices}) != len(choices):
                    continue
                stem = f'{title.strip("*# ")}, {labels[0]} "{k}", column "{col}"'
                yield Fact(doc, spec, "field", stem, v, line, standard), choices


@dataclass(frozen=True)
class QuestionSet:
    rng: Random

    def create(self, f: Fact, values: list[str], label: str) -> Item:
        answer, *others = values
        if len(set(values)) < 4:
            raise ValueError("Too few unique choices")
        self.rng.shuffle(others)
        mc = label in tuple("ABCD")
        opts: dict[str, str] = {}
        if mc:
            choices = others[:3]
            choices.insert("ABCD".index(label), answer)
            opts = dict(zip("ABCD", choices, strict=True))
        value = answer if label == "TRUE" else others[0]
        if f.kind == "quantity":
            stem = f.stem.replace("____", "[missing amount]" if mc else value)
            q = (
                f"Express the missing amount in {answer.split()[1]}. {stem}"
                if mc
                else f'The exact figure in "{f.stem}" is equivalent to {value}.'
            )
        elif f.kind == "field":
            q = f"Find the entry in {f.stem}." if mc else f'In {f.stem}, the entry reads "{value}".'
        elif f.kind == "actor":
            q = f"Who must {f.stem}?" if mc else f"It is mandatory for the {value} to {f.stem}."
        else:
            q = (
                f"Identify the name for this concept. {f.stem}."
                if mc
                else f'The expression "{value}" denotes the following concept. {f.stem}.'
            )
        return Item(f, q + f" (According to 3GPP {f.standard} {f.spec})", opts, label)

    def choose(self, entries: list[Entry], size: int, registry: Registry) -> list[Item]:
        selected: list[Item] = []
        seen: Counter[str] = Counter()
        self.rng.shuffle(entries)
        for kind, plan in zip(
            ("field", "quantity", "actor", "definition"), allocation(size), strict=True
        ):
            pool = [(f, c) for f, c in entries if f.kind == kind]
            print(kind, len(pool), len({f.family for f, _ in pool}), flush=True)
            labels = plan
            self.rng.shuffle(labels)
            values = sorted({f.value for f, _ in pool})
            while labels:
                if not pool:
                    raise ValueError(f"Shortfall {kind} {len(labels)}")
                i = min(range(len(pool)), key=lambda i: seen[pool[i][0].family])
                f, c = pool.pop(i)
                if seen[f.family] >= 12:
                    raise ValueError("Too few families")
                if kind in {"actor", "definition"}:
                    c = [
                        v
                        for v in values
                        if v.lower() not in f.evidence.lower()
                        and f.value.lower() not in v.lower()
                        and abs(len(v.split()) - len(f.value.split())) <= 1
                    ]
                if len(c) < 3 or not registry.accept(f):
                    continue
                if kind == "quantity":
                    n, u = c[0].split()
                    c = [c[0]] + [
                        f"{format((Decimal(n) * ratio).normalize(), 'f')} {u}"
                        for ratio in self.rng.sample(
                            [
                                Decimal("0.25"),
                                Decimal("0.5"),
                                Decimal("0.75"),
                                Decimal("1.5"),
                                Decimal(2),
                                Decimal(4),
                            ],
                            3,
                        )
                    ]
                    item = self.create(f, c, labels.pop())
                else:
                    item = self.create(f, [f.value, *c], labels.pop())
                seen[f.family] += 1
                selected.append(item)
        self.rng.shuffle(selected)
        return selected


def build(runs: Path, db: Path, out: Path) -> None:
    registry = Registry()
    prior: dict[str, set[str]] = defaultdict(set)
    for name in ("bank04/dev", "bank04/holdout", "p7pairs/close"):
        for line in (runs / name / "provenance.jsonl").read_text().splitlines():
            item = json.loads(line)
            item.pop("ID")
            f = Fact(**item)
            prior[name].add(f.family)
            registry.accept(f)
    used = set().union(*prior.values())
    pools: dict[str, list[Entry]] = defaultdict(list)
    unique: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    titles: dict[str, tuple[str, str]] = {}
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for doc, text in conn.execute("SELECT doc_id,text FROM bm25_index ORDER BY rowid"):
            filename = doc.split("::")[0]
            if not filename.startswith("Rel-19/"):
                continue
            if doc.endswith("::0"):
                m = re.search(r"3GPP (TS|TR) (\d{2}\.\d{3}(?:-\d+)?)\b", text[:120])
                if m:
                    titles[filename] = (m[1], m[2])
            if filename not in titles:
                continue
            standard, spec = titles[filename]
            if permitted(spec, used):
                name = "blind"
            elif spec.split("-")[0] in prior["bank04/dev"]:
                name = "practice"
            else:
                continue
            for f, wrong in rows(doc, spec, standard, text):
                unique[f.spec, f.kind, f.key].add(f.value)
                pools[name].append((f, wrong))
            for f in (*extract(doc, text, standard), *numeric_facts(doc, spec, standard, text)):
                if f.spec != spec or f.kind == "field":
                    continue
                unique[f.spec, f.kind, f.key].add(f.value)
                if flags(f, {f.value}) or re.search(
                    r"\b(?:such|otherwise|thereof|this|above|below)\b", f.stem, re.IGNORECASE
                ):
                    continue
                values = alternatives(f.value) if f.kind == "quantity" else []
                if f.kind == "quantity" and not values:
                    continue
                pools[name].append((f, values))
    out.mkdir()
    for name, size in (("blind", 200), ("practice", 80)):
        eligible = [(f, c) for f, c in pools[name] if len(unique[f.spec, f.kind, f.key]) == 1]
        print(name, len(eligible), flush=True)
        items = QuestionSet(Random(82027)).choose(eligible, size, registry)
        if len(items) != size or len({i.question for i in items}) != size:
            raise ValueError("Duplicate or missing questions")
        folder = out / name
        export(folder, items)
        seal = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}
        audit_digest(folder, seal)
        summary = {
            "size": size,
            "families": len({i.fact.family for i in items}),
            "kinds": dict(Counter(i.fact.kind for i in items)),
            "labels": dict(Counter(i.answer for i in items)),
            "sha256": seal,
        }
        (out / (name + ".json")).write_text(json.dumps(summary, indent=2) + "\n")
        print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(Path("../runs"), next(Path("../data/db").glob("*fts.db")), args.out)
