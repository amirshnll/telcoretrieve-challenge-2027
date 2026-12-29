import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path
from random import Random

from telco.bank12 import exclusions, separate
from telco.bank13 import TARGET, Inventory, Sampler
from telco.challenging import alternatives
from telco.contrast_audit import extract
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.fresh import Example
from telco.language14 import profile
from telco.meaning import Measure, measures
from telco.synthesis import Fact, Item, export
from telco.tabular import TABLE


def schedule(scale: int, rng: Random) -> list[tuple[int, str]]:
    out = [(0, k) for k in ["TRUE", "FALSE"] * 25 * scale]
    for n, size in ((3, 10), (4, 25), (5, 15)):
        labels = list("ABCDE"[:n])
        rng.shuffle(labels)
        out.extend((n, labels[i % n]) for i in range(size * scale))
    rng.shuffle(out)
    return out


def forms(f: Fact, v: str, mc: bool, index: int) -> tuple[str, str]:
    s = f.stem.rstrip(".")
    if f.kind == "actor":
        candidates = (
            (
                f"Which entity must {s}?",
                f"Who is required to {s}?",
                f"Which of the following shall {s}?",
            )
            if mc
            else (
                f"The {v} must {s}.",
                f"It is the responsibility of the {v} to {s}.",
                f"The {v} is required to {s}.",
            )
        )
    elif f.kind == "definition":
        candidates = (
            (
                f"Which term refers to {s}?",
                f"What is the name for {s}?",
                f"How is {s} referred to in the specification?",
            )
            if mc
            else (
                f"The term {v} means {s}.",
                f"The specification defines {v} as {s}.",
                f"By definition, {v} denotes {s}.",
            )
        )
    elif f.kind == "field":
        m = TABLE.search(s)
        key, col = re.findall('"([^"]+)"', s)
        if not m:
            raise ValueError("No table")
        title = m[0]
        candidates = (
            (
                f"In {title}, what is the {col} for {key}?",
                f"Which {col} is listed against {key} in {title}?",
                f"What does {title} specify for {key} under {col}?",
            )
            if mc
            else (
                f"In {title}, the {col} of {key} is {v}.",
                f"{title} lists {v} under {col} for {key}.",
                f"For {key}, {title} gives {v} as the {col}.",
            )
        )
    else:
        if s.count("____") != 1:
            raise ValueError("Bad quantity")
        if mc:
            if not s.endswith("____"):
                raise ValueError("Embedded blank")
            a = s[:-4].rstrip()
            candidates = (
                a + " what value?",
                a + " which of the following values?",
                a + " how many " + v.split()[-1] + "?",
            )
        else:
            body = s.replace("____", v)
            candidates = (
                body + ".",
                "The specification states that " + "the " + body[4:] + "."
                if body.startswith("The ")
                else "As specified, " + body + ".",
                "Under the specified conditions, " + body + ".",
            )
    return candidates[index % 3], candidates[(index + 1) % 3]


def design(
    x: Example, pool: list[str], n: int, label: str, convert: bool, rng: Random
) -> tuple[Item, Item]:
    f = x.fact
    value = f.value
    if f.kind == "quantity":
        raw, unit = value.split()
        if "/" in f.stem or "____-" in f.stem or Decimal(raw) <= 0:
            raise ValueError("Compound")
        if convert:
            if unit not in TARGET:
                raise ValueError("Unsupported")
            unit = TARGET[unit]
            value = Measure.parse(raw, f.value.split()[-1]).render(unit)
            if not measures(value) or measures(value) != measures(f.value):
                raise ValueError("Inexact")
        others = [
            format((Decimal(value.split()[0]) * Decimal(k)).normalize(), "f") + " " + unit
            for k in ("0.5", "2", "0.1", "10")
        ]
    else:
        others = alternatives(x, pool, rng)
        if n == 5:
            fourth = alternatives(x, [v for v in pool if v not in others], rng)
            others.extend(v for v in fourth if v not in others)
            if len(others) < 4:
                others.extend(
                    v
                    for v in pool
                    if v.casefold() not in f.evidence.casefold()
                    and v not in others
                    and '"' not in v
                )
    if len(others) < max(1, n - 1):
        raise ValueError("Insufficient choices")
    values = others[: max(1, n - 1)]
    rng.shuffle(values)
    options: dict[str, str] = {}
    claim = value
    if n:
        keys = "ABCDE"[:n]
        values.insert(keys.index(label), value)
        options = dict(zip(keys, values, strict=True))
        if len({v.casefold() for v in values}) != n or options[label] != value:
            raise ValueError("Invalid options")
    elif label == "FALSE":
        claim = values[0]
    elif label != "TRUE":
        raise ValueError("Invalid key")
    first, second = forms(f, claim, bool(n), rng.randrange(3))
    if (
        first == second
        or not n
        and ((claim == value) != (label == "TRUE") or any(claim not in s for s in (first, second)))
    ):
        raise ValueError("Invalid claim")
    suffix = f" (according to 3GPP Rel-19, {f.standard} {f.spec})"
    return Item(f, first + suffix, options, label), Item(f, second + suffix, options, label)


class Bench:
    def __init__(self, db: Inventory, dev: set[str]) -> None:
        self.db = db
        self.dev = dev
        self.used = Sampler(db)
        self.rng = Random(471914)

    def draw(self, root: Path, train: bool) -> None:
        scale = 1 if train else 2
        plan = schedule(scale, self.rng)
        rows: list[tuple[Item, Item, str]] = []
        for kind, num in (
            ("conversion", 11),
            ("quantity", 11),
            ("actor", 31),
            ("field", 23),
            ("definition", 24),
        ):
            pool = [
                x
                for x in self.db.pool["quantity" if kind == "conversion" else kind]
                if (x.fact.family in self.dev) == train
                and not re.search(
                    r"^(?:P?REQ-|note\b|example\b|step\b)", x.fact.value, re.IGNORECASE
                )
            ]
            self.rng.shuffle(pool)
            values = sorted({x.fact.value for x in pool})
            pending = plan[: num * scale]
            del plan[: num * scale]
            pending.sort(key=lambda t: bool(t[0]))
            for limit in (1, 3, 7, 18):
                if not pending:
                    break
                for x in pool:
                    f = x.fact
                    if not self.used.available(f) or self.used.count[f.family] >= limit:
                        continue
                    if (
                        f.kind == "quantity"
                        and pending[-1][0]
                        and not f.stem.rstrip(".").endswith("____")
                    ):
                        continue
                    if kind == "conversion" and f.value.split()[-1] not in TARGET:
                        continue
                    if kind == "definition" and (
                        len(f.stem.split()) < 5
                        or re.search(
                            r"\b(?:shall|requirement|test case|test purpose)\b",
                            f.stem,
                            re.IGNORECASE,
                        )
                    ):
                        continue
                    if kind == "field" and len(re.findall('"([^"]+)"', f.stem)) != 2:
                        continue
                    if kind == "actor" and f.value in {"IF", "AS", "IE", "AND"}:
                        continue
                    if {v for text in self.db.texts[f.spec] for v in extract(f, text)} != {f.value}:
                        continue
                    n, label = pending[-1]
                    try:
                        a, b = design(
                            x,
                            self.rng.sample(values, min(250, len(values))),
                            n,
                            label,
                            kind == "conversion",
                            self.rng,
                        )
                    except ValueError:
                        continue
                    rows.append((a, b, kind))
                    self.used.add(a, kind)
                    pending.pop()
                    if not pending:
                        break
            print(train, kind, len(rows), flush=True)
            if pending:
                raise ValueError(f"Shortfall {kind} {pending}")
        self.rng.shuffle(rows)
        facts = [a.fact for a, _, _ in rows]
        separate(facts, set() if train else self.dev, self.db.old)
        for f, body in zip(facts, Documents(DATABASE).read([f.doc for f in facts]), strict=True):
            if not body or f.evidence not in body:
                raise ValueError("Missing evidence")
        previous = {q.question for q in Dataset.load(root.parent / "data/Test.csv").questions}
        texts = {r.question for a, b, _ in rows for r in (a, b)}
        if texts & previous or len(texts) != len(rows) * 2:
            raise ValueError("Repeated")
        for idx, name in enumerate(["p14dev"] if train else ["p14blind", "p14rewrite"]):
            out = root / name
            items = [(a, b)[idx] for a, b, _ in rows]
            export(out, items)
            info = profile(Dataset.load(out).questions)
            info.update(
                {
                    "families": len({f.family for f in facts}),
                    "labels": Counter(a.answer for a in items),
                    "counts": Counter(k for _, _, k in rows),
                    "old_facts": len(self.db.old),
                }
            )
            (out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
            (out / "strata.json").write_text(json.dumps([k for _, _, k in rows]) + "\n")
        self.db.old.update(facts)


def build(root: Path) -> None:
    dev, old = exclusions(root)
    for name in ("p12blind", "p13blind"):
        for line in (root / name / "provenance.jsonl").read_text().splitlines():
            raw = json.loads(line)
            raw.pop("ID")
            old.add(Fact(**raw))
    for group in json.loads((root / "p13blind/pairs.json").read_text()):
        for elem in group:
            old.add(Fact(**elem["fact"]))
    db = Inventory(old, set())
    db.scan()
    bench = Bench(db, dev)
    bench.draw(root, True)
    bench.draw(root, False)


if __name__ == "__main__":
    build(Path("../runs"))
