import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path
from random import Random

from telco.bank12 import exclusions, separate
from telco.bank13 import TARGET, Inventory, Sampler
from telco.bank14 import design, schedule
from telco.challenging import alternatives
from telco.contrast_audit import extract
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.fresh import Example
from telco.integrity14 import inspect_label, reading
from telco.language14 import profile
from telco.meaning import Measure
from telco.synthesis import Fact, Item, export
from telco.tabular import TABLE


def previous(root: Path) -> tuple[set[str], set[Fact]]:
    dev, old = exclusions(root)
    for name in ("p12blind", "p13blind", "p14dev", "p14blind"):
        for line in (root / name / "provenance.jsonl").read_text().splitlines():
            raw = json.loads(line)
            raw.pop("ID")
            f = Fact(**raw)
            old.add(f)
            if name == "p14dev":
                dev.add(f.family)
    for group in json.loads((root / "p13blind/pairs.json").read_text()):
        for elem in group:
            old.add(Fact(**elem["fact"]))
    return dev, old


def template(f: Fact, i: int) -> str:
    s = f.stem.rstrip(".")
    if f.kind == "actor":
        phrases = (
            f"The @ shall {s}.",
            f"The @ is responsible for the following action: {s}.",
            f"It is the @ that must {s}.",
        )
    elif f.kind == "definition":
        phrases = (
            f"The term @ refers to {s}.",
            f"@ is defined as {s}.",
            f'The definition of "@" is "{s}".',
        )
    elif f.kind == "field":
        m = TABLE.search(s)
        key, col = re.findall('"([^"]+)"', s)
        if not m:
            raise ValueError("Missing table")
        phrases = (
            f"In {m[0]}, {key} has a {col} of @.",
            f'The "{col}" entry for "{key}" in {m[0]} is "@".',
            f"{m[0]} assigns @ to {key} in the {col} column.",
        )
    else:
        body = s.replace("____", "@")
        phrases = (
            body + ".",
            f"Under the specification, {body}.",
            f"The following statement holds: {body}.",
        )
    result = phrases[i % 3]
    if result.count("@") != 1:
        raise ValueError("Invalid slot")
    return result


def assertion(row: Item) -> str:
    txt = row.question.rsplit(" (according to 3GPP", 1)[0]
    matches = set()
    for i in range(3):
        prefix, suffix = template(row.fact, i).split("@")
        if txt.startswith(prefix) and txt.endswith(suffix):
            matches.add(txt[len(prefix):-len(suffix)])
    if len(matches) != 1:
        raise ValueError("Unclear claim")
    return matches.pop()


def validate(a: Item, b: Item) -> None:
    if a.fact != b.fact or a.answer == b.answer or bool(a.options) != bool(b.options):
        raise ValueError("Invalid pair")
    if a.options:
        inspect_label(a)
        inspect_label(b)
        if (
            a.question != b.question
            or sorted(a.options.values()) != sorted(b.options.values())
            or any(a.options[k] == b.options[k] for k in a.options)
        ):
            raise ValueError("Invalid rotation")
    else:
        for item in (a, b):
            v = assertion(item)
            if not v or item.answer != ("TRUE" if reading(v, item.fact) else "FALSE"):
                raise ValueError("Wrong label")
        if not any(
            all(
                row.question.rsplit(" (according to 3GPP", 1)[0]
                == template(row.fact, i).replace("@", assertion(row))
                for row in (a, b)
            )
            for i in range(3)
        ):
            raise ValueError("Unpaired wording")


def construct(
    x: Example, pool: list[str], n: int, label: str, conversion: bool, i: int, rng: Random
) -> tuple[Item, Item]:
    f = x.fact
    if n:
        a, _ = design(x, pool, n, label, conversion, rng)
        values = list(a.options.values())
        shift = rng.randrange(1, n)
        opts = dict(zip(a.options, values[shift:] + values[:shift], strict=True))
        b = Item(f, a.question, opts, next(k for k, v in opts.items() if v == a.options[label]))
    else:
        if f.kind == "quantity":
            raw, unit = f.value.split()
            target = TARGET[unit] if conversion else unit
            if conversion:
                true = Measure.parse(raw, unit).render(target)
            else:
                true = f.value
            false = (
                format(
                    (
                        Decimal(true.split()[0])
                        * rng.choice([Decimal("0.5"), Decimal(2), Decimal(10)])
                    ).normalize(),
                    "f",
                )
                + " "
                + target
            )
        else:
            true = f.value
            others = alternatives(x, pool, rng)
            if not others:
                raise ValueError("No plausible foil")
            false = others[0]
        pattern = template(f, i) + f" (according to 3GPP Rel-19, {f.standard} {f.spec})"
        a = Item(f, pattern.replace("@", true), {}, "TRUE")
        b = Item(f, pattern.replace("@", false), {}, "FALSE")
        if label == "FALSE":
            a, b = b, a
    validate(a, b)
    return a, b


def build(root: Path) -> None:
    dev, old = previous(root)
    db = Inventory(old, dev)
    db.scan()
    used = Sampler(db)
    rng = Random(1547217)
    plan = schedule(2, rng)
    rows: list[tuple[Item, Item, str]] = []
    for kind, count in (
        ("conversion", 20),
        ("quantity", 20),
        ("actor", 60),
        ("definition", 60),
        ("field", 40),
    ):
        pool = db.pool["quantity" if kind == "conversion" else kind]
        rng.shuffle(pool)
        values = sorted({x.fact.value for x in pool if not re.match("P?REQ-", x.fact.value)})
        pending = sorted(plan[:count], key=lambda t: bool(t[0]))
        del plan[:count]
        for limit in (1, 2, 4, 8):
            if not pending:
                break
            for x in pool:
                f = x.fact
                if not used.available(f) or used.count[f.family] >= limit:
                    continue
                if f.kind == "quantity" and (
                    "/" in f.stem
                    or "____-" in f.stem
                    or (pending[-1][0] and not f.stem.rstrip(".").endswith("____"))
                ):
                    continue
                if kind == "conversion" and f.value.split()[-1] not in TARGET:
                    continue
                if kind == "definition" and (
                    len(f.stem.split()) < 6
                    or re.search(
                        r"\b(?:shall|requirement|test case|test"
                        r" purpose|P?REQ-|note\b|example\b|step\b)",
                        f.value + " " + f.stem,
                        re.IGNORECASE,
                    )
                ):
                    continue
                if kind == "actor" and f.value in {"IF", "AS", "IE", "AND"}:
                    continue
                if kind == "field" and (
                    len(re.findall('"([^"]+)"', f.stem)) != 2
                    or len(x.local) < max(1, pending[-1][0] - 1)
                ):
                    continue
                if {v for text in db.texts[f.spec] for v in extract(f, text)} != {f.value}:
                    continue
                n, label = pending[-1]
                try:
                    a, b = construct(
                        x,
                        (
                            list(x.local)
                            if kind == "field"
                            else rng.sample(values, min(400, len(values)))
                        ),
                        n,
                        label,
                        kind == "conversion",
                        rng.randrange(3),
                        rng,
                    )
                except ValueError:
                    continue
                rows.append((a, b, kind))
                used.add(a, kind)
                pending.pop()
                if not pending:
                    break
        print(kind, len(rows), flush=True)
        if pending:
            raise ValueError(f"Shortfall {kind} {pending}")
    rng.shuffle(rows)
    facts = [a.fact for a, _, _ in rows]
    separate(facts, dev, old)
    for f, body in zip(facts, Documents(DATABASE).read([f.doc for f in facts]), strict=True):
        if not body or f.evidence not in body:
            raise ValueError("Evidence missing")
    official = {q.question for q in Dataset.load(root.parent / "data/Test.csv").questions}
    for i, name in enumerate(("p15blind", "p15stress")):
        items = [(a, b)[i] for a, b, _ in rows]
        questions = {z.question for z in items}
        if len(questions) != 200 or questions & official:
            raise ValueError("Overlap")
        out = root / name
        export(out, items)
        info = profile(Dataset.load(out).questions)
        info.update(
            {
                "families": len(used.count),
                "prior": len(old),
                "counts": Counter(k for _, _, k in rows),
                "labels": Counter(z.answer for z in items),
                "dev_overlap": len(set(used.count) & dev),
            }
        )
        (out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        (out / "strata.json").write_text(json.dumps([k for _, _, k in rows]) + "\n")


if __name__ == "__main__":
    build(Path("../runs"))
