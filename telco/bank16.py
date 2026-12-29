import json
import re
from collections import Counter
from pathlib import Path
from random import Random

from telco.bank12 import separate
from telco.bank13 import TARGET, Inventory, Sampler
from telco.bank14 import schedule
from telco.bank15 import assertion, construct, previous
from telco.contrast_audit import extract
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.fresh import Example
from telco.integrity14 import inspect_label, reading
from telco.language14 import parse, profile
from telco.spans import cells
from telco.spans import parse as spans
from telco.synthesis import Fact, Item, export


def wording(text: str) -> str:
    choices = {
        "send": "transmit",
        "sent": "transmitted",
        "notify": "inform",
        "prior to": "before",
        "following the receipt of": "after receiving",
        "in order to": "to",
        "in the absence of": "without",
        "upon receiving": "on receipt of",
        "shall": "must",
        "provided that": "on condition that",
        "is required to": "must",
        "is used to": "serves to",
        "consists of": "is made up of",
    }
    for key, value in choices.items():
        text = re.sub(r"(?<![\w-])" + key + r"(?![\w-])", value, text)
    return text


def unambiguous(f: Fact, texts: list[str]) -> bool:
    key, col = re.findall('"([^"]+)"', f.stem)
    found = set()
    for t in texts:
        if key.casefold() not in t.casefold():
            continue
        for row in spans(t):
            if not row.header:
                continue
            values = cells(row.body)
            headers = [v.casefold() for v in cells(row.header)]
            if (
                not values
                or values[0].casefold() != key.casefold()
                or col.casefold() not in headers
            ):
                continue
            if len(headers) != len(values) or headers.count(col.casefold()) != 1:
                return False
            found.add(values[headers.index(col.casefold())])
    return found == {f.value}


def patterns(f: Fact, mc: bool) -> tuple[str, str]:
    s = f.stem.rstrip(".")
    alt = wording(s)
    if f.kind == "field":
        key, col = re.findall('"([^"]+)"', s)
        return (
            (
                f"What is the {col} associated with {key}?",
                f"For the entry named {key}, which value is listed under {col}?",
            )
            if mc
            else (
                f"The {col} specified for {key} is @.",
                f"For {key}, the specification lists @ under {col}.",
            )
        )
    if f.kind == "actor":
        return (
            (
                f"Which of the following is responsible for this action: {alt}?",
                f"Who has the obligation to {s}?",
            )
            if mc
            else (f"The @ has to {alt}.", f"The specification requires the @ to {s}.")
        )
    if f.kind == "definition":
        return (
            (f"What is the technical term for {alt}?", f"Which of these is defined as {s}?")
            if mc
            else (
                f"The expression @ describes {alt}.",
                f"In the terminology of the specification, @ means {s}.",
            )
        )
    if mc:
        return (
            alt.removesuffix("____").rstrip() + " which value?",
            s.removesuffix("____").rstrip() + " how much?",
        )
    return (
        alt.replace("____", "@") + ".",
        "According to the specification, " + s.replace("____", "@") + ".",
    )


def verify(a: Item, b: Item) -> None:
    if (
        a.fact != b.fact
        or a.answer != b.answer
        or a.options != b.options
        or a.question == b.question
    ):
        raise ValueError("Invalid pair")
    if a.options:
        inspect_label(a)
    values = set()
    for row, pattern in zip((a, b), patterns(a.fact, bool(a.options)), strict=True):
        text = row.question.rsplit(" (according to 3GPP", 1)[0]
        if row.options:
            if text != pattern:
                raise ValueError("Invalid wording")
        else:
            prefix, end = pattern.split("@")
            if not text.startswith(prefix) or not text.endswith(end):
                raise ValueError("Invalid assertion")
            v = text[len(prefix):-len(end)]
            if not v or reading(v, a.fact) != (a.answer == "TRUE"):
                raise ValueError("Invalid truth")
            values.add(v)
    if len(values) > 1:
        raise ValueError("Changed value")


def pair(
    x: Example, pool: list[str], n: int, label: str, conversion: bool, rng: Random
) -> tuple[Item, Item]:
    f = x.fact
    row, _ = construct(x, pool, n, label, conversion, 0, rng)
    value = "" if n else assertion(row)
    first, second = patterns(f, bool(n))
    if "@" in f.stem or "____" in first + second:
        raise ValueError("Unresolved gap")
    suffix = f" (according to 3GPP Rel-19, {f.standard} {f.spec})"
    a = Item(f, first.replace("@", value) + suffix, row.options, label)
    b = Item(f, second.replace("@", value) + suffix, row.options, label)
    verify(a, b)
    return a, b


def history(root: Path) -> tuple[set[str], set[Fact]]:
    dev, old = previous(root)
    for line in (root / "p15blind/provenance.jsonl").read_text().splitlines():
        raw = json.loads(line)
        raw.pop("ID")
        old.add(Fact(**raw))
    return dev, old


def build(root: Path) -> None:
    dev, old = history(root)
    db = Inventory(old, dev)
    db.scan()
    used = Sampler(db)
    rng = Random(162707)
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
                if kind == "field" and (
                    len(re.findall('"([^"]+)"', f.stem)[0]) < 4
                    or not unambiguous(f, db.texts[f.spec])
                ):
                    continue
                if {v for text in db.texts[f.spec] for v in extract(f, text)} != {f.value}:
                    continue
                n, label = pending[-1]
                try:
                    a, b = pair(
                        x,
                        (
                            list(x.local)
                            if kind == "field"
                            else rng.sample(values, min(400, len(values)))
                        ),
                        n,
                        label,
                        kind == "conversion",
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
    official = {
        parse(q.question).stem for q in Dataset.load(root.parent / "data/Test.csv").questions
    }
    for i, name in enumerate(("p16blind", "p16rewrite")):
        items = [(a, b)[i] for a, b, _ in rows]
        questions = {parse(z.question).stem for z in items}
        if len(questions) != 200 or questions & official:
            raise ValueError("Overlap")
        out = root / name
        export(out, items)
        info = profile(Dataset.load(out).questions)
        info.update(
            {
                "prior_family_overlap": len(set(used.count) & {f.family for f in old}),
                "lexical_changes": sum(wording(f.stem) != f.stem for f in facts),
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
