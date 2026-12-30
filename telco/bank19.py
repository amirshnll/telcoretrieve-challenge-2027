import re
from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from telco.audit15 import rows
from telco.audit16 import check_stems
from telco.audit17 import check_balance, extras
from telco.bank17 import Case, verify_source
from telco.bank18 import history, verify_corpus
from telco.diagnose import Dataset
from telco.fields18 import Expanded, ExpandedBank
from telco.integrity14 import inspect_label, reading
from telco.language17 import phrases, suffix, verify
from telco.synthesis import Item

TOPICS = ("quantity", "field", "actor", "definition", "reference")


def check_mix(kinds: list[str]) -> None:
    if Counter(kinds) != {k: 40 for k in TOPICS}:
        raise ValueError("Unbalanced tasks")


def extract_claim(a: Item) -> str:
    f = a.fact
    if a.options:
        inspect_label(a)
        return ""
    if f.kind == "reference":
        value = a.question.removesuffix(suffix(f)).rpartition(" is ")[2].removesuffix(".")
    else:
        matches = set()
        for i in range(3):
            start, end = (phrases(f, False, i)[0] + suffix(f)).split("@")
            if a.question.startswith(start) and a.question.endswith(end):
                matches.add(a.question.removeprefix(start).removesuffix(end))
        if len(matches) != 1:
            raise ValueError("Ambiguous statement")
        value = matches.pop()
    if not value or a.answer != ("TRUE" if reading(value, f) else "FALSE"):
        raise ValueError("Inconsistent assertion")
    return value


def rotate(a: Item, n: int) -> Item:
    inspect_label(a)
    if not 0 < n < len(a.options):
        raise ValueError("Invalid rotation")
    vals = list(a.options.values())
    opts = dict(zip(a.options, vals[n:] + vals[:n], strict=True))
    key = next(k for k, v in opts.items() if v == a.options[a.answer])
    new = replace(a, options=opts, answer=key)
    inspect_label(new)
    return new


def reword(case: Case, index: int) -> Case:
    a = case.a
    f = a.fact
    if f.kind == "reference":
        verify_source(a, case.b)
    else:
        verify(a, case.b, None)
    v = extract_claim(a)
    s = f.stem.rstrip(".")
    if f.kind == "actor":
        x = (
            f"Which of the following is responsible for this action: {s}?"
            if not v
            else f"The {v} has an obligation to {s}."
        )
        y = (
            f"Who is expected to {s} under this requirement?"
            if not v
            else f"The requirement to {s} applies to the {v}."
        )
    elif f.kind == "definition":
        x = f"What is the term for {s}?" if not v else f"The meaning of {v} is {s}."
        y = (
            f"How does the glossary designate the following concept: {s}?"
            if not v
            else f"The definition of {v} reads as follows: {s}."
        )
    elif f.kind == "field":
        k, c = re.findall('"([^"]+)"', f.stem)
        x = (
            f'In the table, which value appears in column "{c}" for the row "{k}"?'
            if not v
            else f'In the table, row "{k}" has {v} in column "{c}".'
        )
        y = (
            f"For the entry {k}, what does the table specify for {c}?"
            if not v
            else f"The table gives {v} as the {c} for {k}."
        )
    elif f.kind == "quantity":
        u = s.replace("____", v or "what value")
        x = f"{u}." if v else f"{u}?"
        y = (
            f"Is the following statement correct? {u}."
            if v
            else f"Which amount completes this requirement: {s}?"
        )
    else:
        x = (
            f'Which specification number identifies "{f.stem}"?'
            if not v
            else f'The reference "{f.stem}" points to {v}.'
        )
        y = (
            f'What is the 3GPP identifier of the document entitled "{f.stem}"?'
            if not v
            else f'In the references, {v} is the identifier for "{f.stem}".'
        )
    b = rotate(a, 1 + index % (len(a.options) - 1)) if a.options else a
    return Case(replace(a, question=x + suffix(f)), replace(b, question=y + suffix(f)), f.kind)


def build(root: Path) -> None:
    dev, old = history(root)
    previous = ("p18blind", "p18confirm/p18blind")
    for path in previous:
        old.update(i.fact for i in rows(root / path))
        old.update(x for x in extras(root / path) if x)
    db = Expanded(old, dev)
    db.scan()
    bank = ExpandedBank(db)
    bank.rng = Random(190501)
    bank.fresh()
    for i, k in enumerate(TOPICS[:-1]):
        bank.singles(k, i)
        print(k, len(bank.cases), flush=True)
    bank.cases = [reword(c, i) for i, c in enumerate(bank.cases)]
    check_mix([x.topic for x in bank.cases])
    with TemporaryDirectory(dir=root.parent) as tmp:
        bank.save(Path(tmp))
        a, b = Path(tmp) / "p17blind", Path(tmp) / "p17rewrite"
        left, right = rows(a), rows(b)
        for group in (left, right):
            check_balance(
                [len(x.options) for x in group], [x.answer for x in group if not x.options]
            )
        blocked = [
            q.question
            for path in (
                *previous,
                "p18rewrite",
                "p18confirm/p18rewrite",
                "p17blind",
                "p17rewrite",
                "../data/Test.csv",
            )
            for q in Dataset.load(root / path).questions
        ]
        check_stems([x.question for x in left], [x.question for x in right], blocked)
        verify_corpus([x.fact for x in left])
        dest = root / "p19"
        dest.mkdir()
        a.rename(dest / "p18blind")
        b.rename(dest / "p18rewrite")


if __name__ == "__main__":
    build(Path("../runs"))
