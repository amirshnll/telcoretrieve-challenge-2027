import argparse
import json
from collections import Counter
from pathlib import Path

from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.fresh import prior, wording
from telco.synthesis import Fact


def infer(f: Fact, question: str, options: dict[str, str]) -> str:
    if options:
        matches = [k for k, v in options.items() if v == f.value]
        if len(matches) != 1 or len({v.casefold() for v in options.values()}) != 4:
            raise ValueError("Nonunique option")
        return matches[0]
    q = question.rsplit(" (", 1)[0]
    v = f.value
    if f.kind == "quantity":
        if q.startswith("The missing figure in "):
            valid = not q.endswith(f" is not {v}.")
        elif q.startswith("The standard gives "):
            valid = q.startswith(f"The standard gives {v} for ")
        elif q.startswith("Using ") and " in place of [value]" in q:
            valid = q.startswith(f"Using {v} in place of ")
        else:
            valid = q == wording(f.stem).replace("____", v)
    elif f.kind == "actor":
        valid = (
            q.startswith(f"The {v} must ")
            and not q.startswith(f"The {v} must not ")
            or q.startswith((f"The {v} is required to ", f"It is not optional for the {v} to "))
            or q.endswith(f"falls on the {v}.")
        )
    elif f.kind == "field":
        if q.startswith("For "):
            valid = not q.endswith(f'is not "{v}".')
        else:
            valid = any(
                p in q
                for p in (f' lists "{v}" under ', f' maps to "{v}" in ', f' gives "{v}" for ')
            )
    elif f.kind == "definition":
        if q.startswith("The following description"):
            valid = f'does not define "{v}":' not in q
        else:
            valid = q.startswith(f'The definition of "{v}" is ') or q.endswith(
                (f'describes "{v}".', f'a case of "{v}" matches the glossary.')
            )
    else:
        raise ValueError("Unknown statement")
    return "TRUE" if valid else "FALSE"


def distribution(observed: Counter[str], n: int) -> None:
    if n % 8 or observed != Counter(
        {k: n // 8 if len(k) == 1 else n // 4 for k in ("A", "B", "C", "D", "TRUE", "FALSE")}
    ):
        raise ValueError("Imbalanced options")


def check(root: Path) -> dict[str, object]:
    used, _, _ = prior(root)
    documents = Documents(DATABASE)
    seen = set()
    summary: dict[str, object] = {}
    for subset, n in (("practice", 80), ("natural", 200)):
        folder = root / "p9set" / subset
        dataset = Dataset.load(folder)
        raw = [json.loads(line) for line in (folder / "provenance.jsonl").read_text().splitlines()]
        bodies = documents.read([r["doc"] for r in raw])
        families = set()
        counts: Counter[str] = Counter()
        for row, body, q in zip(raw, bodies, dataset.questions, strict=True):
            if row.pop("ID") != q.id:
                raise ValueError("Different IDs")
            f = Fact(**row)
            if (
                f.doc in seen
                or not body
                or f.evidence not in body
                or not q.question.endswith(f"3GPP {f.standard} {f.spec})")
            ):
                raise ValueError(f"Unverified or reused source {q.id}")
            seen.add(f.doc)
            families.add(f.family)
            answer = infer(f, q.question, q.options)
            if answer != dataset.labels[q.id]:
                raise ValueError(f"Incorrect key {q.id}")
            counts[answer] += 1
        distribution(counts, n)
        if subset == "natural" and families & used:
            raise ValueError("Family leak")
        used.update(families)
        summary[subset] = {"verified": n, "families": len(families), "distribution": counts}
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = check(args.root)
    with args.out.open("x") as stream:
        print(json.dumps(result, indent=2), file=stream)
    print(result)
