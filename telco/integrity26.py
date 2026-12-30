from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from telco.bank24 import KEYS
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.language14 import parse
from telco.meaning import measures
from telco.order26 import save
from telco.reconcile import Snapshot
from telco.run26 import HISTORY, panels
from telco.runner import DATA
from telco.trial21 import ROOT
from telco.verify19 import context


def check(row: Snapshot, originals: Sequence[str | None]) -> int:
    if not row.ids or len(row.ids) != len(originals) or row.texts != list(originals):
        raise ValueError("Text does not match indexed document")
    return len(row.ids)


def measures_found(target: str, texts: list[str]) -> str:
    wanted = measures(target)
    if not wanted:
        return "unmeasured"
    present = measures("\n".join(texts))
    if wanted <= present:
        return "equivalent"
    dimensions = {x.dimension for x in present}
    if all(x.dimension in dimensions for x in wanted):
        return "dimension"
    return "absent"


def verify(data: Dataset, path: Path, docs: Documents) -> dict[str, object]:
    count = 0
    source: Counter[str] = Counter()
    prompt: Counter[str] = Counter()
    for q, snap in zip(data.questions, Snapshot.load(path), strict=True):
        if q.id != snap.key:
            raise ValueError("Question order mismatch")
        count += check(snap, docs.read(snap.ids))
        stem = parse(q.question).stem
        source[measures_found(stem, snap.texts[:5])] += 1
        prompt[measures_found(stem, [context(q, snap.prompt)])] += 1
    return {"documents": count, "top5": source, "prompt": prompt}


def run() -> None:
    docs = Documents(DATABASE)
    result: dict[str, object] = {}
    for key in (*KEYS, *HISTORY):
        bank, folders = panels(key)
        data = Dataset.load(ROOT / bank)
        result[key] = {v: verify(data, folders[v], docs) for v in ("25", "26")}
    for name in ("official", "repeat", "reverse"):
        data = Dataset.load(ROOT / "p21reverse.csv" if name == "reverse" else DATA / "Test.csv")
        result[name] = {v: verify(data, ROOT / ("p" + v + name), docs) for v in ("25", "26")}
    for index in range(4):
        folder = ROOT / "p26cycle"
        result[f"cycle{index}"] = verify(
            Dataset.load(folder / f"set{index}.csv"), folder / str(index), docs
        )
    save("integrity", result)


if __name__ == "__main__":
    run()
