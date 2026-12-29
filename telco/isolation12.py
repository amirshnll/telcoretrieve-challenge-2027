import argparse
import json
from pathlib import Path

from telco.complement12 import Specialist, Supplement
from telco.diagnose import Dataset
from telco.measure12 import locked
from telco.phase12 import load_panel
from telco.reconcile import Snapshot
from telco.replay import Replay
from telco.runner import DATA
from telco.validation import Result, compare


def overlapping(a: Snapshot, b: Snapshot, q: str) -> tuple[bool, bool]:
    def body(x: Snapshot) -> str:
        text, marker, _ = x.prompt.partition("Passages:\n")[2].rpartition("\n\nQuestion: " + q)
        if not text or not marker:
            raise ValueError("Malformed question")
        return text

    if a.key != b.key:
        raise ValueError("Unmatched IDs")
    return (a.ids == b.ids and a.texts == b.texts, body(a) == body(b))


def consistency(a: list[bool], b: list[bool]) -> int:
    return sum(x != y for x, y in zip(a, b, strict=True))


def split(old: list[Result], new: list[Result], mask: list[bool]) -> dict[str, float]:
    pairs = [(a, b) for a, b, ok in zip(old, new, mask, strict=True) if ok]
    if not pairs:
        return {"n": 0}
    p = compare([x for x, y in pairs], [y for x, y in pairs])
    return {
        "n": p.old.n,
        "old": p.old.correct,
        "new": p.new.correct,
        "gained": p.gained,
        "lost": p.lost,
        "p_exact_unadjusted": p.p_exact,
    }


def probe(root: Path) -> dict[str, object]:
    panel = load_panel(root / "p12checks", "primary")
    data = Dataset.load(root / "p12blind")
    kinds = json.loads((root / "p12blind/strata.json").read_text())
    old = Snapshot.load(root / "p12ref11")
    new = Snapshot.load(root / "p12ref12")
    subset = [k == "double" for k in kinds]
    same = [overlapping(x, y, q.question) for x, y, q in zip(old, new, data.questions, strict=True)]
    checks = [a and b for a, b in same]
    same_body = [b for a, b in same]
    with_word = []
    for x, y in zip(old, new, strict=True):
        a = (
            x.prompt.partition("Passages:\n")[2]
            .partition("\n\nQuestion: ")[0]
            .partition("\nSource modal:")[0]
        )
        b = (
            y.prompt.partition("Passages:\n")[2]
            .partition("\n\nQuestion: ")[0]
            .partition("\nSource modal:")[0]
        )
        with_word.append(a == b)
    answer = {}
    for label, selected in (
        ("all", subset),
        ("same_ranked", [a for a, b in same]),
        ("same_prompt_evidence", same_body),
        ("same_verbatim_source", with_word),
        ("same_ranked_and_prompt_evidence", checks),
    ):
        answer[label] = split(
            panel["11"], panel["12"], [a and b for a, b in zip(selected, subset, strict=True)]
        )
    changed = consistency([x.correct for x in panel["11"]], [x.correct for x in panel["12"]])
    return {"double_vs_eleven": answer, "all_correctness_changes_vs_eleven": changed}


def parity(root: Path) -> dict[str, int]:
    db = DATA / "db/chroma.sqlite3"
    policy = Specialist(locked(root))
    result = {}
    for bank, ref, test in (
        ("p10set/practice", "p10dev9", "p12dev" + locked(root)),
        ("p11set/practice", "p11dev9", "p12completed"),
        ("p11multi", "p11multi9", "p12aligned"),
    ):
        data = Dataset.load(root / bank)
        search = Supplement(Replay(db, root / ref / "trace.jsonl", data.source), db)
        changes = 0
        for q, snap in zip(data.questions, Snapshot.load(root / test), strict=True):
            hits = search(q.question)
            changes += int(snap.prompt != policy(q, hits, 4096).input_prompt)
        result[bank] = changes
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=("probe", "parity"))
    args = p.parse_args()
    out = (probe if args.mode == "probe" else parity)(args.root)
    print(out)
    (args.root / ("p12" + args.mode + ".json")).write_text(json.dumps(out, indent=2) + "\n")
