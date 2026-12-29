import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from matplotlib import pyplot as plt

from telco.blind import audit_digest, permitted
from telco.context_report import unpack
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.meaning import measures
from telco.synthesis import Fact
from telco.validation import Paired, Result, compare, intervals, read


def validate_label(f: Fact, label: str, options: dict[str, str], q: str) -> None:
    if options:
        matches = (
            [
                k
                for k, v in options.items()
                if (measures(f.value) == measures(v) and bool(measures(v)))
            ]
            if f.kind == "quantity"
            else [k for k, v in options.items() if v == f.value]
        )
        if matches != [label]:
            raise ValueError("Nonunique or incorrect key")
        return
    if f.kind == "quantity":
        true = measures(f.value) == measures(
            q.split("is equivalent to ")[-1].split(" (According")[0]
        )
    elif f.kind == "field":
        true = f'the entry reads "{f.value}".' in q
    elif f.kind == "definition":
        true = q.startswith(f'The expression "{f.value}" denotes ')
    else:
        true = q.startswith(f"It is mandatory for the {f.value} to ")
    if label != ("TRUE" if true else "FALSE"):
        raise ValueError("Incorrect assertion key")


def verify(root: Path) -> dict[str, int]:
    used: set[str] = set()
    for folder in ("bank04/dev", "bank04/holdout", "p7pairs/close"):
        for line in (root / folder / "provenance.jsonl").read_text().splitlines():
            used.add(json.loads(line)["spec"].split("-")[0])
    docs = Documents(DATABASE)
    directory = root / "p8bank3"
    selected: set[str] = set()
    families: set[str] = set()
    for subset in ("practice", "blind"):
        d = directory / subset
        manifest = json.loads((directory / (subset + ".json")).read_text())
        audit_digest(d, manifest["sha256"])
        data = Dataset.load(d)
        lines = (d / "provenance.jsonl").read_text().splitlines()
        bodies = docs.read([json.loads(s)["doc"] for s in lines])
        for q, line, body in zip(data.questions, lines, bodies, strict=True):
            raw = json.loads(line)
            if raw.pop("ID") != q.id:
                raise ValueError("Mismatched ID")
            f = Fact(**raw)
            if not body or f.evidence not in body or f.doc in selected:
                raise ValueError(f"Unverified evidence {q.id}")
            selected.add(f.doc)
            if subset == "blind":
                if not permitted(f.spec, used):
                    raise ValueError("Family leak")
                families.add(f.family)
            else:
                used.add(f.family)
            validate_label(f, data.labels[q.id], q.options, q.question)
    return {"sources": len(selected), "blind_families": len(families)}


def compare_retrieval(left: Path, right: Path) -> None:
    for left_line, right_line in zip(
        left.read_text().splitlines(), right.read_text().splitlines(), strict=True
    ):
        a, b = json.loads(left_line), json.loads(right_line)
        if any(a[k] != b[k] for k in ("id", "evidence", "retrieved_texts")):
            raise ValueError("Replay drift")


def group(old: list[Result], new: list[Result]) -> dict[str, Paired]:
    groups = {"all": compare(old, new)}
    for k in sorted({s for row in old for s in (row.kind, row.topic)}):
        groups[k] = compare(
            [a for a in old if k in (a.kind, a.topic)], [b for b in new if k in (b.kind, b.topic)]
        )
    return groups


def decide(primary: Paired, regression: Paired) -> bool:
    return (
        primary.accuracy_pp >= 0
        and primary.new.score > primary.old.score
        and regression.accuracy_pp >= 0
        and regression.new.score >= regression.old.score
    )


def figure(charts: dict[str, Paired], path: Path) -> None:
    navy = "#123854"
    teal = "#007f70"
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.6))
    fig.subplots_adjust(left=0.117, right=0.975, top=0.72, bottom=0.18, wspace=0.3)
    fig.text(
        0.04, 0.89, "TelcoRetrieve   /   Phase 8 evaluation", size=19, weight="bold", color=navy
    )
    fig.text(
        0.04,
        0.81,
        "Phase 7 in navy     •     Phase 8 in teal     •     Synthetic Release 19 questions",
        size=11,
        color=navy,
    )
    for idx, (title, metric) in enumerate(
        (("Accuracy (%)", "accuracy"), ("Mean prompt tokens", "tokens"), ("Local score", "score"))
    ):
        ax = axes[idx]
        for offset, color in ((-0.17, navy), (0.17, teal)):
            series = [c.old if offset < 0 else c.new for c in charts.values()]
            vals = [s.tokens / s.n if metric == "tokens" else getattr(s, metric) for s in series]
            bars = ax.barh([i + offset for i in range(len(series))], vals, height=0.3, color=color)
            ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9, color=navy)
        ax.set_yticks(range(len(charts)), list(charts) if idx == 0 else [""] * len(charts))
        ax.invert_yaxis()
        ax.set_xlim(0, ax.get_xlim()[1] * 1.23)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(title, loc="left", color=navy)
    fig.text(
        0.04,
        0.05,
        "Blind is the primary comparison. Close and reworded use the same 32 facts. No leaderboard"
        " submission.",
        color=navy,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report(root: Path, out: Path) -> None:
    verified = verify(root)
    pairs = {
        "blind": ("p8bank3/blind", "p8beforeblind", "p8blindrun"),
        "regression": ("bank04/holdout", "p7guard150", "p8holdout"),
        "close": ("p7pairs/close", "p7newclose", "p8close"),
        "rewrite": ("p7pairs/rewrite", "p7newrewrite", "p8rewrite"),
        "trial": ("p8bank3/practice", "p8beforepractice", "p8trial"),
        "placement": ("p8bank3/practice", "p8trial", "p8caltest"),
        "fixed": ("p8bank3/practice", "p8beforepractice", "p8fixed"),
        "oracle": ("p8bank3/practice", "p8beforepractice", "p8oracle"),
        "development": ("bank04/dev", "guard150", "p8dev"),
        "conditional": ("bank04/dev", "guard150", "p8cdev"),
        "practice": ("p8bank3/practice", "p8trial", "p8cprac"),
    }
    out.mkdir()
    charts: dict[str, Paired] = {}
    summary: dict[str, object] = {"audit": verified}
    with (out / "changes.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "dataset",
                "id",
                "family",
                "category",
                "type",
                "truth",
                "phase7",
                "phase8",
                "old_tokens",
                "new_tokens",
                "stage7",
                "stage8",
                "old_reference",
                "new_reference",
            ]
        )
        for name, (bank, left, right) in pairs.items():
            dataset = Dataset.load(root / bank)
            a, b = root / left, root / right
            old, new = read(dataset, a), read(dataset, b)
            if name in {"placement", "fixed", "development", "conditional", "practice"}:
                compare_retrieval(a / "trace.jsonl", b / "trace.jsonl")
            groups = group(old, new)
            p = groups["all"]
            summary[name] = {"paired": groups, "bootstrap_95": intervals(old, new)}
            print(
                name,
                p.old.correct,
                p.new.correct,
                p.gained,
                p.lost,
                p.new.tokens,
                p.new.score,
                p.new.errors,
                flush=True,
            )
            if name not in ("blind", "regression", "close", "rewrite"):
                continue
            charts[name] = p
            items = (b / "trace.jsonl").read_text().splitlines()
            for q, row, x, y in zip(dataset.questions, items, old, new, strict=True):
                unpack(json.loads(row)["input_prompt"], q.question, 150)
                writer.writerow(
                    [
                        name,
                        q.id,
                        x.family,
                        x.topic,
                        x.kind,
                        x.truth,
                        x.answer,
                        y.answer,
                        x.tokens,
                        y.tokens,
                        x.outcome,
                        y.outcome,
                        x.retained,
                        y.retained,
                    ]
                )
    summary["promote"] = decide(charts["blind"], charts["regression"])
    print("Promote", summary["promote"], flush=True)
    (out / "evaluation.json").write_text(json.dumps(summary, default=asdict, indent=2) + "\n")
    figure(
        dict(
            zip(
                ("Blind 200", "Previous 200", "Close 32", "Reworded 32"),
                charts.values(),
                strict=True,
            )
        ),
        out / "comparison.png",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.root, args.output)
