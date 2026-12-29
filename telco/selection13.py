import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from open_telco_rag.types import SearchResult

from telco.candidates import Reference
from telco.diagnose import Dataset
from telco.eleven import keep
from telco.reconcile import Snapshot
from telco.reliability import Record, calibrate, records
from telco.thirteen import Policy
from telco.trial11 import errors
from telco.validation import Result, compare, describe, read


@dataclass(frozen=True)
class Score:
    correct: int
    score: float
    fp: int
    fn: int
    tokens: int

    @classmethod
    def of(cls, rows: list[Result]) -> "Score":
        s = describe(rows)
        counts = errors(rows)
        return cls(s.correct, s.score, counts["fp"], counts["fn"], s.tokens)


def chance(x: Result) -> float:
    return 0.5 if x.kind == "tf" else 0.25


def fit(log: list[Record], rows: list[Result]) -> float:
    if not rows:
        raise ValueError("Empty observations")
    numerator = denominator = 0.0
    for r, x in zip(log, rows, strict=True):
        if r.label != x.answer:
            raise ValueError("Label mismatch")
        distance = r.probability - chance(x)
        numerator += distance * (int(x.correct) - chance(x))
        denominator += distance**2
    return max(0.0, min(1.0, numerator / denominator)) if denominator else 1.0


def adjusted(log: list[Record], rows: list[Result], alpha: float) -> list[Record]:
    if not 0 <= alpha <= 1:
        raise ValueError("Invalid scale")
    return [
        replace(
            r, probability=chance(x) + alpha * (r.probability - chance(x)), margin=r.margin * alpha
        )
        for r, x in zip(log, rows, strict=True)
    ]


def decide(scores: dict[str, Score]) -> str:
    base = scores["base"]
    valid = {
        k: v
        for k, v in scores.items()
        if v.correct >= base.correct and v.fp <= base.fp and v.fn <= base.fn
    }
    return max(
        valid,
        key=lambda k: (valid[k].score, -valid[k].fn, -valid[k].tokens, k == "focus", k == "source"),
    )


def gate(new: Score, others: list[Score], history: list[float]) -> bool:
    if len(others) != 4 or len(history) != 4:
        raise ValueError("Incomplete comparison")
    return (
        min(history) >= 0
        and all(new.correct >= s.correct and new.score >= s.score for s in others)
        and new.fn <= others[2].fn
    )


def freeze(root: Path) -> None:
    dev = Dataset.load(root / "p10set/practice")
    ref = read(dev, root / "p11neg")
    scores = {}
    for mode in ("base", "source", "focus", "binary"):
        rows = read(dev, root / ("p13dev" + mode))
        pair = compare(ref, rows)
        if mode == "base" and (pair.changed or pair.new.tokens != pair.old.tokens):
            raise ValueError("Baseline drift")
        scores[mode] = Score.of(rows)
    choice = decide(scores)
    logs = []
    selected = []
    details = {}
    for bank, name, trim in (
        ("p10set/practice", "p13dev" + choice, True),
        ("p11set/practice", "p13verbs", True),
        ("p11multi", "p13dual", False),
    ):
        data = Dataset.load(root / bank)
        folder = root / name
        rows = read(data, folder)
        journal = records(folder)
        details[name] = Score.of(rows)
        matches = []
        for q, snap in zip(data.questions, Snapshot.load(folder), strict=True):
            hits = [SearchResult(t, 0, {}, d) for t, d in zip(snap.texts, snap.ids, strict=True)]
            if trim:
                hits = keep(Reference.parse(q.question).stem, hits)
            matches.append(Policy(choice)(q, hits, 4096).input_prompt == snap.prompt)
        if all(matches):
            selected.extend(rows)
            logs.extend(journal)
    scale = fit(logs, selected)
    labels = [x.correct for x in selected]
    decision = {
        "choice": choice,
        "candidates": scores,
        "specialists": details,
        "alpha": scale,
        "calibration_dev_n": len(logs),
        "raw": calibrate(logs, labels),
        "adjusted": calibrate(adjusted(logs, selected, scale), labels),
        "release": (
            "At least the four primary accuracies and local scores, no more false negatives than"
            " phase eleven, no accuracy loss vs nine on the four historical panels."
        ),
        "tests": (
            "Four exact paired McNemar tests with Holm correction. Family bootstrap 20000 draws."
            " Other comparisons descriptive."
        ),
        "training": (
            "Evaluate persistence on previous generator errors under matched retrieval and oracle"
            " evidence. Do not train without repeatable failures on an independent panel and"
            " evidence of necessity."
        ),
    }
    with (root / "p13decision.json").open("x") as f:
        print(json.dumps(decision, default=asdict, indent=2), file=f)
    print(choice, scores, scale, len(logs))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    freeze(p.parse_args().root)
