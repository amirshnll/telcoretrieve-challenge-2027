import json
from dataclasses import asdict

from telco.audit15 import rows
from telco.bank24 import KEYS
from telco.compare26 import Gate, pairs
from telco.order26 import OUT, save
from telco.report26 import read
from telco.run25 import NAMES as CONTROLS
from telco.run26 import HISTORY
from telco.trial21 import ROOT
from telco.validation import Result


def match(a: list[Result], b: list[Result]) -> int:
    result = 0
    for x, y in zip(a, b, strict=True):
        if (x.key, x.family, x.topic, x.truth, x.kind) != (
            y.key,
            y.family,
            y.topic,
            y.truth,
            y.kind,
        ):
            raise ValueError("Mismatched facts")
        result += x.correct and y.correct
    return result


def decision(
    ok: bool,
    a: list[Result],
    b: list[Result],
    x: list[Result],
    y: list[Result],
    previous: tuple[int, ...],
) -> Gate:
    for group in (a, b, x, y):
        if len(group) != 200 or any(
            sum(row.kind == k for row in group) != 100 for k in ("mc", "tf")
        ):
            raise ValueError("Incorrect question type counts")
    match(a, x)
    match(b, y)

    def correct(group: list[Result], kind: str = "") -> int:
        return sum(row.correct for row in group if not kind or row.kind == kind)

    def change(kind: str) -> tuple[int, int]:
        return correct(x, kind) - correct(a, kind), correct(y, kind) - correct(b, kind)

    def support(group: list[Result]) -> int:
        return sum(1 <= r.support <= 5 for r in group)

    return Gate(
        ok,
        (correct(x), correct(y)),
        (correct(x, "tf"), correct(y, "tf")),
        change("mc"),
        change("tf"),
        match(x, y) - match(a, b),
        previous,
        (support(x) - support(a), support(y) - support(b)),
    )


def finish() -> None:
    for prefix, name in (("p26", "paired"), ("p25", "previous_paired")):
        left, right = (rows(ROOT / (prefix + "bank") / k) for k in KEYS)
        if any(
            x.fact != y.fact or x.options != y.options or x.answer != y.answer
            for x, y in zip(left, right, strict=True)
        ):
            raise ValueError("Unmatched facts")
        first, second = (read(("" if prefix == "p26" else "previous_") + k) for k in KEYS)
        save(name, pairs(first, second))
        if prefix == "p26":
            data = {k: json.loads((OUT / (k + ".json")).read_text()) for k in HISTORY}
            public = json.loads((OUT / "official.json").read_text())
            for ref in CONTROLS:
                history = tuple(data[k]["26"]["correct"] - data[k][ref]["correct"] for k in HISTORY)
                gate = decision(
                    public["passed"], first[ref], second[ref], first["26"], second["26"], history
                )
                save("gate_" + ref, {**asdict(gate), "passed": gate.passed()})
                print(ref, gate, gate.passed(), flush=True)
    readings = [
        json.loads(line)
        for p in ROOT.glob("p26*/**/hardware.jsonl")
        for line in p.read_text().splitlines()
    ]
    peak = {k: max(x[k] for x in readings if k in x) for k in readings[0] if k != "seconds"}
    save("hardware", {"samples": len(readings), "peak": peak})


if __name__ == "__main__":
    finish()
