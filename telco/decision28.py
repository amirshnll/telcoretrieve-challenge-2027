import json
from dataclasses import asdict

from telco.audit15 import rows
from telco.bank24 import KEYS
from telco.compare28 import Gate, pairs
from telco.decision26 import decision as previous_gate
from telco.order28 import OUT, save
from telco.report28 import read
from telco.run27 import NAMES as CONTROLS
from telco.run28 import HISTORY
from telco.trial21 import ROOT
from telco.validation import Result


def decision(
    ok: bool,
    a: list[Result],
    b: list[Result],
    x: list[Result],
    y: list[Result],
    previous: tuple[int, ...],
) -> Gate:
    gate = previous_gate(ok, a, b, x, y, previous)
    return Gate(
        gate.official,
        gate.original_and_rewrite,
        gate.tf,
        gate.mc_delta,
        gate.tf_delta,
        gate.both_delta,
        gate.previous,
        gate.evidence,
    )


def finish() -> None:
    for prefix, name in (
        ("p28", "paired"),
        ("p27", "previous_paired"),
        ("p26", "older_paired"),
        ("p25", "earliest_paired"),
    ):
        left, right = (rows(ROOT / (prefix + "bank") / k) for k in KEYS)
        if any(
            x.fact != y.fact or x.options != y.options or x.answer != y.answer
            for x, y in zip(left, right, strict=True)
        ):
            raise ValueError("Unmatched facts")
        first, second = (read(name.removesuffix("paired") + k) for k in KEYS)
        save(name, pairs(first, second))
        if prefix == "p28":
            data = {k: json.loads((OUT / (k + ".json")).read_text()) for k in HISTORY}
            public = json.loads((OUT / "official.json").read_text())
            for ref in CONTROLS:
                history = tuple(data[k]["28"]["correct"] - data[k][ref]["correct"] for k in HISTORY)
                gate = decision(
                    public["passed"], first[ref], second[ref], first["28"], second["28"], history
                )
                save("gate_" + ref, {**asdict(gate), "passed": gate.passed()})
                print(ref, gate, gate.passed(), flush=True)
    readings = [
        json.loads(line)
        for p in ROOT.glob("p28*/**/hardware.jsonl")
        for line in p.read_text().splitlines()
    ]
    peak = {k: max(x[k] for x in readings if k in x) for k in readings[0] if k != "seconds"}
    save("hardware", {"samples": len(readings), "peak": peak})


if __name__ == "__main__":
    finish()
