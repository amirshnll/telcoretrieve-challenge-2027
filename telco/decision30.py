import json
from dataclasses import asdict

from telco.aggregate28 import combine, overlap
from telco.audit15 import rows
from telco.bank24 import KEYS
from telco.compare29 import confusion
from telco.compare30 import Gate, pairs, repairs
from telco.decision26 import decision as previous_gate
from telco.order30 import OUT, save
from telco.report30 import read
from telco.run30 import CONTROLS, HISTORY, NAMES, PREFIXES
from telco.study19 import Panel, summary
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

    def diff(old: list[Result], new: list[Result], key: str) -> int:
        return confusion(new)[key] - confusion(old)[key]

    return Gate(
        gate.official,
        gate.original_and_rewrite,
        gate.tf,
        gate.mc_delta,
        gate.tf_delta,
        gate.both_delta,
        gate.previous,
        gate.evidence,
        (diff(a, x, "tp"), diff(a, x, "tn"), diff(b, y, "tp"), diff(b, y, "tn")),
    )


def finish() -> None:
    original: list[Panel] = []
    rewrite: list[Panel] = []
    facts = []
    for number, base in enumerate((*PREFIXES, ""), 25):
        prefix = f"p{number}"
        name = base + "paired"
        left, right = (rows(ROOT / (prefix + "bank") / k) for k in KEYS)
        if any(
            x.fact != y.fact or x.options != y.options or x.answer != y.answer
            for x, y in zip(left, right, strict=True)
        ):
            raise ValueError("Unmatched facts")
        first, second = (read(name.removesuffix("paired") + k) for k in KEYS)
        if len(left) != 200:
            raise ValueError("Unexpected panel size")
        facts.append([x.fact for x in left])
        original.append(first)
        rewrite.append(second)
        save(name, pairs(first, second))
        if prefix == "p30":
            data = {k: json.loads((OUT / (k + ".json")).read_text()) for k in HISTORY}
            public = json.loads((OUT / "official.json").read_text())
            for ref in CONTROLS:
                history = tuple(data[k]["30"]["correct"] - data[k][ref]["correct"] for k in HISTORY)
                gate = decision(
                    public["passed"], first[ref], second[ref], first["30"], second["30"], history
                )
                save("gate_" + ref, {**asdict(gate), "passed": gate.passed()})
                print(ref, gate, gate.passed(), flush=True)
    u, v = combine(original, NAMES), combine(rewrite, NAMES)
    save(
        "aggregate",
        {
            "scope": overlap(facts),
            "repairs": [repairs(t["28s"], t["29"], t["30"]) for t in (u, v)],
            "paired": pairs(u, v),
            "original": {k: {**summary(a), "confusion": confusion(a)} for k, a in u.items()},
            "rewrite": {k: {**summary(a), "confusion": confusion(a)} for k, a in v.items()},
        },
    )
    readings = [
        json.loads(line)
        for p in ROOT.glob("p30*/**/hardware.jsonl")
        for line in p.read_text().splitlines()
    ]
    peak = {k: max(x[k] for x in readings if k in x) for k in readings[0] if k != "seconds"}
    save("hardware", {"samples": len(readings), "peak": peak})


if __name__ == "__main__":
    finish()
