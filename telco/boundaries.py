import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from telco.diagnose import DATABASE
from telco.documents import Documents
from telco.synthesis import Fact, Item, export


@dataclass(frozen=True)
class Cases:
    spec: str
    value: str
    subject: str
    direct: str
    paraphrase: str
    offset: int

    def questions(self, fact: Fact) -> list[Item]:
        if (fact.spec, fact.kind, fact.value) != (
            self.spec,
            "quantity",
            self.value,
        ) or self.value not in fact.evidence:
            raise ValueError("Wrong boundary reference")
        citation = f" (According to 3GPP {fact.standard} {fact.spec})"
        items = []
        for i, stem in enumerate((self.direct, self.paraphrase)):
            key = (self.offset + i * 2) % 4
            options = [x for x in ("5 ms", "7 ms", "10 ms", "20 ms", "40 ms") if x != self.value]
            options = options[0:3] if i == 0 else options[-3:]
            options.insert(key, self.value)
            items.append(
                Item(fact, stem + citation, dict(zip("ABCD", options, strict=True)), "ABCD"[key])
            )
        for expression, truth in (
            ("at least", "TRUE"),
            ("less than", "FALSE"),
            ("not more than", "TRUE"),
            ("not equal to", "FALSE"),
        ):
            items.append(
                Item(
                    fact, f"The {self.subject} is {expression} {self.value}." + citation, {}, truth
                )
            )
        return items


PROBES = (
    Cases(
        "22.076",
        "7 ms",
        "maximum extra one-way algorithmic delay allowed for AMR noise suppression",
        "What is the upper bound on one-way algorithmic delay added by AMR noise suppression?",
        "How much extra delay in a single direction may the AMR noise reduction stage introduce at"
        " most?",
        0,
    ),
    Cases(
        "25.300",
        "20 ms",
        "minimum TTI required on all uplink and downlink DCH transport channels for DCH"
        " enhancements",
        "How short can the TTI of all DCH transport channels in both directions be for DCH"
        " enhancements to apply?",
        "For enhanced DCH, what lower bound applies to each transmission time interval on the"
        " uplink and downlink?",
        1,
    ),
    Cases(
        "26.094",
        "10 ms",
        "length of each of the two subframes used to determine a VAD decision",
        "How long is one of the two subframes required to determine one VAD decision?",
        "Two segments feed a single voice activity detection decision. What duration belongs to one"
        " subframe, rather than the pair?",
        2,
    ),
    Cases(
        "26.171",
        "20 ms",
        "duration of one speech frame at which the speech coder can switch its bit-rate on command",
        "How long is each speech frame at which the speech coder can switch its bit-rate upon"
        " command?",
        "For commanded rate changes of the multi-rate speech codec, what is the duration of a"
        " single frame?",
        3,
    ),
)


def build(facts: list[Fact]) -> list[Item]:
    items = []
    for probe in PROBES:
        sources = [f for f in facts if f.spec == probe.spec and f.value == probe.value]
        if len(sources) != 1:
            raise ValueError("Missing or repeated source")
        items.extend(probe.questions(sources[0]))
    return items


def make(source: Path, out: Path) -> None:
    facts = []
    for line in (source / "provenance.jsonl").read_text().splitlines():
        raw = json.loads(line)
        raw.pop("ID")
        facts.append(Fact(**raw))
    items = build(facts)
    unique = list(dict.fromkeys(i.fact for i in items))
    bodies = Documents(DATABASE).read([f.doc for f in unique])
    for f, body in zip(unique, bodies, strict=True):
        if not body or f.evidence not in body:
            raise ValueError("Unverified document")
    export(out, items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    make(args.source, args.out)
