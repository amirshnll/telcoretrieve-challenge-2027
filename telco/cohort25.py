from telco.audit15 import rows
from telco.bank12 import separate
from telco.bank24 import KEYS
from telco.compare25 import analyze, pairs
from telco.order25 import save
from telco.report25 import read
from telco.source22 import ROOT, prior
from telco.synthesis import Fact
from telco.validation import Result


def validate(
    facts: list[Fact], history: set[Fact], excluded: set[str], recent: set[str]
) -> list[bool]:
    separate(facts, excluded, history)
    return [f.family not in recent for f in facts]


def split(data: list[Result], flags: list[bool]) -> list[Result]:
    subset = [x for x, flag in zip(data, flags, strict=True) if flag]
    if not subset:
        raise ValueError("Empty subgroup")
    return subset


def evaluate() -> None:
    excluded, old = prior()
    recent: set[str] = set()
    overlaps = {}
    facts = [x.fact for x in rows(ROOT / "p25bank/original")]
    banks = ("p22bank/dev", "p22bank/blind", "p22logicbank", "p23bank/fresh", "p24bank/original")
    for name in banks:
        group = {x.fact for x in rows(ROOT / name)}
        old.update(group)
        families = {f.family for f in group}
        overlaps[name] = sum(f.family in families for f in facts)
        if name in ("p22bank/dev", "p24bank/original"):
            excluded.update(families)
        if name in ("p23bank/fresh", "p24bank/original"):
            recent.update(families)
    flags = validate(facts, old, excluded, recent)
    known = {f.family for f in old}
    info = {
        "overlap_by_bank": overlaps,
        "outside_23_and_24": sum(flags),
        "excluded_overlap": sum(x.family in excluded for x in facts),
        "outside_all_prior": sum(x.family not in known for x in facts),
    }
    save("coverage", info)
    print(info)
    panels = []
    for key in KEYS:
        if [x.fact for x in rows(ROOT / "p25bank" / key)] != facts:
            raise ValueError("Unmatched cohort")
        panel = {k: split(v, flags) for k, v in read(key).items()}
        panels.append(panel)
        save("subset_" + key, analyze(panel))
    save("subset_paired", pairs(*panels))


if __name__ == "__main__":
    evaluate()
