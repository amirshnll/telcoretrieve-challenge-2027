from collections import Counter
from dataclasses import replace

from telco.audit15 import rows
from telco.compare28 import pairs
from telco.order28 import save
from telco.report28 import read
from telco.run28 import NAMES
from telco.study19 import Panel, summary
from telco.synthesis import Fact
from telco.trial21 import ROOT
from telco.validation import compare


def combine(groups: list[Panel], names: tuple[str, ...]) -> Panel:
    result: Panel = {k: [] for k in names}
    if not groups or not names:
        raise ValueError("Empty aggregate")
    for i, group in enumerate(groups):
        if set(group) != set(names):
            raise ValueError("Incomplete panel")
        for k in names:
            compare(group[names[0]], group[k])
            result[k].extend(replace(x, key=f"{i}/{x.key}") for x in group[k])
    return result


def overlap(groups: list[list[Fact]]) -> dict[str, int]:
    seen: set[tuple[str, str]] = set()
    families: Counter[str] = Counter()
    for facts in groups:
        keys = {
            (kind, value)
            for x in facts
            for kind, value in (("doc", x.doc), ("key", x.key), ("line", x.evidence.casefold()))
        }
        if seen & keys:
            raise ValueError("Repeated fact across banks")
        seen.update(keys)
        families.update({x.family for x in facts})
    return {
        "n": sum(map(len, groups)),
        "families": len(families),
        "shared_families": sum(v > 1 for v in families.values()),
    }


def verify() -> dict[str, int]:
    facts = [[x.fact for x in rows(ROOT / f"p{i}bank/original")] for i in range(25, 29)]
    if any(len(group) != 200 for group in facts):
        raise ValueError("Incomplete bank")
    return overlap(facts)


def run() -> None:
    info = verify()
    prefixes = ("earliest_", "older_", "previous_", "")
    left, right = (combine([read(p + k) for p in prefixes], NAMES) for k in ("original", "rewrite"))
    save(
        "aggregate",
        {
            "scope": info,
            "paired": pairs(left, right),
            "original": {k: summary(v) for k, v in left.items()},
            "rewrite": {k: summary(v) for k, v in right.items()},
        },
    )


if __name__ == "__main__":
    run()
