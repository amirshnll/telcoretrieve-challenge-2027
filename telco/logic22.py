import json
import re
from collections import Counter
from random import Random

from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit15 import rows
from telco.bank12 import separate
from telco.blend22 import selected as locked
from telco.candidate19 import Candidate
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.evidence22 import Search22
from telco.language17 import suffix
from telco.relations import EXCEPT
from telco.reliability import Meter
from telco.run21 import replay
from telco.runner import DATA
from telco.runner15 import Run
from telco.source22 import ROOT, prior
from telco.support20 import Support
from telco.synthesis import Fact, Item, export
from telco.trial21 import locked as previous
from telco.verify20 import Origin

DUTY = re.compile(r"\b(shall|must)( not)?\b")


def flip(text: str) -> str:
    matches = list(DUTY.finditer(text))
    if len(matches) != 1 or "not only" in text:
        raise ValueError("Ambiguous polarity")
    m = matches[0]
    return text.replace(m[0], m[1] + ("" if m[2] else " not"), 1)


def strand(text: str) -> str:
    if EXCEPT.search(text):
        return "exception"
    return "prohibition" if re.search(r"\b(?:shall|must) not\b", text) else "condition"


def reserve() -> None:
    dev, old = prior()
    for name in ("dev", "blind"):
        items = rows(ROOT / "p22bank" / name)
        old.update(x.fact for x in items)
        if name == "dev":
            dev.update(x.fact.family for x in items)
    pool = [Fact(**json.loads(line)) for line in (ROOT / "p22pool.jsonl").read_text().splitlines()]
    rng = Random(220318)
    rng.shuffle(pool)
    counts: Counter[str] = Counter()
    docs = {x.doc for x in old}
    keys = {x.key for x in old}
    seen = {x.evidence.casefold() for x in old}
    facts = []
    for f in pool:
        s = f.evidence
        k = strand(s)
        if (
            f.family in dev
            or f.doc in docs
            or f.key in keys
            or s.casefold() in seen
            or counts[k] >= 10
            or f.kind not in ("condition", "sequence", "rule")
            or k == "condition"
            and f.kind != "condition"
            or re.search(r"\b(?:either|neither|only|and|or)\b", s)
        ):
            continue
        try:
            if flip(flip(s)) != s:
                continue
        except ValueError:
            continue
        facts.append(f)
        docs.add(f.doc)
        keys.add(f.key)
        counts[k] += 1
    print(counts, flush=True)
    if len(facts) != 30:
        raise ValueError("Insufficient independent rules")
    separate(facts, dev, old)
    pairs = []
    for f, text in zip(facts, Documents(DATABASE).read([f.doc for f in facts]), strict=True):
        if not text or f.evidence not in text or flip(f.evidence) in text:
            raise ValueError("Ambiguous evidence")
        pairs.extend(
            [
                Item(f, f.evidence + suffix(f), {}, "TRUE"),
                Item(f, flip(f.evidence) + suffix(f), {}, "FALSE"),
            ]
        )
    rng.shuffle(pairs)
    export(ROOT / "p22logicbank", pairs)


def evaluate() -> None:
    locked()
    data = Dataset.load(ROOT / "p22logicbank")
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    name = "p22logic18a"
    Candidate(ROOT, Origin("align")).evaluate(Run("p22logicbank", "", name, "align"), model)
    Candidate(ROOT, Support("26")).evaluate(Run("p22logicbank", name, "p22logic20c", "26"), model)
    search = replay(data, name)
    previous().run(data.source, ROOT / "p22logic21", search, model)
    locked().run(data.source, ROOT / "p22logic", Search22(search), model)


if __name__ == "__main__":
    reserve()
