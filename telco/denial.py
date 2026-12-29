import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from random import Random

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.candidates import Reference
from telco.diagnose import DATABASE
from telco.documents import Documents
from telco.eleven import policy
from telco.modality import collect
from telco.polarity import MODAL, QUOTED, bind, emit, scope
from telco.synthesis import Fact, Item, export


def quotient(text: str) -> str:
    if scope(re.sub(r"\bnot correct that\b", "not true that", text, flags=re.IGNORECASE)) != 2:
        return ""
    values = [x for x in QUOTED.findall(text) if MODAL.fullmatch(x)]
    return values[0] if len(values) == 1 else ""


def sentence(f: Fact, i: int, correct: bool) -> Item:
    word = f.value if correct else {"may": "shall", "shall": "may"}[f.value]
    gap = f.stem
    variations = (
        f'It is not correct that "{word}" is not the verb missing from "{gap}"',
        f'It is false that the text "{gap}" is not completed by "{word}".',
        f'It is incorrect to claim that "{gap}" does not take "{word}" as the verb.',
        f'It is not true that "{word}" is not used in the gap in "{gap}"',
        f'It is false that "{word}" does not appear at the blank in "{gap}"',
        f'It is incorrect to suggest that the missing verb in "{gap}" is not "{word}".',
    )
    if i not in range(len(variations)):
        raise ValueError("Invalid wording")
    q = variations[i] + f" (According to 3GPP {f.standard} {f.spec})"
    if quotient(q) != word or (word == f.value) != correct:
        raise ValueError("Scope mismatch")
    return Item(f, q, {}, "TRUE" if correct else "FALSE")


def normalize(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    stem = Reference.parse(q.question).stem
    proposed = quotient(stem)
    body = bind(stem, [h.text for h in hits])
    words = MODAL.findall(body)
    if not q.options and proposed and len(words) == 1:
        return emit(
            q,
            body,
            f"The two negatives cancel.\nSource word: {words[0]}\nProposed word: {proposed}\nAre"
            " these words the same? TRUE or FALSE?",
            cap,
        )
    return policy("neg")(q, hits, cap)


def create(out: Path) -> None:
    root = out.parent
    previous = set()
    used = set()
    families = set()
    for folder in (root / "p11multi", root / "p11set/practice", root / "p11set/blind"):
        for line in (folder / "provenance.jsonl").read_text().splitlines():
            raw = json.loads(line)
            raw.pop("ID")
            f = Fact(**raw)
            previous.add(f.doc)
            used.add(f.key)
            families.add(f.family)
    for row in json.loads((root / "p11multi/pairs.json").read_text()):
        for elem in row:
            f = Fact(**elem["fact"])
            used.add(f.key)
            previous.add(f.doc)
    pool = collect(root)["practice"]
    rng = Random(3112028)
    rng.shuffle(pool)
    groups: dict[str, list[Fact]] = defaultdict(list)
    for f in pool:
        if (
            f.value in {"shall", "may"}
            and f.doc not in previous
            and f.key not in used
            and f.family not in families
        ):
            groups[f.value].append(f)
    items = []
    for word in ("may", "shall"):
        for i in range(6):
            for flag in (True, False):
                for _ in range(3):
                    x = next(
                        f for f in groups[word] if f.family not in families and f.key not in used
                    )
                    items.append(sentence(x, i, flag))
                    used.add(x.key)
                    families.add(x.family)
    rng.shuffle(items)
    docs = Documents(DATABASE).read([item.fact.doc for item in items])
    for item, doc in zip(items, docs, strict=True):
        if not doc or item.fact.evidence not in doc:
            raise ValueError("Source mismatch")
    export(out, items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    create(parser.parse_args().out)
