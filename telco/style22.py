import argparse
import re
from collections import Counter

from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit import audit
from telco.blend22 import selected
from telco.diagnose import DATABASE
from telco.order20 import policy
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.replay import Replay
from telco.report22 import panels, save
from telco.runner import DATA
from telco.trial20 import run, write_set
from telco.trial21 import ROOT, locked

FORMS = (
    ("which party", "which network participant"),
    ("which node", "which entity"),
    ("which participant", "which party"),
    (" has to not ", " must not "),
    (" has to ", " must "),
    (" shall ", " must "),
    (" has an obligation to ", " is required to "),
    ("Which value applies here?", "Select the missing quantity."),
    ("What quantity completes this statement?", "Which value belongs in the blank?"),
    ("What is the specified value?", "Identify the value omitted here."),
    ("The table lists ", "The tabulated entries are "),
    ("In column ", "For the column "),
    ("Which pair of values does the table report", "What pair of entries does the table give"),
    ("What values correspond to rows", "Which entries are listed for rows"),
    ("the values in column", "the entries in column"),
    ("The specification states that ", "According to the standard, "),
    ("Under the specified conditions, ", "For the specified case, "),
    (" is the name given to ", " denotes "),
    (" means ", " refers to "),
    (" denotes ", " means "),
    ("Which term corresponds to this definition?", "Identify the concept defined here."),
    ("What is the name for ", "Which expression designates "),
)


def rephrase(q: Question) -> Question:
    stem, sep, suffix = q.question.rpartition(" (according to 3GPP Rel-19, ")
    if not sep or not stem:
        raise ValueError("Missing citation")
    changed = stem
    for first, second in FORMS:
        if first in stem:
            changed = stem.replace(first, second, 1)
            break
    if changed == stem:
        changed = ("Select the answer. " if q.options else "Evaluate this claim. ") + stem
    if re.findall(r"\d+", stem) != re.findall(r"\d+", changed):
        raise ValueError("Numeric drift")
    return Question(q.id, changed + sep + suffix, q.options)


def assess(labels: list[str]) -> None:
    data, folders = panels("blind")
    questions = [rephrase(q) for q in data.questions]
    if len({q.question for q in questions}) != len(data.questions):
        raise ValueError("Duplicate rewrite")
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    for name in labels:
        folder = ROOT / ("p22style" + name)
        src = ROOT / ("p22style" + name + ".csv")
        write_set(src, questions)
        saved = folders[name]
        audit(data.source, saved)
        search = Replay(DATABASE, saved / "trace.jsonl", data.source)
        search.ids = {
            r.question: search.ids[q.question]
            for q, r in zip(data.questions, questions, strict=True)
        }
        if name in ("18a", "20c"):
            run(src, folder, model, search, policy(ROOT, name))
        else:
            engine = locked() if name == "21" else selected()
            engine.run(src, folder, search, model)
        results: Counter[str] = Counter()
        for q, a, b in zip(questions, Snapshot.load(saved), Snapshot.load(folder), strict=True):
            if a.key != q.id or b.key != q.id or a.ids != b.ids or a.texts != b.texts:
                raise ValueError("Evidence drift")
            truth = data.labels[q.id]
            results["original"] += int(a.answer == truth)
            results["rewrite"] += int(b.answer == truth)
            results["both"] += int(a.answer == b.answer == truth)
            results["same"] += int(a.answer == b.answer)
            results["n"] += 1
        print(name, results, flush=True)
        save("style" + name, dict(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+", choices=("18a", "20c", "21", "22"))
    assess(parser.parse_args().names)
