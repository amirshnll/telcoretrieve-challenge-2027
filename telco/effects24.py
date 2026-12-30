from collections import Counter

from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.audit import audit
from telco.order24 import save
from telco.policy24 import MODES as PILOT
from telco.reconcile import Snapshot
from telco.refine24 import MODES
from telco.report23 import check_evidence
from telco.trial21 import ROOT
from telco.trial23 import development
from telco.verify19 import context


def difference(q: Question, a: Snapshot, b: Snapshot) -> str:
    check_evidence(a, b)
    check_evidence(b, a)
    if a.key != q.id:
        raise ValueError("Invalid pair")
    if a.prompt == b.prompt:
        return "same"
    if context(q, a.prompt) != context(q, b.prompt):
        return "body"
    if a.prompt.rpartition("\n")[0] == b.prompt.rpartition("\n")[0]:
        return "cue"
    return "format"


def record(a: str, b: str, target: str) -> str:
    if a == target:
        return "retained" if b == target else "lost"
    return "gained" if b == target else "both_wrong"


def evaluate(key: str) -> dict[str, object]:
    data = development(key)
    controls = {
        "23": Snapshot.load(ROOT / ("p23" + key + "align")),
        "plain": Snapshot.load(ROOT / ("p24" + key + "plain")),
    }
    result: dict[str, object] = {}
    for mode in (*PILOT, *MODES):
        folder = ROOT / ("p24" + key + mode)
        metrics = audit(data.source, folder)
        rows = Snapshot.load(folder)
        reference = "plain" if mode == "full" else "23"
        stats: Counter[str] = Counter()
        for q, x, y in zip(data.questions, controls[reference], rows, strict=True):
            kind = "mc" if q.options else "tf"
            diff = difference(q, x, y)
            outcome = record(x.answer, y.answer, data.labels[q.id])
            stats[kind + ".correct"] += int(data.labels[q.id] == y.answer)
            stats[kind + "." + diff + "." + outcome] += 1
        print(key, mode, stats["mc.correct"], stats["tf.correct"], metrics["tokens"])
        result[mode] = {"reference": reference, "counts": stats, "tokens": metrics["tokens"]}
    return result


if __name__ == "__main__":
    save("effects", {k: evaluate(k) for k in ("dev", "practice")})
