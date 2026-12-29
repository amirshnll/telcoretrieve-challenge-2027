import json
from dataclasses import replace
from pathlib import Path
from typing import TypeAlias

from telco.audit import audit
from telco.audit11 import paired_body, sources
from telco.balanced import prompt
from telco.candidates import Reference
from telco.diagnose import Dataset
from telco.eleven import matched, policy
from telco.evidence11 import narrow
from telco.reconcile import Snapshot, verify_prompt
from telco.relations import secondary
from telco.stability import score_ceiling
from telco.tenth import select
from telco.trial11 import errors
from telco.validation import Paired, Result, compare, intervals, read

Triple: TypeAlias = tuple[list[Result], list[Result], list[Result]]
PHASES = ("9", "10", "11")
CASES = {
    "primary": ("p11set/blind", "p11blind9", "p11blind10", "p11blind11"),
    "multi": ("p11multi", "p11multi9", "p11multi10", "p11multi11"),
    "old120": ("p10set/blind", "p10oldblind", "p10blind", "p11old120"),
    "old80": ("p10set/reserve", "p10oldreserve", "p10reserve", "p11old80"),
    "prev9": ("p9set/natural", "p9natural9", "p10prev9", "p11prev9"),
    "rewrite": ("p7pairs/rewrite", "p9rewrite", "p10rewrite", "p11rewrite"),
    "probes": ("p10probes", "p10challenge9", "p10challenge10", "p11probes"),
    "official": ("../data/Test.csv", "p9public", "p10public", "p11public"),
}


def effective(x: Result, n: int) -> Result:
    stage = x.outcome
    if not x.correct and not x.retained and x.support > n:
        stage = "retrieval"
    return replace(
        x,
        rank=x.rank if x.rank <= n else 0,
        support=x.support if x.support <= n else 0,
        outcome=stage,
    )


def compare_three(triple: Triple) -> dict[str, Paired]:
    return {
        phase: compare(rows, triple[2]) for phase, rows in zip(("9", "10"), triple[:2], strict=True)
    }


def report_slice(triple: Triple, keys: set[str]) -> dict[str, Paired]:
    if not keys or not keys <= {x.key for x in triple[0]}:
        raise ValueError("Invalid group")
    a, b, c = [[x for x in rows if x.key in keys] for rows in triple]
    return compare_three((a, b, c))


def verify_summary(n: int, calls: int, empty: int, accuracy: float | None) -> None:
    if n <= 0 or n != calls or empty or accuracy is not None:
        raise ValueError("Invalid official measurements")


def replayed(name: str, phase: str) -> bool:
    if phase == "9":
        return False
    if phase == "10":
        return name in {"multi", "prev9"}
    return name not in {"primary", "multi", "official"}


def cutoff(name: str, phase: str, question: str, count: int) -> int:
    stem = Reference.parse(question).stem
    if replayed(name, phase) and (
        (phase == "10" and not secondary(stem)) or (phase == "11" and narrow(stem))
    ):
        return min(count, 5)
    return count


def read_group(root: Path, name: str) -> Triple:
    bank, *runs = CASES[name]
    data = Dataset.load(root / bank)
    groups = []
    for phase, run in zip(PHASES, runs, strict=True):
        original = read(data, root / run)
        rows = [
            effective(x, cutoff(name, phase, q.question, len(s.ids)))
            for x, q, s in zip(original, data.questions, Snapshot.load(root / run), strict=True)
        ]
        groups.append(rows)
    a, b, c = groups
    return a, b, c


def summarize(triple: Triple) -> dict[str, object]:
    pairs = compare_three(triple)
    result: dict[str, object] = {
        "paired": pairs,
        "binary": {p: errors(rows) for p, rows in zip(PHASES, triple, strict=True)},
        "bootstrap95": {
            p: intervals(rows, triple[2]) for p, rows in zip(("9", "10"), triple[:2], strict=True)
        },
        "ceiling": score_ceiling(triple[2]),
    }
    for kind in ("mc", "tf"):
        keys = {x.key for x in triple[0] if x.kind == kind}
        if keys:
            result[kind] = report_slice(triple, keys)
    return result


def verify_runs(root: Path, name: str, mode: str) -> dict[str, object]:
    bank, *runs = CASES[name]
    data = Dataset.load(root / bank)
    out: dict[str, object] = {}
    original = Snapshot.load(root / runs[0])
    policies = [prompt, select(42), matched(mode) if replayed(name, "11") else policy(mode)]
    for phase, run, builder in zip(PHASES, runs, policies, strict=True):
        folder = root / run
        stats = json.loads((folder / "metrics.json").read_text())
        record = audit(data.source, folder)
        if stats["questions_sha256"] != data.checksums["questions"] or stats["empty_answers"]:
            raise ValueError("Different tasks")
        if name == "official":
            if data.labels:
                raise ValueError("Unexpected labels")
            verify_summary(
                len(original), int(str(record["calls"])), stats["empty_answers"], stats["accuracy"]
            )
        peak = changes = answers = extra = prefix = both = retained = 0
        pairs = sources(root / bank) if name == "multi" else []
        for i, (q, x, y) in enumerate(
            zip(data.questions, original, Snapshot.load(folder), strict=True)
        ):
            peak = max(peak, verify_prompt(q, y, builder))
            prefix += int(x.ids[:5] != y.ids[:5] or x.texts[:5] != y.texts[:5])
            if replayed(name, phase) and (x.ids != y.ids or x.texts != y.texts):
                raise ValueError("Ranked evidence drift")
            changes += int(x.prompt != y.prompt)
            answers += int(x.answer != y.answer)
            n = cutoff(name, phase, q.question, len(y.ids))
            extra += int(n > 5)
            if pairs:
                a, b = pairs[i]
                both += int(paired_body(a, b, "\n".join(y.texts[:n])))
                body = y.prompt.partition("Passages:\n")[2].rpartition(
                    "\n\nQuestion: " + q.question
                )[0]
                retained += int(paired_body(a, b, body))
        out[phase] = {
            "metrics": stats,
            "audit": record,
            "replay": replayed(name, phase),
            "peak_context": peak,
            "prefix_mismatch": prefix,
            "supplemented": extra,
            "prompt_changes_vs9": changes,
            "answer_changes_vs9": answers,
            "both_retrieved": both if pairs else None,
            "both_retained": retained if pairs else None,
        }
    return out
