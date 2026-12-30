import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.audit import audit
from telco.audit15 import rows
from telco.audit17 import band, extras
from telco.candidates import Reference
from telco.contrast12 import peaks
from telco.diagnose import DATABASE, Dataset
from telco.eleven import keep
from telco.integrity13 import decode, evidence_status
from telco.phase16 import load_panel
from telco.reconcile import Snapshot, verify_prompt
from telco.reliability import records
from telco.runner import Builder
from telco.runner15 import Run
from telco.runner17 import plans, selected
from telco.semantic17 import Decision
from telco.seventeen import Policy, Search
from telco.sixteen import Policy as Anchor
from telco.thirteen import Policy as Focus
from telco.trial11 import errors
from telco.validation import Result, compare, describe, intervals, read
from telco.verification13 import schema
from telco.verify14 import details, validate_log
from telco.verify15 import check_replay
from telco.verify16 import Panel, Summary, drift_counts, subset, write

BASE = ("13", "16")
PHASES = (*BASE, "17")


def adjust(values: list[float]) -> list[float]:
    if len(values) != 2 or not all(0 <= x <= 1 for x in values):
        raise ValueError("Invalid comparisons")
    low = min(values)
    return [min(1.0, max(2 * low, x)) for x in values]


def transitions(group: Panel) -> dict[str, int]:
    if set(group) != set(PHASES):
        raise ValueError("Incomplete panel")
    a, b, c = (group[k] for k in PHASES)
    x, y = compare(a, c), compare(b, c)
    cases = [k.correct for i, j, k in zip(a, b, c, strict=True) if i.correct and not j.correct]
    return {"recoverable": len(cases), "restored": sum(cases), "lost13": x.lost, "lost16": y.lost}


def summarize(group: Panel) -> Summary:
    transitions(group)
    return {
        p: {**asdict(describe(g)), **errors(g), "mean_tokens": mean(x.tokens for x in g)}
        for p, g in group.items()
    }


def partition(group: Panel, labels: list[str]) -> dict[str, Summary]:
    return {k: summarize(subset(group, [v == k for v in labels])) for k in sorted(set(labels))}


def contrasts(group: Panel) -> Summary:
    transitions(group)
    pairs = [compare(group[p], group["17"]) for p in BASE]
    corrected = adjust([x.p_exact for x in pairs])
    return {
        p: {
            "gained": x.gained,
            "lost": x.lost,
            "changed": x.changed,
            "accuracy_pp": x.accuracy_pp,
            "score_delta": x.new.score - x.old.score,
            "tokens_delta": x.new.tokens - x.old.tokens,
            "exact": x.p_exact,
            "holm": a,
            "ci95": intervals(group[p], group["17"]),
        }
        for p, x, a in zip(BASE, pairs, corrected, strict=True)
    }


def ensure_equal(drift: dict[str, object], old: str, new: str) -> None:
    if not old or old != new or any(drift[k] != 0 for k in ("answers", "prompts", "retrieval")):
        raise ValueError("Output changed")


@dataclass(frozen=True)
class Recorded:
    mode: str
    event: dict[str, object]

    def __call__(self, q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        name, p = Policy(self.mode).choose(q, hits, cap, Decision.read(self.event))
        if self.event["route"] != name:
            raise ValueError("Different route")
        return p


def inspect(root: Path, run: Run, data: Dataset) -> tuple[dict[str, object], list[str]]:
    folder = root / run.name
    meta = json.loads((folder / "metrics.json").read_text())
    measured = audit(data.source, folder)
    schema(
        len(data.questions),
        int(measured["calls"]),
        meta["empty_answers"],
        meta["questions_sha256"],
        data.checksums["questions"],
    )
    if run.mode != meta["mode"] or run.old != meta["source_run"]:
        raise ValueError("Run drift")
    snaps = Snapshot.load(folder)
    original = Snapshot.load(root / run.old) if run.old else snaps
    journal = [json.loads(line) for line in (folder / "routes.jsonl").read_text().splitlines()]
    validate_log(
        [q.id for q in data.questions],
        [r["id"] for r in journal],
        [r["visible"] for r in journal],
        [len(s.ids) for s in snaps],
    )
    if len(records(folder)) != len(snaps):
        raise ValueError("Missing confidences")
    counts = []
    for q, s, prior, r in zip(data.questions, snaps, original, journal, strict=True):
        old = [SearchResult(t, 0, {}, d) for t, d in zip(prior.texts, prior.ids, strict=True)]
        if run.name in {"p17ref17", "p17alt17"}:

            def saved(text: str, values: list[SearchResult] = old) -> list[SearchResult]:
                return values

            expected = Search(saved, DATABASE)(q.question)
            actual = [SearchResult(t, 0, {}, d) for t, d in zip(s.texts, s.ids, strict=True)]
            if [(h.doc_id, h.text) for h in expected] != [(h.doc_id, h.text) for h in actual]:
                raise ValueError("Wrong supplements")
        else:
            length = len(keep(Reference.parse(q.question).stem, old)) if run.trim else len(old)
            check_replay(prior, s, length, run.name == "p17repeat")
        counts.append(verify_prompt(q, s, Recorded(run.mode, r)))
    return {
        "audit": measured,
        "metrics": meta,
        "peaks": peaks(folder),
        "peak_context": max(counts),
        "intents": Counter(r["intent"] for r in journal),
    }, [str(r["route"]) for r in journal]


def corrected(data: Dataset, folder: Path) -> list[Result]:
    bank = data.source.parent
    obs = read(data, folder)
    snaps = Snapshot.load(folder)
    if bank.name == "p13blind":
        pairs = json.loads((bank / "pairs.json").read_text())
        return [
            evidence_status(x, s, [v.fact for v in decode(refs)], q.question)
            for x, s, refs, q in zip(obs, snaps, pairs, data.questions, strict=True)
        ]
    if bank.name not in {"p17blind", "p17rewrite"}:
        return obs
    return [
        evidence_status(x, s, [v.fact, f] if f else [], q.question)
        for x, s, v, f, q in zip(obs, snaps, rows(bank), extras(bank), data.questions, strict=True)
    ]


def validate(root: Path, batch: str, run: Run) -> dict[str, object]:
    data = Dataset.load(root / run.bank if run.bank else root.parent / "data/Test.csv")
    info, tags = inspect(root, run, data)
    result: dict[str, object] = {"runs": {"17": info}, "routes": Counter(tags)}
    current = Snapshot.load(root / run.name)
    if batch in {"dev", "ablation"}:
        result.update(rows=corrected(data, root / run.name), case_routes=tags)
        return result
    if batch in {"repeat", "live"}:
        original = root / "p17ref17"
        diff = drift_counts(Snapshot.load(original), current)
        old = audit(data.source, original)
        new = audit(data.source, root / run.name)
        ensure_equal(diff, str(old["submission_sha256"]), str(new["submission_sha256"]))
        result.update(equal=True, drift=diff)
        return result
    panel: Panel = {}
    if batch in {"history", "early", "recent"}:
        name = run.name[3:]
        name = "primary" if name == "prev16" else name
        folder = root / "p16checks"
        cache = json.loads((folder / (name + ".json")).read_text())
        if audit(data.source, root / run.old) != cache["runs"]["16"]["audit"]:
            raise ValueError("Changed historical data")
        historical = load_panel(folder, name)
        panel = {p: historical[p] for p in BASE}
    else:
        prefix = "p17alt" if batch == "paired" else "p17ref"
        runs = {"17": info}
        drift = {}
        builders: list[Builder] = [Focus("focus"), Anchor("anchor")]
        for k, builder in zip(BASE, builders, strict=True):
            ref = "p" + k + "public" if batch == "official" else prefix + k
            runs[k] = details(root, ref, data, builder)
            drift[k] = drift_counts(Snapshot.load(root / ref), current)
            if batch != "official":
                panel[k] = corrected(data, root / ref)
        result.update(runs=runs, drift=drift)
        if batch == "official":
            if data.labels or any(
                json.loads((root / f"p{k}public/metrics.json").read_text())["accuracy"] is not None
                for k in PHASES
            ):
                raise ValueError("Unexpected labels")
            return result
        strata = json.loads((root / run.bank / "strata.json").read_text())
        prior = json.loads((root / run.bank / "prior.json").read_text())
    panel["17"] = corrected(data, root / run.name)
    result.update(
        rows=panel,
        case_routes=tags,
        summary=summarize(panel),
        transitions=transitions(panel),
        formats=partition(panel, [x.kind for x in panel["17"]]),
    )
    if batch in {"primary", "paired"}:
        result.update(
            tests=contrasts(panel),
            strata=partition(panel, strata),
            exposure=partition(panel, [band(n) for n in prior]),
            non_reference=summarize(subset(panel, [x != "reference" for x in strata])),
            by_route=partition(panel, tags),
            sizes=partition(panel, [str(len(q.options)) for q in data.questions]),
        )
    return result


if __name__ == "__main__":
    root = Path("../runs")
    out = root / "p17checks"
    out.mkdir(exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("batches", nargs="+")
    for batch in parser.parse_args().batches:
        for run in plans(batch, selected(root)):
            key = (
                batch
                if batch in {"primary", "paired", "official", "repeat", "live"}
                else run.name[3:]
            )
            write(out, key, validate(root, batch, run))
