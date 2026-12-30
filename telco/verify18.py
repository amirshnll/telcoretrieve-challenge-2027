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
from telco.diagnose import DATABASE, Dataset
from telco.eighteen import Policy
from telco.integrity13 import evidence_status
from telco.phase14 import impact
from telco.phase17 import Checks
from telco.reconcile import Snapshot
from telco.reliability import calibrate, records
from telco.runner15 import Run
from telco.runner18 import plans, selected
from telco.seventeen import Search
from telco.sixteen import Policy as Anchor
from telco.trial11 import errors
from telco.validation import Result, compare, describe, intervals, read
from telco.verify14 import details, validate_log
from telco.verify15 import check_replay
from telco.verify16 import Panel, Summary, drift_counts, subset, write
from telco.verify17 import adjust, corrected, ensure_equal

BASE = ("16", "17s")
PHASES = (*BASE, "18")


def summarize(group: Panel) -> Summary:
    if set(group) != set(PHASES):
        raise ValueError("Incomplete panel")
    result = {}
    for p, g in group.items():
        compare(g, group["18"])
        result[p] = {**asdict(describe(g)), **errors(g), "mean_tokens": mean(x.tokens for x in g)}
    return result


def partition(group: Panel, labels: list[str]) -> dict[str, Summary]:
    if len(labels) != len(group["18"]):
        raise ValueError("Incorrect grouping")
    return {k: summarize(subset(group, [x == k for x in labels])) for k in sorted(set(labels))}


def contrast(group: Panel) -> Summary:
    summarize(group)
    target = group["18"]
    stats = [impact(group[p], target) for p in BASE]
    holm = adjust([float(v["exact"]) for v in stats])
    return {
        p: {**v, "holm": a, "ci95": intervals(group[p], target)}
        for p, v, a in zip(BASE, stats, holm, strict=True)
    }


def compare_routes(actual: str, expected: str) -> None:
    if actual != expected:
        raise ValueError("Changed routing")


def verify_metadata(run: Run, old: str, mode: str) -> None:
    if (run.mode, run.old) != (mode, old):
        raise ValueError("Changed run")


@dataclass
class Recorder:
    policy: Policy
    routes: list[str]

    def __call__(self, q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        tag, prompt = self.policy.choose(q, hits, cap)
        self.routes.append(tag)
        return prompt


def inspect(root: Path, run: Run, data: Dataset) -> tuple[dict[str, object], list[str]]:
    folder = root / run.name
    meta = json.loads((folder / "metrics.json").read_text())
    verify_metadata(run, meta["source_run"], meta["mode"])
    builder = Recorder(Policy(run.mode), [])
    info = details(root, run.name, data, builder)
    snapshots = Snapshot.load(folder)
    journal = [json.loads(line) for line in (folder / "routes.jsonl").read_text().splitlines()]
    validate_log(
        [q.id for q in data.questions],
        [r["id"] for r in journal],
        [r["visible"] for r in journal],
        [len(s.ids) for s in snapshots],
    )
    if len(records(folder)) != len(snapshots):
        raise ValueError("Incomplete predictions")
    for route, r in zip(builder.routes, journal, strict=True):
        compare_routes(route, r["route"])
    if run.old:
        source = Snapshot.load(root / run.old)
        for q, a, b in zip(data.questions, source, snapshots, strict=True):
            if run.name in {"p18ref17s", "p18alt17s"}:

                def saved(text: str, ref: Snapshot = a) -> list[SearchResult]:
                    return [
                        SearchResult(t, 0, {}, d) for t, d in zip(ref.texts, ref.ids, strict=True)
                    ]

                expected = Search(saved, DATABASE)(q.question)
                if [(h.doc_id, h.text) for h in expected] != list(zip(b.ids, b.texts, strict=True)):
                    raise ValueError("Unexpected supplement")
            else:
                check_replay(a, b, len(a.ids), run.name == "p18repeat")
    return info, builder.routes


def outcomes(data: Dataset, folder: Path) -> list[Result]:
    bank = data.source.parent
    if bank.name not in {"p18blind", "p18rewrite"}:
        return corrected(data, folder)
    return [
        evidence_status(x, s, [v.fact, f] if f else [], q.question)
        for x, s, v, f, q in zip(
            read(data, folder),
            Snapshot.load(folder),
            rows(bank),
            extras(bank),
            data.questions,
            strict=True,
        )
    ]


def summary(group: Panel, tags: list[str]) -> dict[str, object]:
    return {
        "rows": group,
        "summary": summarize(group),
        "routes": Counter(tags),
        "formats": partition(group, [x.kind for x in group["18"]]),
        "case_routes": tags,
        "change": {p: impact(group[p], group["18"]) for p in BASE},
    }


def fresh(root: Path, batch: str, mode: str) -> dict[str, object]:
    live = batch == "official"
    a, b = (plans(t, mode)[0] for t in ("control", "official")) if live else plans(batch, mode)
    data = Dataset.load(root.parent / "data/Test.csv" if live else root / a.bank)
    ref = "p16public" if live else a.old
    runs = {"16": details(root, ref, data, Anchor("anchor"))}
    runs["17s"], old = inspect(root, a, data)
    runs["18"], tags = inspect(root, b, data)
    paths = {"16": root / ref, "17s": root / a.name, "18": root / b.name}
    snaps = {k: Snapshot.load(path) for k, path in paths.items()}
    drift = {p: drift_counts(snaps[p], snaps["18"]) for p in BASE}
    result: dict[str, object] = {
        "runs": runs,
        "drift": drift,
        "routes": Counter(tags),
        "stable_routes": Counter(old),
    }
    if live:
        if data.labels or any(
            json.loads((path / "metrics.json").read_text())["accuracy"] is not None
            for path in paths.values()
        ):
            raise ValueError("Unexpected labels")
        return result
    panel = {k: outcomes(data, path) for k, path in paths.items()}
    strata = json.loads((root / a.bank / "strata.json").read_text())
    prior = json.loads((root / a.bank / "prior.json").read_text())
    result.update(summary(panel, tags))
    result.update(
        tests=contrast(panel),
        strata=partition(panel, strata),
        exposure=partition(panel, [band(n) for n in prior]),
        by_route=partition(panel, tags),
        sizes=partition(panel, [str(len(q.options)) for q in data.questions]),
        calibration={
            p: calibrate(records(path), [x.correct for x in panel[p]]) for p, path in paths.items()
        },
    )
    return result


def validate(root: Path, batch: str, run: Run) -> dict[str, object]:
    data = Dataset.load(root / run.bank)
    info, tags = inspect(root, run, data)
    obj: dict[str, object] = {"run": info, "routes": Counter(tags)}
    if batch in ("repeat", "live"):
        a = root / "p18ref18"
        b = root / run.name
        drift = drift_counts(Snapshot.load(a), Snapshot.load(b))
        key = "submission_sha256"
        ensure_equal(drift, str(audit(data.source, a)[key]), str(audit(data.source, b)[key]))
        obj.update(equal=True, drift=drift)
        return obj
    current = outcomes(data, root / run.name)
    prior = Checks(root)
    if batch == "dev":
        first = run.bank == "p17blind"
        old = "stable" if first else "controlalt17"
        key = "primary" if first else "paired"
        ref = "p17ref16" if first else "p17alt16"
    else:
        key = run.name[3:]
        old = "control" + key
        ref = "p16ref16" if key == "prev16" else "p16" + key
    if (
        audit(data.source, root / run.old)
        != json.loads((prior.folder / (old + ".json")).read_text())["runs"]["17"]["audit"]
    ):
        raise ValueError("Changed stable control")
    stable = prior.single(old)
    earlier = prior.panel(key)["16"]
    if batch == "dev":
        details(root, run.old, data, Policy("stable"))
        expected = outcomes(data, root / ref)
        if earlier != expected:
            raise ValueError("Development drift")
    else:
        cache = "primary" if key == "prev16" else key
        expected_audit = json.loads((root / "p16checks" / (cache + ".json")).read_text())
        if audit(data.source, root / ref) != expected_audit["runs"]["16"]["audit"]:
            raise ValueError("Changed anchor")
    obj.update(summary({"16": earlier, "17s": stable, "18": current}, tags))
    if batch == "dev":
        strata = json.loads((root / run.bank / "strata.json").read_text())
        obj["strata"] = partition({"16": earlier, "17s": stable, "18": current}, strata)
    return obj


if __name__ == "__main__":
    root = Path("../runs")
    out = root / "p18checks"
    out.mkdir(exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("batches", nargs="+")
    for batch in parser.parse_args().batches:
        mode = "stable" if batch == "dev" else selected(root)
        if batch in ("main", "alt", "official"):
            write(out, batch, fresh(root, batch, mode))
        else:
            for run in plans(batch, mode):
                write(out, run.name[3:], validate(root, batch, run))
