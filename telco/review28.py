import json
from collections import Counter
from dataclasses import asdict

from telco.aggregate28 import combine
from telco.audit28 import preservation
from telco.challenge28 import candidate
from telco.compare23 import paired
from telco.compare24 import paired_stats
from telco.compare28 import clustered
from telco.decision28 import decision
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.integrity26 import verify
from telco.order28 import OUT, save
from telco.reconcile import Snapshot
from telco.refit28 import locked
from telco.report28 import outcome, read
from telco.review import review
from telco.run28 import HISTORY, NAMES, panels
from telco.study19 import Panel, summary, values
from telco.trial21 import ROOT
from telco.validation import Result, compare
from telco.verify19 import hits


def join(panel: Panel, other: list[Result]) -> Panel:
    if "28s" in panel:
        raise ValueError("Duplicate comparison")
    for group in panel.values():
        compare(group, other)
    return {**panel, "28s": other}


def changes(panel: Panel) -> dict[str, dict[str, int | float]]:
    result: dict[str, dict[str, int | float]] = {}
    for k in panel:
        d = compare(panel[k], panel["28s"])
        result[k] = {"gained": d.gained, "lost": d.lost, "p": d.p_exact}
    return result


def evaluate(key: str, docs: Documents) -> Panel:
    bank, folders = panels(key)
    data = Dataset.load(ROOT / bank)
    path = ROOT / ("p28s" + key)
    policy = candidate()
    policy.verify(data.source, path)
    if not (path / "score.json").is_file():
        review(ROOT / bank, path)
    extra = values(data, path)
    result = join(read(key), extra)
    detail: Counter[str] = Counter()
    for i, (q, x, y) in enumerate(
        zip(data.questions, Snapshot.load(folders["27"]), Snapshot.load(path), strict=True)
    ):
        route = policy.decide(q, hits(y), 4096)[2]
        preservation(q, x, y, route)
        state, saved = outcome(result["27"][i], extra[i])
        detail[route + "." + state] += 1
        detail[route + ".tokens_saved"] += saved
    save(
        "secondary_" + key,
        {
            **summary(extra),
            "kinds": {k: summary([r for r in extra if r.kind == k]) for k in ("mc", "tf")},
            "effects": detail,
            "changes": changes(result),
            "integrity": verify(data, path, docs),
        },
    )
    return result


def stats(a: Panel, b: Panel) -> dict[str, object]:
    x, y = a["28s"], b["28s"]
    return {
        **paired(x, y),
        "kinds": {
            k: paired([r for r in x if r.kind == k], [r for r in y if r.kind == k])
            for k in ("mc", "tf")
        },
        "versus": {k: paired_stats(a[k], b[k], x, y) for k in NAMES},
        "family_bootstrap": clustered(a["27"], b["27"], x, y),
    }


def run() -> None:
    docs = Documents(DATABASE)
    keys = ("", "previous_", "older_", "earliest_")
    results = {}
    for key in ("original", "rewrite", *HISTORY):
        print(key, flush=True)
        results[key] = evaluate(key, docs)
    first, second = results["original"], results["rewrite"]
    public = json.loads((OUT / "secondary_public.json").read_text())
    gates = {}
    for k in NAMES:
        history = tuple(
            sum(r.correct for r in results[t]["28s"]) - sum(r.correct for r in results[t][k])
            for t in HISTORY
        )
        gate = decision(
            public["passed"] and locked().mode != "base",
            first[k],
            second[k],
            first["28s"],
            second["28s"],
            history,
        )
        gates[k] = {**asdict(gate), "passed": gate.passed()}
    x, y = (
        combine([results[p + key] for p in keys], (*NAMES, "28s"))
        for key in ("original", "rewrite")
    )
    save(
        "secondary_results",
        {
            "mode": candidate().mode,
            "eligible": locked().mode != "base",
            "gates": gates,
            "aggregate": stats(x, y),
            "banks": {
                p + "paired": stats(results[p + "original"], results[p + "rewrite"]) for p in keys
            },
        },
    )


if __name__ == "__main__":
    run()
