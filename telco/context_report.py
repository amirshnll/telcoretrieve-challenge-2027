import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

from matplotlib import pyplot as plt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.budget import compression, guarded
from telco.diagnose import Dataset
from telco.focus import direct_prompt
from telco.sweep import is_check


@dataclass(frozen=True)
class Sample:
    shell: tuple[str, str]
    total: int
    context: int


def unpack(prompt: str, question: str, budget: int) -> Sample:
    prefix, marker, remaining = prompt.partition("Passages:\n")
    evidence, separator, suffix = remaining.rpartition("\n\nQuestion: " + question)
    used = count_tokens(evidence)
    if not marker or not separator or not evidence.strip() or used > budget:
        raise ValueError("Malformed or excessive evidence")
    return Sample((prefix, suffix), count_tokens(prompt), used)


def project_cost(
    q: ChallengeQuestion, hits: list[SearchResult], baseline: str
) -> dict[str, Sample]:
    if direct_prompt(q, hits, 4096).input_prompt != baseline:
        raise ValueError(f"Different baseline for {q.id}")
    samples = {"direct": unpack(baseline, q.question, 4096)}
    for size in (100, 150, 200, 250):
        for factory in (compression, guarded):
            builder = factory(size)
            prompt = builder(q, hits, 4096)
            item = unpack(prompt.input_prompt, q.question, size)
            if item.shell != samples["direct"].shell or item.total != prompt.n_tokens:
                raise ValueError(f"Prompt drift for {q.id}")
            samples[builder.__name__] = item
    return samples


@dataclass(frozen=True)
class Entry:
    key: str
    kind: str
    check: bool
    correct: bool
    tokens: int
    context: int
    passages: int
    retained: bool
    topic: str = ""


@dataclass(frozen=True)
class Metrics:
    n: int
    correct: int
    accuracy: float
    gained: int
    lost: int
    delta_pp: float
    tokens: int
    mean_tokens: float
    mean_context: float
    max_context: int
    multiple: int
    retained: int
    score: float
    counts: dict[int, int]


def measure(old: list[Entry], new: list[Entry]) -> Metrics:
    if not old or len({r.key for r in new}) != len(new):
        raise ValueError("Missing or repeated question")
    gained = lost = 0
    for a, b in zip(old, new, strict=True):
        if (a.key, a.kind, a.check, a.topic) != (b.key, b.kind, b.check, b.topic):
            raise ValueError("Unpaired cases")
        gained += int(b.correct and not a.correct)
        lost += int(a.correct and not b.correct)
    n = len(new)
    correct = sum(b.correct for b in new)
    tokens = sum(b.tokens for b in new)
    score = 70 * correct / n + 30 * (850 * n) / (850 * n + tokens)
    return Metrics(
        n,
        correct,
        100 * correct / n,
        gained,
        lost,
        100 * (gained - lost) / n,
        tokens,
        tokens / n,
        mean(b.context for b in new),
        max(b.context for b in new),
        sum(b.passages > 1 for b in new),
        sum(b.retained for b in new),
        score,
        {k: sum(b.passages == k for b in new) for k in sorted({b.passages for b in new})},
    )


def choose(rows: dict[int, Metrics]) -> int:
    base = rows[0]
    eligible = [
        k
        for k, r in rows.items()
        if not k or (r.correct >= base.correct and r.tokens < base.tokens and r.score > base.score)
    ]
    return max(eligible, key=lambda k: (rows[k].score, -k))


def plot(rows: dict[int, Metrics], path: Path) -> None:
    navy, teal = "#183750", "#007A70"
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.9))
    fig.subplots_adjust(left=0.085, right=0.96, bottom=0.22, top=0.72, wspace=0.55)
    fig.text(0.04, 0.88, "Adaptive context compression", size=19, weight="bold", color=navy)
    fig.text(
        0.04,
        0.79,
        f"{rows[0].n} development questions   /   Identical retrieval and instructions   /  "
        " Budgets apply to evidence",
        size=11,
        color=navy,
    )
    for ax, title, values in zip(
        axes,
        ["Accuracy (%)", "Mean prompt tokens", "Local score"],
        [
            [r.accuracy for r in rows.values()],
            [r.mean_tokens for r in rows.values()],
            [r.score for r in rows.values()],
        ],
        strict=True,
    ):
        labels = [str(k) if k else "Direct" for k in rows]
        bars = ax.barh(labels, values, color=[teal if k else navy for k in rows], height=0.62)
        ax.bar_label(bars, fmt="%.2f", padding=5, color=navy)
        ax.set_xlim(0, max(values) * 1.25)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", color=navy)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.text(
        0.04,
        0.08,
        "Each run uses one generation per question. Full prompt tokens include the question,"
        " options and instructions.",
        color=navy,
        size=10,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


def read(data: Dataset, run: Path, control: Path, limit: int) -> list[Entry]:
    trace = (run / "trace.jsonl").read_text().splitlines()
    base = (control / "trace.jsonl").read_text().splitlines()
    refs = (data.source.parent / "provenance.jsonl").read_text().splitlines()
    cases = data.cases(run, None)
    name = json.loads((run / "metrics.json").read_text())["builder"]
    if limit and name not in (f"context_{limit}", f"guarded_{limit}"):
        raise ValueError("Unexpected compression mode")
    build = (
        (guarded(limit) if name.startswith("guarded_") else compression(limit))
        if limit
        else direct_prompt
    )
    rows = []
    for q, case, current, previous, source in zip(
        data.questions, cases, trace, base, refs, strict=True
    ):
        row, old, ref = json.loads(current), json.loads(previous), json.loads(source)
        if q.id != old["id"] or q.id != ref["ID"] or not case.label or case.retained is None:
            raise ValueError(f"Unverified question {q.id}")
        if any(row[k] != old[k] for k in ("evidence", "retrieved_texts")):
            raise ValueError(f"Retrieval changed for {q.id}")
        hits = [
            SearchResult(t, 0, {}, d)
            for t, d in zip(row["retrieved_texts"], row["evidence"], strict=True)
        ]
        expected = build(q, hits, 4096)
        if expected.input_prompt != row["input_prompt"] or expected.n_passages != row["passages"]:
            raise ValueError(f"Prompt mismatch at {q.id} in {run.name}")
        sample = unpack(row["input_prompt"], q.question, limit or 4096)
        if sample.shell != unpack(old["input_prompt"], q.question, 4096).shell:
            raise ValueError("Instruction drift")
        rows.append(
            Entry(
                q.id,
                case.kind,
                is_check(ref["spec"]),
                case.answer == case.label,
                sample.total,
                sample.context,
                expected.n_passages,
                case.retained,
                ref["kind"],
            )
        )
    return rows


def compare(source: Path, baseline: Path, prefix: Path, out: Path) -> None:
    data = Dataset.load(source)
    runs = {0: read(data, baseline, baseline, 0)}
    for size in (100, 150, 200, 250):
        run = prefix.with_name(prefix.name + str(size))
        runs[size] = read(data, run, baseline, size)
    report: dict[str, dict[int, Metrics]] = {}
    for name in ("all", "tuning", "check", "mc", "tf", "field", "quantity", "actor", "definition"):

        def group(entries: list[Entry], name: str = name) -> list[Entry]:
            return [
                r
                for r in entries
                if name in ("all", r.kind, r.topic, "check" if r.check else "tuning")
            ]

        old = group(runs[0])
        if not old:
            continue
        report[name] = {k: measure(old, group(v)) for k, v in runs.items()}
    chosen = choose(report["tuning"])
    out.mkdir()
    (out / "comparison.json").write_text(
        json.dumps({"selected_on_tuning": chosen, "groups": report}, default=asdict, indent=2)
        + "\n"
    )
    plot(report["all"], out / "comparison.png")
    print("Selected", chosen)
    for k, m in report["all"].items():
        print(k, m)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    compare(args.data, args.baseline, args.prefix, args.out)
