import argparse
import csv
import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Self

from matplotlib import pyplot as plt
from open_telco_rag.challenge.questions import ChallengeQuestion, load_questions

from telco.audit import audit
from telco.diagnostics import ERRORS, Case, Evidence, Stats, paired, summarize
from telco.documents import Documents

DATABASE = Path(__file__).resolve().parents[2] / "data/db/chroma.sqlite3"


@dataclass(frozen=True)
class Dataset:
    source: Path
    questions: list[ChallengeQuestion]
    labels: dict[str, str]
    references: dict[str, Evidence]
    checksums: dict[str, str]

    @classmethod
    def load(cls, source: Path, labels: Path | None = None, provenance: Path | None = None) -> Self:
        if source.is_dir():
            if labels is None and (source / "answers.csv").is_file():
                labels = source / "answers.csv"
            if provenance is None and (source / "provenance.jsonl").is_file():
                provenance = source / "provenance.jsonl"
            source = source / "questions.csv"
        questions = load_questions(source)
        keys = {q.id for q in questions}
        answers: dict[str, str] = {}
        references: dict[str, Evidence] = {}
        if labels:
            with labels.open(newline="", encoding="utf-8-sig") as file:
                for row in csv.DictReader(file):
                    if row["ID"] in answers:
                        raise ValueError("Duplicate reference ID")
                    answers[row["ID"]] = row["answer"].strip().upper()
            if set(answers) != keys or any(
                answers[q.id] not in (tuple(q.options) or ("TRUE", "FALSE")) for q in questions
            ):
                raise ValueError("Invalid answer key or different question IDs")
        if provenance:
            for line in provenance.read_text().splitlines():
                record = json.loads(line)
                key = record["ID"]
                if key not in keys or key in references:
                    raise ValueError("Unexpected or duplicate evidence ID")
                references[key] = Evidence(record["doc"], record["evidence"])
        checksums = {
            name: sha256(path.read_bytes()).hexdigest()
            for name, path in (
                ("questions", source),
                ("answers", labels),
                ("provenance", provenance),
            )
            if path
        }
        return cls(source, questions, answers, references, checksums)

    def cases(self, folder: Path, database: Path | None) -> list[Case]:
        metadata = folder / "metrics.json"
        if (
            metadata.is_file()
            and json.loads(metadata.read_text())["questions_sha256"] != self.checksums["questions"]
        ):
            raise ValueError("Question checksum mismatch")
        audit(self.source, folder)
        documents = None
        rows: list[Case] = []
        lines = (folder / "trace.jsonl").read_text().splitlines()
        for q, line in zip(self.questions, lines, strict=True):
            record = json.loads(line)
            reference = self.references.get(q.id)
            source_rank = None
            support_rank = None
            retained = None
            if reference:
                ids: list[str] = record["evidence"]
                texts: list[str | None]
                if "retrieved_texts" in record:
                    texts = record["retrieved_texts"]
                elif database and database.is_file():
                    documents = documents or Documents(database)
                    texts = documents.read(ids)
                else:
                    texts = [None] * len(ids)
                source_rank, support_rank, retained = reference.locate(
                    q.question, record["input_prompt"], ids, texts
                )
            rows.append(
                Case(
                    q.id,
                    "mc" if q.options else "tf",
                    record["answer"],
                    self.labels.get(q.id),
                    record["tokens"],
                    record.get("search_s"),
                    record.get("generation_s"),
                    source_rank,
                    support_rank,
                    retained,
                )
            )
        return rows


def plot(groups: dict[str, Stats], name: str, destination: Path) -> None:
    navy, teal = "#15304D", "#007C76"
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    fig.subplots_adjust(left=0.055, right=0.98, top=0.72, bottom=0.24, wspace=0.31)
    fig.text(0.04, 0.87, f"TelcoRetrieve   /   {name}", fontsize=18, weight="bold", color=navy)
    fig.text(0.04, 0.79, "Question format and evidence audit", fontsize=11, color=navy)
    keys = [key for key in ("mc", "tf") if groups[key]["count"]]
    titles = {"mc": "Multiple choice", "tf": "True / false"}
    for index, (title, values) in enumerate(
        (
            ("Accuracy (%)", [groups[k]["accuracy_pct"] for k in keys]),
            ("Mean prompt tokens", [groups[k]["mean_tokens"] for k in keys]),
        )
    ):
        ax = axes[index]
        ax.set_title(title, color=navy, loc="left")
        if all(v is None for v in values):
            ax.text(0.5, 0.5, "No answer key", ha="center", color=navy)
            ax.set_xticks([])
        else:
            bars = ax.bar(
                [titles[k] for k in keys], [v or 0 for v in values], color=[navy, teal], width=0.55
            )
            ax.bar_label(bars, fmt="%.2f", padding=5)
            ax.set_ylim(0, 115 if index == 0 else max(v or 0 for v in values) * 1.25)
    ax = axes[2]
    ax.set_title("Likely error stage (count)", color=navy, loc="left")
    if groups["all"]["errors"] is None:
        ax.text(0.5, 0.5, "No answer key", ha="center", color=navy)
        ax.set_xticks([])
    else:
        offset = [0] * len(keys)
        for stage, color in zip(ERRORS, ["#215C94", "#E4A244", "#C4574F", "#8C98A6"], strict=True):
            heights = [groups[k]["error_count"][stage.value] or 0 for k in keys]
            bars = ax.bar(
                [titles[k] for k in keys],
                heights,
                bottom=offset,
                width=0.55,
                color=color,
                label=stage.title(),
            )
            ax.bar_label(
                bars,
                labels=[str(h) if h else "" for h in heights],
                label_type="center",
                color="white",
                weight="bold",
            )
            offset = [a + b for a, b in zip(offset, heights, strict=True)]
        ax.legend(
            ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False, fontsize=9
        )
    for ax in axes:
        ax.tick_params(length=0, labelleft=False)
        ax.spines[:].set_visible(False)
    fig.text(
        0.04,
        0.06,
        "Evidence matching is a diagnostic proxy. A paraphrase may also support an answer.",
        color=navy,
        fontsize=9,
    )
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def diagnose(
    data: Dataset,
    run: Path,
    output: Path,
    *,
    previous: Path | None = None,
    database: Path | None = DATABASE,
) -> None:
    cases = data.cases(run, database)
    groups = summarize(cases)
    report: dict[str, object] = {
        "schema_version": 1,
        "run": run.name,
        "sha256": data.checksums,
        "groups": groups,
    }
    if previous:
        report["previous"] = previous.name
        report["vs_previous"] = paired(data.cases(previous, database), cases)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cases.jsonl").open("w") as file:
        for case, q in zip(cases, data.questions, strict=True):
            ref = data.references.get(case.id)
            print(
                json.dumps(
                    {
                        **asdict(case),
                        "outcome": case.outcome.value,
                        "question": q.question,
                        "options": q.options,
                        "reference": asdict(ref) if ref else None,
                    }
                ),
                file=file,
            )
    plot(groups, run.name, output / "breakdown.png")
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Diagnose an audited run without inference")
    parser.add_argument("data", type=Path, help="Dataset directory or question CSV")
    parser.add_argument("run", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--provenance", type=Path)
    parser.add_argument("--database", type=Path, default=DATABASE)
    args = parser.parse_args()
    destination = args.output or args.run / "diagnostics"
    diagnose(
        Dataset.load(args.data, args.labels, args.provenance),
        args.run,
        destination,
        previous=args.previous,
        database=args.database,
    )
    print(destination / "summary.json")
