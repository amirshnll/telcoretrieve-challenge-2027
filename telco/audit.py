import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

from open_telco_rag.challenge.check import check_submission
from open_telco_rag.challenge.questions import load_questions
from open_telco_rag.challenge.tokens import count_tokens


def audit(source: Path, folder: Path) -> dict[str, int | str]:
    submission = folder / "submission.csv"
    report = check_submission(submission, source)
    if not report.ok:
        raise ValueError(report.issues)
    questions = load_questions(source)
    journal = folder / "calls"
    calls = len(list(journal.glob("*.json")))
    if calls != len(questions):
        raise ValueError("Generator journal count differs from question count")
    trace = (folder / "trace.jsonl").read_text().splitlines()
    with submission.open(newline="") as file:
        for question, line, row in zip(questions, trace, csv.DictReader(file), strict=True):
            key = sha256(question.id.encode()).hexdigest()
            request = json.loads((journal / f"{key}.json").read_text())
            record = json.loads(line)
            text = row["input_prompt"]
            valid = (
                request["ID"] == record["id"] == row["ID"] == question.id
                and request["input_prompt"] == text == record["input_prompt"]
                and request["rendered"] == record["rendered"]
                and text in record["rendered"]
                and row["answer"] == record["answer"]
                and bool(row["answer"])
                and all(value in text for value in (question.question, *question.options.values()))
                and 0 < count_tokens(text) == record["tokens"] <= 4096
                and record["passages"] > 0
                and bool(record["evidence"])
                and all(doc.startswith("Rel-19/") for doc in record["evidence"])
            )
            if not valid:
                raise ValueError(f"Trace mismatch for {question.id}")
    return {
        "calls": calls,
        "rows": report.n_rows,
        "tokens": report.total_prompt_tokens,
        "submission_sha256": sha256(submission.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    result = audit(args.source, args.folder)
    (args.folder / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
