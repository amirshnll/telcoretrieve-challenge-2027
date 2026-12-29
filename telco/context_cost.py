import argparse
import json
from pathlib import Path
from statistics import mean

from open_telco_rag.challenge.questions import load_questions
from open_telco_rag.types import SearchResult

from telco.audit import audit
from telco.context_report import Sample, project_cost


def costs(source: Path, run: Path, path: Path) -> None:
    audit(source, run)
    samples: dict[str, list[Sample]] = {}
    trace = (run / "trace.jsonl").read_text().splitlines()
    for q, line in zip(load_questions(source), trace, strict=True):
        row = json.loads(line)
        hits = [
            SearchResult(t, 0, {}, d)
            for t, d in zip(row["retrieved_texts"], row["evidence"], strict=True)
        ]
        for name, entry in project_cost(q, hits, row["input_prompt"]).items():
            samples.setdefault(name, []).append(entry)
    report = {
        k: {
            "n": len(v),
            "tokens": sum(s.total for s in v),
            "mean_tokens": mean(s.total for s in v),
            "max_tokens": max(s.total for s in v),
            "mean_context": mean(s.context for s in v),
            "max_context": max(s.context for s in v),
        }
        for k, v in samples.items()
    }
    with path.open("x") as stream:
        print(
            json.dumps({"mode": "prompt_only", "source": run.name, "runs": report}, indent=2),
            file=stream,
        )
    for k, item in report.items():
        print(k, item["mean_tokens"], item["max_context"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    costs(args.source, args.run, args.out)
