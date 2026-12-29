import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.adaptive import lean_prompt, precise_prompt
from telco.focus import direct_prompt, grounded_prompt, trimmed_prompt
from telco.sweep import is_check

Builder = Callable[[ChallengeQuestion, list[SearchResult], int], Prompt]
BUILDERS: dict[str, Builder] = {
    "grounded": grounded_prompt,
    "precise": precise_prompt,
    "lean": lean_prompt,
    "direct": direct_prompt,
    "trimmed": trimmed_prompt,
}
FORMATS = ("mc", "tf")


def policy(rules: dict[str, str]) -> Builder:
    if set(rules) != set(FORMATS) or not set(rules.values()) <= set(BUILDERS):
        raise ValueError("Invalid prompt selection")
    mc, tf = (BUILDERS[rules[k]] for k in FORMATS)

    def dispatch(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        return (mc if q.options else tf)(q, hits, cap)

    dispatch.__name__ = f"mc_{rules['mc']}_tf_{rules['tf']}"
    return dispatch


@dataclass(frozen=True)
class Observation:
    key: str
    kind: str
    check: bool
    correct: bool
    tokens: int


@dataclass(frozen=True)
class Totals:
    n: int
    correct: int
    tokens: int


Report = dict[str, dict[str, dict[str, Totals]]]


def decide(runs: dict[str, list[Observation]]) -> tuple[dict[str, str], Report]:
    if not runs or not set(runs) <= set(BUILDERS):
        raise ValueError("Unknown experiments")
    report: Report = {}
    reference: dict[str, tuple[str, bool]] | None = None
    for name, rows in runs.items():
        ids = {r.key: (r.kind, r.check) for r in rows}
        if len(ids) != len(rows) or (reference is not None and reference != ids):
            raise ValueError("Unpaired cases")
        reference = ids
        report[name] = {}
        for split, flag in (("tuning", False), ("check", True), ("all", None)):
            result: dict[str, Totals] = {}
            for kind in FORMATS:
                group = [r for r in rows if r.kind == kind and (flag is None or flag == r.check)]
                if not group:
                    raise ValueError("Missing format")
                result[kind] = Totals(
                    len(group), sum(r.correct for r in group), sum(r.tokens for r in group)
                )
            report[name][split] = result

    def key(name: str, kind: str) -> tuple[int, int, bool, str]:
        s = report[name]["tuning"][kind]
        return (-s.correct, s.tokens, name != "grounded", name)

    choices = {k: min(runs, key=lambda name: key(name, k)) for k in FORMATS}
    return choices, report


def read(data: Path, run: Path) -> list[Observation]:
    cases = (run / "diagnostics/cases.jsonl").read_text().splitlines()
    sources = (data / "provenance.jsonl").read_text().splitlines()
    rows = []
    for line, source in zip(cases, sources, strict=True):
        case, ref = json.loads(line), json.loads(source)
        if case["id"] != ref["ID"] or not case["label"] or case["kind"] not in FORMATS:
            raise ValueError("Invalid labelled run")
        rows.append(
            Observation(
                case["id"],
                case["kind"],
                is_check(ref["spec"]),
                case["label"] == case["answer"],
                case["tokens"],
            )
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    for name in BUILDERS:
        parser.add_argument(
            "--" + name, type=Path, required=name in ("grounded", "precise", "lean")
        )
    args = parser.parse_args()
    choice, summary = decide(
        {n: read(args.data, getattr(args, n)) for n in BUILDERS if getattr(args, n)}
    )
    args.out.mkdir()
    (args.out / "policy.json").write_text(json.dumps(choice, indent=2) + "\n")
    (args.out / "prompts.json").write_text(json.dumps(summary, default=asdict, indent=2) + "\n")
    print(choice)
