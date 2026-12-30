import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.types import SearchResult

from telco.audit20 import LABELS, view
from telco.candidate19 import Candidate
from telco.claim20 import split_claim
from telco.diagnose import Dataset
from telco.eighteen import Policy as Previous
from telco.nineteen import Policy
from telco.precision19 import Precision
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.reserve19 import Balanced
from telco.runner import DATA
from telco.runner15 import Run
from telco.study19 import values
from telco.verify19 import alignment, inspect


@dataclass(frozen=True)
class Origin(Policy):
    def __post_init__(self) -> None:
        if self.mode != "align":
            raise ValueError("Invalid reference")

    def choose(
        self, q: ChallengeQuestion, hits: list[SearchResult], cap: int
    ) -> tuple[str, Prompt]:
        return Previous("align").choose(q, hits, cap)


def plan(root: Path, label: str) -> tuple[Policy, Run]:
    options: dict[str, Policy] = {
        "18a": Origin("align"),
        "19b": Balanced("careful"),
        "19c": Precision("medium"),
    }
    if label not in LABELS:
        raise ValueError("Unexpected version")
    strategy = (
        options[label]
        if label in options
        else view(root, {"20a": "p20", "20b": "b20", "20c": "c20"}[label]).strategy
    )
    return strategy, Run(
        "p20confirm", "" if label == "18a" else "p20final18a", "p20final" + label, strategy.mode
    )


def cohort(mc: list[bool], mask: set[int]) -> list[str]:
    if any(i < 0 or i >= len(mc) or mc[i] for i in mask):
        raise ValueError("Invalid mask")
    return ["mc" if q else "negated" if i in mask else "positive_form" for i, q in enumerate(mc)]


def verify(root: Path) -> None:
    bank = root / "p20confirm"
    data = Dataset.load(bank)
    questions = data.questions
    mask = set(json.loads((bank / "mask.json").read_text()))
    if (
        len(mask) != 50
        or len(questions) != 200
        or mask != {i for i, q in enumerate(questions) if split_claim(q.question)[1]}
    ):
        raise ValueError("Mask mismatch")
    groups = cohort([bool(q.options) for q in questions], mask)
    reference = Snapshot.load(root / "p20final18a")
    meta = {}
    results = {}
    for label in LABELS:
        strategy, job = plan(root, label)
        meta[label] = inspect(root, job, data, strategy)
        alignment(reference, Snapshot.load(root / job.name))
        group = values(data, root / job.name)
        results[label] = [asdict(x) for x in group]
        print(label, sum(x.correct for x in group), flush=True)
    (root / "p20verified.json").write_text(
        json.dumps({"rows": results, "cohort": groups, "audit": meta}, indent=2, allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    root = Path("../runs")
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", nargs="+")
    tasks = parser.parse_args().tasks
    if tasks == ["verify"]:
        verify(root)
    else:
        set_all_seeds(1234)
        model = Meter.load(DATA / "gemma", "cuda:0")
        for label in tasks:
            strategy, job = plan(root, label)
            Candidate(root, strategy).evaluate(job, model)
