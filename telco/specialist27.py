import json
from dataclasses import asdict, dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.types import SearchResult

from telco.mapping21 import Layout
from telco.policy27 import MODES, Policy
from telco.trial21 import ROOT
from telco.trial25 import Counts, Score
from telco.trial27 import locked as joint


@dataclass(frozen=True)
class Specialist(Policy):
    boolean: str

    def __post_init__(self) -> None:
        if self.mode not in MODES or self.boolean not in MODES:
            raise ValueError("Invalid format selector")

    def for_choice(self, mc: bool) -> Policy:
        return Policy(self.mode if mc else self.boolean)

    def decide(
        self, q: Question, evidence: list[SearchResult], cap: int
    ) -> tuple[Layout, Prompt, str]:
        return self.for_choice(bool(q.options)).decide(q, evidence, cap)


def choose(scores: list[Score]) -> Specialist:
    if tuple(x.mode for x in scores) != MODES:
        raise ValueError("Incomplete development scores")
    if any(
        not x.mc.valid() or not x.tf.valid() or min(x.first, x.second, x.public) <= 0
        for x in scores
    ):
        raise ValueError("Invalid score")

    def select(mc: bool) -> str:
        def counts(x: Score) -> Counts:
            return x.mc if mc else x.tf

        def rank(x: Score) -> tuple[int, int, int]:
            c = counts(x)
            return c.both, min(c.first, c.second), c.first + c.second

        eligible = [x for x in scores if x.public < 10000 and counts(x).retains(counts(scores[0]))]
        return max(eligible, key=rank).mode

    return Specialist(select(True), select(False))


def from_development() -> Specialist:
    joint()
    obj = json.loads((ROOT / "p27choice.json").read_text())
    scores = [
        Score(s["mode"], Counts(**s["mc"]), Counts(**s["tf"]), s["public"], s["first"], s["second"])
        for s in obj["trials"]
    ]
    result = choose(scores)
    for mode in {result.mode, result.boolean}:
        if obj["routes"].get(mode + ".parent") != 100:
            raise ValueError("Joint cost needs a fresh measurement")
    return result


def locked() -> Specialist:
    policy = from_development()
    if asdict(policy) != json.loads((ROOT / "p27specialist.json").read_text()):
        raise ValueError("Specialist drift")
    return policy


if __name__ == "__main__":
    selected = from_development()
    print(selected)
    with (ROOT / "p27specialist.json").open("x") as out:
        print(json.dumps(asdict(selected), indent=2), file=out)
