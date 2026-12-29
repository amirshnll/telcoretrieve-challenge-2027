import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.types import SearchResult

from telco.audit import audit
from telco.diagnose import DATABASE, Dataset
from telco.fifteen import Policy, gate
from telco.language14 import parse
from telco.monitor import Monitor, plot
from telco.reliability import Meter
from telco.replay import Replay
from telco.review import review
from telco.runner import DATA, Experiment
from telco.thirteen import Policy as Previous
from telco.validation import compare, read
from telco.verify14 import details
from telco.verify15 import selected


@dataclass(frozen=True)
class Conservative:
    mode: str

    def __call__(self, q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        if gate(parse(q.question).stem) != "open":
            return Previous("focus")(q, hits, cap)
        return Policy(self.mode)(q, hits, cap)


def run(root: Path, model: Meter, bank: str, source: str, name: str) -> dict[str, object]:
    data = Dataset.load(root / bank)
    audit(data.source, root / source)
    out = root / ("p15guard" + name)
    out.mkdir()
    search = Replay(DATABASE, root / source / "trace.jsonl", data.source)
    builder = Conservative(selected(root))
    set_all_seeds(1234)
    model.journal = out / "confidence.jsonl"
    start = perf_counter()
    with Monitor(out):
        metrics = Experiment(search, model, builder).evaluate(data.source, out, None)
    metrics.update(
        seconds=perf_counter() - start,
        source_run=source,
        seed=1234,
        engine="Meter",
        retriever="Replay",
    )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    lines = [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]
    plot(out, [x["tokens"] for x in lines], [x["generation_s"] for x in lines])
    review(root / bank, out)
    result = details(root, out.name, data, builder)
    pair = compare(read(data, root / source), read(data, out))
    print(name, pair.old.correct, pair.new.correct, flush=True)
    return {"run": result, "vs_frozen": asdict(pair)}


if __name__ == "__main__":
    root = Path("../runs")
    model = Meter.load(DATA / "gemma", "cuda:0")
    result = {
        name: run(root, model, bank, source, name)
        for bank, source, name in (
            ("p12blind", "p15prev12", "12"),
            ("p13blind", "p15prev13", "13"),
            ("p14blind", "p15prev14", "14"),
            ("p15blind", "p15ref15", "15"),
        )
    }
    (root / "p15transfer.json").write_text(json.dumps(result, indent=2) + "\n")
