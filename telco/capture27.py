import argparse
import json
from hashlib import sha256

from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.types import SearchResult

from telco.diagnose import DATABASE
from telco.fusion27 import Fusion
from telco.monitor import Monitor
from telco.replay import Replay
from telco.run21 import replay
from telco.search26 import Engine, Search
from telco.trial21 import ROOT
from telco.trial23 import development
from telco.trial26 import locked

KEYS = ("dev", "practice")


def record(q: Question, hits: list[SearchResult]) -> dict[str, object]:
    ids = [h.doc_id for h in hits]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Invalid retrieval")
    digest = sha256(
        json.dumps([q.question, q.options, [h.text for h in hits]], sort_keys=True).encode()
    ).hexdigest()
    return {"id": q.id, "evidence": ids, "digest": digest}


def validate(q: Question, obj: dict[str, object], hits: list[SearchResult]) -> None:
    if record(q, hits) != obj:
        raise ValueError("Changed development question or source")


def captured(key: str) -> Fusion:
    if key not in KEYS:
        raise ValueError(key)
    data = development(key)
    trace = ROOT / ("p27capture" + key) / "index.jsonl"
    extra = Replay(DATABASE, trace, data.source)
    for q, line in zip(data.questions, trace.read_text().splitlines(), strict=True):
        validate(q, json.loads(line), extra(q.question))
    return Fusion(replay(data, "p25" + key + "focus"), extra)


def run(key: str) -> None:
    data = development(key)
    folder = ROOT / ("p27capture" + key)
    folder.mkdir()
    with Monitor(folder), (folder / "index.jsonl").open("x") as out:
        extra = Search(Engine(), locked(), folder / "search.jsonl")
        for idx, q in enumerate(data.questions, 1):
            print(json.dumps(record(q, extra(q.question))), file=out)
            print(idx, flush=True)
    captured(key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=KEYS)
    set_all_seeds(1234)
    run(parser.parse_args().key)
