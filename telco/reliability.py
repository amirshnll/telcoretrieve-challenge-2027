import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import torch

from telco.generation import LabelGemma


@dataclass(frozen=True)
class Distribution:
    label: str
    probability: float
    margin: float

    @classmethod
    def make(cls, labels: tuple[str, ...], scores: torch.Tensor) -> "Distribution":
        if (
            len(labels) < 2
            or len(set(labels)) != len(labels)
            or scores.shape != (len(labels),)
            or not torch.isfinite(scores).all()
        ):
            raise ValueError("Invalid label logits")
        probabilities = torch.softmax(scores.float(), dim=0)
        first, second = probabilities.topk(2).values.tolist()
        return cls(labels[int(scores.argmax().item())], float(first), float(first - second))


@dataclass(frozen=True)
class Record:
    digest: str
    label: str
    probability: float
    margin: float


def fingerprint(text: str) -> str:
    return sha256(text.encode()).hexdigest()


class Meter(LabelGemma):
    journal: Path

    def generate(self, rendered: str, labels: tuple[str, ...] = ()) -> str:
        encoded = [self.tokenizer.encode(x, add_special_tokens=False) for x in labels]
        if len(encoded) < 2 or any(len(token) != 1 for token in encoded):
            raise ValueError("Invalid labels")
        ids = self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt")[
            "input_ids"
        ].to(self.device)
        with torch.inference_mode():
            output = self.model(
                input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True, logits_to_keep=1
            )
            dist = Distribution.make(labels, output.logits[0, -1, [token[0] for token in encoded]])
        record = Record(fingerprint(rendered), dist.label, dist.probability, dist.margin)
        with self.journal.open("a") as stream:
            print(json.dumps(asdict(record)), file=stream)
        return dist.label


def records(folder: Path) -> list[Record]:
    rows = []
    for a, b in zip(
        (folder / "confidence.jsonl").read_text().splitlines(),
        (folder / "trace.jsonl").read_text().splitlines(),
        strict=True,
    ):
        x = Record(**json.loads(a))
        trace = json.loads(b)
        if x.digest != fingerprint(trace["rendered"]) or x.label != trace["answer"]:
            raise ValueError("Unmatched score")
        rows.append(x)
    return rows


def calibrate(rows: list[Record], correct: list[bool]) -> dict[str, object]:
    n = len(rows)
    if not n or len({r.digest for r in rows}) != n:
        raise ValueError("Duplicate or empty observations")
    bins: dict[int, list[tuple[float, int]]] = defaultdict(list)
    loss = 0.0
    for x, ok in zip(rows, correct, strict=True):
        if not 0 <= x.margin <= x.probability <= 1:
            raise ValueError("Invalid probability")
        loss += (x.probability - int(ok)) ** 2
        bins[min(int(x.probability * 10), 9)].append((x.probability, int(ok)))
    ece = 0.0
    stats = {}
    for i, items in sorted(bins.items()):
        avg = sum(x for x, _ in items) / len(items)
        acc = sum(v for _, v in items) / len(items)
        ece += abs(avg - acc) * len(items)
        stats[str(i)] = {"count": len(items), "probability": avg, "accuracy": acc}
    return {"count": n, "brier": loss / n, "ece": ece / n, "bins": stats}
