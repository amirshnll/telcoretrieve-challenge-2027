import csv
import json
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from random import Random

KINDS = ("actor", "definition", "quantity", "field")
DOCUMENT = re.compile(r"Rel-19/\d+_series/(\d\d)(\d{3})(-\d+)?(?:-[a-z]\w+)?\.md::otel-0\.6b::\d+")
NUMBER = re.compile(
    r"(?<![\w.+/-])\d+(?:\.\d+)?"
    r" (?:ms|bits|octets|MHz|dB|seconds|bytes|kHz|slots|s|dBm|Hz|symbols|minutes|hours|km|frames)\b"
)
OLD = frozenset(
    [
        "23.012",
        "23.700",
        "27.005",
        "38.101",
        "36.523",
        "29.392",
        "29.522",
        "33.503",
        "23.237",
        "36.104",
    ]
)


class Partition:
    @staticmethod
    def of(spec: str) -> str | None:
        family = spec.split("-")[0]
        if family in OLD:
            return None
        return "dev" if int(sha256(family.encode()).hexdigest(), 16) % 5 < 3 else "holdout"


@dataclass(frozen=True)
class Fact:
    doc: str
    spec: str
    kind: str
    stem: str
    value: str
    evidence: str
    standard: str = "TS"

    @property
    def family(self) -> str:
        return self.spec.split("-")[0]

    @property
    def key(self) -> str:
        return " ".join(re.findall("[a-z0-9]+", self.stem.lower()))


def sentences(text: str) -> Iterator[str]:
    for row in text.splitlines():
        if row.startswith(("|", "**")) or ". " not in row:
            yield row
        elif any(t in row for t in (" shall ", " is ", " has ", " are ", " must ", " contains ")):
            yield from re.split(r"(?<=\.)\s+(?=[A-Z])", row)


def extract(doc: str, text: str, standard: str = "TS") -> Iterator[Fact]:
    match = DOCUMENT.fullmatch(doc)
    if not match:
        return
    spec = match[1] + "." + match[2] + (match[3] or "")
    for raw in sentences(text):
        if not 42 <= len(raw) <= 235 or re.search(r"[\[\]{}$\\<>#]|\.{3}|https?:|[;]|\u2014", raw):
            continue
        line = raw.strip()
        if line.startswith("|"):
            cells = [x.strip() for x in line.strip("|").split("|")]
            if len(cells) < 5:
                continue
            field, dtype, presence, card, desc = cells[:5]
            if (
                re.fullmatch("[a-z][A-Za-z0-9]{5,35}", field)
                and re.fullmatch("[a-zA-Z][A-Za-z0-9]{2,36}", dtype)
                and presence in {"M", "C", "O"}
                and card in {"1", "0..1", "0..N", "1..N"}
                and field.lower() != dtype.lower()
                and 28 <= len(desc) <= 145
                and desc.endswith(".")
                and dtype.lower() not in desc.lower()
                and "*" not in desc
            ):
                yield Fact(doc, spec, "field", f'{field} ("{desc}")', dtype, raw, standard)
            continue
        definition = re.fullmatch(
            r"\*\*([A-Za-z0-9][A-Za-z0-9 /()-]{3,48}):\*\* ([A-Za-z].{35,175})\.", line
        )
        if (
            definition
            and " " in definition[1]
            and definition[1][0].isalpha()
            and len(definition[1].split()[0]) > 1
            and definition[1].count("(") == definition[1].count(")")
            and not definition[1].startswith(
                ("REQ-", "API description", "Request URI", "Field length")
            )
            and not any(x in definition[2] for x in ("*", '"', ". "))
            and definition[1].lower() not in definition[2].lower()
        ):
            if not re.search(
                r"(?i)\b(note|example|solution|step|figure|table|option|case|editor|scenario|"
                r"issue|requirement|enhancement|aspect|steps|parameters|request"
                r" body|description|operation name|procedure"
                r" name|mandatory|optional|precondition|input|output|use"
                r" case|modifying|execution)\b",
                definition[1],
            ):
                yield Fact(doc, spec, "definition", definition[2], definition[1], raw, standard)
            continue
        if not line.endswith(".") or re.search(
            r"\. [A-Z]|[*|:]|\b(?:this|above|below|following|previous|step|figure|see|clause|"
            r"table)\b",
            line,
            re.IGNORECASE,
        ):
            continue
        actor = re.fullmatch(r"The ([A-Z][A-Z0-9]{1,6}) shall ([a-z].{38,145})\.", line)
        if actor and not actor[2].startswith(("not ", "be ", "have ")) and actor[1] not in actor[2]:
            yield Fact(doc, spec, "actor", actor[2], actor[1], raw, standard)
        numbers = NUMBER.findall(line)
        if (
            len(numbers) == 1
            and line[0].isupper()
            and not line.startswith(
                (
                    "Otherwise ",
                    "Thus ",
                    "However ",
                    "By default ",
                    "It ",
                    "They ",
                    "These ",
                    "For ",
                    "In ",
                    "If ",
                    "When ",
                    "As ",
                    "Then ",
                    "Its ",
                    "An example",
                )
            )
            and len(line) < 175
            and not any(x in line for x in ("`", chr(34)))
            and re.search(r"\b(?:shall|must|is|are|has|contains|equals)\b", line)
            and not re.search(
                r"\b(?:class|these|those|then|example|approximately|between|either|or|range|"
                r"typically|from|may)\b",
                line,
                re.IGNORECASE,
            )
            and not re.search(r"\b\d+\s+(?:to|and)\b", line.replace(numbers[0], ""))
        ):
            yield Fact(
                doc, spec, "quantity", line.replace(numbers[0], "____"), numbers[0], raw, standard
            )


class Registry:
    def __init__(self) -> None:
        self.docs: set[str] = set()
        self.grams: set[tuple[str, ...]] = set()
        self.keys: set[str] = set()

    def accept(self, fact: Fact) -> bool:
        words = fact.key.split()
        grams = {tuple(words[i:i + 5]) for i in range(len(words) - 4)}
        if (
            fact.doc in self.docs
            or fact.key in self.keys
            or (grams and len(grams & self.grams) / len(grams) > 0.3)
        ):
            return False
        self.docs.add(fact.doc)
        self.grams.update(grams)
        self.keys.add(fact.key)
        return True


def allocate(size: int, rng: Random) -> list[tuple[str, str]]:
    if size not in (300, 200):
        raise ValueError(size)
    labels = ["TRUE", "FALSE"] * (size // 4)
    letters = ["ABCD"[i % 4] for i in range(size // 2)]
    rng.shuffle(letters)
    plan = [
        (
            KINDS[i % 4],
            (
                letters[2 * (i // 4) + i % 2]
                if i % 4 in ({0, 1} if i // 4 % 2 == 0 else {2, 3})
                else ""
            ),
        )
        for i in range(size)
    ]
    rng.shuffle(labels)
    result = [(kind, label or labels.pop()) for kind, label in plan]
    rng.shuffle(result)
    return result


@dataclass(frozen=True)
class Item:
    fact: Fact
    question: str
    options: dict[str, str]
    answer: str


def compose(fact: Fact, label: str, wrong: list[str], rng: Random) -> Item:
    spec = f" (According to 3GPP {fact.standard} {fact.spec})"
    stem = fact.stem
    options: dict[str, str] = {}
    if label in ("TRUE", "FALSE"):
        value = fact.value if label == "TRUE" else wrong[0]
        if label == "FALSE" and value.lower() == fact.value.lower():
            raise ValueError(value)
        question = {
            "field": f"The declared data type of {stem} is {value}.",
            "definition": f'The term "{value}" is defined as {stem}.',
            "actor": f"The {value} shall {stem}.",
            "quantity": f'The value completing "{stem}" is {value}.',
        }[fact.kind]
    else:
        choices = wrong[:3]
        if len({x.lower() for x in [*choices, fact.value]}) != 4:
            raise ValueError(choices)
        rng.shuffle(choices)
        choices.insert("ABCD".index(label), fact.value)
        options = dict(zip("ABCD", choices, strict=True))
        question = {
            "field": f"What is the declared data type for {stem}?",
            "definition": f'Which term is defined as "{stem}"?',
            "actor": f"Which entity is required to {stem}?",
            "quantity": f'Which value completes the requirement "{stem}"?',
        }[fact.kind]
    return Item(fact, question + spec, options, label)


def export(path: Path, items: list[Item]) -> None:
    path.mkdir()
    with (
        (path / "questions.csv").open("x", newline="") as q,
        (path / "answers.csv").open("x", newline="") as a,
        (path / "provenance.jsonl").open("x") as p,
    ):
        questions, answers = csv.writer(q), csv.writer(a)
        questions.writerow(["ID", "question", "options"])
        answers.writerow(["ID", "answer"])
        for i, item in enumerate(items, 1):
            key = f"{path.name}-{i:03d}"
            questions.writerow([key, item.question, json.dumps(item.options)])
            answers.writerow([key, item.answer])
            print(json.dumps({"ID": key, **asdict(item.fact)}), file=p)
