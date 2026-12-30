import re
from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens as tokens
from open_telco_rag.types import SearchResult

from telco.eighteen import Policy as Prior
from telco.language14 import parse

MODES = ("tight", "guide", "scope", "plain")
LIMITS = {"tight": 27, "guide": 33, "scope": 30, "plain": 42}
TERM = re.compile(r"[\w.-]+", re.IGNORECASE)
QUALIFIER = re.compile(
    r"\b(?:not|except|unless|never|only|shall|must|if|when|before|after|may|without)\b",
    re.IGNORECASE,
)


def parts(q: ChallengeQuestion, p: Prompt) -> tuple[str, str]:
    _, marker, rest = p.input_prompt.partition("Passages:\n")
    body, sep, tail = rest.rpartition("\n\nQuestion: " + q.question)
    if not marker or not sep or not body.strip():
        raise ValueError("Invalid source prompt")
    for v in q.options.values():
        _, found, tail = tail.partition(v)
        if not found:
            raise ValueError("Missing option")
    return body.strip(), tail.strip()


def terms(text: str) -> set[str]:
    return {
        x.casefold().strip(".")
        for x in TERM.findall(text)
        if len(x) > 2 or x.isupper() or x.isdigit()
    }


@dataclass(frozen=True)
class Clip:
    cap: int

    def __post_init__(self) -> None:
        if self.cap < 1:
            raise ValueError("Invalid length")

    def extract(self, q: ChallengeQuestion, body: str) -> str:
        if not body.strip():
            raise ValueError("Empty context")
        if tokens(body) <= self.cap:
            return body
        wanted = terms(parse(q.question).stem)
        opts: set[str] = (
            set().union(*(terms(v) for v in q.options.values())) if q.options else set()
        )
        marks = list(re.finditer(r"\S+", body))
        best = -20.0
        result = ""
        end = 0
        for i, m in enumerate(marks):
            start = m.start()
            end = max(end, i)
            while end < len(marks) and tokens(body[slice(start, marks[end].end())]) <= self.cap:
                end += 1
            if end == i:
                continue
            for j in range(end, max(i, end - 4), -1):
                line = body[slice(start, marks[j - 1].end())]
                words = terms(line)
                score = 2.0 * len(words & wanted) + 3 * len(words & opts)
                score += min(3, len(QUALIFIER.findall(line)))
                score += min(3, len(re.findall(r"\b(?:\d+|[A-Z]{2,})\b", line)))
                score += 1.2 * int(i == 0 or bool(re.search(r"[.;:]\s*$|\n\s*$", body[:start])))
                score += 1.1 * int(j == len(marks) or line.endswith((".", ";")))
                score -= 4 * int(i > 0 and bool(QUALIFIER.fullmatch(marks[i - 1][0])))
                score -= 4 * int(bool(QUALIFIER.fullmatch(marks[j - 1][0])))
                score += 0.01 * (j - i)
                if score > best:
                    best = score
                    result = line
        return result or body


@dataclass(frozen=True)
class Composer:
    mode: str

    def pack(self, q: ChallengeQuestion, body: str, task: str, cap: int) -> Prompt:
        if not body.strip():
            raise ValueError("Empty evidence")
        label = "Letter only." if q.options else "TRUE or FALSE?"
        suffix = task if tokens(task) > 6 and self.mode != "tight" else label
        opts = "".join(f"\n{k}){v}" for k, v in q.options.items())
        text = f"{body}\n\n{q.question}{opts}\n{suffix}"
        n = tokens(text)
        if n > min(cap, 4096):
            raise ValueError("Prompt exceeds budget")
        return Prompt([{"role": "user", "content": text}], text, n, 1)


@dataclass(frozen=True)
class Policy:
    mode: str

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError("Unknown compression policy")

    def choose(
        self, q: ChallengeQuestion, hits: list[SearchResult], cap: int
    ) -> tuple[str, Prompt]:
        route, prior = Prior("align").choose(q, hits, 4096)
        body, task = parts(q, prior)
        limit = LIMITS[self.mode]
        if self.mode == "scope":
            limit += 5 if QUALIFIER.search(body) else -3
        if route in {"pair", "joint", "joint_fallback"}:
            limit = max(limit, 52)
        evidence = Clip(limit).extract(q, body)
        p = Composer(self.mode).pack(q, evidence, task, cap)
        if p.n_tokens >= prior.n_tokens:
            return "keep", prior
        return ("clip" if body != evidence else "layout"), p

    def __call__(self, q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        return self.choose(q, hits, cap)[1]
