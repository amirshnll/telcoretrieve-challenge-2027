import argparse
import re
from pathlib import Path

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.balanced import prompt
from telco.candidates import Reference
from telco.lab import replay
from telco.meaning import features
from telco.reason import content
from telco.relations import EXCEPT
from telco.runner import Builder
from telco.spans import parse

MODAL = re.compile(r"\b(?:shall|should|may|must)\b", re.IGNORECASE)
QUOTED = re.compile(r'"([^"]+)"')
FORCE = re.compile(
    r"\b(?:requirement|permission|recommendation|obligation|mandatory|permitted|optional)\b",
    re.IGNORECASE,
)


def scope(text: str) -> int | None:
    outer = QUOTED.sub('""', text).casefold()
    if EXCEPT.search(outer) or re.search(
        r"\b(?:impossible|unless|neither|cannot|without|never|no|except)\b|\b(?:shall|must|may|"
        r"should)\s+not\b",
        outer,
    ):
        return None
    n = len(re.findall(r"\b(?:not|incorrect|false)\b", outer))
    if n == 2 and not re.search(
        r"\b(?:incorrect to|not true that|false that|not correct to)", outer
    ):
        return None
    return n if n <= 2 else None


def bind(q: str, texts: list[str]) -> str:
    gaps = [x for x in QUOTED.findall(q) if x.count("____") == 1]
    if len(gaps) != 1:
        return ""
    left, right = gaps[0].split("____")
    if len(left + right) < 12:
        return ""
    pattern = re.compile(
        r"(?<!\w)" + re.escape(left) + r"(?:shall|should|may|must)" + re.escape(right) + r"(?!\w)",
        re.IGNORECASE,
    )
    options = {m[0] for t in texts for m in pattern.finditer(t)}
    return next(iter(options)) if len(options) == 1 else ""


def expand(body: str, texts: list[str], q: str, reverse: bool) -> str:
    target = content(q)
    lines = [
        x.body
        for text in texts
        for x in parse(text)
        if not x.table
        and x.body not in body
        and body not in x.body
        and len(x.body) >= 18
        and count_tokens(x.body + "\n" + body) <= 150
    ]
    if not lines:
        return body
    extra = max(lines, key=lambda x: len(features(x) & target))
    return "\n".join((extra, body) if reverse else (body, extra))


def emphasis(stem: str, body: str) -> str:
    words = MODAL.findall(body)
    outer = QUOTED.sub("", stem)
    if len(words) != 1 or "____" not in stem:
        return ""
    actual = words[0].lower()
    if FORCE.search(outer):
        strength = {
            "shall": "requirement",
            "must": "requirement",
            "may": "permission",
            "should": "recommendation",
        }
        return f"Source modal: {actual} ({strength[actual]})."
    return f"Source modal: {actual}."


def instruction(stem: str, mode: str) -> str:
    n = scope(stem)
    if mode == "short" or n is None:
        return "TRUE or FALSE?"
    words = [w for w in QUOTED.findall(stem) if MODAL.fullmatch(w)]
    if not words and FORCE.search(QUOTED.sub("", stem)):
        return "Shall and must require. May permits. Should recommends. TRUE or FALSE?"
    if mode == "focus" and len(words) == 1 and "____" in stem:
        op = "different from" if n == 1 else "identical to"
        return f'Is the source modal {op} "{words[0]}"? TRUE or FALSE?'
    hint = (
        "Check the exact wording.",
        "Check whether the proposed word differs.",
        "Two negations cancel. Check for an exact match.",
    )[n]
    return hint + " TRUE or FALSE?"


def emit(q: ChallengeQuestion, body: str, task: str, cap: int) -> Prompt:
    opts = "".join(f"\n{k}. {v}" for k, v in q.options.items())
    text = f"Passages:\n{body}\n\nQuestion: {q.question}{opts}\n{task}"
    tokens = count_tokens(text)
    if not body.strip() or count_tokens(body) > 150 or tokens > min(cap, 4096):
        raise ValueError("Invalid budget")
    return Prompt([{"role": "user", "content": text}], text, tokens, 1)


def build(mode: str) -> Builder:
    if mode not in {"short", "scope", "focus", "long", "reverse"}:
        raise ValueError(mode)

    def form(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        if not hits:
            raise ValueError("Missing evidence")
        stem = Reference.parse(q.question).stem
        texts = [h.text for h in hits]
        body = bind(stem, texts)
        if not body:
            body = (
                prompt(q, hits, 4096)
                .input_prompt.partition("Passages:\n")[2]
                .rpartition("\n\nQuestion: " + q.question)[0]
            )
        if mode in {"focus", "long", "reverse"}:
            hint = emphasis(stem, body)
            if hint and count_tokens(body + "\n" + hint) <= 150:
                body += "\n" + hint
        if mode in {"long", "reverse"}:
            core = body.split("\nSource modal:")[0]
            body = expand(
                body,
                [line for t in texts for line in t.splitlines() if core not in line],
                stem,
                mode == "reverse",
            )
        task = (
            "Letter only."
            if q.options
            else instruction(stem, "focus" if mode in {"long", "reverse"} else mode)
        )
        return emit(q, body, task, cap)

    return form


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("mode")
    args = parser.parse_args()
    r = args.root
    replay(r / "p11set/practice", r / "p11dev9", r / ("p11" + args.mode), build(args.mode))
