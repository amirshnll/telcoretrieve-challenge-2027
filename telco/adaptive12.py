import re
from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.balanced import prompt
from telco.candidates import Reference
from telco.denial import normalize, quotient
from telco.eleven import modal
from telco.evidence11 import joint, linked, parts
from telco.polarity import MODAL, QUOTED, build, emit
from telco.rowmatch import resolve
from telco.tabular import TABLE
from telco.tenth import select


def conflicts(stem: str, hits: list[SearchResult]) -> bool:
    for piece in parts(stem) or [stem]:
        if TABLE.search(piece):
            rows: dict[tuple[str, str], set[str]] = {}
            for hit in hits:
                lines = resolve(piece, [hit]).splitlines()
                if len(lines) >= 2:
                    header, row = lines[-2:]
                    key = row.strip("| ").split("|")[0].strip().casefold()
                    rows.setdefault((header.casefold(), key), set()).add(" ".join(row.split()))
            if any(len(x) > 1 for x in rows.values()):
                return True
        for gap in QUOTED.findall(piece):
            if gap.count("____") != 1 or len(gap) < 16:
                continue
            left, right = gap.split("____")
            match = re.compile(
                r"(?<!\w)"
                + re.escape(left)
                + "("
                + MODAL.pattern
                + ")"
                + re.escape(right)
                + r"(?!\w)",
                re.IGNORECASE,
            )
            if len({word.lower() for h in hits for word in match.findall(h.text)}) > 1:
                return True
    return False


def compress(mode: str, old: str, new: str) -> bool:
    return bool(new) and (mode == "lean" or mode == "safe" and old == new)


def body(p: Prompt, q: ChallengeQuestion) -> str:
    return (
        str(p.input_prompt).partition("Passages:\n")[2].rpartition("\n\nQuestion: " + q.question)[0]
    )


@dataclass(frozen=True)
class Router:
    mode: str

    def __post_init__(self) -> None:
        if self.mode not in {"guard", "safe", "lean"}:
            raise ValueError(self.mode)

    def choose(
        self, q: ChallengeQuestion, hits: list[SearchResult], cap: int
    ) -> tuple[str, Prompt]:
        if not hits:
            raise ValueError("No evidence")
        stem = Reference.parse(q.question).stem
        if conflicts(stem, hits):
            return "conflict", prompt(q, hits, cap)
        if parts(stem):
            pair = joint(stem, hits)
            if (
                pair
                and len(
                    {
                        h.doc_id.split("::")[0]
                        for h in hits
                        if any(x in h.text for x in (pair.splitlines()[0], pair.splitlines()[-1]))
                    }
                )
                <= 1
            ):
                task = (
                    "Letter only."
                    if q.options
                    else (
                        "Compare each claim with its own source in order. One mismatch means FALSE."
                        " Both exact means TRUE. TRUE or FALSE?"
                    )
                )
                return "pair", emit(q, pair, task, cap)
            return "default", prompt(q, hits, cap)
        anchor = linked(stem, hits)
        if anchor:
            return "linked", emit(q, anchor, "Letter only." if q.options else "TRUE or FALSE?", cap)
        if modal(stem, q.options):
            if not q.options and quotient(stem):
                return "double", normalize(q, hits, cap)
            return "modal", build("focus")(q, hits, cap)
        old = prompt(q, hits, cap)
        if q.options and self.mode != "guard":
            new = select(42)(q, hits, cap)
            if new.n_tokens < old.n_tokens and compress(self.mode, body(old, q), body(new, q)):
                return "compact", new
        return "default", old

    def __call__(self, q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        return self.choose(q, hits, cap)[1]
