import argparse
from pathlib import Path

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.eighth import Search, evidence, render
from telco.generation import LabelGemma
from telco.meaning import equivalents
from telco.runner import run


def calibrated(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    text = evidence(q, hits)
    conversion = equivalents(text, " ".join((q.question, *q.options.values())))
    if not conversion or count_tokens(text + "\n" + conversion) > 150:
        return render(q, text, cap)
    choices = "".join(f"\n{key}. {value}" for key, value in q.options.items())
    task = (
        "Select the matching letter."
        if choices
        else "Compare the stated value exactly. TRUE or FALSE?"
    )
    content = (
        f"Passages:\n{text}\n\nQuestion: {q.question}{choices}\n\nUnit conversion:"
        f" {conversion}\n{task}"
    )
    tokens = count_tokens(content)
    if tokens > min(cap, 4096):
        raise ValueError("Excessive prompt")
    return Prompt([{"role": "user", "content": content}], content, tokens, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.replay:
        from telco.probe import experiment

        experiment(args.questions, args.output, args.replay, calibrated)
    else:
        run(
            args.questions,
            args.output,
            calibrated,
            LabelGemma,
            profile=Path("benchmarks/tuning/profile.json"),
            factory=Search,
        )
