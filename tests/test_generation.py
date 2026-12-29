from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from open_telco_rag.challenge.normalise import normalise_answer
from open_telco_rag.challenge.prompt import build_prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.generation import Gemma, OneCall


def test_greedy() -> None:
    tokenizer = Mock()
    tokenizer.return_value = {"input_ids": torch.tensor([[2, 3]])}
    tokenizer.decode.return_value = "A"
    model = Mock()
    model.generate.return_value = torch.tensor([[2, 3, 7]])
    generator = Gemma(model, tokenizer, "cpu")
    assert generator.generate("actual") == "A"
    model.generate.assert_called_once()
    assert model.generate.call_args.kwargs["do_sample"] is False
    assert model.generate.call_args.kwargs["max_new_tokens"] == 8
    tokenizer.assert_called_once_with("actual", add_special_tokens=False, return_tensors="pt")


def test_once(tmp_path: Path) -> None:
    generator = Mock()
    generator.render.side_effect = lambda text: "<bos>" + text
    generator.generate.return_value = "Answer: B"
    call = OneCall(generator, tmp_path)
    question = ChallengeQuestion("0001", "Which?", {"A": "First", "B": "Second"})
    hits = [SearchResult("evidence", 0, {}, "Rel-19/a")]
    prompt = build_prompt(question, hits, 4096)
    result = call.answer(question, prompt)
    assert result.answer == "B"
    assert result.input_prompt == prompt.input_prompt
    assert result.rendered == "<bos>" + result.input_prompt
    generator.generate.assert_called_once_with(result.rendered, ("A", "B"))
    with pytest.raises(FileExistsError):
        OneCall(generator, tmp_path).answer(question, prompt)
    generator.generate.assert_called_once()


def test_refuse_and_never_retry(tmp_path: Path) -> None:
    generator = Mock()
    call = OneCall(generator, tmp_path)
    question = ChallengeQuestion("x", "True?", {})
    with pytest.raises(ValueError):
        call.answer(question, build_prompt(question, [], 4096))
    generator.generate.assert_not_called()
    prompt = build_prompt(question, [SearchResult("passage", 0, {}, "id")], 4096)
    generator.render.side_effect = lambda text: text
    generator.generate.side_effect = RuntimeError("interrupted")
    with pytest.raises(RuntimeError):
        call.answer(question, prompt)
    with pytest.raises(FileExistsError):
        call.answer(question, prompt)
    generator.generate.assert_called_once()


def test_gemma_inference() -> None:
    gemma = Gemma.load(Path("../data/gemma"), "cuda:0")
    prompt = "Answer only TRUE or FALSE. Is 3 greater than 2?"
    rendered = gemma.render(prompt)
    assert prompt in rendered
    assert normalise_answer(gemma.generate(rendered), {}) == "TRUE"
