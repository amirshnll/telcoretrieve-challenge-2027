from unittest.mock import Mock

import pytest
import torch

from telco.generation import LabelGemma


def test_select_valid_label_once() -> None:
    tokenizer = Mock()
    tokenizer.return_value = {"input_ids": torch.tensor([[2, 3]])}
    tokenizer.encode.side_effect = [[2], [1]]
    model = Mock()
    model.return_value.logits = torch.tensor([[[9.0, 2.0, 1.0]]])
    assert LabelGemma(model, tokenizer, "cpu").generate("x", ("A", "B")) == "B"
    model.assert_called_once()
    assert model.call_args.kwargs["use_cache"] is True
    assert model.call_args.kwargs["logits_to_keep"] == 1


def test_bad_tokenization() -> None:
    model = Mock()
    tokenizer = Mock()
    tokenizer.encode.return_value = [1, 2]
    with pytest.raises(ValueError):
        LabelGemma(model, tokenizer, "cpu").generate("x", ("TRUE", "FALSE"))
    model.assert_not_called()


def test_nonfinite() -> None:
    tokenizer = Mock()
    tokenizer.return_value = {"input_ids": torch.tensor([[2, 3]])}
    tokenizer.encode.side_effect = [[0], [1]]
    model = Mock()
    model.return_value.logits = torch.tensor([[[float("nan"), 1.0]]])
    with pytest.raises(FloatingPointError):
        LabelGemma(model, tokenizer, "cpu").generate("x", ("A", "B"))
