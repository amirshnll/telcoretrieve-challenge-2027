import json
import os
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Protocol, Self

import torch
from open_telco_rag.challenge.normalise import normalise_answer
from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from transformers import AutoTokenizer, Gemma3nConfig, Gemma3nForCausalLM, PreTrainedTokenizerBase


class Generator(Protocol):
    def render(self, text: str) -> str: ...
    def generate(self, rendered: str, labels: tuple[str, ...] = ()) -> str: ...


@dataclass
class Gemma:
    model: Gemma3nForCausalLM
    tokenizer: PreTrainedTokenizerBase
    device: str

    @classmethod
    def load(cls, path: Path, device: str) -> Self:
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        config = Gemma3nConfig.from_pretrained(path, local_files_only=True).text_config
        model, info = Gemma3nForCausalLM.from_pretrained(
            path,
            config=config,
            output_loading_info=True,
            dtype=torch.float16,
            device_map={"": device},
            attn_implementation="eager",
            local_files_only=True,
        )
        if info["missing_keys"] or info["mismatched_keys"]:
            raise RuntimeError(f"Incomplete text checkpoint: {info['missing_keys']}")
        model.eval()
        return cls(model, tokenizer, device)

    def render(self, text: str) -> str:
        value: str = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
        )
        return value

    def generate(self, rendered: str, labels: tuple[str, ...] = ()) -> str:
        batch = self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
        ids = batch["input_ids"].to(self.device)
        with torch.inference_mode():
            result = self.model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                max_new_tokens=8,
                return_dict_in_generate=False,
                top_p=1.0,
                top_k=50,
                temperature=1.0,
            )
        text: str = self.tokenizer.decode(result[0, ids.shape[1] :], skip_special_tokens=True)
        return text.strip()


@dataclass(frozen=True)
class Prediction:
    id: str
    input_prompt: str
    rendered: str
    tokens: int
    answer: str
    raw: str


@dataclass(frozen=True)
class OneCall:
    generator: Generator
    directory: Path

    def answer(self, question: ChallengeQuestion, prompt: Prompt) -> Prediction:
        text = prompt.input_prompt
        tokens = count_tokens(text)
        fields = [question.question, *question.options.values()]
        if not prompt.n_passages or tokens > 4096 or any(x not in text for x in fields):
            raise ValueError(f"Invalid prompt for {question.id}")
        rendered = self.generator.render(text)
        if text not in rendered:
            raise ValueError("Chat template modified the prompt")
        key = sha256(question.id.encode()).hexdigest()
        with (self.directory / f"{key}.json").open("x", encoding="utf-8") as handle:
            json.dump({"ID": question.id, "input_prompt": text, "rendered": rendered}, handle)
            handle.flush()
            os.fsync(handle.fileno())
        labels = tuple(question.options) or ("TRUE", "FALSE")
        raw = self.generator.generate(rendered, labels)
        answer = normalise_answer(raw, question.options)
        return Prediction(question.id, text, rendered, tokens, answer, raw)


class LabelGemma(Gemma):
    def generate(self, rendered: str, labels: tuple[str, ...] = ()) -> str:
        encoded = [self.tokenizer.encode(label, add_special_tokens=False) for label in labels]
        if not labels or any(len(ids) != 1 for ids in encoded):
            raise ValueError("Answer labels must be single tokens")
        batch = self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
        ids = batch["input_ids"].to(self.device)
        with torch.inference_mode():
            output = self.model(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                use_cache=True,
                logits_to_keep=1,
            )
            scores = output.logits[0, -1, [entry[0] for entry in encoded]].float()
            if not torch.isfinite(scores).all():
                raise FloatingPointError("Invalid label logits")
            return labels[int(scores.argmax().item())]
