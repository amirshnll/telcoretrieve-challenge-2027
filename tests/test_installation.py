import sys
from pathlib import Path

import torch
from open_telco_rag.challenge.settings import profile_defaults
from open_telco_rag.challenge.tokens import count_tokens


def test_runtime() -> None:
    assert sys.version_info[:2] == (3, 11)
    assert count_tokens("3GPP") == 3
    assert profile_defaults()["max_prompt_tokens"] == 4096
    assert torch.cuda.is_available()
    for index in range(torch.cuda.device_count()):
        x = torch.eye(64, device=f"cuda:{index}", dtype=torch.float16)
        assert torch.equal(x @ x, x)


def test_pinned_runtime() -> None:
    from importlib.metadata import version

    pins = Path("requirements.txt").read_text().splitlines()
    for package in ("transformers", "chromadb", "sentence-transformers", "tiktoken"):
        assert f"{package}=={version(package)}" in pins
    assert Path("server.txt").is_file()
