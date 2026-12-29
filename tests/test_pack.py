import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.compression import packed_prompt


def test_keep_complete_table_and_skip_duplicates() -> None:
    table = "| Session | Role |\n|---------------|------------|\n| UE | controller |"
    items = [
        SearchResult(t, 0, {}, str(i))
        for i, t in enumerate((table, table, "The UE is not a relay.", "Last"))
    ]
    q = ChallengeQuestion("q", "Role?", {"A": "Controller", "B": "Relay"})
    p = packed_prompt(q, items, 4096)
    assert p.n_passages == 2
    assert p.input_prompt.count("| UE | controller |") == 1
    assert "| Session | Role |" in p.input_prompt
    assert "The UE is not a relay." in p.input_prompt
    assert "Last" not in p.input_prompt
    assert p.n_tokens == count_tokens(p.input_prompt)
    assert table == items[0].text
    with pytest.raises(ValueError):
        packed_prompt(q, [], 4096)
