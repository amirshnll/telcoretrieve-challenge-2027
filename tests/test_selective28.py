import pytest
from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.tokens import count_tokens

from telco.binding27 import Binding
from telco.mapping21 import Layout
from telco.selective28 import Selective, refine


def prompt(q: Question, body: str) -> Prompt:
    text = f"Passages:\n{body}\n\nQuestion: {q.question}\nTRUE or FALSE?"
    return Prompt([{"role": "user", "content": text}], text, count_tokens(text), 1)


def test_require_explicit_table_structure_before_removing_headers() -> None:
    q = Question("one", "The reference is 4.1.1.", {})
    layout = Layout.make(q, "alpha", "")
    for body, route in (
        ("| Name | Value |\n| Foo | 4.1.1 |", "compact"),
        ("Foo | 4.1.1", "parent"),
        ("Text 4.1.1", "parent"),
    ):
        result, actual = refine("table", layout, prompt(q, body), None, 4096)
        assert actual == route and body in result.input_prompt
    with pytest.raises(ValueError):
        Selective("bad")


def test_treat_structured_references_separately_from_numeric_values() -> None:
    q = Question("a", "Entries in order?", {"A": "4.1.1 / 4.1.2", "B": "4.1.2 / 4.1.1"})
    layout = Layout.make(q, "alpha", "")
    from telco.policy22 import compose

    raw = compose(layout.question, "Ref (Foo, Bar): 4.1.1 / 4.1.2", "Letter only.")
    for value, route in (("4.1.1 / 4.1.2", "rows"), ("0.12 / 2.45", "parent")):
        b = Binding("rows", "Ref\nFoo: 4.1.1\nBar: 4.1.2", value)
        revised, actual = refine("refs", layout, raw, b, 4096)
        assert actual == route and q.question in revised.input_prompt
        if route == "rows":
            assert refine("refs", layout, raw, b, raw.n_tokens)[1] == "budget"


def test_definition_prompt_checks_both_headings_without_polarity() -> None:
    q = Question("a", "Clock means the running timer.", {})
    layout = Layout.make(q, "alpha", "")
    for term in ("Timer", "Clock"):
        b = Binding("term", f"**{term}:** the running timer.", term, "Clock")
        raw = prompt(q, b.body)
        result, route = refine("heading", layout, raw, b, 4096)
        assert route == "term" and b.body in result.input_prompt
        assert result.input_prompt.endswith("TRUE or FALSE?") and q.question in result.input_prompt
        assert refine("refs", layout, raw, b, 4096)[0] == raw
