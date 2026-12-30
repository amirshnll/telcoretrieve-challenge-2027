from dataclasses import replace

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.tokens import count_tokens

from telco.mapping21 import Layout
from telco.policy22 import compose
from telco.policy25 import Policy, adapt, shell
from telco.source25 import Field
from telco.verify19 import context

Q = Question("x", "Which value?", {"A": "12 / 34", "B": "34 / 12"})
FIELD = Field("table", "Column (Beta, Alpha): 34 / 12", "34 / 12")


def test_only_evidence_may_change_in_either_phase_23_template() -> None:
    base = compose(Q, "Old.", "Letter only.")
    wrapped = replace(
        base,
        input_prompt="Passages:\n" + base.input_prompt.replace(
            Q.question, "Question: " + Q.question
        ),
    )
    for source in (base, wrapped):
        layout = Layout.make(Q, "alpha", "")
        result, route = adapt("rows", layout, source, FIELD, 4096)
        assert shell(Q, result.input_prompt) == shell(Q, source.input_prompt)
        assert route == "table" and context(Q, result.input_prompt) == FIELD.body
        assert result.n_tokens == count_tokens(result.input_prompt)
        assert result.messages[0]["content"] == result.input_prompt


def test_retain_base_when_uncertain_or_over_budget() -> None:
    base = compose(Q, "Old.", "Letter only.")
    layout = Layout.make(Q, "alpha", "")
    assert adapt("rows", layout, base, None, 4096)[0] == base
    assert adapt("rows", layout, base, FIELD, base.n_tokens)[0] == base
    long = replace(FIELD, body="context " * 150)
    assert adapt("focus", layout, base, long, 4096)[0] == base
    assert adapt("rows", layout, base, replace(FIELD, role="term"), 4096)[0] == base
    with pytest.raises(ValueError):
        Policy("missing")


def test_boolean_interventions_are_opt_in_and_keep_the_task() -> None:
    q = Question("x", "The values are 34 / 12.", {})
    layout = Layout.make(q, "front", "")
    base = compose(q, "Old.", "TRUE or FALSE?")
    assert adapt("rows", layout, base, FIELD, 4096)[0] == base
    proposal, route = adapt("pairs", layout, base, FIELD, 4096)
    assert route == "table" and proposal.input_prompt.endswith("TRUE or FALSE?")
    assert adapt("pairs", layout, base, replace(FIELD, role="actor"), 4096)[0] == base


def test_focus_keeps_complete_numeric_clause_and_existing_instruction() -> None:
    line = "When ready, the timer shall expire after 16 ms."
    field = Field("quantity", line, "16 ms")
    q = Question("x", "What applies?", {"A": "16 ms", "B": "10 ms"})
    base = compose(q, line, "Letter only.")
    layout = Layout.make(q, "alpha", "")
    result, route = adapt("focus", layout, base, field, 4096)
    assert route == "quantity" and line in context(q, result.input_prompt)
    assert shell(q, result.input_prompt) == shell(q, base.input_prompt)


def test_preserve_full_prefix_even_if_it_repeats_a_source_word() -> None:
    prefix = "You answer 3GPP questions using only the supplied evidence.\n\nPassages:\n"
    end = "\n\nQuestion: Which value?\nA. 12 / 34\nB. 34 / 12\nLetter only."
    assert shell(Q, prefix + "3GPP" + end) == (prefix, end)
    with pytest.raises(ValueError):
        shell(Q, "Missing marker" + end)
