from dataclasses import replace

from telco.integrity import collisions, flags, valid_statement
from telco.synthesis import Fact


def test_value_audit_checks_context_and_contradictions() -> None:
    f = Fact(
        "doc",
        "12.345",
        "quantity",
        "The UE waits ____ before paging.",
        "10 ms",
        "The UE waits 10 ms before paging.",
    )
    body = f.evidence + " The UE waits 5 ms before paging. The UE waits 7 ms before teardown."
    assert collisions(f, body) == {"10 ms", "5 ms"}
    assert "competing_values" in flags(f, {"5 ms", "10 ms"})
    assert not flags(f, {"10 ms"})
    assert valid_statement(
        f,
        'The value completing "The UE waits ____ before paging." is 5 ms. (According to 3GPP TS'
        " 12.345)",
        "FALSE",
    )
    assert not valid_statement(f, "An unrelated question.", "FALSE")
    assert not valid_statement(
        f,
        'The value completing "The UE waits ____ before paging." is 10 ms. (According to 3GPP TS'
        " 12.345)",
        "FALSE",
    )


def test_actor_definition_and_row_checks() -> None:
    f = Fact("doc", "12.345", "actor", "perform work", "MS", "The MS shall perform work.")
    assert collisions(f, "The MS shall perform work. The UE shall perform work.") == {"MS", "UE"}
    assert "fragment" in flags(replace(f, evidence="The MS shall perform work (i.e."), {"MS"})
    d = replace(f, kind="definition", stem="Service client", value="Known Consumers")
    assert collisions(d, "**Known Consumers:** Service client.") == {"Known Consumers"}
    assert "heading" in flags(d, {"Known Consumers"})
    t = replace(f, kind="field", stem='clockTime ("Time since start.")', value="Time")
    assert collisions(
        t,
        "| clockTime | Time | O | 1 | Time since start. |\n| clockTime | Wrong | O | 1 | Other. |",
    ) == {"Time"}


def test_last_cell_can_end_at_chunk_boundary() -> None:
    f = Fact(
        "doc",
        "12.345",
        "field",
        'itemName ("The timestamp.")',
        "DateTime",
        "| itemName | DateTime | C | 0..1 | The timestamp.",
    )
    assert collisions(f, f.evidence) == {"DateTime"}
    assert "partial_row" in flags(f, {"DateTime"})
