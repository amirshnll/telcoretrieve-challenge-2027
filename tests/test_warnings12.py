from telco.warnings12 import classify


def test_column_conflict() -> None:
    a = "| Key | Code | Label |\n| A | 1 | First |"
    q = 'Key "A", column "Code"'
    assert classify(q, [a, a.replace("First", "Other")]) == "same_value"
    assert classify(q, [a, a.replace("1", "2")]) == "different_values"
    assert classify(q, [a, a.replace("Code", "Type")]) == "unresolved"
    assert classify("Missing column", [a]) == "unresolved"

    assert (
        classify('Which "Code" entry for "A" in Table 2?', [a, a.replace("1", "2")])
        == "different_values"
    )
