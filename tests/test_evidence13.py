from open_telco_rag.types import SearchResult

from telco.evidence13 import Column, measure, pair_context, span


def hit(text: str, key: str = "a") -> SearchResult:
    return SearchResult(text, 0, {}, f"Rel-19/{key}::1")


t = "Table 1: Rules\n| Key | Code | Label |\n|---|---|---|\n| Release | 110 | OK |"
q = 'Which "Code" entry for "Release" in Table 1?'


def test_scope_and_conflict() -> None:
    a = hit(t)
    b = hit(t.replace("OK", "NO"))
    c = hit(t.replace("110", "210"))
    assert Column.find(q, [a, b]).value == "110"
    assert Column.find(q, [a, c]).state == "conflict"
    assert Column.find(q, [a, hit(c.text.replace("Table 1", "Table 10"))]).value == "110"
    assert Column.find(q, [a, hit(c.text.split("\n", 1)[1])]).value == "110"
    assert Column.find(q, [hit(t.replace("Label", "Code"))]).state == "missing"
    assert Column.find(q.replace("Code", "Type"), [a]).state == "missing"
    assert Column.find(q.replace("Table 1", "Table 1.1A"), [a]).state == "missing"
    assert Column.find(q, [a, hit(c.text, "other")]).state == "conflict"
    assert Column.find('Table 1, Key "Release", column "Code" reads "200"', [a]).value == "110"


def test_numeric_binding() -> None:
    s = "The duration is [value] per slot."
    a = hit("The duration is 5 ms per slot.")
    b = hit("The duration is 50 ms per slot.")
    query = f'The missing measurement in "{s}" equals "0.005 s".'
    assert span(query, [a]) == a.text
    assert not span(query, [a, b])
    assert not span(query, [hit("The duration is 5 ms per symbol.")])
    assert "0.005 s" in measure(query, [a], {})
    assert "0.005 s" in measure(f'Fill "{s}".', [a], {"A": "0.05 s"})
    assert not measure(query, [a, b], {})
    assert not measure("How long?", [a], {})


def test_joint_sources() -> None:
    s = (
        'Both entries are exact: Table 1, Key "Release", column "Code" reads "110" and Table 2, Key'
        ' "Attach", column "Code" reads "120".'
    )
    a = hit(t)
    other = t.replace("Table 1", "Table 2").replace("Release", "Attach").replace("110", "120")
    assert pair_context(s, [a, hit(other)])
    assert not pair_context(s, [a])
    assert not pair_context(s, [a, hit(other, "other")])
