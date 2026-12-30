from telco.source22 import extract, tables


def test_conditional_and_negative() -> None:
    text = "If the service is disabled, the AMF shall not forward the request to the UE."
    row = list(extract(text))
    assert len(row) == 1
    assert row[0].value == "AMF"
    assert row[0].kind == "condition"
    assert "not forward" in row[0].stem
    assert list(extract("It shall not be sent.")) == []


def test_number() -> None:
    text = "The maximum transmission time for the test signal is 250 ms."
    assert next(extract(text)).value == "250 ms"
    assert not list(extract(text.replace("250 ms", "250 ms or 500 ms")))


def test_paired_rows() -> None:
    body = "| Name | Time |\n| --- | --- |\n| Retry | 8 ms |\n| Setup | 9 ms |"
    pairs = [x for x in tables(body) if x.kind == "pair"]
    assert pairs and pairs[0].value == "8 ms / 9 ms"
    assert pairs[0].evidence in body
    assert not list(tables(body.replace("Setup", "Retry")))
