from open_telco_rag.types import SearchResult

from telco.ground14 import authority, entry, focus, glossary, numeric, semantic


def hit(s: str) -> SearchResult:
    return SearchResult(s, 0, {}, "Rel-19/file::1")


def test_unique_and_ambiguous_names() -> None:
    desc = "a logical connection between peer entities"
    a = hit("**link:** " + desc + ".")
    b = hit("**path:** " + desc + ".")
    assert glossary("Which term means " + desc + "?", [a]).value == "link"
    assert not glossary(desc, [a, b]).text
    assert not glossary("What is a protocol?", [a]).text
    assert "UE" in semantic("What is user equipment?")


def test_authority_requires_full_predicate() -> None:
    a = hit("The AMF shall send a release notification to the UE.")
    assert authority("Which entity must send a release notification to the UE?", [a]).value == "AMF"
    assert not authority("Who must not send a release notification to the UE?", [a]).text
    assert not authority("Who must send a release notification to the CU?", [a]).text


def test_units_and_compound_rejection() -> None:
    a = hit("The nominal timer duration is 20 ms.")
    assert numeric("The nominal timer duration is 0.02 s.", {}, [a]).value == "0.02 s"
    assert (
        numeric(
            "The nominal timer duration is what value?", {"A": "0.02 s", "B": "0.1 s"}, [a]
        ).value
        == "0.02 s"
    )
    assert not numeric("The nominal timer duration is 20 bits.", {}, [a]).text
    assert not numeric(
        "The nominal timer duration is 5 s.", {}, [a, hit("The nominal timer duration is 50 ms.")]
    ).text
    assert not numeric("The data rate is 1 byte.", {}, [hit("The data rate is 8 bits/s.")]).text


def test_column_and_conditional() -> None:
    a = hit("Table 1: Rules\n| Key | Mode |\n|---|---|\n| Release | R |\n| Accept | X |")
    assert entry("In Table 1, what is the Mode for Release?", [a]).value == "R"
    assert not entry("In Table 2, what is the Mode for Release?", [a]).text
    assert not entry("In Table 1, what is the Mode for Accept and Release?", [a]).text
    assert "unless" in focus("timer", "The timer stops unless requested.\nThe counter advances.", 6)
