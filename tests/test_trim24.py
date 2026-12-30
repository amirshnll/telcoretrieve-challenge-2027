from telco.trim24 import compact, fragments, preserve


def test_retain_negation_and_values() -> None:
    text = "The maximum is -15 dBm, unless the device is idle."
    assert not preserve(text, "The maximum is 15 dBm, unless the device is idle.")
    assert not preserve(text, "The maximum is -15 dBm, the device is idle.")
    assert not preserve(text, "The maximum is -15 dB, unless the device is idle.")
    assert preserve(text, text)


def test_deduplicate_whole_lines_only() -> None:
    assert compact("First\nFirst\nNext") == "First\nNext"
    assert compact("The UE must send\nThe UE must not send") == (
        "The UE must send\nThe UE must not send"
    )
    assert compact("| A |\n| A |") == "| A |\n| A |"


def test_repeated_text_keeps_distinct_actor_and_scope() -> None:
    src = "If the cell is available the AMF shall send a notification to the serving controller."
    q = src.replace("AMF", "SMF")
    text = fragments(q, src)
    assert "AMF" in text and "If" in text and "shall" in text
    assert len(text) < len(src)
    assert "SMF" not in text


def test_avoid_accidental_scope_loss() -> None:
    text = "The maximum delay is 100 ms before the UE may send the report, but never later."
    changed = fragments(text, text)
    assert "100 ms" in changed and "before" in changed and "never" in changed
    assert fragments("Different sentence", text) == text
    assert fragments(text, "Table | 2 | 4") == "Table | 2 | 4"
