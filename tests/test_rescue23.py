from telco.rescue23 import literal, recover

OPTIONS = ("20 mA", "40 mA", "50 mA")
QUERY = "What is the maximum input current for the receiver during startup?"
SOURCE = "During startup the maximum input current for the receiver is 40 mA."


def test_signed_literal_and_units() -> None:
    assert not literal("20 mA", "Current 120 mA")
    assert not literal("20 mA", "Current -20 mA")
    assert not literal("20 mA", "Current 20 mAh")
    assert not literal("20 mA", "Current 20 MA")
    assert not literal("20 mA", "Current 20 mA/s")
    assert literal("-20 dBm", "Power −20 dBm.")
    assert literal("20 mA", "Peak 20  mA.")


def test_lost_value_recovery_only() -> None:
    assert recover(QUERY, OPTIONS, "partial", (SOURCE,)) == SOURCE
    assert recover(QUERY, OPTIONS[::-1], "partial", (SOURCE,)) == SOURCE
    assert not recover(QUERY, OPTIONS, SOURCE, (SOURCE,))
    assert not recover(QUERY, OPTIONS, "partial", ("Elsewhere it is 20 mA.",))
    assert not recover(QUERY, OPTIONS, "partial", (SOURCE.replace("maximum", "minimum"),))
    assert not recover(QUERY, OPTIONS, "partial", (SOURCE, SOURCE.replace("40", "50")))
    assert not recover(QUERY, OPTIONS, "partial", (SOURCE.replace("40", "20 or 40"),))
    assert not recover(QUERY, OPTIONS, "partial", (SOURCE.replace("40", "not 40"),))
