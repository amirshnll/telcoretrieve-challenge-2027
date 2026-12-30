from telco.report25 import movement


def test_recover_v24_regressions_and_retain_improvements_separately() -> None:
    assert movement(True, False, True) == "recovered"
    assert movement(True, False, False) == "still_wrong"
    assert movement(False, True, True) == "kept_gain"
    assert movement(False, True, False) == "dropped_gain"
    assert movement(False, False, True) == "new_gain"
    assert movement(False, False, False) == "unresolved"
    assert movement(True, True, True) == "held"
    assert movement(True, True, False) == "new_loss"


def test_inference_verification_and_order_checks_share_the_lock() -> None:
    from telco import order25, report25, run25, trial25

    for module in (order25, report25, run25):
        assert vars(module)["locked"] is trial25.locked
