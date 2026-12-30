from dataclasses import replace

import pytest

from telco.ablation18 import audit_change
from telco.reconcile import Snapshot


def test_controls() -> None:
    x = Snapshot("1", ["d"], ["t"], "p", "A")
    y = replace(x, prompt="new", answer="B")
    audit_change(x, x, "pair", "pair")
    audit_change(x, y, "fallback", "compare_quantity")
    for a, b in (("pair", "pair"), ("pair", "different")):
        with pytest.raises(ValueError):
            audit_change(x, y, a, b)
    with pytest.raises(ValueError):
        audit_change(x, replace(y, ids=[]), "fallback", "compare_quantity")
    with pytest.raises(ValueError):
        audit_change(x, replace(x, answer="B"), "pair", "pair")
