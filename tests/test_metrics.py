import pytest

from bgc.metrics import gini


def test_gini_known_values():
    assert gini([1, 1, 1, 1]) == pytest.approx(0.0)
    # one area holds everything: known result is (n-1)/n
    assert gini([0, 0, 0, 10]) == pytest.approx(0.75)
