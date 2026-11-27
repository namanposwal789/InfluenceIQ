"""ml/finance.py: the single source of money math."""
import math
import pytest
from ml import finance


def test_standard_roi_on_fee_plus_production():
    inv = finance.total_investment(6000.0, 2000.0)
    rev = finance.revenue(240, 50.0)
    assert inv == 8000.0 and rev == 12000.0
    assert finance.roi_pct(rev, inv) == pytest.approx(50.0)
    assert finance.net_profit(rev, inv) == 4000.0
    assert finance.roas(rev, inv) == pytest.approx(1.5)
    assert finance.cpa(inv, 240) == pytest.approx(33.3333, abs=1e-4)


def test_break_even_rounds_up():
    assert finance.break_even_units(5000.0, 50.0) == 100
    assert finance.break_even_units(5001.0, 50.0) == 101


def test_negative_roi():
    assert finance.roi_pct(4000.0, 5000.0) == pytest.approx(-20.0)


def test_zero_guards():
    assert finance.roi_pct(1000.0, 0.0) == 0.0
    assert finance.roas(1000.0, 0.0) == 0.0
    assert math.isinf(finance.cpa(500.0, 0))
    assert math.isinf(finance.break_even_units(500.0, 0.0))
