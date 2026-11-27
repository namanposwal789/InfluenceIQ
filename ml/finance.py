"""
InfluenceIQ - Campaign Finance (single source of truth)
Pure functions shared by the dataset generator, inference and tests.
All inputs are plain floats (or numpy arrays, element-wise).
"""
import numpy as np


def total_investment(influencer_fee, production_cost):
    return influencer_fee + production_cost


def revenue(conversions, avg_order_value):
    return conversions * avg_order_value


def net_profit(revenue_amount, investment):
    return revenue_amount - investment


def roi_pct(revenue_amount, investment):
    """(revenue - investment) / investment * 100; 0.0 when investment <= 0 (ROI undefined)."""
    investment = np.asarray(investment, dtype=float)
    safe = np.where(investment > 0, investment, 1.0)
    out = np.where(investment > 0, (revenue_amount - investment) / safe * 100.0, 0.0)
    return float(out) if out.ndim == 0 else out


def cpa(investment, conversions):
    """Cost per acquisition; inf when there are no conversions."""
    conversions = np.asarray(conversions, dtype=float)
    safe = np.where(conversions > 0, conversions, 1.0)
    out = np.where(conversions > 0, investment / safe, np.inf)
    return float(out) if out.ndim == 0 else out


def roas(revenue_amount, investment):
    """Return on ad spend (revenue / investment); 0.0 when investment <= 0."""
    investment = np.asarray(investment, dtype=float)
    safe = np.where(investment > 0, investment, 1.0)
    out = np.where(investment > 0, revenue_amount / safe, 0.0)
    return float(out) if out.ndim == 0 else out


def break_even_units(investment, avg_order_value):
    """Units that must sell for revenue to cover investment (rounded up); inf when AOV <= 0."""
    aov = np.asarray(avg_order_value, dtype=float)
    safe = np.where(aov > 0, aov, 1.0)
    out = np.where(aov > 0, np.ceil(investment / safe), np.inf)
    return float(out) if out.ndim == 0 else out
