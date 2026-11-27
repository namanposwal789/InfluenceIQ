"""
InfluenceIQ - Indian Rupee formatting. Every money value shown to users goes through these helpers.
format_inr:        ₹12,34,567   (Indian digit grouping: last 3 digits, then pairs)
format_inr_short:  ₹850, ₹45.2K, ₹3.4 L, ₹1.25 Cr
"""
import math

from config import CURRENCY_SYMBOL


def _group_indian(digits: str) -> str:
    if len(digits) <= 3:
        return digits
    head, tail = digits[:-3], digits[-3:]
    pairs = []
    while len(head) > 2:
        pairs.insert(0, head[-2:])
        head = head[:-2]
    return ",".join([head] + pairs + [tail]) if head else ",".join(pairs + [tail])


def format_inr(x, decimals: int = 0, sign: bool = False, symbol: str = CURRENCY_SYMBOL) -> str:
    """₹12,34,567 (decimals=2 -> ₹12,34,567.00). sign=True prefixes + for positives. inf/NaN -> 'n/a'."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n/a"
    if math.isnan(v) or math.isinf(v):
        return "n/a"
    s = f"{abs(v):.{decimals}f}"
    whole, _, frac = s.partition(".")
    if int(whole or 0) == 0 and not any(c != "0" for c in frac):
        v = 0.0  # avoid "-₹0"
    prefix = "-" if v < 0 else ("+" if sign and v > 0 else "")
    return f"{prefix}{symbol}{_group_indian(whole)}" + (f".{frac}" if frac else "")


def format_inr_short(x, sign: bool = False, symbol: str = CURRENCY_SYMBOL) -> str:
    """Compact Indian units: < 1K as-is, K (thousand), L (lakh = 1,00,000), Cr (crore = 1,00,00,000)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n/a"
    if math.isnan(v) or math.isinf(v):
        return "n/a"
    a = abs(v)
    body = f"{a:.0f}"
    # largest unit whose rounded value is at least 1 (so 99,950 -> 1 L, not 100K)
    for scale, digits, unit in ((1e7, 2, " Cr"), (1e5, 1, " L"), (1e3, 1, "K")):
        if round(a / scale, digits) >= 1:
            body = f"{a / scale:.{digits}f}".rstrip("0").rstrip(".") + unit
            break
    prefix = "-" if v < 0 and body not in ("0",) else ("+" if sign and v > 0 else "")
    return f"{prefix}{symbol}{body}"


def pdf_safe(text: str, unicode_font: bool) -> str:
    """Core PDF fonts are Latin-1 only: replace ₹ with 'Rs.' when no Unicode font is available."""
    return text if unicode_font else text.replace(CURRENCY_SYMBOL, "Rs. ")
