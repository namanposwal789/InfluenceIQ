"""
InfluenceIQ - PDF Prediction Report (fpdf2)
build_prediction_pdf(record) accepts either a live result from execute_campaign_prediction()
or a saved Prediction.to_dict() row, and returns the PDF as bytes.
"""
from datetime import datetime
from pathlib import Path
from typing import Dict, Any
from fpdf import FPDF

from config import BASE_DIR
from ml.predict import FEATURE_LABELS, _fmt
from utils.currency import format_inr, pdf_safe

# Bundled Unicode font (DejaVu Sans, see assets/fonts/LICENSE_DEJAVU) so ₹ renders; core fonts are Latin-1 only.
FONT_DIR = BASE_DIR / "assets" / "fonts"
FONT_FILES = {"": "DejaVuSans.ttf", "B": "DejaVuSans-Bold.ttf", "I": "DejaVuSans-Oblique.ttf"}

DISCLAIMER = (
    "Disclaimer: these projections come from machine learning models trained on a SYNTHETIC dataset "
    "generated from published Instagram marketing benchmarks, not on real campaign transactions. "
    "Treat them as directional estimates, not guarantees."
)
PURPLE = (124, 58, 237)
GREY = (90, 90, 100)


def _latin1(text) -> str:
    """Core PDF fonts are Latin-1 only: ₹ -> 'Rs.', anything else unsupported replaced instead of crashing."""
    return pdf_safe(str(text), unicode_font=False).replace("—", "-").replace("–", "-").replace("’", "'").encode(
        "latin-1", "replace").decode("latin-1")


def _drivers_chart_png(drivers: Dict[str, list]):
    """PNG bytes of the drivers bar chart, or None when kaleido (plotly static export) is unavailable."""
    items = drivers.get("positive", []) + drivers.get("negative", [])
    if not items:
        return None
    try:
        import plotly.graph_objects as go
        items = sorted(items, key=lambda d: d["impact_roi_pts"])
        fig = go.Figure(go.Bar(
            x=[d["impact_roi_pts"] for d in items],
            y=[FEATURE_LABELS.get(d["feature"], d["feature"]) for d in items],
            orientation="h",
            marker_color=["#10B981" if d["impact_roi_pts"] > 0 else "#EF4444" for d in items],
        ))
        fig.update_layout(width=700, height=320, margin=dict(l=10, r=10, t=30, b=10),
                          title="Impact on predicted ROI (percentage points)")
        return fig.to_image(format="png")
    except Exception:
        return None


class _ReportPDF(FPDF):
    def __init__(self, font_dir: Path = FONT_DIR, **kwargs):
        super().__init__(**kwargs)
        self.family, self.unicode = "Helvetica", False
        try:
            for style, name in FONT_FILES.items():
                self.add_font("DejaVu", style, str(font_dir / name))
            self.family, self.unicode = "DejaVu", True
        except Exception:  # font files missing/unreadable: core font, ₹ written as "Rs."
            pass

    def txt(self, text) -> str:
        return str(text) if self.unicode else _latin1(text)

    def header(self):
        self.set_font(self.family, "B", 15)
        self.set_text_color(*PURPLE)
        self.cell(0, 9, "InfluenceIQ - Campaign Prediction Report", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*PURPLE)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(3)

    def footer(self):
        self.set_y(-12)
        self.set_font(self.family, "I", 8)
        self.set_text_color(*GREY)
        self.cell(0, 6, f"Page {self.page_no()}  |  Amounts in Indian Rupees (INR)  |  Synthetic-data model output - directional only", align="C")


def _section(pdf: "_ReportPDF", title: str):
    pdf.ln(2)
    pdf.set_font(pdf.family, "B", 12)
    pdf.set_text_color(30, 30, 40)
    pdf.cell(0, 8, pdf.txt(title), new_x="LMARGIN", new_y="NEXT")


def _rows(pdf: "_ReportPDF", rows):
    pdf.set_font(pdf.family, "", 10)
    for label, value in rows:
        pdf.set_text_color(*GREY)
        pdf.cell(70, 5.2, pdf.txt(label))
        pdf.set_text_color(20, 20, 30)
        pdf.cell(0, 5.2, pdf.txt(value), new_x="LMARGIN", new_y="NEXT")


def build_prediction_pdf(record: Dict[str, Any], font_dir: Path = FONT_DIR) -> bytes:
    inputs = record.get("inputs") or {}
    drivers = record.get("drivers") or {"positive": [], "negative": []}
    prob = float(record.get("success_probability", 0))
    prob_pct = prob * 100 if prob <= 1.0 else prob  # saved rows store percent, live results a fraction

    pdf = _ReportPDF(font_dir=font_dir, format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font(pdf.family, "", 10)
    pdf.set_text_color(*GREY)
    generated = record.get("created_at") or datetime.now().strftime("%Y-%m-%d %H:%M")
    pdf.multi_cell(0, 5, pdf.txt(
        f"Campaign: {record.get('campaign_name', '-')}   |   Creator: @{record.get('influencer_username', '-')}   |   "
        f"{'Record #' + str(record['id']) + '   |   ' if record.get('id') else ''}Generated: {generated}"))

    _section(pdf, "Inputs")
    if inputs:
        _rows(pdf, [(FEATURE_LABELS.get(k, k), _fmt(k, v)) for k, v in inputs.items()])
    else:
        _rows(pdf, [("Follower count", f"{record.get('follower_count', 0):,}"),
                    ("Influencer fee", format_inr(record.get('est_cost', 0))),
                    ("Note", "Full input set not stored for this legacy record")])

    _section(pdf, "Predictions")
    roi_line = f"{record.get('predicted_roi', 0):+.1f}%"
    if record.get("model_roi") is not None:
        roi_line += f"  (ROI model raw output: {record['model_roi']:+.1f}%)"
    _rows(pdf, [
        ("Campaign engagement rate", f"{record.get('expected_engagement_rate', 0):.2f}%"),
        ("Estimated reach", f"{record.get('expected_reach', 0):,}"),
        ("Estimated impressions", f"{record.get('expected_impressions', 0):,}"),
        ("Expected likes / comments", f"{record.get('expected_likes', 0):,} / {record.get('expected_comments', 0):,}"),
        ("Expected conversions", f"{record.get('expected_conversions', 0):,} units"),
        ("Average order value", format_inr(record.get('avg_order_value', 0))),
        ("Total investment", format_inr(record.get('total_investment', record.get('budget', 0)))),
        ("Expected revenue", format_inr(record.get('expected_revenue', 0))),
        ("Net profit", format_inr(record.get('net_profit', 0), sign=True)),
        ("Predicted ROI", roi_line),
        ("Success probability", f"{prob_pct:.0f}%  ({'Likely success' if record.get('is_successful') else 'Below target'})"),
        ("Models", str(record.get("model_type_used", "-"))),
    ])

    _section(pdf, "What drives this ROI prediction")
    items = drivers.get("positive", []) + drivers.get("negative", [])
    if items:
        png = _drivers_chart_png(drivers)
        if png:
            import io
            pdf.image(io.BytesIO(png), w=pdf.epw)
        pdf.set_font(pdf.family, "", 10)
        for d in items:
            pdf.set_text_color(16, 150, 100) if d["impact_roi_pts"] > 0 else pdf.set_text_color(200, 50, 50)
            pdf.multi_cell(0, 5, pdf.txt(f"{'+' if d['impact_roi_pts'] > 0 else '-'} {d['sentence']}"),
                           align="L", new_x="LMARGIN", new_y="NEXT")
    else:
        _rows(pdf, [("Drivers", "Not available for this record")])

    pdf.ln(4)
    pdf.set_font(pdf.family, "I", 9)
    pdf.set_text_color(*GREY)
    pdf.multi_cell(0, 4.5, pdf.txt(DISCLAIMER))
    return bytes(pdf.output())
