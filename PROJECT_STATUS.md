# InfluenceIQ: Project Status

**Updated:** 27 November 2026 · **Phase:** final submission

## 1. Summary
Every issue raised in the 13 November 2026 audit is **resolved**. The project is priced in **Indian Rupees (₹)**: the dataset was
regenerated with Indian rate cards and order values, the models retrained in 898 s, and the full pytest suite (108 tests)
passes against a temporary database. Current metrics are in Section 3 and in `models/evaluation_metrics.json`.

## 2. Issue tracker

| # | Issue (from the audit) | Status | Fix | Evidence |
| --- | --- | --- | --- | --- |
| 4.1 | **Target leakage in the engagement model** (ER rebuilt from its own inputs; R² 0.989) | ✅ Resolved | Dataset split into pre-campaign history (`historical_engagement_rate`) and post-campaign outcome (`campaign_engagement_rate`, lognormal noise σ = 0.25). One `INPUT_COLUMNS` list; `FORBIDDEN_FEATURES` + `assert_no_forbidden()` in training, saved pipelines and inference | Holdout R² **0.618** (noise ceiling ≈ 0.6); tests assert no forbidden column in any saved pipeline and R² < 0.95 |
| 4.2a | **ROI denominator inconsistent** (fee only vs fee + production) | ✅ Resolved | `ml/finance.py` is the single source: investment = fee + production cost, ROI on investment. Used by generator, predictor, ROI calculator, API and PDF | `test_prediction_money_invariants`, `test_roi_calculator_finance` |
| 4.2b | **Revenue disconnected from conversions** (implied price erratic) | ✅ Resolved | `avg_order_value` input; revenue = conversions × AOV everywhere | Same tests; checked on every live API prediction |
| 4.3 | **Native boosting library hang on Python 3.14 / Windows** | ✅ Resolved | Dependency removed; scikit-learn only (Ridge, Random Forest, Gradient Boosting, Hist Gradient Boosting, Logistic Regression) | No such import or label anywhere in the code; `requirements.txt` pinned |
| 3.1 | **Predictions not linked to campaigns in the UI** | ✅ Resolved | "Link to campaign" selector (existing or new) on the predictor; `campaign_id` validated by the API; history grouped by campaign; `GET /api/campaigns/<id>/predictions` | `test_prediction_saved_and_linked` |
| 3.2 | **No PDF report** | ✅ Resolved | fpdf2 report with inputs, outcomes, finance, drivers and a synthetic-data disclaimer; on the predictor, in history and at `GET /api/predict/<id>/pdf` | `test_pdf_report` |
| 3.3 | **Meta API sandbox only** (Basic Display API since shut down) | ✅ Resolved | Graph API Business Discovery client: token and account id from `.env`, stats from the last 25 posts, Live/Mock label, Mock fallback, token redaction; "Fetch from Instagram" on two pages | `tests/test_instagram.py`, `test_fetch_from_instagram_fills_form` |
| 10.4 | **Model artifacts stale** | ✅ Resolved | Full regenerate + retrain; metrics, plots and `models/model_report.md` rewritten | `models/evaluation_metrics.json` generated 2026-11-26 19:26 UTC |
| - | Ad-hoc print-based tests touching the live DB | ✅ Resolved | pytest with a temp SQLite fixture, Flask `test_client()`, mocked network | `pytest -q`: 108 passed |
| - | **Currency switched from USD to INR** | ✅ Done | `CURRENCY_CODE`/`CURRENCY_SYMBOL` in `config.py`; `utils/currency.py` (`format_inr` with Indian grouping, `format_inr_short` with K / L / Cr) used for every displayed amount; generator re-priced on Indian rate cards (Nano ₹2K–15K … Mega ₹10 L+) and Indian AOVs; all money constants rescaled; Plotly ticks, CSV headers (`*_inr`) and API `"currency": "INR"`; PDF embeds DejaVu Sans for ₹ (falls back to "Rs."); older databases backed up to `*.usd-backup.db` and reseeded | `tests/test_currency.py` (formatting, PDF ₹, no `$` in `frontend/`, API tag, INR seeds, DB rebuild) |

## 3. Model metrics: before vs after (600-campaign holdout)

| Model | Audit (13 Nov, leaky) | Now | Baseline now |
| --- | --- | --- | --- |
| Engagement | Random Forest, R² 0.989, MAE 0.044 (invalid: leakage) | **Gradient Boosting**, R² **0.618**, MAE 1.135, RMSE 1.546 | R² 0.001, MAE 1.930 |
| ROI | Gradient Boosting, R² 0.465, MAE 25.51 | **Hist Gradient Boosting**, R² **0.673**, MAE 88.451, RMSE 197.606 | R² 0.001, MAE 203.612 |
| Success | Random Forest (balanced), ROC-AUC 0.807, F1 0.502, accuracy 78.5 % (below the 83.0 % majority rate) | **Logistic Regression (balanced)**, ROC-AUC **0.980**, PR-AUC 0.942, F1 0.857, precision 0.804, recall 0.918, accuracy 0.925 at threshold 0.62 | ROC-AUC 0.500, PR-AUC 0.245, accuracy 0.755 |

The ROI MAE is not comparable to the audit value: ROI is now computed on fee + production cost with revenue from
conversions × AOV, in rupees, which changes the target's scale (median ROI −70 %, 24.5 % of campaigns successful).
The success classifier scores higher than in the USD version because, at Indian prices, payback depends mostly on
order value against the creator fee, which the model sees. Models are chosen by 5-fold CV and tuned with `RandomizedSearchCV`
before a single holdout evaluation; the full comparison table is in `README.md` Section 5.

## 4. Feature status

| Area | Status |
| --- | --- |
| Executive dashboard, analyzer, predictor, ROI calculator, comparison, recommendations, history, model governance | Complete; all 8 pages render in tests |
| Predictor inputs | Production cost, AOV, content details, caption analyzer, model-based drivers chart |
| Model governance page | CV comparison, holdout metrics vs baselines, best parameters, plots, permutation importance |
| REST API | 21 routes, all exercised by tests; validators reject zero/negative followers, fee and AOV |
| Database | SQLite created by `bootstrap_database()` on first run (gitignored); forward-only column migration for older files |
| Launch | `python run_app.py` (or `start.bat` / `start.ps1`) starts API + Streamlit; Ctrl+C stops both |
| EDA | `notebooks/01_eda.ipynb`, executed with outputs |

## 5. Known limitations (not defects)
* Synthetic training data: metrics show the method is sound and leakage-free, not real-world accuracy.
* Reach, impressions and likes/comments at inference are rule-based derivations; only engagement, ROI and success are model outputs.
* Business Discovery exposes public counts only, for Business/Creator accounts; live calls were not tested here (no token), only mocked.
* Single-user SQLite app without authentication.
* Streamlit warns that `use_container_width` is deprecated; it still works on the pinned 1.67.0 but should be replaced with `width=` before upgrading.
