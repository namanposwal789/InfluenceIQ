# InfluenceIQ: Influencer Campaign Performance Prediction

InfluenceIQ predicts how a sponsored Instagram campaign will perform **before** a brand pays for it: engagement, reach,
conversions, revenue, ROI and the probability that the campaign succeeds. It pairs three scikit-learn models with a
Flask REST API, a SQLite store and an eight-page Streamlit app.

> All models are trained on **synthetic** data (see [Limitations](#11-limitations)). Treat predictions as directional.

## Contents
1. [Problem statement](#1-problem-statement)
2. [Architecture](#2-architecture)
3. [Dataset design: history vs outcome](#3-dataset-design-history-vs-outcome)
4. [Features](#4-features)
5. [Modelling and results](#5-modelling-and-results)
6. [Application](#6-application)
7. [How to run](#7-how-to-run)
8. [Tests](#8-tests)
9. [Instagram Graph API setup](#9-instagram-graph-api-setup)
10. [REST API](#10-rest-api)
11. [Limitations](#11-limitations)
12. [Future work](#12-future-work)

---

## 1. Problem statement
Brands choose creators largely on follower count and gut feel, then learn after the campaign whether it paid off.
The questions a marketer needs answered up front are:

* How much engagement will this creator's sponsored post get, given their history, the content format and the post itself?
* After the creator fee **and** production cost, will the campaign return money (ROI), and how sure are we?
* Which inputs (price, format, caption, timing) move the result, so the brief can be changed before signing?

InfluenceIQ answers these from information available before posting only. Nothing the model sees is measured after the
campaign runs; that rule is enforced in code (Section 4).

## 2. Architecture

```mermaid
flowchart LR
    subgraph Offline training
        G[ml/generate_dataset.py<br/>synthetic campaigns, seed 42] --> P[ml/data_preprocessing.py<br/>clean + stratified 80/20 split]
        P --> T[ml/training.py<br/>5-fold CV, RandomizedSearchCV,<br/>holdout evaluation]
        T --> M[(models/*.joblib<br/>evaluation_metrics.json<br/>plots, model_report.md)]
    end

    subgraph Runtime
        UI[Streamlit app.py<br/>8 pages, port 8501]
        API[Flask backend/app.py<br/>REST API, port 5001]
        S[backend/services<br/>prediction, recommendations,<br/>Instagram, PDF reports]
        PR[ml/predict.py<br/>pipelines + drivers + finance]
        F[ml/finance.py<br/>single source of money math]
        DB[(SQLite<br/>database/influenceiq.db)]
        IG[Instagram Graph API<br/>Business Discovery]
    end

    M --> PR
    UI --> S
    API --> S
    S --> PR
    PR --> F
    S --> DB
    S -->|token from .env; Mock fallback| IG
```

| Layer | Path | Responsibility |
| --- | --- | --- |
| Data & training | `ml/generate_dataset.py`, `ml/data_preprocessing.py`, `ml/training.py`, `ml/train_all.py` | Generate data, split, compare models, tune, evaluate, save |
| Features | `ml/feature_engineering.py` | Column lists, leakage guard, engineered features, preprocessing |
| Inference | `ml/predict.py`, `ml/finance.py`, `ml/caption.py` | Predictions, per-prediction drivers, ROI math, caption parsing |
| Services | `backend/services/` | Prediction persistence, recommendations, Instagram client, PDF reports |
| API | `backend/app.py`, `backend/routes/`, `backend/schemas/validators.py` | REST endpoints with input validation |
| Storage | `database/` | SQLAlchemy models, CRUD, seed data, forward-only column migration |
| UI | `app.py`, `frontend/` | Streamlit pages |

## 3. Dataset design: history vs outcome
`ml/generate_dataset.py` writes 3,000 campaigns (fixed seed, so it regenerates byte-for-byte). Every row has two kinds of column:

| | Known before the campaign (features) | Known only after the campaign (targets) |
| --- | --- | --- |
| Creator | followers, niche, `historical_engagement_rate`, `historical_avg_likes`, `historical_avg_comments` | |
| Campaign | product category, content format, duration, creator fee, production cost, average order value | |
| Content | caption length, hashtags, call to action, discount code, posting hour/day, paid-partnership label, media items | |
| Outcome | | `campaign_engagement_rate`, interactions, reach, impressions, clicks, conversions, revenue, net profit, ROAS, `roi_percentage`, `is_successful` |

How outcomes are generated:

1. **History first.** A creator's historical engagement rate comes from niche and follower tier plus noise (smaller accounts engage more).
2. **Campaign engagement** = historical ER × format multiplier × niche–product synergy × content effects (call to action, hashtags, timing, …)
   × **lognormal noise (σ = 0.25)**. The noise is independent of every input, so the target is never an arithmetic identity of a
   feature, and it caps achievable R² for engagement at about 0.6.
3. **Funnel.** Reach grows with followers, format and the engagement lift over history; clicks come from reach (higher with a call
   to action); conversions are Poisson draws from clicks × a niche/format conversion rate (higher with a discount code).
4. **Money** goes through `ml/finance.py` only: revenue = conversions × AOV; total investment = creator fee + production cost;
   ROI % = (revenue − investment) / investment × 100.
5. **Success** = ROI ≥ 15 % and campaign ER ≥ 2 % (24.5 % of campaigns; the classifier handles the imbalance).

### Currency and pricing (INR)
Every amount is in **Indian Rupees (₹)**. `config.py` sets `CURRENCY_CODE = "INR"` and `CURRENCY_SYMBOL = "₹"`, and
`utils/currency.py` formats all money: `format_inr` uses Indian digit grouping (₹12,34,567) and `format_inr_short` uses
K / lakh / crore (₹45.2K, ₹3.4 L, ₹1.25 Cr). Pricing assumptions (commented in `ml/feature_engineering.py` and
`ml/generate_dataset.py`):

| Tier | Followers | Creator fee per post |
| --- | --- | --- |
| Nano | 1K–10K | ₹2K–15K |
| Micro | 10K–100K | ₹15K–1 L |
| Mid-Tier | 100K–500K | ₹1 L–4 L |
| Macro | 500K–1M | ₹4 L–10 L |
| Mega | 1M+ | ₹10 L+ |

Fees are interpolated on log(followers) within each band (`typical_fee_inr`), then varied by niche and historical
engagement. Production costs ₹1,500–10,000 plus 5–30 % of the fee. Average order values follow Indian D2C prices
(food ₹450, software ₹500, cosmetics ₹900, supplements ₹1,800, apparel ₹2,000, electronics ₹15,000, luxury & travel
₹25,000). At these prices low-AOV categories usually lose money on a single post, so median ROI is about −70 %.
The PDF report embeds DejaVu Sans (`assets/fonts/`, license included) so ₹ renders; without the font it prints "Rs.".
Databases created before the INR switch are copied to `*.usd-backup.db` and reseeded in rupees on first start
(SQLite `user_version` 2).

`notebooks/01_eda.ipynb` explores the data (distributions, followers vs ER, ROI by niche and format, content effects,
correlations, class balance) and lists the synthetic-data caveats.

## 4. Features
The model input is exactly 19 pre-campaign columns (`INPUT_COLUMNS` in `ml/feature_engineering.py`). The pipeline adds
11 engineered features: follower tier, log followers, historical interactions, cost per engagement, cost per 1k followers,
log total investment, log break-even units, niche–product synergy, hashtag bucket, weekend flag and time of day. Categoricals
are one-hot encoded and numerics standardised inside the saved pipeline, so raw inputs go in and predictions come out.

**Leakage guard.** `FORBIDDEN_FEATURES` lists every outcome column. Training, the saved pipelines and inference all call
`assert_no_forbidden()`, which raises if any outcome column reaches the features. Tests check the saved models' inputs and fail
if engagement R² reaches 0.95 (a sign of leakage).

**Drivers.** Each prediction comes with model-based reasons: every input is swapped for its training-set median/mode and
the change in predicted ROI is reported (top 5 positive, top 3 negative).

**Caption analyzer.** `ml/caption.py` reads a draft caption and fills caption length, hashtag count, call to action and
discount-code fields.

## 5. Modelling and results
Pipeline (`ml/training.py`), per task:

1. 5-fold cross-validation of every candidate on the 2,400-row training split (a dummy baseline included).
2. `RandomizedSearchCV` (15 iterations, 5 folds, `random_state=42`) on the leader, plus the runner-up when it is within one standard deviation.
3. Refit the best configuration on the full training split; evaluate **once** on the 600-row holdout.
4. Classifier only: choose the decision threshold that maximises F1 using out-of-fold training predictions (never the holdout).

Training is scikit-learn only and takes about 15 minutes on a laptop (`n_jobs=1`). The numbers below are copied from
`models/evaluation_metrics.json`.

### Holdout results (600 campaigns)

| Task | Target | Selected model | Holdout metrics | Baseline |
| --- | --- | --- | --- | --- |
| Engagement | `campaign_engagement_rate` | Gradient Boosting | R² **0.618**, MAE 1.135, RMSE 1.546 | mean: R² 0.001, MAE 1.930 |
| ROI | `roi_percentage` | Hist Gradient Boosting | R² **0.673**, MAE 88.451, RMSE 197.606 | mean: R² 0.001, MAE 203.612 |
| Success | `is_successful` | Logistic Regression (balanced), threshold 0.62 | ROC-AUC **0.980**, PR-AUC 0.942, F1 0.857, precision 0.804, recall 0.918, accuracy 0.925 | ROC-AUC 0.500, PR-AUC 0.245, accuracy 0.755 |

The engagement R² is close to the noise ceiling built into the generator (about 0.6), which is the expected
result for a model without leakage. The earlier version of this project reported R² 0.989 because the target was
reconstructable from its inputs; see `PROJECT_STATUS.md`. Success is easy to separate under INR pricing: whether a
single post pays back depends mostly on the product's order value against the creator fee, which the model sees.
ROI errors are in percentage points; the target has a long right tail (median −70 %, mean +58 %), hence the large RMSE.

### 5-fold cross-validation comparison (training split)

**Engagement** (R² / MAE)

| Model | CV R² | CV MAE | Tuned CV R² |
| --- | --- | --- | --- |
| Gradient Boosting (selected) | 0.653 ± 0.021 | 1.056 | 0.654 |
| Ridge | 0.639 ± 0.028 | 1.082 | 0.641 |
| Hist Gradient Boosting | 0.636 ± 0.018 | 1.074 | - |
| Random Forest | 0.626 ± 0.018 | 1.097 | - |
| Dummy (mean) | -0.002 ± 0.002 | 1.894 | - |

**ROI** (R² / MAE)

| Model | CV R² | CV MAE | Tuned CV R² |
| --- | --- | --- | --- |
| Random Forest | 0.610 ± 0.048 | 84.824 | 0.610 |
| Hist Gradient Boosting (selected) | 0.597 ± 0.102 | 84.011 | 0.623 |
| Gradient Boosting | 0.593 ± 0.100 | 85.346 | - |
| Ridge | 0.507 ± 0.060 | 128.899 | - |
| Dummy (mean) | -0.001 ± 0.001 | 194.854 | - |

**Success** (ROC-AUC / PR-AUC / F1 at 0.5)

| Model | CV ROC-AUC | CV PR-AUC | CV F1 | Tuned CV ROC-AUC |
| --- | --- | --- | --- | --- |
| Logistic Regression, balanced (selected) | 0.978 ± 0.004 | 0.926 | 0.876 | 0.978 |
| Hist Gradient Boosting, balanced | 0.975 ± 0.005 | 0.923 | 0.866 | 0.976 |
| Random Forest, balanced | 0.972 ± 0.005 | 0.909 | 0.868 | - |
| Dummy (most frequent) | 0.500 ± 0.000 | 0.245 | 0.000 | - |

The model with the best tuned CV score wins.

**Most important inputs** (permutation importance on the holdout): engagement relies on `historical_engagement_rate`, `content_format`;
ROI on `avg_order_value`, `content_format`, `historical_avg_likes`, `est_collaboration_cost`; success on `product_category`, `est_collaboration_cost`, `follower_count`, `avg_order_value`. Plots
(actual vs predicted, residuals, ROC, PR, confusion matrix) are in `models/plots/`, and the full report in `models/model_report.md`.

## 6. Application
| Page | What it does |
| --- | --- |
| Executive Dashboard | KPIs, ROI by niche, creator scale vs ROI, recent predictions |
| Influencer Analyzer | Creator diagnostic score, engagement quality, SWOT, CSV bulk import, **Fetch from Instagram** |
| AI Campaign Predictor | Full prediction with drivers chart, caption analyzer, campaign linking, PDF download, **Fetch from Instagram** |
| ROI & Scenario Calculator | Break-even and worst/expected/best scenarios using `ml/finance.py` |
| Influencer Comparison | Up to 5 creators side by side with a radar chart |
| Smart Recommendations | Ranks creators for a brief (budget, niche, objective) |
| Campaign History & Export | Saved predictions grouped by campaign, drivers, CSV and PDF export |
| Model Governance & API | CV comparison, holdout metrics, plots, feature importance, Graph API status |

## 7. How to run
Requires Python 3.14 (tested on Windows 11).

```bash
pip install -r requirements.txt
python run_app.py
```

`run_app.py` creates `database/influenceiq.db` with sample data on first run (the file is gitignored), then starts the
Flask API on <http://127.0.0.1:5001> and the Streamlit app on <http://localhost:8501>. **Ctrl+C stops both.**
On Windows, `start.bat` or `start.ps1` run the same command.

Run one side only:
```bash
streamlit run app.py          # UI only
python backend/app.py         # API only
```

Regenerate the dataset and retrain from scratch (about 15 minutes; overwrites `models/`):
```bash
python ml/generate_dataset.py
python ml/train_all.py
```
`train_all.py` also generates the dataset if it is missing. The EDA notebook can be re-run in Jupyter/VS Code or with
`jupyter nbconvert --execute`.

## 8. Tests
```bash
pytest -q
```
(`python tests/run_all_tests.py` does the same.) 108 tests, about 50 seconds. They need the trained models and the dataset.

* **Isolation:** `tests/conftest.py` points the app at a temp SQLite file (`INFLUENCEIQ_DB_PATH`), seeds a fresh copy for each
  test and deletes it afterwards; `database/influenceiq.db` is never opened. Meta credentials are blanked and `requests.get` is
  blocked, so no test uses the network.
* **API:** every Flask route through `test_client()` (a test fails if a route is added without coverage), validation errors,
  CSV import and the PDF report.
* **ML:** no forbidden column in any saved pipeline's inputs; engagement holdout R² < 0.95; revenue = conversions × AOV and
  ROI = `finance.roi_pct`; identical input gives identical output; validators reject zero/negative followers, fee and AOV.
* **Frontend:** every Streamlit page renders headlessly (AppTest); caption analyzer and Fetch from Instagram fill the forms.
* **Currency:** `format_inr`/`format_inr_short` outputs, ₹ in the PDF (and the "Rs." fallback), no `$` in `frontend/`,
  `"currency": "INR"` on API responses, INR seed prices, and the one-time rebuild of USD-era databases.
* **Instagram:** response parsing from a canned payload, Mock fallback on errors and without a token, token redaction.

## 9. Instagram Graph API setup
The Instagram Basic Display API is shut down. InfluenceIQ uses the Graph API **Business Discovery** endpoint, which returns
public metrics for any Business/Creator account, queried through your own IG Business account:

```
GET /{IG_BUSINESS_ACCOUNT_ID}?fields=business_discovery.username(X){followers_count,media_count,
    media.limit(25){like_count,comments_count,caption,media_type,timestamp}}
```

From the last 25 posts it computes average likes and comments, historical engagement rate, average hashtags and caption
length, the dominant media type (mapped to a content format) and the most common posting hour (UTC). Results are labelled
**Live** or **Mock**: without credentials, or if the call fails, a deterministic sandbox profile is used and the reason is shown.

1. Convert an Instagram account you own to a **Business** or **Creator** account and connect it to a Facebook Page.
2. Create an app at [developers.facebook.com](https://developers.facebook.com/) and add the Instagram Graph API product.
3. In the Graph API Explorer, generate a user token with `instagram_basic`, `pages_show_list` and `pages_read_engagement`,
   then exchange it for a long-lived token (about 60 days).
4. Find your IG Business account id: `GET /me/accounts`, then `GET /{page-id}?fields=instagram_business_account`.
5. Copy `.env.example` to `.env` and set `META_GRAPH_ACCESS_TOKEN` and `IG_BUSINESS_ACCOUNT_ID`
   (optionally `META_GRAPH_API_VERSION`, default `v23.0`). `.env` is gitignored; the token is never logged or shown
   (error messages are redacted).
6. Restart the app. The Model Governance & API page shows the token status.

Business Discovery only works for Business/Creator accounts, and `like_count` is missing when a creator hides likes
(counted as 0). No scraping or private APIs are used. CSV import works without credentials.

## 10. REST API
Base URL `http://127.0.0.1:5001`. JSON in and out.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/`, `/api/health` | Service info, health check |
| GET, POST | `/api/influencers` | List (`?limit=`), create/update a creator |
| GET, DELETE | `/api/influencers/<id>` | Get or delete a creator |
| POST | `/api/influencers/analyze` | Diagnostic score and SWOT |
| POST | `/api/influencers/import-csv` | Bulk import (multipart `file`; see `data/sample/sample_campaign_import.csv`) |
| GET, POST | `/api/campaigns` | List or create campaigns |
| GET | `/api/campaigns/<id>`, `/api/campaigns/<id>/predictions` | Campaign and its linked predictions |
| POST | `/api/predict` | Predict (`?save=false` to skip saving); optional `campaign_id` links it to a campaign |
| GET | `/api/predict/history` | Saved predictions |
| GET, DELETE | `/api/predict/<id>` | Get or delete a prediction |
| GET | `/api/predict/<id>/pdf` | PDF report for a saved prediction |
| GET | `/api/analytics/dashboard` | Dashboard KPIs and chart data |
| POST | `/api/analytics/roi-calculate` | Break-even and scenarios (`influencer_fees`, `production_cost`, `product_price`, …) |
| POST | `/api/analytics/recommend` | Ranked creators for a brief |
| GET | `/api/analytics/models/info` | Model metadata and metrics |

Example:
```bash
curl -X POST "http://127.0.0.1:5001/api/predict?save=false" -H "Content-Type: application/json" -d '{
  "follower_count": 85000, "influencer_niche": "Fashion & Style", "product_category": "Apparel & Footwear",
  "content_format": "Instagram Reel", "est_collaboration_cost": 87000, "production_cost": 21000,
  "avg_order_value": 2000, "historical_avg_likes": 3500, "historical_avg_comments": 150}'
```
All amounts are rupees; every JSON response carries `"currency": "INR"`. Invalid input (for example zero followers, a non-positive fee or AOV, an unknown niche or format) returns HTTP 400 with a message.

## 11. Limitations
* **Synthetic data.** The models learn the generator's assumptions (format multipliers, niche–product synergy, funnel rates,
  AOV per category, Indian rate cards), not real Instagram behaviour. The metrics above show the method works and is leakage-free; they are not
  evidence of real-world accuracy.
* **Independent rows.** No repeat creators or time order, so a random split is valid here. Real data would need creator- or
  time-grouped validation.
* **Partly rule-based outputs.** Only engagement, ROI and success come from models. At inference, reach and impressions are
  rule-of-thumb multiples of followers and format, likes/comments are split from predicted engagement, and conversions are
  implied by the ROI model. All are point predictions without intervals.
* **Instagram data is shallow.** Business Discovery gives public counts only (no reach, saves or audience demographics) and
  only for Business/Creator accounts. Posting hours are in UTC.
* **Single-user app.** SQLite, no authentication; the schema migration only adds columns.

## 12. Future work
* Train and validate on real campaign outcomes (brand-supplied results or the Instagram Insights API for owned accounts),
  with creator-grouped and time-based splits.
* Prediction intervals (quantile gradient boosting or conformal prediction).
* Calibrated success probabilities and cost-sensitive thresholds per brand.
* Authentication, PostgreSQL and Alembic migrations for multi-user deployment.
* Scheduled token refresh for long-lived Meta tokens.
