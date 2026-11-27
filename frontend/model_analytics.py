"""
InfluenceIQ - Module 8: Machine Learning Analytics, Explainability & Meta API Architecture
"""
import streamlit as st
import pandas as pd
import json
import plotly.graph_objects as go
import plotly.express as px
from config import MODEL_METRICS_PATH, MODELS_DIR, THEME, API_BASE_URL, API_PORT
from html import escape
from frontend.components import render_top_banner, render_stat_card, get_plotly_layout, render_html, card, section_heading, _api_online
from backend.services.instagram_service import InstagramGraphAPIClient
from database.database import get_db_session
from database.models import Prediction
from ml.predict import FEATURE_LABELS

TASKS = {"engagement": "Campaign Engagement Rate", "roi": "Campaign ROI %", "classifier": "Campaign Success"}
METRIC_NAMES = {"r2": "R²", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "neg_mean_absolute_error": "MAE"}


def _importance_chart(feats, color, metric):
    df = pd.DataFrame(feats).sort_values("importance", ascending=True)
    fig = go.Figure(go.Bar(
        x=df["importance"], y=[FEATURE_LABELS.get(f, f) for f in df["feature"]], orientation="h", marker_color=color,
        error_x=dict(type="data", array=df["std"], color="#4B5563", thickness=1) if "std" in df else None,
        text=[f"{v:.3f}" for v in df["importance"]], textposition="auto",
        hovertemplate="%{y}: %{x:.3f}<extra></extra>",
    ))
    fig.update_layout(get_plotly_layout(height=max(300, 30 * len(df) + 60)))
    fig.update_layout(margin=dict(l=10, r=20, t=10, b=40))
    fig.update_yaxes(automargin=True)
    fig.update_xaxes(title=f"Drop in holdout {METRIC_NAMES.get(metric, metric)} when shuffled")
    return fig


def _status_row(name, ok, value, detail):
    tone = "badge-success" if ok else "badge-warning"
    return (f"<div class='kv-row'><span>{escape(name)}</span><b><span class='badge {tone}'>{escape(value)}</span></b></div>"
            f"<div class='muted-note' style='margin:0.2rem 0 0.5rem'>{escape(detail)}</div>")


def render_model_analytics():
    render_top_banner(
        title="ML Architecture, Model Governance & Explainability",
        subtitle="How the three models were selected and evaluated, what drives them, and the status of every integration.",
        badge_text="AI Governance"
    )

    # Load metrics JSON
    metrics_data = {}
    if MODEL_METRICS_PATH.exists():
        with open(MODEL_METRICS_PATH, "r") as f:
            metrics_data = json.load(f)
    models = metrics_data.get("models", {})
    with get_db_session() as session:
        n_saved = session.query(Prediction).count()

    # 1. Model Overview
    with card("Model Overview"):
        if not models:
            st.info("No evaluation metrics found. Run `python ml/train_all.py` to train and evaluate the models.")
            return
        render_html(f"""
        <div style="display:flex; gap:0.5rem; flex-wrap:wrap; margin-bottom:0.6rem">
            <span class="badge badge-warning">Synthetic benchmark data</span>
            <span class="badge badge-neutral">{metrics_data.get('test_samples', '?')} holdout campaigns</span>
            <span class="badge badge-neutral">Trained {escape(str(metrics_data.get('generated_at', '—')))} UTC</span>
            <span class="badge badge-primary">{n_saved:,} real predictions saved in the app</span>
        </div>
        """)
        st.caption("Every metric on this page comes from the synthetic holdout set used in training. "
                   "The saved-prediction count is the number of actual runs users stored in Campaign History; those have no ground truth to score against.")
        cols = st.columns(len([k for k in TASKS if k in models]))
        for col, (key, title) in zip(cols, [(k, t) for k, t in TASKS.items() if k in models]):
            m = models[key]
            if key == "classifier":
                value, sub = f"{m['roc_auc']:.3f}", f"ROC-AUC · F1 {m['f1_score']:.3f} at threshold {m.get('decision_threshold', 0.5)}"
            else:
                value, sub = f"{m['r2_score']:.3f}", f"Holdout R² · MAE {m['mae']:.2f}"
            with col:
                render_stat_card(title, value, f"{m.get('name', '-')} — {sub}", neutral=True, variant="primary")

    # 2. Model Performance (holdout vs baseline)
    with card("Model Performance"):
        st.caption("Holdout metrics for the selected model of each task, compared with a naive baseline "
                   "(mean prediction for regressors, majority class / chance for the classifier).")
        tabs = st.tabs([TASKS[k] for k in TASKS if k in models])
        for tab, key in zip(tabs, [k for k in TASKS if k in models]):
            m, b = models[key], models[key].get("baseline", {})
            with tab:
                st.markdown(f"**Selected model:** {escape(str(m.get('name', '-')))} · target `{m.get('target', '-')}`")
                c1, c2, c3, c4 = st.columns(4)
                if key == "classifier":
                    c1.metric("ROC-AUC", f"{m['roc_auc']:.3f}", f"{m['roc_auc'] - b.get('roc_auc', 0.5):+.3f} vs chance")
                    c2.metric("PR-AUC", f"{m['pr_auc']:.3f}", f"{m['pr_auc'] - b.get('pr_auc', 0):+.3f} vs positive rate")
                    c3.metric("F1", f"{m['f1_score']:.3f}", f"threshold {m.get('decision_threshold', 0.5)}", delta_color="off")
                    c4.metric("Accuracy", f"{m['accuracy'] * 100:.1f}%", f"majority baseline {b.get('accuracy', 0) * 100:.1f}%", delta_color="off")
                else:
                    c1.metric("Holdout R²", f"{m['r2_score']:.3f}", f"{m['r2_score'] - b.get('r2_score', 0):+.3f} vs mean baseline")
                    c2.metric("MAE", f"{m['mae']:.2f}", f"{m['mae'] - b.get('mae', 0):+.2f} vs baseline", delta_color="inverse")
                    c3.metric("RMSE", f"{m['rmse']:.2f}", f"{m['rmse'] - b.get('rmse', 0):+.2f} vs baseline", delta_color="inverse")
                    c4.metric("Baseline R²", f"{b.get('r2_score', 0):.3f}", None)
                    plots = [MODELS_DIR / rel for rel in m.get("plots", []) if (MODELS_DIR / rel).exists()]
                    if plots:
                        section_heading("Diagnostic plots (holdout)")
                        for col, img in zip(st.columns(len(plots)), plots):
                            col.image(str(img), use_container_width=True)
                with st.expander("Best hyperparameters"):
                    st.json(m.get("best_params", {}))

    # 3. Cross-validation Results
    with card("Cross-validation Results"):
        st.caption(f"5-fold cross-validation on the train split → RandomizedSearchCV on the best 1–2 candidates → refit → one evaluation on "
                   f"{metrics_data.get('test_samples', '?')} holdout campaigns. 🏆 marks the selected model.")
        tabs = st.tabs([TASKS[k] for k in TASKS if k in models])
        for tab, key in zip(tabs, [k for k in TASKS if k in models]):
            m = models[key]
            is_clf = key == "classifier"
            cols = ["roc_auc", "pr_auc", "f1"] if is_clf else ["r2", "mae", "rmse"]
            heads = ["CV ROC-AUC", "CV PR-AUC", "CV F1 @0.5"] if is_clf else ["CV R²", "CV MAE", "CV RMSE"]
            tuned = {t["model"]: t for t in m.get("tuned", [])}
            rows = []
            for r in sorted(m.get("cv_results", []), key=lambda r: r[f"cv_{cols[0]}_mean"], reverse=True):
                row = {"Model": ("🏆 " if r["model"] == m.get("name") else "") + r["model"]}
                for c, h in zip(cols, heads):
                    row[h] = f"{r[f'cv_{c}_mean']:.3f} ± {r[f'cv_{c}_std']:.3f}"
                t = tuned.get(r["model"])
                row["Tuned CV"] = f"{t[f'cv_{cols[0]}_best']:.3f} ± {t['cv_best_std']:.3f}" if t else "-"
                rows.append(row)
            with tab:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True,
                             column_config={"Model": st.column_config.TextColumn(width="large")})

    clf = models.get("classifier")
    if clf:
        col_cm, col_curves = st.columns([1, 1.6], gap="medium")
        # 4. Confusion Matrix (holdout counts from the metrics file)
        with col_cm:
            with card("Confusion Matrix"):
                cm = clf.get("confusion_matrix")
                if cm:
                    labels = ["Sub-target", "Success"]
                    fig_cm = go.Figure(go.Heatmap(
                        z=cm, x=[f"Predicted {l}" for l in labels], y=[f"Actual {l}" for l in labels],
                        colorscale=[[0, "#182132"], [1, "#8B5CF6"]], showscale=False,
                        text=[[f"{v:,}" for v in row] for row in cm], texttemplate="%{text}", textfont=dict(size=18, color="#F3F4F6"),
                        hovertemplate="%{y} · %{x}: %{z}<extra></extra>",
                    ))
                    fig_cm.update_layout(get_plotly_layout(height=300))
                    fig_cm.update_layout(margin=dict(l=10, r=10, t=10, b=30))
                    fig_cm.update_yaxes(autorange="reversed", automargin=True)
                    fig_cm.update_xaxes(automargin=True)
                    st.plotly_chart(fig_cm, use_container_width=True)
                    p1, p2 = st.columns(2)
                    with p1:
                        render_stat_card("Precision", f"{clf['precision']:.3f}", "Predicted successes that were right", neutral=True, variant="compact")
                    with p2:
                        render_stat_card("Recall", f"{clf['recall']:.3f}", "Actual successes found", neutral=True, variant="compact")
                    st.caption(f"Threshold {clf.get('decision_threshold', 0.5)} on {metrics_data.get('test_samples', '?')} holdout campaigns.")
                else:
                    st.info("Confusion matrix not recorded in the metrics file.")
        # 5. ROC and PR curves (rendered at training time)
        with col_curves:
            with card("ROC and PR Curves"):
                curve_imgs = [MODELS_DIR / rel for rel in clf.get("plots", []) if "confusion" not in rel and (MODELS_DIR / rel).exists()]
                if curve_imgs:
                    for col, img in zip(st.columns(len(curve_imgs)), curve_imgs):
                        col.image(str(img), use_container_width=True)
                    st.caption(f"ROC-AUC {clf['roc_auc']:.3f} · PR-AUC {clf['pr_auc']:.3f} "
                               f"(chance PR-AUC = positive rate {clf.get('baseline', {}).get('pr_auc', 0):.3f}). "
                               "Curves were drawn on the holdout set when the model was trained.")
                else:
                    st.info("Curve images not found. Re-run training to regenerate them.")

    # 6. Feature Importance
    with card("Feature Importance"):
        st.caption("Permutation importance on the holdout set: how much the score drops when one input is shuffled. "
                   "Error bars show the spread over 5 repeats.")
        tabs = st.tabs([TASKS[k] for k in TASKS if k in models])
        colors = {"engagement": "#8B5CF6", "roi": "#3B82F6", "classifier": "#10B981"}
        for tab, key in zip(tabs, [k for k in TASKS if k in models]):
            with tab:
                feats = models[key].get("top_features", [])
                if feats:
                    st.plotly_chart(_importance_chart(feats, colors[key], models[key].get("cv_primary_metric", "r2")), use_container_width=True)
                else:
                    st.info("Feature importance data unavailable.")

    # 7. API and Integration Status
    with card("API and Integration Status"):
        client = InstagramGraphAPIClient()
        token_status = client.verify_token()
        api_ok = _api_online(f"{API_BASE_URL}/health")
        live = bool(token_status.get("valid")) and client.is_connected

        col_status, col_test = st.columns([1, 1.2], gap="medium")
        with col_status:
            section_heading("Live status")
            render_html(
                _status_row("Meta Graph API", live, "Live" if live else "Mock / sandbox",
                            f"{client.GRAPH_API_VERSION} · token {token_status['status'].lower()}"
                            + ("" if live else " · lookups return generated mock profiles, clearly labelled 'Mock'"))
                + _status_row("InfluenceIQ REST API", api_ok, f"Online · port {API_PORT}" if api_ok else f"Offline · port {API_PORT}",
                              f"{API_BASE_URL} (health endpoint checked every 30 s)")
                + _status_row("Prediction models", True, f"{len(models)}/3 evaluated", "Loaded from the models/ folder; metrics from synthetic holdout data")
                + _status_row("Campaign database", True, f"{n_saved:,} saved predictions", "SQLite; these are real user runs, not benchmark data")
            )
            with st.expander("Platform policy & data sources"):
                render_html(f"""
                <div class="detail-panel" style="margin:0">
                    <ul>
                        <li><b>No Scraping:</b> Zero unauthorized web scraping or reverse-engineered private endpoints.</li>
                        <li><b>Official Meta Graph API {client.GRAPH_API_VERSION}:</b> Business Discovery lookups through your own IG Business account (<code>instagram_basic</code>, <code>pages_show_list</code>, <code>pages_read_engagement</code>). Token and account id are read from <code>.env</code>.</li>
                        <li><b>Demonstration & Sandbox Mode:</b> Automatically engages resilient benchmark simulations when external tokens are omitted, allowing full offline development and evaluations.</li>
                        <li><b>CSV Ingestion Pipeline:</b> Supports manual profile diagnostics and batch CSV ingestion without requiring live API keys.</li>
                    </ul>
                </div>
                """)
        with col_test:
            section_heading("Test Business Discovery")
            st.caption("Falls back to a Mock profile without credentials; the result's `source` field says which.")
            test_user = st.text_input("Business Discovery lookup (username)", value="alex_techlab").strip()
            if st.button("Query Business Discovery"):
                sim_res = client.fetch_public_business_profile(test_user)
                src = sim_res.get("source", "Mock")
                st.markdown(f"<span class='badge {'badge-success' if src == 'Live' else 'badge-warning'}'>{escape(str(src))}</span>",
                            unsafe_allow_html=True)
                st.json(sim_res)
