"""
InfluenceIQ - Model Evaluation Reporting
Turns the results of ml/training.py into:
- models/evaluation_metrics.json (CV mean±std, best params, test metrics, baselines, permutation importances)
- models/plots/*.png (actual vs predicted, residuals, confusion matrix, ROC, PR)
- models/model_report.md (model-comparison tables)
- a ModelEvaluation row per model in SQLite
"""
import sys
import json
from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import matplotlib
matplotlib.use("Agg")  # headless: files only
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay

from config import MODELS_DIR, MODEL_METRICS_PATH
from database.database import get_db_session
from database.models import ModelEvaluation

PLOTS_DIR = MODELS_DIR / "plots"
TASK_TITLES = {
    "engagement": "Campaign Engagement Rate (%)",
    "roi": "Campaign ROI (%)",
    "classifier": "Campaign Success",
}


def _save(fig, name: str) -> str:
    path = PLOTS_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return f"plots/{name}"


def save_plots(key: str, plot: dict, metrics: dict) -> list:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    title = f"{TASK_TITLES[key]} - {metrics['name']}"
    files = []
    if "y_prob" in plot:
        fig, ax = plt.subplots(figsize=(5, 4.5))
        ConfusionMatrixDisplay.from_predictions(plot["y_true"], plot["y_pred"], display_labels=["Fail", "Success"],
                                                cmap="Purples", ax=ax, colorbar=False)
        ax.set_title(f"Confusion matrix (threshold {metrics['decision_threshold']})")
        files.append(_save(fig, f"{key}_confusion_matrix.png"))

        fig, ax = plt.subplots(figsize=(5, 4.5))
        RocCurveDisplay.from_predictions(plot["y_true"], plot["y_prob"], ax=ax, name=metrics["name"])
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
        ax.set_title(f"ROC curve (AUC {metrics['roc_auc']:.3f})")
        files.append(_save(fig, f"{key}_roc.png"))

        fig, ax = plt.subplots(figsize=(5, 4.5))
        PrecisionRecallDisplay.from_predictions(plot["y_true"], plot["y_prob"], ax=ax, name=metrics["name"])
        ax.axhline(metrics["baseline"]["pr_auc"], color="k", ls="--", lw=1, label="Positive rate")
        ax.set_title(f"Precision-recall (AP {metrics['pr_auc']:.3f})")
        files.append(_save(fig, f"{key}_pr.png"))
    else:
        y, p = plot["y_true"], plot["y_pred"]
        fig, ax = plt.subplots(figsize=(5, 4.5))
        ax.scatter(y, p, s=10, alpha=0.5)
        lo, hi = float(min(y.min(), p.min())), float(max(y.max(), p.max()))
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title(f"{title}\nR² {metrics['r2_score']:.3f}", fontsize=10)
        files.append(_save(fig, f"{key}_actual_vs_predicted.png"))

        fig, ax = plt.subplots(figsize=(5, 4.5))
        ax.scatter(p, y - p, s=10, alpha=0.5)
        ax.axhline(0, color="k", ls="--", lw=1)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Residual (actual - predicted)")
        ax.set_title(f"{title}\nResiduals", fontsize=10)
        files.append(_save(fig, f"{key}_residuals.png"))
    return files


def write_reports(results: dict, test_df) -> dict:
    """results: {"engagement"|"roi"|"classifier": {"metrics", "pipeline", "plot"}} from ml.training."""
    positive_rate = float(test_df["is_successful"].mean())
    all_metrics = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "test_samples": len(test_df),
        "majority_class_rate": round(max(positive_rate, 1 - positive_rate), 4),
        "models": {},
    }
    for key, res in results.items():
        metrics = dict(res["metrics"])
        metrics["plots"] = save_plots(key, res["plot"], metrics)
        all_metrics["models"][key] = metrics

    with open(MODEL_METRICS_PATH, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"Saved evaluation metrics to: {MODEL_METRICS_PATH}")

    report_path = MODELS_DIR / "model_report.md"
    report_path.write_text(generate_markdown_report(all_metrics), encoding="utf-8")
    print(f"Saved model report to: {report_path} (plots in {PLOTS_DIR})")

    persist_to_database(all_metrics)
    return all_metrics


def _comparison_table(m: dict) -> str:
    is_clf = m["cv_primary_metric"] == "roc_auc"
    cols = ["roc_auc", "pr_auc", "f1"] if is_clf else ["r2", "mae", "rmse"]
    heads = ["ROC-AUC", "PR-AUC", "F1 @0.5"] if is_clf else ["R²", "MAE", "RMSE"]
    tuned = {t["model"]: t for t in m["tuned"]}
    out = "| Model | " + " | ".join(f"CV {h}" for h in heads) + " | Tuned CV | Time |\n"
    out += "| :--- |" + " ---: |" * (len(cols) + 2) + "\n"
    for r in sorted(m["cv_results"], key=lambda r: r[f"cv_{cols[0]}_mean"], reverse=True):
        name = f"**{r['model']}** (winner)" if r["model"] == m["name"] else r["model"]
        cells = [f"{r[f'cv_{c}_mean']:.3f} ± {r[f'cv_{c}_std']:.3f}" for c in cols]
        t = tuned.get(r["model"])
        tuned_cell = f"{t[f'cv_{cols[0]}_best']:.3f} ± {t['cv_best_std']:.3f}" if t else "-"
        secs = r["seconds"] + (t["seconds"] if t else 0)
        out += f"| {name} | " + " | ".join(cells) + f" | {tuned_cell} | {secs:.0f}s |\n"
    return out


def generate_markdown_report(metrics: dict) -> str:
    models = metrics["models"]
    md = (f"# InfluenceIQ - Machine Learning Evaluation Report\n"
          f"*Generated {metrics['generated_at']} UTC | 5-fold CV on the train split, "
          f"single evaluation on {metrics['test_samples']} holdout campaigns*\n\n"
          "Workflow per task: compare candidates with 5-fold CV, tune the leader (and the runner-up when it is "
          "within one std) with RandomizedSearchCV (15 iterations, 5 folds), refit the winner on the full train "
          "split, evaluate once on the holdout set. Permutation importances are measured on the holdout set "
          "against the original input columns.\n\n")

    for i, key in enumerate(["engagement", "roi", "classifier"], start=1):
        m = models.get(key)
        if not m:
            continue
        b = m["baseline"]
        md += f"---\n\n## {i}. {TASK_TITLES[key]} (`{m['target']}`)\n\n### Model comparison\n\n"
        md += _comparison_table(m)
        md += f"\n**Best params ({m['name']})**: `{json.dumps(m['best_params'])}`\n\n### Holdout test set\n\n"
        if key == "classifier":
            md += "| Metric | Model | Baseline |\n| :--- | ---: | ---: |\n"
            md += f"| Accuracy | {m['accuracy']:.3f} | {b['accuracy']:.3f} (majority class) |\n"
            md += f"| Precision | {m['precision']:.3f} | - |\n| Recall | {m['recall']:.3f} | - |\n"
            md += f"| F1 | {m['f1_score']:.3f} | {b['f1_score']:.3f} |\n"
            md += f"| ROC-AUC | {m['roc_auc']:.3f} | {b['roc_auc']:.3f} |\n"
            md += f"| PR-AUC | {m['pr_auc']:.3f} | {b['pr_auc']:.3f} (positive rate) |\n\n"
            cm = m["confusion_matrix"]
            md += (f"Decision threshold **{m['decision_threshold']}** (max F1 on out-of-fold CV probabilities, "
                   f"CV F1 {m['cv_f1_at_threshold']:.3f}). Confusion matrix: TN={cm[0][0]}, FP={cm[0][1]}, "
                   f"FN={cm[1][0]}, TP={cm[1][1]}.\n\n")
        else:
            md += "| Metric | Model | Baseline (train mean) |\n| :--- | ---: | ---: |\n"
            for k, label in [("r2_score", "R²"), ("mae", "MAE"), ("rmse", "RMSE")]:
                md += f"| {label} | {m[k]:.3f} | {b[k]:.3f} |\n"
            md += "\n"
        md += "### Top drivers (permutation importance, holdout)\n\n"
        for f in m["permutation_importances"][:6]:
            md += f"- `{f['feature']}`: {f['importance']:.4f} ± {f['std']:.4f}\n"
        md += "\n" + "".join(f"![{p}]({p})\n" for p in m.get("plots", [])) + "\n"

    md += "---\n*Generated by ml/evaluate.py.*\n"
    return md


def persist_to_database(metrics: dict):
    """Persists model run metrics into the SQLite model_evaluations table."""
    try:
        with get_db_session() as session:
            for key, data in metrics.get("models", {}).items():
                session.add(ModelEvaluation(
                    model_name=f"{data['name']} ({TASK_TITLES.get(key, key)})",
                    target_metric=key,
                    algorithm=data["name"],
                    metrics_json=json.dumps(data),
                    parameters_json=json.dumps(data.get("best_params", {})),
                    is_active=True
                ))
        print("Model evaluation metrics successfully persisted to SQLite.")
    except Exception as e:
        print(f"Notice: Could not persist model evaluation to DB: {e}")
