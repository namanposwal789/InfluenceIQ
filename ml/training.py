"""
InfluenceIQ - Shared model selection workflow (used by all 3 training scripts)
1. 5-fold CV comparison of candidate algorithms on the train set
2. RandomizedSearchCV on the best 1-2 (runner-up only if within 1 std of the leader)
3. Refit the winner on the full train set as one deployable pipeline
4. Single evaluation on the holdout test set + permutation importances on original inputs
Classification also tunes the decision threshold for F1 on out-of-fold CV probabilities.
"""
import sys
import time
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    KFold, StratifiedKFold, cross_validate, cross_val_predict, RandomizedSearchCV
)
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor,
    RandomForestClassifier, HistGradientBoostingClassifier
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_absolute_error, root_mean_squared_error, r2_score, accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix
)
from ml.feature_engineering import InfluencerFeatureEngineer, build_preprocessor_pipeline, INPUT_COLUMNS

SEED = 42
# shortcut: 15 iterations (not 25) keeps all 3 tasks near the ~3 min laptop budget with n_jobs=1; raise on faster hardware
N_ITER = 15
N_FOLDS = 5

_RF_SPACE = {
    "model__max_depth": [None, 8, 12, 16],
    "model__min_samples_leaf": [1, 2, 4, 8],
    "model__max_features": ["sqrt", 0.3, 0.5],
}
_HGB_SPACE = {
    "model__learning_rate": loguniform(0.02, 0.2),
    "model__max_iter": [200, 400],  # upper bound; early stopping picks the real count
    "model__max_leaf_nodes": [15, 31, 63],
    "model__min_samples_leaf": [10, 20, 40],
    "model__l2_regularization": loguniform(1e-4, 1.0),
}

# name -> (estimator, search space or None for "never tune")
REGRESSORS = {
    "Dummy (mean)": (DummyRegressor(strategy="mean"), None),
    "Ridge": (Ridge(), {"model__alpha": loguniform(1e-2, 1e3)}),
    "Random Forest": (RandomForestRegressor(n_estimators=100, max_features=0.5, random_state=SEED, n_jobs=1), _RF_SPACE),
    "Gradient Boosting": (GradientBoostingRegressor(random_state=SEED), {
        # shortcut: small trees + fixed 100 rounds/70% subsample keep tuning ~4x cheaper (was 137-158s per task)
        "model__n_estimators": [100],
        "model__learning_rate": loguniform(0.04, 0.3),
        "model__max_depth": [2, 3],
        "model__subsample": [0.7],
        "model__min_samples_leaf": [5, 10, 20, 40],
    }),
    "Hist Gradient Boosting": (HistGradientBoostingRegressor(early_stopping=True, random_state=SEED), _HGB_SPACE),
}
CLASSIFIERS = {
    "Dummy (most frequent)": (DummyClassifier(strategy="most_frequent"), None),
    "Logistic Regression (balanced)": (
        LogisticRegression(class_weight="balanced", max_iter=2000), {"model__C": loguniform(1e-2, 1e2)}
    ),
    "Random Forest (balanced)": (
        RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=SEED, n_jobs=1), _RF_SPACE
    ),
    "Hist Gradient Boosting (balanced)": (
        HistGradientBoostingClassifier(class_weight="balanced", early_stopping=True, random_state=SEED), _HGB_SPACE
    ),
}


def _inner(estimator) -> Pipeline:
    return Pipeline([("preprocessor", build_preprocessor_pipeline()), ("model", clone(estimator))])


def _py(v):
    return v.item() if hasattr(v, "item") else v


def reference_row(X: pd.DataFrame) -> dict:
    """Train medians (numeric) / modes (categorical): the 'typical campaign' used for perturbation explanations."""
    return {c: (_py(X[c].median()) if pd.api.types.is_numeric_dtype(X[c]) else X[c].mode()[0]) for c in X.columns}


def select_and_train(task: str, train_df: pd.DataFrame, test_df: pd.DataFrame, target: str) -> dict:
    is_clf = task == "classification"
    candidates = CLASSIFIERS if is_clf else REGRESSORS
    cv = (StratifiedKFold if is_clf else KFold)(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    scoring = ({"roc_auc": "roc_auc", "pr_auc": "average_precision", "f1": "f1"} if is_clf
               else {"r2": "r2", "mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"})
    primary = "roc_auc" if is_clf else "r2"

    X_train, y_train = train_df[INPUT_COLUMNS], train_df[target]
    X_test, y_test = test_df[INPUT_COLUMNS], test_df[target]
    # Feature engineering is stateless (row-wise), so applying it once outside CV cannot leak across folds
    Xf_train = InfluencerFeatureEngineer().transform(X_train)

    # 1. CV comparison
    cv_results = []
    for name, (est, _) in candidates.items():
        t0 = time.time()
        scores = cross_validate(_inner(est), Xf_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        row = {"model": name}
        for key in scoring:
            vals = scores[f"test_{key}"] * (-1 if key in ("mae", "rmse") else 1)
            row[f"cv_{key}_mean"] = round(float(vals.mean()), 4)
            row[f"cv_{key}_std"] = round(float(vals.std()), 4)
        row["seconds"] = round(time.time() - t0, 1)
        cv_results.append(row)
        print(f"  CV {name:34s} {primary}={row[f'cv_{primary}_mean']:.3f} ± {row[f'cv_{primary}_std']:.3f}  ({row['seconds']}s)")

    # 2. Tune the leader, plus the runner-up if it is within one std of the leader
    ranked = sorted((r for r in cv_results if candidates[r["model"]][1] is not None),
                    key=lambda r: r[f"cv_{primary}_mean"], reverse=True)
    to_tune = ranked[:1]
    if len(ranked) > 1 and ranked[1][f"cv_{primary}_mean"] >= ranked[0][f"cv_{primary}_mean"] - ranked[0][f"cv_{primary}_std"]:
        to_tune.append(ranked[1])

    tuned = []
    for r in to_tune:
        est, space = candidates[r["model"]]
        t0 = time.time()
        search = RandomizedSearchCV(_inner(est), space, n_iter=N_ITER, cv=cv, scoring=primary,
                                    random_state=SEED, n_jobs=1, refit=False)
        search.fit(Xf_train, y_train)
        params = {k.replace("model__", ""): _py(v) for k, v in search.best_params_.items()}
        tuned.append({"model": r["model"], "cv_untuned": r[f"cv_{primary}_mean"],
                      f"cv_{primary}_best": round(float(search.best_score_), 4),
                      "cv_best_std": round(float(search.cv_results_["std_test_score"][search.best_index_]), 4),
                      "best_params": params, "seconds": round(time.time() - t0, 1)})
        print(f"  Tuned {r['model']:31s} {primary}={search.best_score_:.3f} ({tuned[-1]['seconds']}s) {params}")

    winner = max(tuned, key=lambda t: t[f"cv_{primary}_best"])
    best_est = clone(candidates[winner["model"]][0]).set_params(**winner["best_params"])

    # 3. Refit the winner on all training data as one deployable pipeline
    pipeline = Pipeline([
        ("feature_engineer", InfluencerFeatureEngineer()),
        ("preprocessor", build_preprocessor_pipeline()),
        ("model", best_est),
    ]).fit(X_train, y_train)
    pipeline.algorithm_name_ = winner["model"]
    pipeline.reference_row_ = reference_row(X_train)

    metrics = {"name": winner["model"], "target": target, "cv_primary_metric": primary,
               "cv_results": cv_results, "tuned": tuned, "best_params": winner["best_params"]}

    # 4. One holdout evaluation
    if is_clf:
        oof = cross_val_predict(_inner(best_est), Xf_train, y_train, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
        grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
        f1s = [f1_score(y_train, oof >= t, zero_division=0) for t in grid]
        threshold = float(grid[int(np.argmax(f1s))])
        pipeline.decision_threshold_ = threshold

        probs = pipeline.predict_proba(X_test)[:, 1]
        preds = (probs >= threshold).astype(int)
        majority = int(y_train.mode()[0])
        metrics.update({
            "decision_threshold": threshold,
            "cv_f1_at_threshold": round(float(max(f1s)), 4),
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
            "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
            "baseline": {
                "accuracy": round(float(accuracy_score(y_test, np.full(len(y_test), majority))), 4),
                "f1_score": round(float(f1_score(y_test, np.full(len(y_test), majority), zero_division=0)), 4),
                "roc_auc": 0.5,
                "pr_auc": round(float(y_test.mean()), 4),  # AP of a constant score = positive rate
            },
        })
        plot = {"y_true": y_test.to_numpy(), "y_prob": probs, "y_pred": preds}
    else:
        preds = pipeline.predict(X_test)
        base = np.full(len(y_test), y_train.mean())
        metrics.update({
            "mae": round(float(mean_absolute_error(y_test, preds)), 4),
            "rmse": round(float(root_mean_squared_error(y_test, preds)), 4),
            "r2_score": round(float(r2_score(y_test, preds)), 4),
            "baseline": {
                "mae": round(float(mean_absolute_error(y_test, base)), 4),
                "rmse": round(float(root_mean_squared_error(y_test, base)), 4),
                "r2_score": round(float(r2_score(y_test, base)), 4),
            },
        })
        plot = {"y_true": y_test.to_numpy(), "y_pred": preds}

    # Permutation importance on the raw input columns (the pipeline re-derives engineered features)
    perm = permutation_importance(pipeline, X_test, y_test, scoring=primary, n_repeats=5,
                                  random_state=SEED, n_jobs=1)
    importances = sorted(
        ({"feature": c, "importance": round(float(m), 4), "std": round(float(s), 4)}
         for c, m, s in zip(INPUT_COLUMNS, perm.importances_mean, perm.importances_std)),
        key=lambda d: d["importance"], reverse=True)
    metrics["permutation_importances"] = importances
    metrics["top_features"] = importances[:10]

    test_line = (f"F1={metrics['f1_score']:.3f} ROC-AUC={metrics['roc_auc']:.3f} PR-AUC={metrics['pr_auc']:.3f} @thr={threshold}"
                 if is_clf else f"R2={metrics['r2_score']:.3f} MAE={metrics['mae']:.3f} RMSE={metrics['rmse']:.3f}")
    print(f"  Winner: {winner['model']} -> holdout {test_line}")
    return {"metrics": metrics, "pipeline": pipeline, "plot": plot}
