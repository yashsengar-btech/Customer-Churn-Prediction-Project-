"""End-to-end training, cross-validation, threshold tuning, and evaluation for Telco Churn."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_prep import clean_data, fetch_dataset, load_raw_data, split_train_test
from src.features import TelcoFeatureEngineer, build_preprocessor

logger = logging.getLogger(__name__)


def build_candidate_pipelines(random_state: int = 42, scale_pos_weight: float = 2.77) -> Dict[str, ImbPipeline]:
    """Create candidate ML pipelines with leak-free preprocessing inside CV folds."""
    lr_clf = LogisticRegression(max_iter=1500, C=0.2, random_state=random_state)
    xgb_reg_clf = XGBClassifier(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=3,
        min_child_weight=5,
        reg_lambda=2.0,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )
    hgb_reg_clf = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.04,
        max_depth=3,
        min_samples_leaf=30,
        l2_regularization=1.0,
        random_state=random_state,
    )

    candidates: Dict[str, ImbPipeline] = {
        "Soft Voting Ensemble (LR + XGB + HGB)": ImbPipeline(
            steps=[
                ("features", TelcoFeatureEngineer()),
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    VotingClassifier(
                        estimators=[
                            ("lr", LogisticRegression(max_iter=1500, C=0.2, random_state=random_state)),
                            (
                                "xgb",
                                XGBClassifier(
                                    n_estimators=300,
                                    learning_rate=0.03,
                                    max_depth=3,
                                    min_child_weight=5,
                                    reg_lambda=2.0,
                                    subsample=0.8,
                                    colsample_bytree=0.8,
                                    eval_metric="logloss",
                                    random_state=random_state,
                                    n_jobs=-1,
                                ),
                            ),
                            (
                                "hgb",
                                HistGradientBoostingClassifier(
                                    max_iter=250,
                                    learning_rate=0.04,
                                    max_depth=3,
                                    min_samples_leaf=30,
                                    l2_regularization=1.0,
                                    random_state=random_state,
                                ),
                            ),
                        ],
                        voting="soft",
                        weights=[1, 2, 1],
                    ),
                ),
            ]
        ),
        "Logistic Regression (Regularized)": ImbPipeline(
            steps=[
                ("features", TelcoFeatureEngineer()),
                ("preprocessor", build_preprocessor()),
                ("classifier", lr_clf),
            ]
        ),
        "XGBoost (Regularized)": ImbPipeline(
            steps=[
                ("features", TelcoFeatureEngineer()),
                ("preprocessor", build_preprocessor()),
                ("classifier", xgb_reg_clf),
            ]
        ),
        "HistGradientBoosting (Regularized)": ImbPipeline(
            steps=[
                ("features", TelcoFeatureEngineer()),
                ("preprocessor", build_preprocessor()),
                ("classifier", hgb_reg_clf),
            ]
        ),
        "Random Forest (Regularized)": ImbPipeline(
            steps=[
                ("features", TelcoFeatureEngineer()),
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=400,
                        max_depth=8,
                        min_samples_leaf=8,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Logistic Regression + SMOTE": ImbPipeline(
            steps=[
                ("features", TelcoFeatureEngineer()),
                ("preprocessor", build_preprocessor()),
                ("smote", SMOTE(random_state=random_state)),
                ("classifier", LogisticRegression(max_iter=1000, C=0.5, random_state=random_state)),
            ]
        ),
        "XGBoost (Class Weighted)": ImbPipeline(
            steps=[
                ("features", TelcoFeatureEngineer()),
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=250,
                        learning_rate=0.05,
                        max_depth=4,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="logloss",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }
    return candidates


def find_optimal_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> Tuple[float, float]:
    """Find probability threshold maximizing accuracy (with recall >= 0.45) on OOF predictions."""
    thresholds = np.linspace(0.30, 0.70, 81)
    best_thresh = 0.50
    best_acc = -1.0
    for thresh in thresholds:
        preds = (y_proba >= thresh).astype(int)
        rec = recall_score(y_true, preds, zero_division=0)
        if rec < 0.45:
            continue
        acc = accuracy_score(y_true, preds)
        if acc > best_acc:
            best_acc = acc
            best_thresh = float(thresh)

    if best_acc < 0:
        best_acc = float(accuracy_score(y_true, (y_proba >= 0.50).astype(int)))
    return round(best_thresh, 2), float(best_acc)


def compute_metrics(y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    """Compute binary classification metrics for churn prediction."""
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "accuracy": round(float((y_pred == y_true).mean()), 4),
        "threshold": round(float(threshold), 2),
        "confusion_matrix": cm.tolist(),
    }


def extract_feature_importances(pipeline: ImbPipeline, top_n: int = 15) -> List[Dict[str, Any]]:
    """Extract normalized feature importances or absolute coefficients from the fitted pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = list(preprocessor.get_feature_names_out())

    if hasattr(classifier, "feature_importances_"):
        raw_scores = np.asarray(classifier.feature_importances_, dtype=float)
    elif hasattr(classifier, "coef_"):
        raw_scores = np.abs(np.asarray(classifier.coef_, dtype=float).ravel())
    elif hasattr(classifier, "estimators_"):
        sub_scores = []
        for est in classifier.estimators_:
            if hasattr(est, "feature_importances_"):
                arr = np.asarray(est.feature_importances_, dtype=float)
            elif hasattr(est, "coef_"):
                arr = np.abs(np.asarray(est.coef_, dtype=float).ravel())
            else:
                continue
            s = arr.sum()
            if s > 0:
                sub_scores.append(arr / s)
        if not sub_scores:
            return []
        raw_scores = np.mean(sub_scores, axis=0)
    else:
        return []

    total = raw_scores.sum()
    norm_scores = raw_scores / total if total > 0 else raw_scores
    order = np.argsort(norm_scores)[::-1][:top_n]
    return [
        {"feature": str(feature_names[idx]), "importance": round(float(norm_scores[idx]), 4)}
        for idx in order
    ]


def save_evaluation_plots(
    df_clean: pd.DataFrame,
    y_test: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    feature_importances: List[Dict[str, Any]],
    figures_dir: Path,
) -> None:
    """Generate and save EDA and model evaluation figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. ROC & Precision-Recall Curves
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc_val = auc(fpr, tpr)
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    pr_auc_val = average_precision_score(y_test, y_proba)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(fpr, tpr, color="#2563eb", lw=2, label=f"ROC AUC = {roc_auc_val:.3f}")
    axes[0].plot([0, 1], [0, 1], color="#94a3b8", linestyle="--")
    axes[0].set_title("ROC Curve (Test Set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")

    axes[1].plot(recall, precision, color="#0d9488", lw=2, label=f"PR AUC = {pr_auc_val:.3f}")
    axes[1].set_title("Precision-Recall Curve (Test Set)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(figures_dir / "roc_pr_curves.png", dpi=150)
    plt.close(fig)

    # 2. Confusion Matrix
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Retained (0)", "Churned (1)"],
        yticklabels=["Retained (0)", "Churned (1)"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix (Threshold = {threshold:.2f})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 3. Feature Importances
    if feature_importances:
        imp_df = pd.DataFrame(feature_importances).sort_values("importance", ascending=True)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(imp_df["feature"], imp_df["importance"], color="#2563eb")
        ax.set_title("Top Churn Drivers (Normalized Importance)")
        ax.set_xlabel("Relative Importance")
        fig.tight_layout()
        fig.savefig(figures_dir / "feature_importance.png", dpi=150)
        plt.close(fig)

    # 4. EDA Churn Overview
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    contract_churn = df_clean.groupby("Contract")["Churn"].mean().sort_values(ascending=False) * 100
    sns.barplot(x=contract_churn.index, y=contract_churn.values, ax=axes[0], color="#f97316")
    axes[0].set_title("Churn Rate by Contract (%)")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].tick_params(axis="x", rotation=15)

    internet_churn = df_clean.groupby("InternetService")["Churn"].mean().sort_values(ascending=False) * 100
    sns.barplot(x=internet_churn.index, y=internet_churn.values, ax=axes[1], color="#2563eb")
    axes[1].set_title("Churn Rate by Internet Service (%)")
    axes[1].set_ylabel("Churn Rate (%)")

    sns.histplot(
        data=df_clean,
        x="tenure",
        hue="Churn",
        bins=24,
        multiple="stack",
        palette={0: "#10b981", 1: "#ef4444"},
        ax=axes[2],
    )
    axes[2].set_title("Tenure Distribution by Churn")
    axes[2].set_xlabel("Tenure (Months)")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_churn_overview.png", dpi=150)
    plt.close(fig)


def train_and_evaluate(
    data_path: str | Path = "data/raw/telco_customer_churn.csv",
    model_dir: str | Path = "models",
    reports_dir: str | Path = "reports",
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run full training, CV model selection, test evaluation, and artifact persistence."""
    csv_path = fetch_dataset(data_path)
    raw_df = load_raw_data(csv_path)
    clean_df = clean_data(raw_df, include_target=True)

    # Save cleaned snapshot for EDA & reproducibility
    processed_path = Path("data/processed/telco_cleaned.csv")
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(processed_path, index=False)

    X_train, X_test, y_train, y_test = split_train_test(clean_df, test_size=0.2, random_state=random_state)

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    candidates = build_candidate_pipelines(random_state=random_state, scale_pos_weight=scale_pos_weight)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    leaderboard: List[Dict[str, Any]] = []
    best_name = ""
    best_score = -1.0
    best_threshold = 0.5
    best_pipeline: ImbPipeline | None = None

    for name, pipeline in candidates.items():
        logger.info("Evaluating candidate model: %s", name)
        oof_proba = cross_val_predict(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]
        opt_thresh, _ = find_optimal_threshold(y_train.to_numpy(), oof_proba)
        cv_metrics = compute_metrics(y_train.to_numpy(), oof_proba, threshold=opt_thresh)
        entry = {"model": name, **cv_metrics}
        leaderboard.append(entry)

        if (cv_metrics["accuracy"], cv_metrics["roc_auc"]) > (best_score, 0.0) and cv_metrics["accuracy"] > best_score:
            best_score = cv_metrics["accuracy"]
            best_name = name
            best_threshold = opt_thresh
            best_pipeline = pipeline

    assert best_pipeline is not None
    leaderboard.sort(key=lambda row: (row["accuracy"], row["roc_auc"]), reverse=True)

    logger.info("Fitting winning model '%s' on full training set...", best_name)
    best_pipeline.fit(X_train, y_train)

    test_proba = best_pipeline.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test.to_numpy(), test_proba, threshold=best_threshold)
    feature_importances = extract_feature_importances(best_pipeline, top_n=15)

    # Save artifacts
    model_out = Path(model_dir)
    model_out.mkdir(parents=True, exist_ok=True)
    reports_out = Path(reports_dir)
    reports_out.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_pipeline, model_out / "churn_pipeline.joblib")

    dataset_summary = {
        "total_customers": int(len(clean_df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "churn_rate": round(float(clean_df["Churn"].mean()), 4),
        "avg_monthly_charges": round(float(clean_df["MonthlyCharges"].mean()), 2),
        "median_tenure": int(clean_df["tenure"].median()),
    }

    metadata = {
        "best_model": best_name,
        "optimal_threshold": best_threshold,
        "test_metrics": test_metrics,
        "cv_leaderboard": leaderboard,
        "feature_importances": feature_importances,
        "dataset_summary": dataset_summary,
    }

    with open(model_out / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    with open(reports_out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    save_evaluation_plots(
        df_clean=clean_df,
        y_test=y_test.to_numpy(),
        y_proba=test_proba,
        threshold=best_threshold,
        feature_importances=feature_importances,
        figures_dir=reports_out / "figures",
    )

    return metadata


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    results = train_and_evaluate()
    print(json.dumps(results["test_metrics"], indent=2))
