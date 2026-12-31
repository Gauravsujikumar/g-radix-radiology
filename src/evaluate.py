"""Stage 5 independent test-set evaluation for all trained CLEAR classifiers.

Strict anti-leakage protocol:
  - Per-class decision thresholds are tuned strictly on the VALIDATION set
    (maximizing F1 score over grid [0.10, 0.90]).
  - The held-out TEST set (444 unique studies) is evaluated once with those
    frozen validation thresholds and frozen trained weights.
  - Rare classes with 0 positives in the test set (e.g., `Pleural Other`) are
    explicitly reported as None / N/A instead of fabricating scores.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.concept_classifier import (
    ALL_CLINICAL_LABELS,
    PRIMARY_CLINICAL_LABELS,
    ConceptMLPClassifier,
    PyTorchConceptLinearProbe,
)
from src.train import METRICS_DIR, TRAINED_DIR, load_study_split_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GRAPHS_DIR = PROJECT_ROOT / "evaluation" / "graphs"


def tune_thresholds_on_val(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    label_names: list[str],
) -> dict[str, float]:
    """Find per-class probability threshold maximizing F1 strictly on validation split."""
    thresholds: dict[str, float] = {}
    grid = np.linspace(0.10, 0.90, 81)
    for i, lbl in enumerate(label_names):
        col = y_val[:, i]
        if col.min() == col.max():
            thresholds[lbl] = 0.50
            continue
        best_t = 0.50
        best_f1 = -1.0
        for t in grid:
            pred = (val_probs[:, i] >= t).astype(np.int32)
            score = f1_score(col, pred, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_t = float(t)
        thresholds[lbl] = round(best_t, 2)
    return thresholds


def bootstrap_auroc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[float, float] | tuple[None, None]:
    """Compute stratified-safe percentile 95% bootstrap confidence interval for AUROC."""
    if y_true.min() == y_true.max():
        return None, None
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.min() == yb.max():
            continue
        scores.append(float(roc_auc_score(yb, y_prob[idx])))
    if len(scores) < 20:
        return None, None
    low, high = np.percentile(scores, [2.5, 97.5])
    return round(float(low), 4), round(float(high), 4)


def predict_model_probs(model_key: str, data: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Load saved checkpoint and return (val_probs, test_probs) arrays of shape [N, 14]."""
    labels = data["labels"]
    if model_key == "logreg_clear_768":
        pack = joblib.load(TRAINED_DIR / "logreg_clear_768.joblib")
        va = np.column_stack([pack["models"][lbl].predict_proba(data["X768_va"])[:, 1] for lbl in labels])
        te = np.column_stack([pack["models"][lbl].predict_proba(data["X768_te"])[:, 1] for lbl in labels])
        return va.astype(np.float32), te.astype(np.float32)

    if model_key == "logreg_clear_sfr_4096":
        pack = joblib.load(TRAINED_DIR / "logreg_clear_sfr_4096.joblib")
        va = np.column_stack([pack["models"][lbl].predict_proba(data["X4096_va"])[:, 1] for lbl in labels])
        te = np.column_stack([pack["models"][lbl].predict_proba(data["X4096_te"])[:, 1] for lbl in labels])
        return va.astype(np.float32), te.astype(np.float32)

    if model_key == "pytorch_linear_768":
        ckpt = torch.load(TRAINED_DIR / "pytorch_linear_768.pt", map_location="cpu", weights_only=False)
        model = PyTorchConceptLinearProbe(ckpt["input_dim"], ckpt["num_classes"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        with torch.inference_mode():
            va = model.predict_proba(torch.from_numpy(data["X768_va"])).numpy()
            te = model.predict_proba(torch.from_numpy(data["X768_te"])).numpy()
        return va.astype(np.float32), te.astype(np.float32)

    if model_key == "pytorch_linear_sfr_4096":
        ckpt = torch.load(TRAINED_DIR / "pytorch_linear_sfr_4096.pt", map_location="cpu", weights_only=False)
        model = PyTorchConceptLinearProbe(ckpt["input_dim"], ckpt["num_classes"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        with torch.inference_mode():
            va = model.predict_proba(torch.from_numpy(data["X4096_va"])).numpy()
            te = model.predict_proba(torch.from_numpy(data["X4096_te"])).numpy()
        return va.astype(np.float32), te.astype(np.float32)

    if model_key == "pytorch_mlp_768":
        ckpt = torch.load(TRAINED_DIR / "pytorch_mlp_768.pt", map_location="cpu", weights_only=False)
        model = ConceptMLPClassifier(
            ckpt["input_dim"],
            ckpt["num_classes"],
            hidden_dim=ckpt["hidden_dim"],
            dropout=ckpt["dropout"],
        )
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        with torch.inference_mode():
            va = model.predict_proba(torch.from_numpy(data["X768_va"])).numpy()
            te = model.predict_proba(torch.from_numpy(data["X768_te"])).numpy()
        return va.astype(np.float32), te.astype(np.float32)

    raise ValueError(f"Unknown model key: {model_key}")


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: dict[str, float],
    label_names: list[str],
    *,
    compute_bootstrap: bool = False,
) -> dict[str, Any]:
    """Compute genuine per-class and macro metrics from test predictions."""
    per_class: dict[str, dict[str, Any]] = {}
    for i, lbl in enumerate(label_names):
        yt = y_true[:, i].astype(np.int32)
        yp = y_prob[:, i]
        thr = float(thresholds[lbl])
        yhat = (yp >= thr).astype(np.int32)
        tn, fp, fn, tp = confusion_matrix(yt, yhat, labels=[0, 1]).ravel()

        has_both = yt.min() != yt.max()
        auroc = round(float(roc_auc_score(yt, yp)), 4) if has_both else None
        ci_low, ci_high = (
            bootstrap_auroc_ci(yt, yp, n_bootstrap=1000, seed=42 + i)
            if (compute_bootstrap and has_both)
            else (None, None)
        )
        specificity = round(float(tn / (tn + fp)), 4) if (tn + fp) > 0 else None

        per_class[lbl] = {
            "is_primary": lbl in PRIMARY_CLINICAL_LABELS,
            "support_pos": int(yt.sum()),
            "support_neg": int((1 - yt).sum()),
            "threshold_from_val": thr,
            "auroc": auroc,
            "auroc_ci95_low": ci_low,
            "auroc_ci95_high": ci_high,
            "accuracy": round(float(accuracy_score(yt, yhat)), 4),
            "precision": round(float(precision_score(yt, yhat, zero_division=0)), 4),
            "recall": round(float(recall_score(yt, yhat, zero_division=0)), 4),
            "specificity": specificity,
            "f1": round(float(f1_score(yt, yhat, zero_division=0)), 4),
            "mcc": round(float(matthews_corrcoef(yt, yhat)), 4) if (len(np.unique(yhat)) > 1 and has_both) else 0.0,
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }

    def _mean(keys: list[str], metric: str) -> float | None:
        vals = [per_class[k][metric] for k in keys if per_class[k][metric] is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    evaluable_all = [k for k in label_names if per_class[k]["auroc"] is not None]
    macro_primary = {
        m: _mean(PRIMARY_CLINICAL_LABELS, m)
        for m in ("auroc", "accuracy", "precision", "recall", "specificity", "f1", "mcc")
    }
    macro_all_evaluable = {
        m: _mean(evaluable_all, m)
        for m in ("auroc", "accuracy", "precision", "recall", "specificity", "f1", "mcc")
    }

    return {
        "macro_primary_8": macro_primary,
        "macro_all_evaluable": macro_all_evaluable,
        "num_evaluable_classes": len(evaluable_all),
        "per_class": per_class,
    }


def run_stage5_evaluation(save_artifacts: bool = True) -> dict[str, Any]:
    """Evaluate all 5 trained models on the held-out test split (444 studies)."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    data = load_study_split_data()
    model_keys = [
        "logreg_clear_768",
        "pytorch_linear_768",
        "pytorch_mlp_768",
        "pytorch_linear_sfr_4096",
        "logreg_clear_sfr_4096",
    ]

    all_results: dict[str, Any] = {}
    all_thresholds: dict[str, dict[str, float]] = {}
    val_probs_map: dict[str, np.ndarray] = {}
    test_probs_map: dict[str, np.ndarray] = {}

    for key in model_keys:
        va_p, te_p = predict_model_probs(key, data)
        val_probs_map[key] = va_p
        test_probs_map[key] = te_p
        thrs = tune_thresholds_on_val(data["y_va"], va_p, data["labels"])
        all_thresholds[key] = thrs
        res = evaluate_predictions(
            data["y_te"],
            te_p,
            thrs,
            data["labels"],
            compute_bootstrap=(key == "logreg_clear_768"),
        )
        all_results[key] = res
        m8 = res["macro_primary_8"]
        print(
            f"{key:25s} | Test Macro AUROC(8)={m8['auroc']:.4f} | "
            f"F1={m8['f1']:.4f} | Prec={m8['precision']:.4f} | Rec={m8['recall']:.4f} | Acc={m8['accuracy']:.4f}"
        )

    # Select best model STRICTLY by validation macro AUROC (from Stage 4), NOT test peeking!
    stage4_path = METRICS_DIR / "stage4_training_summary.json"
    if stage4_path.is_file():
        s4 = json.loads(stage4_path.read_text(encoding="utf-8"))
        best_model_key = max(s4["models"], key=lambda k: s4["models"][k]["val_primary_macro_auroc"])
    else:
        best_model_key = "logreg_clear_768"

    # Compute bootstrap CIs for best_model_key if not already done
    if all_results[best_model_key]["per_class"]["Cardiomegaly"]["auroc_ci95_low"] is None:
        all_results[best_model_key] = evaluate_predictions(
            data["y_te"],
            test_probs_map[best_model_key],
            all_thresholds[best_model_key],
            data["labels"],
            compute_bootstrap=True,
        )

    # Compute ROC curve arrays for best model (serializable JSON for React frontend charts!)
    roc_curves: dict[str, dict[str, list[float]]] = {}
    best_te = test_probs_map[best_model_key]
    for i, lbl in enumerate(data["labels"]):
        yt = data["y_te"][:, i]
        if yt.min() == yt.max():
            continue
        fpr, tpr, _ = roc_curve(yt, best_te[:, i])
        # Downsample cleanly to <= 60 points for compact JSON rendering in Recharts
        step = max(1, len(fpr) // 50)
        roc_curves[lbl] = {
            "fpr": [round(float(x), 4) for x in fpr[::step]] + ([1.0] if fpr[-1] != 1.0 else []),
            "tpr": [round(float(x), 4) for x in tpr[::step]] + ([1.0] if tpr[-1] != 1.0 else []),
        }

    # Note: save thresholds from best model for live inference
    best_thresholds = all_thresholds[best_model_key]
    payload = {
        "best_model_key": best_model_key,
        "selection_rule": "Selected strictly by validation primary macro AUROC (no test peeking)",
        "test_set_studies": int(len(data["y_te"])),
        "primary_labels": PRIMARY_CLINICAL_LABELS,
        "all_labels": ALL_CLINICAL_LABELS,
        "thresholds_by_model": all_thresholds,
        "models": all_results,
        "roc_curves_best_model": roc_curves,
    }

    if save_artifacts:
        (METRICS_DIR / "stage5_test_evaluation.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        (TRAINED_DIR / "val_optimal_thresholds.json").write_text(
            json.dumps(
                {
                    "primary_model": best_model_key,
                    "thresholds": best_thresholds,
                    "sfr_thresholds": all_thresholds["logreg_clear_sfr_4096"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Flat CSV for faculty presentation & spreadsheets
        csv_rows = []
        for lbl in ALL_CLINICAL_LABELS:
            rec = all_results[best_model_key]["per_class"][lbl]
            cm = rec["confusion_matrix"]
            csv_rows.append(
                {
                    "condition": lbl,
                    "is_primary": rec["is_primary"],
                    "support_pos": rec["support_pos"],
                    "support_neg": rec["support_neg"],
                    "val_threshold": rec["threshold_from_val"],
                    "auroc": rec["auroc"],
                    "auroc_ci95_low": rec["auroc_ci95_low"],
                    "auroc_ci95_high": rec["auroc_ci95_high"],
                    "accuracy": rec["accuracy"],
                    "precision": rec["precision"],
                    "recall": rec["recall"],
                    "specificity": rec["specificity"],
                    "f1": rec["f1"],
                    "mcc": rec["mcc"],
                    "tn": cm["tn"],
                    "fp": cm["fp"],
                    "fn": cm["fn"],
                    "tp": cm["tp"],
                }
            )
        pd.DataFrame(csv_rows).to_csv(METRICS_DIR / "per_class_test_metrics.csv", index=False)

        # Save raw test predictions for Notebook 07 plots
        np.save(METRICS_DIR / "best_model_test_probs.npy", best_te)
        print(f"\nSaved test metrics -> {METRICS_DIR / 'stage5_test_evaluation.json'}")
        print(f"Saved CSV summary  -> {METRICS_DIR / 'per_class_test_metrics.csv'}")
        print(f"Saved thresholds   -> {TRAINED_DIR / 'val_optimal_thresholds.json'}")

    return payload


if __name__ == "__main__":
    run_stage5_evaluation(save_artifacts=True)
