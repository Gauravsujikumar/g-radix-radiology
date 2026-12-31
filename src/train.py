"""Stage 4 training pipeline for CLEAR downstream concept classifiers.

Trains and compares strictly on the leak-free patient-level split (train/val only;
test split is held out exclusively for Stage 5 evaluation and Notebook 07):
  - Model A1: L2-regularized Logistic Regression (768-D CLEAR space, tuned C on val)
  - Model A2: L2-regularized Logistic Regression (4,096-D CLEAR SFR centered space, tuned C on val)
  - Model B1: PyTorch Concept Linear Probe (768-D CLEAR space, mirrors CLEAR exp_linear.py)
  - Model B2: PyTorch Concept Linear Probe (4,096-D CLEAR SFR centered space, mirrors CLEAR exp_linear.py)
  - Model C : Small PyTorch MLP (768-D -> 256 -> LayerNorm -> GELU -> Dropout -> 14)

Also computes:
  - Official CLEAR concept importance: cos(w_y, c_i) across all 368,294 concepts
  - Real retrained-mask concept intervention experiment (excludes cross-pathology /
    confounding concepts from the concept bank, re-projects via streaming SFR memmap,
    and refits the linear classifier WITHOUT retraining the image encoder!)
"""
from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.concept_classifier import (
    ALL_CLINICAL_LABELS,
    PRIMARY_CLINICAL_LABELS,
    RARE_CLINICAL_LABELS,
    ConceptMLPClassifier,
    PyTorchConceptLinearProbe,
    center_and_l2_normalize,
    compute_concept_importance_streaming,
    compute_pos_weight,
)
from src.feature_extraction import (
    CLEAR_PRETRAINED_DIR,
    CLIP_FP16_FILE,
    FEATURES_DIR,
    SFR_FP16_MEMMAP_FILE,
    load_concept_vocabulary,
    project_to_sfr_concept_space_streaming,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAINED_DIR = PROJECT_ROOT / "models" / "trained"
METRICS_DIR = PROJECT_ROOT / "evaluation" / "metrics"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_macro_auroc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label_names: list[str],
    subset: list[str] | None = None,
) -> tuple[float | None, dict[str, float | None]]:
    """Compute per-class AUROC and macro mean strictly over classes with both 0 and 1 present."""
    per_class: dict[str, float | None] = {}
    vals: list[float] = []
    for i, lbl in enumerate(label_names):
        if subset is not None and lbl not in subset:
            continue
        col = y_true[:, i]
        if col.min() == col.max():
            per_class[lbl] = None
            continue
        auc = float(roc_auc_score(col, y_prob[:, i]))
        per_class[lbl] = round(auc, 4)
        vals.append(auc)
    macro = round(float(np.mean(vals)), 4) if vals else None
    return macro, per_class


def load_study_split_data() -> dict[str, Any]:
    """Load study-level metadata and both 768-D and 4,096-D CLEAR embeddings."""
    meta = pd.read_csv(FEATURES_DIR / "study_metadata.csv")
    emb_768 = np.load(FEATURES_DIR / "study_image_embeddings_768.npy").astype(np.float32)
    emb_4096_raw = np.load(FEATURES_DIR / "study_image_embeddings_clear_sfr_4096.npy").astype(np.float32)
    y = meta[ALL_CLINICAL_LABELS].to_numpy(dtype=np.float32)

    tr_mask = (meta["split"] == "train").to_numpy()
    va_mask = (meta["split"] == "val").to_numpy()
    te_mask = (meta["split"] == "test").to_numpy()

    # Mean-center 4,096-D SFR embeddings using TRAIN mean ONLY (zero leakage!)
    emb_4096_c, mean_4096 = center_and_l2_normalize(emb_4096_raw)
    emb_4096_tr_c, mean_4096 = center_and_l2_normalize(emb_4096_raw[tr_mask], mean_vec=None)
    emb_4096_va_c, _ = center_and_l2_normalize(emb_4096_raw[va_mask], mean_vec=mean_4096)
    emb_4096_te_c, _ = center_and_l2_normalize(emb_4096_raw[te_mask], mean_vec=mean_4096)
    del emb_4096_c

    return {
        "meta": meta,
        "labels": ALL_CLINICAL_LABELS,
        "primary_labels": PRIMARY_CLINICAL_LABELS,
        "rare_labels": RARE_CLINICAL_LABELS,
        "tr_mask": tr_mask,
        "va_mask": va_mask,
        "te_mask": te_mask,
        "X768_tr": emb_768[tr_mask],
        "X768_va": emb_768[va_mask],
        "X768_te": emb_768[te_mask],
        "X4096_tr": emb_4096_tr_c,
        "X4096_va": emb_4096_va_c,
        "X4096_te": emb_4096_te_c,
        "mean_4096": mean_4096,
        "y_tr": y[tr_mask],
        "y_va": y[va_mask],
        "y_te": y[te_mask],
    }


def train_sklearn_logreg_suite(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    label_names: list[str],
    c_grid: list[float] = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0],
) -> dict[str, Any]:
    """Fit one L2-regularized LogisticRegression per label; tune C strictly on val macro AUROC."""
    best_macro = -1.0
    best_c = c_grid[0]
    best_models: dict[str, LogisticRegression] = {}
    best_per_class: dict[str, float | None] = {}
    sweep_log: list[dict[str, Any]] = []

    for c_val in c_grid:
        models: dict[str, LogisticRegression] = {}
        val_probs = np.zeros((len(X_va), len(label_names)), dtype=np.float32)
        for i, lbl in enumerate(label_names):
            clf = LogisticRegression(
                C=c_val,
                max_iter=1000,
                class_weight="balanced",
                solver="lbfgs",
                random_state=42,
            )
            clf.fit(X_tr, y_tr[:, i])
            models[lbl] = clf
            val_probs[:, i] = clf.predict_proba(X_va)[:, 1]

        primary_macro, per_cls = safe_macro_auroc(y_va, val_probs, label_names, PRIMARY_CLINICAL_LABELS)
        all_macro, _ = safe_macro_auroc(y_va, val_probs, label_names, None)
        sweep_log.append(
            {
                "C": c_val,
                "val_primary_macro_auroc": primary_macro,
                "val_all_macro_auroc": all_macro,
            }
        )
        if primary_macro is not None and primary_macro > best_macro:
            best_macro = primary_macro
            best_c = c_val
            best_models = models
            best_per_class = per_cls

    # Extract stacked linear weight & bias matrices matching PyTorch probe format
    weights = np.vstack([best_models[lbl].coef_[0] for lbl in label_names]).astype(np.float32)
    biases = np.array([best_models[lbl].intercept_[0] for lbl in label_names], dtype=np.float32)
    return {
        "best_C": best_c,
        "best_val_primary_macro_auroc": best_macro,
        "val_per_class_auroc": best_per_class,
        "sweep": sweep_log,
        "models": best_models,
        "weight_matrix": weights,
        "bias_vector": biases,
    }


def train_pytorch_classifier(
    model: nn.Module,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    label_names: list[str],
    *,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 1e-2,
    weight_decay: float = 1e-3,
    patience: int = 12,
    max_pos_weight: float = 10.0,
    seed: int = 42,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Train a PyTorch multi-label classifier with AdamW, cosine LR, and early stopping on val AUROC."""
    set_seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(dev)

    pos_w = compute_pos_weight(y_tr, max_weight=max_pos_weight).to(dev)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    tr_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

    X_va_t = torch.from_numpy(X_va).to(dev)
    y_va_t = torch.from_numpy(y_va).to(dev)

    best_score = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        n_tr = 0
        for bx, by in tr_loader:
            bx = bx.to(dev)
            by = by.to(dev)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(bx)
            n_tr += len(bx)
        scheduler.step()
        tr_loss = tr_loss_sum / max(n_tr, 1)

        model.eval()
        with torch.inference_mode():
            va_logits = model(X_va_t)
            va_loss = float(criterion(va_logits, y_va_t).item())
            va_probs = torch.sigmoid(va_logits).cpu().numpy()

        primary_macro, _ = safe_macro_auroc(y_va, va_probs, label_names, PRIMARY_CLINICAL_LABELS)
        all_macro, _ = safe_macro_auroc(y_va, va_probs, label_names, None)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 5),
                "val_loss": round(va_loss, 5),
                "val_primary_macro_auroc": primary_macro,
                "val_all_macro_auroc": all_macro,
                "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
            }
        )

        if primary_macro is not None and primary_macro > best_score:
            best_score = primary_macro
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    elapsed = round(time.time() - t0, 2)
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        best_va_probs = torch.sigmoid(model(X_va_t)).cpu().numpy()
    _, best_per_class = safe_macro_auroc(y_va, best_va_probs, label_names, PRIMARY_CLINICAL_LABELS)

    return {
        "model": model.cpu(),
        "best_state_dict": best_state,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_val_primary_macro_auroc": round(best_score, 4),
        "val_per_class_auroc": best_per_class,
        "history": history,
        "train_seconds": elapsed,
        "hyperparams": {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "patience": patience,
            "max_pos_weight": max_pos_weight,
            "seed": seed,
        },
    }


def run_retrained_mask_intervention(
    data: dict[str, Any],
    target_label: str,
    exclude_regex: str,
    experiment_name: str,
    *,
    c_val: float = 2.0,
) -> dict[str, Any]:
    """Faithful CLEAR concept intervention: mask concepts & refit linear classifier.

    Zeroes out matching concepts in the 368,294-concept bank, re-projects cached 768-D
    image embeddings through the filtered SFR concept bank (WITHOUT retraining the
    vision encoder), mean-centers using train mean only, and refits LogisticRegression
    for `target_label`. Reports genuine before vs. after validation AUROC.
    """
    vocab_df = load_concept_vocabulary(CLEAR_PRETRAINED_DIR)
    concept_texts = vocab_df["concept"].tolist()
    pat = re.compile(exclude_regex, re.IGNORECASE)
    excluded_mask = np.array([bool(pat.search(c)) for c in concept_texts], dtype=bool)
    active_mask = ~excluded_mask
    n_excluded = int(excluded_mask.sum())

    lbl_idx = data["labels"].index(target_label)
    y_tr_col = data["y_tr"][:, lbl_idx]
    y_va_col = data["y_va"][:, lbl_idx]

    # Baseline on FULL 368,294 concept bank
    base_clf = LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced", solver="lbfgs", random_state=42)
    base_clf.fit(data["X4096_tr"], y_tr_col)
    base_va_prob = base_clf.predict_proba(data["X4096_va"])[:, 1]
    base_va_auroc = float(roc_auc_score(y_va_col, base_va_prob))

    # Re-project ALL studies through FILTERED concept bank (image encoder stays frozen!)
    study_img_768 = np.load(FEATURES_DIR / "study_image_embeddings_768.npy").astype(np.float32)
    proj_masked = project_to_sfr_concept_space_streaming(
        study_img_768,
        CLEAR_PRETRAINED_DIR / CLIP_FP16_FILE,
        CLEAR_PRETRAINED_DIR / SFR_FP16_MEMMAP_FILE,
        concept_chunk_size=8192,
        sample_batch_size=512,
        active_concept_mask=active_mask,
    )
    X_tr_m, mu_m = center_and_l2_normalize(proj_masked[data["tr_mask"]], mean_vec=None)
    X_va_m, _ = center_and_l2_normalize(proj_masked[data["va_mask"]], mean_vec=mu_m)
    X_te_m, _ = center_and_l2_normalize(proj_masked[data["te_mask"]], mean_vec=mu_m)

    new_clf = LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced", solver="lbfgs", random_state=42)
    new_clf.fit(X_tr_m, y_tr_col)
    new_va_prob = new_clf.predict_proba(X_va_m)[:, 1]
    new_va_auroc = float(roc_auc_score(y_va_col, new_va_prob))

    sample_excluded = [c for c, m in zip(concept_texts, excluded_mask) if m][:12]
    return {
        "experiment_name": experiment_name,
        "target_label": target_label,
        "exclude_regex": exclude_regex,
        "concepts_total": len(concept_texts),
        "concepts_excluded": n_excluded,
        "concepts_retained": int(active_mask.sum()),
        "pct_excluded": round(100.0 * n_excluded / len(concept_texts), 3),
        "sample_excluded_concepts": sample_excluded,
        "baseline_val_auroc": round(base_va_auroc, 4),
        "intervened_val_auroc": round(new_va_auroc, 4),
        "delta_val_auroc": round(new_va_auroc - base_va_auroc, 4),
        "baseline_clf": base_clf,
        "intervened_clf": new_clf,
        "mean_vec_masked": mu_m,
        "X_te_masked": X_te_m,
    }


def run_stage4_training(save_artifacts: bool = True) -> dict[str, Any]:
    """Execute full Stage 4 training, validation tuning, concept auditing, and saving."""
    TRAINED_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Stage 4: Loading Leak-Free CLEAR Study Embeddings ===")
    data = load_study_split_data()
    print(f"Train: {len(data['X768_tr'])} | Val: {len(data['X768_va'])} | Test (held out): {len(data['X768_te'])}")

    # 1. Logistic Regression 768-D
    print("\n[1/5] Tuning L2 Logistic Regression (768-D CLEAR space)...")
    lr_768 = train_sklearn_logreg_suite(data["X768_tr"], data["y_tr"], data["X768_va"], data["y_va"], data["labels"])
    print(f"  Best C={lr_768['best_C']} | Val Primary Macro AUROC = {lr_768['best_val_primary_macro_auroc']:.4f}")

    # 2. Logistic Regression 4,096-D SFR centered
    print("\n[2/5] Tuning L2 Logistic Regression (4,096-D CLEAR SFR centered)...")
    lr_4096 = train_sklearn_logreg_suite(data["X4096_tr"], data["y_tr"], data["X4096_va"], data["y_va"], data["labels"])
    print(f"  Best C={lr_4096['best_C']} | Val Primary Macro AUROC = {lr_4096['best_val_primary_macro_auroc']:.4f}")

    # 3. PyTorch Concept Linear Probe 768-D
    print("\n[3/5] Training PyTorch Concept Linear Probe (768-D CLEAR space)...")
    pt_lin_768 = train_pytorch_classifier(
        PyTorchConceptLinearProbe(768, len(data["labels"])),
        data["X768_tr"], data["y_tr"], data["X768_va"], data["y_va"], data["labels"],
        epochs=100, batch_size=64, lr=1.5e-2, weight_decay=5e-3, patience=15, max_pos_weight=10.0, seed=42,
    )
    print(f"  Best epoch={pt_lin_768['best_epoch']}/{pt_lin_768['epochs_run']} ({pt_lin_768['train_seconds']}s) | Val Primary Macro AUROC = {pt_lin_768['best_val_primary_macro_auroc']:.4f}")

    # 4. PyTorch Concept Linear Probe 4,096-D SFR centered
    print("\n[4/5] Training PyTorch Concept Linear Probe (4,096-D CLEAR SFR centered)...")
    pt_lin_4096 = train_pytorch_classifier(
        PyTorchConceptLinearProbe(4096, len(data["labels"])),
        data["X4096_tr"], data["y_tr"], data["X4096_va"], data["y_va"], data["labels"],
        epochs=100, batch_size=64, lr=1e-2, weight_decay=1e-2, patience=15, max_pos_weight=10.0, seed=42,
    )
    print(f"  Best epoch={pt_lin_4096['best_epoch']}/{pt_lin_4096['epochs_run']} ({pt_lin_4096['train_seconds']}s) | Val Primary Macro AUROC = {pt_lin_4096['best_val_primary_macro_auroc']:.4f}")

    # 5. Small PyTorch MLP 768-D
    print("\n[5/5] Training Small PyTorch MLP (768-D -> 256 -> LayerNorm -> GELU -> Dropout(0.4) -> 14)...")
    pt_mlp_768 = train_pytorch_classifier(
        ConceptMLPClassifier(768, len(data["labels"]), hidden_dim=256, dropout=0.4),
        data["X768_tr"], data["y_tr"], data["X768_va"], data["y_va"], data["labels"],
        epochs=100, batch_size=64, lr=2e-3, weight_decay=1e-2, patience=15, max_pos_weight=10.0, seed=42,
    )
    print(f"  Best epoch={pt_mlp_768['best_epoch']}/{pt_mlp_768['epochs_run']} ({pt_mlp_768['train_seconds']}s) | Val Primary Macro AUROC = {pt_mlp_768['best_val_primary_macro_auroc']:.4f}")

    # Compute OFFICIAL CLEAR concept importance cos(w_y, c_i) on 368,294 concepts!
    print("\nComputing official CLEAR concept importance cos(w_y, c_i) across 368,294 concepts...")
    vocab_df = load_concept_vocabulary(CLEAR_PRETRAINED_DIR)
    concept_texts = vocab_df["concept"].tolist()

    imp_sfr_4096 = compute_concept_importance_streaming(
        lr_4096["weight_matrix"],
        data["labels"],
        str(CLEAR_PRETRAINED_DIR / SFR_FP16_MEMMAP_FILE),
        concept_texts,
        top_k=25,
        concept_mean_vec=data["mean_4096"],
    )
    imp_clip_768 = compute_concept_importance_streaming(
        lr_768["weight_matrix"],
        data["labels"],
        str(CLEAR_PRETRAINED_DIR / CLIP_FP16_FILE),
        concept_texts,
        top_k=25,
    )

    # Real retrained-mask concept interventions (no vision encoder retraining!)
    print("\nRunning real retrained-mask concept intervention experiments...")
    int_cardiomegaly_drop_effusion = run_retrained_mask_intervention(
        data,
        target_label="Cardiomegaly",
        exclude_regex=r"\b(?:pleural effusion|effusion|edema|congestion)\b",
        experiment_name="Remove effusion/edema confounders from Cardiomegaly classifier",
        c_val=lr_4096["best_C"],
    )
    print(
        f"  [Cardiomegaly | drop effusion/edema ({int_cardiomegaly_drop_effusion['concepts_excluded']:,} concepts)] "
        f"val AUROC: {int_cardiomegaly_drop_effusion['baseline_val_auroc']:.4f} -> "
        f"{int_cardiomegaly_drop_effusion['intervened_val_auroc']:.4f} "
        f"({int_cardiomegaly_drop_effusion['delta_val_auroc']:+.4f})"
    )

    int_devices_drop_hardware = run_retrained_mask_intervention(
        data,
        target_label="Support Devices",
        exclude_regex=r"\b(?:pacemaker|icd|defibrillator|catheter|picc|line|tube|sternotomy|stent|clip|wire|hardware|prosthe|valve|port)\b",
        experiment_name="Ablation sanity test: remove hardware concepts from Support Devices classifier",
        c_val=lr_4096["best_C"],
    )
    print(
        f"  [Support Devices | drop hardware ({int_devices_drop_hardware['concepts_excluded']:,} concepts)] "
        f"val AUROC: {int_devices_drop_hardware['baseline_val_auroc']:.4f} -> "
        f"{int_devices_drop_hardware['intervened_val_auroc']:.4f} "
        f"({int_devices_drop_hardware['delta_val_auroc']:+.4f})"
    )

    summary = {
        "labels": data["labels"],
        "primary_labels": data["primary_labels"],
        "rare_labels": data["rare_labels"],
        "split_sizes": {
            "train_studies": int(len(data["X768_tr"])),
            "val_studies": int(len(data["X768_va"])),
            "test_studies_held_out": int(len(data["X768_te"])),
        },
        "models": {
            "logreg_clear_768": {
                "architecture": "L2 LogisticRegression (sklearn, class_weight=balanced)",
                "feature_space": "768-D official CLEAR vision-language embedding",
                "best_C": lr_768["best_C"],
                "val_primary_macro_auroc": lr_768["best_val_primary_macro_auroc"],
                "val_per_class_auroc": lr_768["val_per_class_auroc"],
                "sweep": lr_768["sweep"],
            },
            "logreg_clear_sfr_4096": {
                "architecture": "L2 LogisticRegression (sklearn, class_weight=balanced)",
                "feature_space": "4096-D official CLEAR SFR-Embedding-Mistral projection (train-mean centered)",
                "best_C": lr_4096["best_C"],
                "val_primary_macro_auroc": lr_4096["best_val_primary_macro_auroc"],
                "val_per_class_auroc": lr_4096["val_per_class_auroc"],
                "sweep": lr_4096["sweep"],
            },
            "pytorch_linear_768": {
                "architecture": "PyTorchConceptLinearProbe (nn.Linear(768, 14))",
                "feature_space": "768-D official CLEAR vision-language embedding",
                "best_epoch": pt_lin_768["best_epoch"],
                "epochs_run": pt_lin_768["epochs_run"],
                "train_seconds": pt_lin_768["train_seconds"],
                "val_primary_macro_auroc": pt_lin_768["best_val_primary_macro_auroc"],
                "val_per_class_auroc": pt_lin_768["val_per_class_auroc"],
                "hyperparams": pt_lin_768["hyperparams"],
                "history": pt_lin_768["history"],
            },
            "pytorch_linear_sfr_4096": {
                "architecture": "PyTorchConceptLinearProbe (nn.Linear(4096, 14))",
                "feature_space": "4096-D official CLEAR SFR-Embedding-Mistral projection (train-mean centered)",
                "best_epoch": pt_lin_4096["best_epoch"],
                "epochs_run": pt_lin_4096["epochs_run"],
                "train_seconds": pt_lin_4096["train_seconds"],
                "val_primary_macro_auroc": pt_lin_4096["best_val_primary_macro_auroc"],
                "val_per_class_auroc": pt_lin_4096["val_per_class_auroc"],
                "hyperparams": pt_lin_4096["hyperparams"],
                "history": pt_lin_4096["history"],
            },
            "pytorch_mlp_768": {
                "architecture": "ConceptMLPClassifier (768 -> 256 -> LayerNorm -> GELU -> Dropout(0.4) -> 14)",
                "feature_space": "768-D official CLEAR vision-language embedding",
                "best_epoch": pt_mlp_768["best_epoch"],
                "epochs_run": pt_mlp_768["epochs_run"],
                "train_seconds": pt_mlp_768["train_seconds"],
                "val_primary_macro_auroc": pt_mlp_768["best_val_primary_macro_auroc"],
                "val_per_class_auroc": pt_mlp_768["val_per_class_auroc"],
                "hyperparams": pt_mlp_768["hyperparams"],
                "history": pt_mlp_768["history"],
            },
        },
        "interventions": [
            {
                k: v
                for k, v in rec.items()
                if k not in ("baseline_clf", "intervened_clf", "mean_vec_masked", "X_te_masked")
            }
            for rec in (int_cardiomegaly_drop_effusion, int_devices_drop_hardware)
        ],
    }

    if save_artifacts:
        # Save sklearn models
        joblib.dump(
            {
                "models": lr_768["models"],
                "labels": data["labels"],
                "weight_matrix": lr_768["weight_matrix"],
                "bias_vector": lr_768["bias_vector"],
                "best_C": lr_768["best_C"],
                "feature_dim": 768,
            },
            TRAINED_DIR / "logreg_clear_768.joblib",
        )
        joblib.dump(
            {
                "models": lr_4096["models"],
                "labels": data["labels"],
                "weight_matrix": lr_4096["weight_matrix"],
                "bias_vector": lr_4096["bias_vector"],
                "mean_vec": data["mean_4096"],
                "best_C": lr_4096["best_C"],
                "feature_dim": 4096,
            },
            TRAINED_DIR / "logreg_clear_sfr_4096.joblib",
        )

        # Save PyTorch checkpoints
        torch.save(
            {
                "state_dict": pt_lin_768["best_state_dict"],
                "input_dim": 768,
                "num_classes": len(data["labels"]),
                "labels": data["labels"],
                "hyperparams": pt_lin_768["hyperparams"],
                "best_epoch": pt_lin_768["best_epoch"],
                "val_primary_macro_auroc": pt_lin_768["best_val_primary_macro_auroc"],
            },
            TRAINED_DIR / "pytorch_linear_768.pt",
        )
        torch.save(
            {
                "state_dict": pt_lin_4096["best_state_dict"],
                "input_dim": 4096,
                "num_classes": len(data["labels"]),
                "labels": data["labels"],
                "mean_vec": data["mean_4096"],
                "hyperparams": pt_lin_4096["hyperparams"],
                "best_epoch": pt_lin_4096["best_epoch"],
                "val_primary_macro_auroc": pt_lin_4096["best_val_primary_macro_auroc"],
            },
            TRAINED_DIR / "pytorch_linear_sfr_4096.pt",
        )
        torch.save(
            {
                "state_dict": pt_mlp_768["best_state_dict"],
                "input_dim": 768,
                "hidden_dim": 256,
                "dropout": 0.4,
                "num_classes": len(data["labels"]),
                "labels": data["labels"],
                "hyperparams": pt_mlp_768["hyperparams"],
                "best_epoch": pt_mlp_768["best_epoch"],
                "val_primary_macro_auroc": pt_mlp_768["best_val_primary_macro_auroc"],
            },
            TRAINED_DIR / "pytorch_mlp_768.pt",
        )

        # Save concept importance JSONs (both 4096-D SFR and 768-D CLIP spaces)
        (TRAINED_DIR / "concept_importance_sfr_4096.json").write_text(
            json.dumps(imp_sfr_4096, indent=2), encoding="utf-8"
        )
        (TRAINED_DIR / "concept_importance_clip_768.json").write_text(
            json.dumps(imp_clip_768, indent=2), encoding="utf-8"
        )

        # Save training summary & mean centering vector for inference
        np.save(TRAINED_DIR / "sfr_4096_train_mean.npy", data["mean_4096"])
        (METRICS_DIR / "stage4_training_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(f"\nSaved all trained checkpoints to {TRAINED_DIR}")
        print(f"Saved training summary to {METRICS_DIR / 'stage4_training_summary.json'}")

    return summary


if __name__ == "__main__":
    run_stage4_training(save_artifacts=True)
