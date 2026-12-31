"""Downstream concept-based classifiers and CLEAR concept-importance auditing.

Architectures implemented (trained on frozen official CLEAR embeddings):
  1. PyTorchConceptLinearProbe : nn.Linear(input_dim, num_classes) — mirrors
     `peterhan91/CLEAR/examples/concepts/exp_linear.py` (uses BCEWithLogitsLoss
     for numerical stability with optional positive-class weighting).
  2. ConceptMLPClassifier      : lightweight 2-layer MLP (d -> hidden -> Dropout -> C)
     for comparing linear vs. nonlinear concept heads on the same split.
  3. ConceptImportanceAuditor  : exact cosine alignment cos(w_y, c_i) from
     `peterhan91/CLEAR/examples/concepts/concept_importance.py`.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn


# 8 well-supported conditions in IU X-Ray (>= 60 positive studies total; >= 7 in val/test)
PRIMARY_CLINICAL_LABELS: list[str] = [
    "No Finding",
    "Lung Opacity",
    "Lung Lesion",
    "Support Devices",
    "Cardiomegaly",
    "Atelectasis",
    "Pleural Effusion",
    "Fracture",
]

# All 14 CheXpert / MIMIC-CXR thoracic conditions (including 6 rare low-support classes)
ALL_CLINICAL_LABELS: list[str] = [
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
]

RARE_CLINICAL_LABELS: list[str] = [
    lbl for lbl in ALL_CLINICAL_LABELS if lbl not in PRIMARY_CLINICAL_LABELS
]


class PyTorchConceptLinearProbe(nn.Module):
    """Multi-label linear classifier over CLEAR embeddings (matches exp_linear.py)."""

    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.linear = nn.Linear(self.input_dim, self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))


class ConceptMLPClassifier(nn.Module):
    """Small regularized MLP head over CLEAR embeddings for comparison vs. linear probe."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 256,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))


def center_and_l2_normalize(
    X: np.ndarray,
    mean_vec: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract training mean (fixes anisotropy in 4096-D SFR embeddings) and L2-normalize.

    Note: mean_vec MUST be computed exclusively on the training split to prevent leakage.
    """
    Xf = X.astype(np.float32)
    if mean_vec is None:
        mean_vec = Xf.mean(axis=0, keepdims=True)
    centered = Xf - mean_vec
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    centered = centered / np.where(norms == 0, 1.0, norms)
    return centered.astype(np.float32), mean_vec.astype(np.float32)


def compute_pos_weight(y_train: np.ndarray, max_weight: float = 15.0) -> torch.Tensor:
    """Compute clipped positive-class weights (neg / pos) for BCEWithLogitsLoss."""
    pos = y_train.sum(axis=0).astype(np.float32)
    neg = (len(y_train) - pos).astype(np.float32)
    weights = np.where(pos > 0, neg / np.maximum(pos, 1.0), 1.0)
    weights = np.clip(weights, 1.0, max_weight)
    return torch.tensor(weights, dtype=torch.float32)


@torch.inference_mode()
def compute_concept_importance_streaming(
    weight_matrix: np.ndarray,
    label_names: Sequence[str],
    concept_emb_npy: str,
    concept_texts: Sequence[str],
    *,
    top_k: int = 25,
    chunk_size: int = 16384,
    concept_mean_vec: np.ndarray | None = None,
    device: str | torch.device | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute official CLEAR cosine alignment cos(w_y, c_i) across all 368,294 concepts.

    Mirrors `peterhan91/CLEAR/examples/concepts/concept_importance.py` while streaming
    from float16 memmap so 8 GB VRAM / 16 GB RAM is never exceeded. When the classifier
    was trained on mean-centered embeddings, pass `concept_mean_vec` so alignments are
    computed in the exact same centered semantic space.
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    mm = np.load(concept_emb_npy, mmap_mode="r")
    n_concepts, dim = mm.shape
    num_labels = len(label_names)
    if weight_matrix.shape != (num_labels, dim):
        raise ValueError(
            f"weight_matrix shape {weight_matrix.shape} does not match ({num_labels}, {dim})"
        )

    W = torch.from_numpy(weight_matrix.astype(np.float32)).to(dev)
    W_norm = torch.nn.functional.normalize(W, dim=-1)  # [C, D]
    mean_t = (
        torch.from_numpy(concept_mean_vec.astype(np.float32).reshape(1, dim)).to(dev)
        if concept_mean_vec is not None
        else None
    )

    best_pos_vals = torch.full((num_labels, top_k), -2.0, device=dev, dtype=torch.float32)
    best_pos_idx = torch.zeros((num_labels, top_k), device=dev, dtype=torch.long)
    best_neg_vals = torch.full((num_labels, top_k), 2.0, device=dev, dtype=torch.float32)
    best_neg_idx = torch.zeros((num_labels, top_k), device=dev, dtype=torch.long)

    for start in range(0, n_concepts, chunk_size):
        stop = min(start + chunk_size, n_concepts)
        chunk_np = np.array(mm[start:stop], dtype=np.float16, copy=True)
        c_t = torch.from_numpy(chunk_np).to(device=dev, dtype=torch.float32)
        if mean_t is not None:
            c_t = c_t - mean_t
        c_t = torch.nn.functional.normalize(c_t, dim=-1)  # [K, D]

        # [C, K] cosine alignments in [-1, 1]
        align = W_norm @ c_t.T
        k_local = min(top_k, stop - start)

        pv, pi = torch.topk(align, k=k_local, dim=-1, largest=True)
        pi = pi + start
        mpv = torch.cat([best_pos_vals, pv], dim=-1)
        mpi = torch.cat([best_pos_idx, pi], dim=-1)
        best_pos_vals, sel_p = torch.topk(mpv, k=top_k, dim=-1, largest=True)
        best_pos_idx = torch.gather(mpi, -1, sel_p)

        nv, ni = torch.topk(align, k=k_local, dim=-1, largest=False)
        ni = ni + start
        mnv = torch.cat([best_neg_vals, nv], dim=-1)
        mni = torch.cat([best_neg_idx, ni], dim=-1)
        best_neg_vals, sel_n = torch.topk(mnv, k=top_k, dim=-1, largest=False)
        best_neg_idx = torch.gather(mni, -1, sel_n)

    pos_vals_cpu = best_pos_vals.cpu().numpy()
    pos_idx_cpu = best_pos_idx.cpu().numpy()
    neg_vals_cpu = best_neg_vals.cpu().numpy()
    neg_idx_cpu = best_neg_idx.cpu().numpy()

    results: dict[str, dict[str, Any]] = {}
    for li, lbl in enumerate(label_names):
        results[lbl] = {
            "top_positive": [
                {
                    "rank": r + 1,
                    "concept_idx": int(pos_idx_cpu[li, r]),
                    "concept": str(concept_texts[int(pos_idx_cpu[li, r])]),
                    "alignment": round(float(pos_vals_cpu[li, r]), 4),
                }
                for r in range(top_k)
            ],
            "top_negative": [
                {
                    "rank": r + 1,
                    "concept_idx": int(neg_idx_cpu[li, r]),
                    "concept": str(concept_texts[int(neg_idx_cpu[li, r])]),
                    "alignment": round(float(neg_vals_cpu[li, r]), 4),
                }
                for r in range(top_k)
            ],
        }
    return results
