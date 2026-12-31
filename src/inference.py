"""Live end-to-end CLEAR inference, concept auditing, report parsing, and comparison.

STRICT SEPARATION GUARANTEE:
  - `analyze_xray_image()` consumes ONLY the chest X-ray image. It NEVER receives
    or reads the uploaded radiology report or its extracted labels.
  - `analyze_radiology_report()` consumes ONLY the uploaded report text/PDF.
  - `compare_image_and_report()` compares the two independent outputs AFTER both
    have completed separately.

INTERVENTION TRANSPARENCY:
  - Stage 4 (`src/train.py`) implements CLEAR's faithful *retrained-mask intervention*
    (masking concepts in the 368,294 bank and refitting the linear classifier).
  - For interactive single-patient what-if auditing in the hospital UI, this module
    also exposes `run_concept_ablation_what_if()`, which explicitly labels itself as
    a **simplified inference-time concept ablation** (removing selected concepts'
    contribution from the image's projected score without refitting weights).
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter

from src.concept_classifier import (
    ALL_CLINICAL_LABELS,
    PRIMARY_CLINICAL_LABELS,
    center_and_l2_normalize,
)
from src.feature_extraction import (
    CLEAR_PRETRAINED_DIR,
    CLIP_FP16_FILE,
    SFR_FP16_MEMMAP_FILE,
    load_clear_backbone,
    load_concept_vocabulary,
    retrieve_top_concepts,
)
from src.preprocessing import extract_report_findings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAINED_DIR = PROJECT_ROOT / "models" / "trained"


def _sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _slugify_label(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _describe_cxr_region(grid_32: np.ndarray) -> str:
    """Summarize peak activation zone on a 32x32 frontal CXR grid.

    Follows standard chest X-ray viewing convention:
    viewer's LEFT corresponds to the patient's RIGHT hemithorax.
    """
    h, w = grid_32.shape
    threshold = float(np.percentile(grid_32, 92))
    mask = grid_32 >= threshold
    if not np.any(mask):
        return "Diffuse / low focal peak"
    ys, xs = np.nonzero(mask)
    weights = grid_32[ys, xs]
    cy = float(np.average(ys, weights=weights)) / h
    cx = float(np.average(xs, weights=weights)) / w

    if cy < 0.36:
        vert = "Upper"
    elif cy < 0.66:
        vert = "Mid"
    else:
        vert = "Lower"

    if cx < 0.38:
        side = "Right lung zone (viewer left)"
    elif cx > 0.62:
        side = "Left lung zone (viewer right)"
    else:
        side = "Central / cardiomediastinal zone"
    return f"{vert} · {side}"


def _extract_peak_hotspots(
    grid_32: np.ndarray,
    *,
    max_points: int = 1,
    min_dist_px: int = 7,
) -> list[dict[str, Any]]:
    """Find genuine peak causal sensitivity location(s) on a 32x32 DINOv2 gradient-norm map.

    Excludes the outermost 4 patches (~12.5%) ONLY when picking pin coordinates so
    radiograph text markers ('L', 'AP', 'STANDING') in black corners don't steal the pin
    from the actual thoracic anatomy (the full heatmap overlay still displays everything honestly).
    """
    smooth = gaussian_filter(grid_32.astype(np.float32), sigma=0.9)
    lo = float(np.percentile(smooth, 35.0))
    hi = float(np.percentile(smooth, 99.6))
    if hi - lo < 1e-6:
        return []
    norm = np.clip((smooth - lo) / (hi - lo), 0.0, 1.0)

    h, w = norm.shape
    interior = np.zeros_like(norm, dtype=bool)
    # Standard thoracic interior window (skips black corners / corner text stamps)
    interior[4 : h - 4, 4 : w - 4] = True

    local_max = (norm == maximum_filter(norm, size=5)) & (norm >= 0.40) & interior
    ys, xs = np.nonzero(local_max)
    if len(ys) == 0:
        masked = np.where(interior, norm, -1.0)
        y0, x0 = np.unravel_index(int(np.argmax(masked)), masked.shape)
        ys, xs = np.array([y0]), np.array([x0])

    # Sort descending by activation strength
    order = np.argsort(norm[ys, xs])[::-1]
    selected: list[dict[str, Any]] = []
    for idx in order:
        ry, rx = int(ys[idx]), int(xs[idx])
        if any(((ry - p["_y"]) ** 2 + (rx - p["_x"]) ** 2) ** 0.5 < min_dist_px for p in selected):
            continue
        x_pct = round((rx + 0.5) / w * 100.0, 1)
        y_pct = round((ry + 0.5) / h * 100.0, 1)

        if y_pct < 36:
            vert = "Upper"
        elif y_pct < 66:
            vert = "Mid"
        else:
            vert = "Lower"
        if x_pct < 38:
            side = "Right lung zone"
        elif x_pct > 62:
            side = "Left lung zone"
        else:
            side = "Central / cardiac zone"

        selected.append(
            {
                "x_pct": x_pct,
                "y_pct": y_pct,
                "strength": round(float(norm[ry, rx]), 3),
                "region": f"{vert} · {side}",
                "_x": rx,
                "_y": ry,
            }
        )
        if len(selected) >= max_points:
            break

    # Strip internal integer coords
    for p in selected:
        p.pop("_x", None)
        p.pop("_y", None)
    return selected


def _save_transparent_heatmap_png(
    grid_32: np.ndarray,
    out_path: Path,
    target_size: tuple[int, int],
    *,
    cmap_name: str = "turbo",
    gamma: float = 1.25,
    max_alpha: float = 0.82,
    low_pct: float = 45.0,
    high_pct: float = 99.5,
) -> None:
    """Render a smooth RGBA heatmap PNG aligned pixel-for-pixel to `target_size` (W, H)."""
    smooth = gaussian_filter(grid_32.astype(np.float32), sigma=1.15)
    lo = float(np.percentile(smooth, low_pct))
    hi = float(np.percentile(smooth, high_pct))
    if hi - lo < 1e-6:
        norm = np.zeros_like(smooth, dtype=np.float32)
    else:
        norm = np.clip((smooth - lo) / (hi - lo), 0.0, 1.0)

    # Smooth upsampling to target radiograph resolution
    norm_img = Image.fromarray((norm * 255.0).astype(np.uint8), mode="L").resize(
        target_size, resample=Image.Resampling.BICUBIC
    )
    norm_hi = np.asarray(norm_img, dtype=np.float32) / 255.0

    # Colorize with turbo colormap & ramp alpha smoothly so anatomy stays crisp underneath
    rgba = matplotlib.colormaps[cmap_name](norm_hi)  # [H, W, 4] float 0..1
    alpha = np.power(norm_hi, gamma) * max_alpha
    # Soft fade-out for lowest 12% so background stays completely clean
    alpha = np.where(norm_hi < 0.12, 0.0, alpha)
    rgba[..., 3] = np.clip(alpha, 0.0, 1.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((rgba * 255.0).astype(np.uint8), mode="RGBA").save(out_path, format="PNG")


def _save_composite_overlay_png(
    base_xray_path: Path,
    overlay_rgba_path: Path,
    out_path: Path,
) -> None:
    """Blend original X-ray and RGBA heatmap into a standalone PNG for PDF embedding."""
    base = Image.open(base_xray_path).convert("RGBA")
    ov = Image.open(overlay_rgba_path).convert("RGBA").resize(base.size, resample=Image.Resampling.BICUBIC)
    blended = Image.alpha_composite(base, ov).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blended.save(out_path, format="PNG")


class CLEARInferenceEngine:
    """Singleton lazy-loading inference engine for FastAPI and notebooks."""

    _lock = threading.Lock()

    def __init__(self, device: str | None = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.backbone = None
        self.preprocess = None
        self.concept_texts: list[str] = []
        self.lr_768_pack: dict[str, Any] = {}
        self.lr_sfr_pack: dict[str, Any] = {}
        self.thresholds: dict[str, float] = {}
        self.concept_importance_clip: dict[str, Any] = {}
        self.concept_importance_sfr: dict[str, Any] = {}
        self.clip_concept_path = CLEAR_PRETRAINED_DIR / CLIP_FP16_FILE
        self.sfr_concept_path = CLEAR_PRETRAINED_DIR / SFR_FP16_MEMMAP_FILE
        self._loaded = False

    def load(self) -> None:
        with self._lock:
            if self._loaded:
                return
            self.backbone, self.preprocess = load_clear_backbone(
                device=self.device,
                pretrained_dir=CLEAR_PRETRAINED_DIR,
                local_files_only=True,
            )
            vocab_df = load_concept_vocabulary(CLEAR_PRETRAINED_DIR)
            self.concept_texts = vocab_df["concept"].tolist()

            self.lr_768_pack = joblib.load(TRAINED_DIR / "logreg_clear_768.joblib")
            self.lr_sfr_pack = joblib.load(TRAINED_DIR / "logreg_clear_sfr_4096.joblib")

            thr_file = TRAINED_DIR / "val_optimal_thresholds.json"
            if thr_file.is_file():
                self.thresholds = json.loads(thr_file.read_text(encoding="utf-8"))["thresholds"]
            else:
                self.thresholds = {lbl: 0.50 for lbl in ALL_CLINICAL_LABELS}

            imp_clip_file = TRAINED_DIR / "concept_importance_clip_768.json"
            if imp_clip_file.is_file():
                self.concept_importance_clip = json.loads(imp_clip_file.read_text(encoding="utf-8"))

            imp_sfr_file = TRAINED_DIR / "concept_importance_sfr_4096.json"
            if imp_sfr_file.is_file():
                self.concept_importance_sfr = json.loads(imp_sfr_file.read_text(encoding="utf-8"))

            self._loaded = True

    @torch.inference_mode()
    def _encode_image_768(self, image_path: str | Path) -> np.ndarray:
        self.load()
        with Image.open(image_path) as img:
            tensor = self.preprocess(img.convert("RGB")).unsqueeze(0).to(self.device)
        use_amp = self.device.type == "cuda"
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
            feats = self.backbone.encode_image(tensor)
        feats = torch.nn.functional.normalize(feats.float(), dim=-1)
        return feats.cpu().numpy().astype(np.float32)  # [1, 768]

    def _compute_per_concept_contributions(
        self,
        img_768: np.ndarray,
        top_concepts: list[dict[str, Any]],
        weight_matrix: np.ndarray,
        labels: list[str],
    ) -> dict[str, list[dict[str, Any]]]:
        """Decompose each label's logit alignment with the top retrieved clinical concepts.

        For each retrieved concept i with similarity s_i = <f_img, c_i>:
            alignment_i(y) = cos(w_y, c_i)
            weighted_contribution_i(y) = s_i * (w_y · c_i)
        """
        from src.feature_extraction import get_cached_concept_tensor

        idxs = [it["concept_idx"] for it in top_concepts]
        concept_mat = get_cached_concept_tensor(self.clip_concept_path, device=self.device)
        c_vecs = concept_mat[idxs].float().cpu().numpy()  # [K, 768]
        c_norms = np.linalg.norm(c_vecs, axis=1, keepdims=True)
        c_vecs = c_vecs / np.where(c_norms == 0, 1.0, c_norms)

        w_norms = np.linalg.norm(weight_matrix, axis=1, keepdims=True)
        w_unit = weight_matrix / np.where(w_norms == 0, 1.0, w_norms)

        sims = np.array([it["similarity"] for it in top_concepts], dtype=np.float32)
        raw_dots = weight_matrix @ c_vecs.T        # [C, K]
        cos_align = w_unit @ c_vecs.T              # [C, K]

        explanations: dict[str, list[dict[str, Any]]] = {}
        for li, lbl in enumerate(labels):
            items = []
            for k, tc in enumerate(top_concepts):
                score = float(sims[k] * raw_dots[li, k])
                items.append(
                    {
                        "concept_idx": tc["concept_idx"],
                        "concept": tc["concept"],
                        "image_similarity": tc["similarity"],
                        "class_alignment": round(float(cos_align[li, k]), 4),
                        "contribution_score": round(score, 4),
                        "direction": "supports" if score >= 0 else "opposes",
                    }
                )
            items.sort(key=lambda d: abs(d["contribution_score"]), reverse=True)
            explanations[lbl] = items[:8]
        return explanations

    def generate_spatial_heatmaps(
        self,
        image_path: str | Path,
        output_dir: str | Path,
        exam_uid: str,
        *,
        top_positive_condition: str | None = None,
    ) -> dict[str, Any]:
        """Generate anatomy-masked pathology Grad-CAM heatmaps, lung/heart contours,
        frontal-view validation, and real Cardiothoracic Ratio (CTR) via
        TorchXRayVision (7-hospital DenseNet-121 + ChestX-Det PSPNet)."""
        from src.cxr_localization import get_xrv_analyzer

        xrv_engine = get_xrv_analyzer()
        result = xrv_engine.analyze_and_localize(
            image_path=image_path,
            output_dir=output_dir,
            exam_uid=exam_uid,
        )
        return result

    def analyze_xray_image(
        self,
        image_path: str | Path,
        *,
        top_k_concepts: int = 15,
        excluded_concept_indices: list[int] | None = None,
    ) -> dict[str, Any]:
        """Run genuine image-ONLY CLEAR inference (NEVER accesses report text)."""
        self.load()
        img_768 = self._encode_image_768(image_path)  # [1, 768]
        labels = self.lr_768_pack["labels"]
        W = self.lr_768_pack["weight_matrix"]
        b = self.lr_768_pack["bias_vector"]

        # Retrieve highest-similarity clinical concepts out of all 368,294 concepts
        top_concepts = retrieve_top_concepts(
            img_768,
            self.clip_concept_path,
            self.concept_texts,
            top_k=top_k_concepts,
            device=self.device,
        )[0]

        # Standard model logits & probabilities
        logits = (img_768 @ W.T + b)[0]
        probs = _sigmoid(logits)

        # Optional simplified inference-time concept ablation (explicitly labeled!)
        ablation_info = None
        if excluded_concept_indices:
            clip_mm = np.load(self.clip_concept_path, mmap_mode="r")
            excl_set = [int(i) for i in excluded_concept_indices if 0 <= int(i) < len(self.concept_texts)]
            if excl_set:
                c_excl = np.array(clip_mm[excl_set], dtype=np.float32, copy=True)
                # Remove projection of img_768 onto the subspace spanned by excluded concept vectors (SVD-safe)
                _, s_vals, vt = np.linalg.svd(c_excl, full_matrices=False)
                valid_rank = vt[s_vals > 1e-4]
                if len(valid_rank) > 0:
                    proj = (img_768 @ valid_rank.T) @ valid_rank
                    ablated = img_768 - proj
                    norm = np.linalg.norm(ablated, axis=1, keepdims=True)
                    ablated = ablated / np.where(norm == 0, 1.0, norm)
                    abl_logits = (ablated @ W.T + b)[0]
                    abl_probs = _sigmoid(abl_logits)
                    ablation_info = {
                        "method": "simplified_inference_time_subspace_ablation",
                        "note": (
                            "Removes the image embedding component aligned with selected concepts "
                            "at inference time without refitting weights. Distinct from CLEAR's "
                            "retrained-mask intervention (reported in Stage 4 / Notebook 06)."
                        ),
                        "excluded_concepts": [
                            {"concept_idx": idx, "concept": self.concept_texts[idx]} for idx in excl_set
                        ],
                        "deltas": {
                            lbl: round(float(abl_probs[i] - probs[i]), 4)
                            for i, lbl in enumerate(labels)
                        },
                        "ablated_probabilities": {
                            lbl: round(float(abl_probs[i]), 4)
                            for i, lbl in enumerate(labels)
                        },
                    }

        findings = []
        for i, lbl in enumerate(labels):
            p = float(probs[i])
            thr = float(self.thresholds.get(lbl, 0.50))
            pred_pos = p >= thr
            findings.append(
                {
                    "condition": lbl,
                    "probability": round(p, 4),
                    "threshold": round(thr, 2),
                    "predicted_positive": bool(pred_pos),
                    "confidence_tier": (
                        "High" if p >= max(0.75, thr + 0.15) else ("Moderate" if pred_pos else "Low")
                    ),
                    "is_primary_supported": lbl in PRIMARY_CLINICAL_LABELS,
                }
            )
        findings.sort(key=lambda d: d["probability"], reverse=True)

        per_concept_explanations = self._compute_per_concept_contributions(
            img_768, top_concepts, W, labels
        )

        # Global class-level top positive concepts from official cos(w_y, c_i)
        global_concepts = {
            lbl: self.concept_importance_clip.get(lbl, {}).get("top_positive", [])[:6]
            for lbl in labels
        }

        return {
            "model_used": "logreg_clear_768 (on frozen official peterhan91/CLEAR DINOv2 ViT-B/14-reg)",
            "image_embedding_dim": int(img_768.shape[1]),
            "concept_bank_size": len(self.concept_texts),
            "findings": findings,
            "positive_predictions": [f["condition"] for f in findings if f["predicted_positive"]],
            "top_retrieved_concepts": top_concepts,
            "per_prediction_concept_contributions": per_concept_explanations,
            "global_class_aligned_concepts": global_concepts,
            "concept_ablation": ablation_info,
        }


def analyze_radiology_report(report_text: str | None) -> dict[str, Any]:
    """Parse uploaded report text ONLY (never touches the X-ray image)."""
    parsed = extract_report_findings(report_text)
    return {
        "cleaned_report": parsed["cleaned_report"],
        "positive_findings": parsed["positive_findings"],
        "negative_findings": parsed["negative_findings"],
        "uncertain_findings": parsed["uncertain_findings"],
        "labels_raw": parsed["labels_raw"],
        "evidence": parsed["evidence"],
    }


def compare_image_and_report(
    image_analysis: dict[str, Any],
    report_analysis: dict[str, Any],
) -> dict[str, Any]:
    """Compare independently computed image predictions against report observations."""
    img_map = {f["condition"]: f for f in image_analysis["findings"]}
    rpt_raw = report_analysis["labels_raw"]

    in_both: list[dict[str, Any]] = []
    image_only: list[dict[str, Any]] = []
    report_only: list[dict[str, Any]] = []
    conflicting: list[dict[str, Any]] = []
    concordant_negative: list[str] = []

    for lbl in ALL_CLINICAL_LABELS:
        if lbl == "No Finding":
            continue
        img_f = img_map[lbl]
        img_pos = bool(img_f["predicted_positive"])
        rpt_val = rpt_raw.get(lbl)  # 1=pos, 0=neg, -1=uncertain, None=not mentioned

        entry = {
            "condition": lbl,
            "image_probability": img_f["probability"],
            "image_threshold": img_f["threshold"],
            "image_predicted": "positive" if img_pos else "negative",
            "report_status": (
                "positive" if rpt_val == 1 else
                "negative" if rpt_val == 0 else
                "uncertain" if rpt_val == -1 else
                "not_mentioned"
            ),
            "is_primary_supported": lbl in PRIMARY_CLINICAL_LABELS,
            "report_evidence": report_analysis.get("evidence", {}).get(lbl, []),
        }

        if img_pos and rpt_val == 1:
            in_both.append(entry)
        elif img_pos and rpt_val == 0:
            entry["review_reason"] = "AI image model predicts positive, but uploaded report explicitly negates this finding."
            conflicting.append(entry)
        elif (not img_pos) and rpt_val == 1:
            entry["review_reason"] = "Uploaded report documents a positive finding, but AI image model score is below threshold."
            conflicting.append(entry)
        elif img_pos and rpt_val in (None, -1):
            image_only.append(entry)
        elif (not img_pos) and rpt_val == -1:
            report_only.append(entry)
        else:
            concordant_negative.append(lbl)

    return {
        "in_both": in_both,
        "image_only": image_only,
        "report_only": report_only,
        "conflicting": conflicting,
        "concordant_negative": concordant_negative,
        "requires_radiologist_review": len(conflicting) > 0 or len(image_only) > 0,
        "summary_counts": {
            "in_both": len(in_both),
            "image_only": len(image_only),
            "report_only": len(report_only),
            "conflicting": len(conflicting),
            "concordant_negative": len(concordant_negative),
        },
    }


_ENGINE_SINGLETON: CLEARInferenceEngine | None = None


def get_inference_engine() -> CLEARInferenceEngine:
    global _ENGINE_SINGLETON
    if _ENGINE_SINGLETON is None:
        _ENGINE_SINGLETON = CLEARInferenceEngine()
    return _ENGINE_SINGLETON
