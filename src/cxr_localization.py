"""High-accuracy multi-dataset Chest X-Ray pathology & anatomy-guided Grad-CAM module.

Combines two open-access TorchXRayVision pretrained models (pure PyTorch, no torchvision DLL needed):
  1. `densenet121-res224-all` — trained on 7 major chest X-ray datasets
     (NIH, PadChest, CheXpert, MIMIC-CXR, Google, OpenI, Kaggle RSNA) for strong
     generalization across arbitrary PA/AP frontal chest X-rays.
  2. `chestx_det.PSPNet` — pixel-level 14-structure thoracic anatomy segmentation
     (Left Lung, Right Lung, Heart, Hilum, Mediastinum, Diaphragm, Clavicles, etc.).

Key improvements for clinical honesty & localization accuracy:
  - Every Grad-CAM heatmap is **anatomically masked inside the segmented thoracic cavity**
    (lungs + heart + mediastinum + diaphragm margins), eliminating shoulder, neck, black-corner,
    and radiograph text-marker artifacts.
  - Directly computes the real **Cardiothoracic Ratio (CTR = heart width / thoracic lung width)**
    from the segmented Heart & Lung masks (textbook threshold: CTR > 0.50).
"""
from __future__ import annotations

import re
import sys
import threading
import types
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter


def _ensure_torchvision_shim() -> None:
    """Provide minimal pure-PyTorch shim for torchvision.transforms.Normalize
    so TorchXRayVision's DenseNet & PSPNet run cleanly on Windows environments
    where torchvision's optional C++ extension DLL is blocked."""
    if "torchvision" in sys.modules:
        return
    try:
        import torchvision  # noqa: F401
        return
    except Exception:
        pass

    tv = types.ModuleType("torchvision")
    tr = types.ModuleType("torchvision.transforms")

    class _Compose:
        def __init__(self, fns):
            self.fns = fns

        def __call__(self, x):
            for fn in self.fns:
                x = fn(x)
            return x

    class _Normalize:
        def __init__(self, mean, std):
            self.mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
            self.std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)

        def __call__(self, x):
            return (x - self.mean.to(x.device, x.dtype)) / self.std.to(x.device, x.dtype)

    class _NoOp:
        def __init__(self, *_a, **_kw):
            pass

        def __call__(self, x):
            return x

    tr.Compose = _Compose
    tr.Normalize = _Normalize
    tr.Resize = _NoOp
    tr.CenterCrop = _NoOp
    tr.ToTensor = _NoOp
    tv.transforms = tr
    tv.models = types.ModuleType("torchvision.models")
    sys.modules["torchvision"] = tv
    sys.modules["torchvision.transforms"] = tr
    sys.modules["torchvision.models"] = tv.models


# Map XRV pathology names -> unified clinical label names used across the app
XRV_TO_APP_LABEL: dict[str, str] = {
    "Effusion": "Pleural Effusion",
    "Pleural_Thickening": "Pleural Other",
    "Atelectasis": "Atelectasis",
    "Cardiomegaly": "Cardiomegaly",
    "Consolidation": "Consolidation",
    "Edema": "Edema",
    "Enlarged Cardiomediastinum": "Enlarged Cardiomediastinum",
    "Fracture": "Fracture",
    "Lung Lesion": "Lung Lesion",
    "Lung Opacity": "Lung Opacity",
    "Pneumonia": "Pneumonia",
    "Pneumothorax": "Pneumothorax",
}

# Anatomical mask targets relevant to each pathology (indices looked up dynamically)
ANATOMY_MASKS: dict[str, tuple[str, ...]] = {
    "Cardiomegaly": ("Heart", "Mediastinum", "Left Lung", "Right Lung"),
    "Enlarged Cardiomediastinum": ("Heart", "Mediastinum", "Aorta"),
    "Pleural Effusion": ("Left Lung", "Right Lung", "Facies Diaphragmatica"),
    "Pleural Other": ("Left Lung", "Right Lung", "Facies Diaphragmatica"),
    "Pneumothorax": ("Left Lung", "Right Lung"),
    "Atelectasis": ("Left Lung", "Right Lung"),
    "Consolidation": ("Left Lung", "Right Lung"),
    "Edema": ("Left Lung", "Right Lung", "Left Hilus Pulmonis", "Right Hilus Pulmonis"),
    "Pneumonia": ("Left Lung", "Right Lung"),
    "Lung Opacity": ("Left Lung", "Right Lung"),
    "Lung Lesion": ("Left Lung", "Right Lung"),
    "Fracture": ("Left Lung", "Right Lung", "Left Clavicle", "Right Clavicle"),
}


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _prep_xrv_image(image_path: Path, size: int) -> np.ndarray:
    """Convert any RGB/grayscale PNG/JPG chest X-ray to TorchXRayVision [-1024, 1024] format."""
    with Image.open(image_path) as im:
        gray = im.convert("L")
        w, h = gray.size
        # Center-crop to square so anatomy proportions stay exact (same as XRV XRayCenterCrop)
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        cropped = gray.crop((left, top, left + side, top + side))
        resized = cropped.resize((size, size), resample=Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32)  # 0..255
    # Exact XRV normalization formula: xrv.datasets.normalize(img, maxval=255)
    norm = (2.0 * (arr / 255.0) - 1.0) * 1024.0
    return norm[None, None, :, :]  # [1, 1, size, size]


def _unpad_center_crop_map(
    square_map: np.ndarray,
    orig_size: tuple[int, int],
) -> np.ndarray:
    """Map a square center-cropped heatmap back onto the exact full original (W, H) image."""
    orig_w, orig_h = orig_size
    side = min(orig_w, orig_h)
    left = (orig_w - side) // 2
    top = (orig_h - side) // 2

    sq_img = Image.fromarray(square_map.astype(np.float32), mode="F").resize(
        (side, side), resample=Image.Resampling.BICUBIC
    )
    full = np.zeros((orig_h, orig_w), dtype=np.float32)
    full[top : top + side, left : left + side] = np.asarray(sq_img, dtype=np.float32)
    return full


def _describe_cxr_region(mask_norm: np.ndarray) -> str:
    h, w = mask_norm.shape
    hi = float(mask_norm.max())
    if hi < 1e-6:
        return "Thoracic field"
    py, px = np.unravel_index(int(np.argmax(mask_norm)), mask_norm.shape)
    y_pct = py / h * 100.0
    x_pct = px / w * 100.0
    vert = "Upper" if y_pct < 38 else ("Mid" if y_pct < 66 else "Lower")
    side = "Right lung zone" if x_pct < 38 else ("Left lung zone" if x_pct > 62 else "Central / cardiac zone")
    return f"{vert} · {side}"


def _save_rgba_overlay(norm_hw: np.ndarray, out_path: Path, *, max_alpha: float = 0.78) -> None:
    """Save crisp, clean RGBA turbo heatmap matching exact pixel size of original X-ray."""
    hi = float(norm_hw.max())
    if hi < 1e-6:
        rgba = np.zeros((norm_hw.shape[0], norm_hw.shape[1], 4), dtype=np.uint8)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgba, mode="RGBA").save(out_path, format="PNG", compress_level=1)
        return

    norm = np.clip(norm_hw / hi, 0.0, 1.0)
    rgba = matplotlib.colormaps["turbo"](norm)
    # Keep background completely clear; emphasize genuinely high regions smoothly
    alpha = np.where(norm < 0.22, 0.0, np.power((norm - 0.22) / 0.78, 1.1) * max_alpha)
    rgba[..., 3] = np.clip(alpha, 0.0, 1.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((rgba * 255.0).astype(np.uint8), mode="RGBA").save(out_path, format="PNG", compress_level=1)


def _save_composite(base_path: Path, overlay_path: Path, out_path: Path) -> None:
    base = Image.open(base_path).convert("RGBA")
    ov = Image.open(overlay_path).convert("RGBA").resize(base.size, resample=Image.Resampling.BICUBIC)
    blended = Image.alpha_composite(base, ov).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blended.save(out_path, format="PNG")


class XRVAnalyzer:
    """Singleton TorchXRayVision DenseNet-121 + PSPNet Anatomy Segmentation engine."""

    _lock = threading.Lock()

    def __init__(self, device: str | None = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.clf = None
        self.seg = None
        self._loaded = False

    def load(self) -> None:
        with self._lock:
            if self._loaded:
                return
            _ensure_torchvision_shim()
            import torchxrayvision as xrv

            self.clf = xrv.models.DenseNet(weights="densenet121-res224-all").to(self.device).eval()
            self.seg = xrv.baseline_models.chestx_det.PSPNet().to(self.device).eval()
            self._loaded = True

    def analyze_and_localize(
        self,
        image_path: str | Path,
        output_dir: str | Path,
        exam_uid: str,
        *,
        positive_threshold: float = 0.50,
    ) -> dict[str, Any]:
        """Run 7-dataset DenseNet-121 classification + PSPNet lung/heart segmentation
        + anatomically masked true Grad-CAM + exact Cardiothoracic Ratio (CTR)."""
        self.load()
        img_path = Path(image_path)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        with Image.open(img_path) as im:
            orig_size = im.size  # (W, H)

        # 1. Anatomy Segmentation via ChestX-Det PSPNet (512x512)
        seg_in = torch.from_numpy(_prep_xrv_image(img_path, 512)).to(self.device)
        with torch.inference_mode():
            seg_logits = self.seg(seg_in)[0]  # [14, 512, 512]
            seg_probs = torch.sigmoid(seg_logits).cpu().numpy()

        targets: list[str] = list(self.seg.targets)
        target_masks: dict[str, np.ndarray] = {}
        for i, name in enumerate(targets):
            target_masks[name] = seg_probs[i] > 0.5

        heart_m = target_masks.get("Heart")
        ll_m = target_masks.get("Left Lung")
        rl_m = target_masks.get("Right Lung")

        # Validate that this is actually a frontal PA/AP chest X-ray (catches lateral views & non-CXR uploads!)
        heart_area = float(heart_m.mean()) if heart_m is not None else 0.0
        ll_area = float(ll_m.mean()) if ll_m is not None else 0.0
        rl_area = float(rl_m.mean()) if rl_m is not None else 0.0
        is_frontal_cxr = heart_area >= 0.015 and ll_area >= 0.025 and rl_area >= 0.025
        view_warning: str | None = None
        if not is_frontal_cxr:
            view_warning = (
                "Non-frontal or lateral chest X-ray detected (missing paired frontal lung/heart contours). "
                "Please upload a frontal PA/AP radiograph for accurate pathology localization and CTR measurement."
            )

        # Compute REAL Cardiothoracic Ratio (CTR = max heart width / max thoracic lung width)
        ctr_value: float | None = None
        ctr_status: str = "Unavailable"
        if is_frontal_cxr and heart_m is not None and ll_m is not None and rl_m is not None:
            lungs_union = ll_m | rl_m
            hx = np.where(heart_m.any(axis=0))[0]
            lx = np.where(lungs_union.any(axis=0))[0]
            if len(hx) > 10 and len(lx) > 30:
                heart_w = float(hx[-1] - hx[0])
                thorax_w = float(lx[-1] - lx[0])
                ctr_value = round(heart_w / thorax_w, 3)
                if ctr_value >= 0.55:
                    ctr_status = "Enlarged (Moderate–Severe)"
                elif ctr_value >= 0.50:
                    ctr_status = "Borderline / Mild Cardiomegaly"
                else:
                    ctr_status = "Normal (< 0.50)"

        # Combined thoracic mask for general overview
        thorax_mask_512 = np.zeros((512, 512), dtype=bool)
        for tname in ("Left Lung", "Right Lung", "Heart", "Mediastinum"):
            if tname in target_masks:
                thorax_mask_512 |= target_masks[tname]
        if not thorax_mask_512.any():
            thorax_mask_512[50:462, 50:462] = True
        thorax_mask_512 = binary_dilation(thorax_mask_512, iterations=6)

        # Save subtle clean lung+heart contour overlay for visual reference (optional toggle)
        contour_img = np.zeros((512, 512, 4), dtype=np.uint8)
        if ll_m is not None and rl_m is not None:
            lung_union = ll_m | rl_m
            lung_edge = binary_dilation(lung_union, iterations=2) ^ lung_union
            contour_img[lung_edge] = (74, 222, 128, 170)  # subtle emerald lung outline
        if heart_m is not None:
            heart_edge = binary_dilation(heart_m, iterations=2) ^ heart_m
            contour_img[heart_edge] = (251, 191, 36, 185)  # subtle amber heart outline
        full_contour = Image.fromarray(contour_img, mode="RGBA").resize(
            (min(orig_size), min(orig_size)), resample=Image.Resampling.NEAREST
        )
        canvas = Image.new("RGBA", orig_size, (0, 0, 0, 0))
        canvas.paste(
            full_contour,
            ((orig_size[0] - min(orig_size)) // 2, (orig_size[1] - min(orig_size)) // 2),
        )
        canvas.save(out_dir / "anatomy_contours.png", format="PNG")

        # 2. Multi-dataset DenseNet-121 pathology prediction + TRUE positive-gradient Grad-CAM
        clf_in = torch.from_numpy(_prep_xrv_image(img_path, 224)).to(self.device)
        probs_map: dict[str, float] = {}
        cam_maps_224: dict[str, np.ndarray] = {}
        # Precompute lung-only mask (excludes heart core so lung diseases never pin onto healthy heart!)
        lung_only_mask = np.zeros((512, 512), dtype=bool)
        if ll_m is not None:
            lung_only_mask |= ll_m
        if rl_m is not None:
            lung_only_mask |= rl_m
        heart_core = binary_dilation(heart_m, iterations=2) if heart_m is not None else np.zeros((512, 512), dtype=bool)
        # Keep slight pleural padding on lungs, subtract central heart core
        lung_only_no_heart = binary_dilation(lung_only_mask, iterations=6) & (~heart_core)
        if not lung_only_no_heart.any():
            lung_only_no_heart = lung_only_mask

        try:
            with torch.enable_grad():
                # Compute RAW pre-sigmoid logits directly so Grad-CAM gradients never vanish or invert
                feat_raw = self.clf.features(clf_in)
                feat_relu = F.relu(feat_raw)
                feat_relu.retain_grad()
                pooled = F.adaptive_avg_pool2d(feat_relu, (1, 1)).flatten(1)
                raw_logits = self.clf.classifier(pooled)[0]  # [18] raw DenseNet logits
                # Calibrated scores via full XRV forward pass (op_norm applied)
                with torch.no_grad():
                    cal_probs = self.clf(clf_in)[0]

                for pi, xrv_name in enumerate(self.clf.pathologies):
                    app_label = XRV_TO_APP_LABEL.get(xrv_name)
                    if not app_label:
                        continue
                    probs_map[app_label] = round(float(cal_probs[pi].detach().item()), 4)

                    grad = torch.autograd.grad(
                        raw_logits[pi], feat_relu, retain_graph=(pi < len(self.clf.pathologies) - 1)
                    )[0]
                    # Standard signed Grad-CAM (Selvaraju et al.) cancels out heart-bias channels
                    weights = grad.mean(dim=(2, 3), keepdim=True)
                    cam = F.relu((weights * feat_relu).sum(dim=1, keepdim=True))
                    # Fallback to positive-gradient Grad-CAM only if signed map is empty
                    if float(cam.max().item()) < 1e-6:
                        weights_pos = F.relu(grad).mean(dim=(2, 3), keepdim=True)
                        cam = (weights_pos * feat_relu).sum(dim=1, keepdim=True)
                    cam_up = F.interpolate(cam, size=(512, 512), mode="bicubic", align_corners=False)
                    cam_maps_224[app_label] = cam_up[0, 0].detach().float().cpu().numpy()
        finally:
            self.clf.zero_grad(set_to_none=True)

        # 3. Anatomically mask every Grad-CAM map strictly inside its relevant segmented organs!
        overlay_urls: dict[str, str] = {}
        peak_regions: dict[str, str] = {}
        hotspots: dict[str, list[dict[str, Any]]] = {}

        # Build crisp average overlay for "Overall Attention"
        all_cams = [np.maximum(v, 0.0) for v in cam_maps_224.values()]
        if all_cams:
            avg_cam = np.mean(all_cams, axis=0) * thorax_mask_512.astype(np.float32)
            avg_cam = gaussian_filter(avg_cam, sigma=8.0)
            avg_full = _unpad_center_crop_map(avg_cam, orig_size)
            _save_rgba_overlay(avg_full, out_dir / "overall_attention.png")
            overlay_urls["Overall Attention"] = f"/api/files/heatmaps/{exam_uid}/overall_attention.png"
            peak_regions["Overall Attention"] = _describe_cxr_region(avg_full)
            py, px = np.unravel_index(int(np.argmax(avg_full)), avg_full.shape)
            hotspots["Overall Attention"] = [
                {
                    "x_pct": round(px / avg_full.shape[1] * 100.0, 1),
                    "y_pct": round(py / avg_full.shape[0] * 100.0, 1),
                    "strength": 1.0,
                    "region": peak_regions["Overall Attention"],
                }
            ]

        CARDIAC_LABELS = {"Cardiomegaly", "Enlarged Cardiomediastinum"}
        for app_label, cam_512 in cam_maps_224.items():
            # Restrict strictly to relevant organ mask; subtract heart core for lung parenchymal pathologies
            if app_label not in CARDIAC_LABELS and lung_only_no_heart.any():
                organ_mask = lung_only_no_heart
            else:
                want_names = ANATOMY_MASKS.get(app_label, ("Left Lung", "Right Lung"))
                organ_mask = np.zeros((512, 512), dtype=bool)
                for tname in want_names:
                    if tname in target_masks:
                        organ_mask |= target_masks[tname]
                if not organ_mask.any():
                    organ_mask = thorax_mask_512
                else:
                    organ_mask = binary_dilation(organ_mask, iterations=10)

            masked = np.maximum(cam_512, 0.0) * organ_mask.astype(np.float32)
            masked = gaussian_filter(masked, sigma=9.0) * organ_mask.astype(np.float32)
            full_map = _unpad_center_crop_map(masked, orig_size)

            slug = _slugify(app_label)
            fname = f"{slug}.png"
            _save_rgba_overlay(full_map, out_dir / fname)
            overlay_urls[app_label] = f"/api/files/heatmaps/{exam_uid}/{fname}"

            if float(full_map.max()) > 1e-6:
                py, px = np.unravel_index(int(np.argmax(full_map)), full_map.shape)
                reg = _describe_cxr_region(full_map)
                peak_regions[app_label] = reg
                hotspots[app_label] = [
                    {
                        "x_pct": round(px / full_map.shape[1] * 100.0, 1),
                        "y_pct": round(py / full_map.shape[0] * 100.0, 1),
                        "strength": 1.0,
                        "region": reg,
                    }
                ]
            else:
                peak_regions[app_label] = "No focal peak in segmented anatomy"
                hotspots[app_label] = []

        # Pick top positive condition for composite PDF thumbnail
        sorted_probs = sorted(probs_map.items(), key=lambda kv: kv[1], reverse=True)
        top_pos = next((k for k, v in sorted_probs if v >= positive_threshold), None)
        pdf_focus = top_pos or "Overall Attention"
        pdf_ov_name = "overall_attention.png" if pdf_focus == "Overall Attention" else f"{_slugify(pdf_focus)}.png"
        composite_path = out_dir / "pdf_focus_composite.png"
        _save_composite(img_path, out_dir / pdf_ov_name, composite_path)

        return {
            "engine": "torchxrayvision_densenet121_all_plus_pspnet",
            "method": "anatomy_masked_densenet121_gradcam_pspnet",
            "grid_size": "7x7->512x512 (anatomy masked)",
            "note": (
                "Multi-dataset DenseNet-121 (trained on 7 hospitals: NIH, PadChest, CheXpert, "
                "MIMIC-CXR, Google, OpenI, RSNA) with Grad-CAM strictly masked inside ChestX-Det "
                "PSPNet segmented lung/heart anatomy."
            ),
            "anatomy": {
                "is_frontal_cxr": is_frontal_cxr,
                "view_warning": view_warning,
                "cardiothoracic_ratio": ctr_value,
                "ctr_status": ctr_status,
                "contour_url": f"/api/files/heatmaps/{exam_uid}/anatomy_contours.png",
            },
            "probabilities": probs_map,
            "default_condition": pdf_focus,
            "overlay_urls": overlay_urls,
            "peak_regions": peak_regions,
            "hotspots": hotspots,
            "pdf_composite_path": str(composite_path),
        }


_singleton_xrv: XRVAnalyzer | None = None


def get_xrv_analyzer() -> XRVAnalyzer:
    global _singleton_xrv
    if _singleton_xrv is None:
        _singleton_xrv = XRVAnalyzer()
    return _singleton_xrv
