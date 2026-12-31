"""Dataset loading, quality control, pairing, and leak-free splitting for IU X-Ray."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_IU_DIR = PROJECT_ROOT / "dataset" / "raw" / "iu_xray"


def _find_images_root(raw_path: Path) -> Path | None:
    """Locate the extracted 'images' directory directly without slow recursive scanning."""
    direct_candidates = [
        raw_path / "images",
        raw_path / "image",
        raw_path / "iu_xray" / "images",
        raw_path / "iu_xray" / "image",
    ]
    for c in direct_candidates:
        if c.is_dir():
            return c
    # Handle dz-osamu/IU-Xray nested archive layout directly via shallow glob
    for pat in ("mnt/*/*/medical/*/*/*/medical_dataset/iu_xray/iu_xray/images", "**/iu_xray/images"):
        matches = list(raw_path.glob(pat))
        if matches and matches[0].is_dir():
            return matches[0]
    return None


def _resolve_image_path(
    raw_ref: str,
    image_root: Path,
    images_dir: Path | None = None,
) -> Path:
    """Map JSONL path like '/iu_xray/image/CXR2384_IM-0942/0.png' to local extracted file."""
    cleaned = raw_ref.replace("\\", "/").lstrip("/")
    parts = Path(cleaned).parts
    if images_dir is not None and len(parts) >= 2:
        candidate = images_dir / parts[-2] / parts[-1]
        if candidate.exists():
            return candidate
    for prefix in ("iu_xray/",):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    candidate = image_root / cleaned
    if candidate.exists():
        return candidate
    if len(parts) >= 2:
        alt = image_root / "image" / parts[-2] / parts[-1]
        if alt.exists():
            return alt
    return candidate


def _extract_study_and_patient_id(rel_path: str) -> tuple[str, str]:
    """Extract study ID (e.g. 'CXR2384_IM-0942') and patient group (e.g. 'CXR2384')."""
    parts = Path(rel_path.replace("\\", "/")).parts
    study_id = parts[-2] if len(parts) >= 2 else Path(rel_path).stem
    patient_id = study_id.split("_")[0] if "_" in study_id else study_id
    return study_id, patient_id


def load_iu_xray_manifests(raw_dir: Path | str = RAW_IU_DIR) -> pd.DataFrame:
    """Load train/val/test JSONL records from IU X-Ray into a flat study-image DataFrame."""
    raw_path = Path(raw_dir)
    images_dir = _find_images_root(raw_path)
    rows: list[dict[str, Any]] = []
    for split_name in ("train", "val", "test"):
        jsonl_file = raw_path / f"{split_name}.jsonl"
        if not jsonl_file.exists():
            raise FileNotFoundError(f"Missing manifest file: {jsonl_file}")
        with jsonl_file.open("r", encoding="utf-8") as handle:
            for line_idx, line in enumerate(handle):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                report_text = rec.get("response", "")
                images = rec.get("images", [])
                if not isinstance(images, list) or len(images) == 0:
                    rows.append(
                        {
                            "source_split": split_name,
                            "record_idx": line_idx,
                            "study_id": None,
                            "patient_id": None,
                            "view_index": -1,
                            "raw_image_ref": None,
                            "image_path": None,
                            "report_raw": report_text,
                            "num_images_in_study": 0,
                        }
                    )
                    continue

                for view_idx, img_ref in enumerate(images):
                    resolved = _resolve_image_path(img_ref, raw_path, images_dir=images_dir)
                    study_id, patient_id = _extract_study_and_patient_id(img_ref)
                    rows.append(
                        {
                            "source_split": split_name,
                            "record_idx": line_idx,
                            "study_id": study_id,
                            "patient_id": patient_id,
                            "view_index": view_idx,
                            "raw_image_ref": img_ref,
                            "image_path": str(resolved),
                            "report_raw": report_text,
                            "num_images_in_study": len(images),
                        }
                    )
    return pd.DataFrame(rows)


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_image_quality_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Inspect every image path for existence, corruption, dimensions, mode, and SHA-256 hash."""
    audits: list[dict[str, Any]] = []
    for raw_path in df["image_path"]:
        if not raw_path or pd.isna(raw_path):
            audits.append(
                {
                    "file_exists": False,
                    "is_corrupted": True,
                    "width": np.nan,
                    "height": np.nan,
                    "mode": None,
                    "file_size_bytes": 0,
                    "sha256": None,
                    "error": "missing_path",
                }
            )
            continue

        path = Path(str(raw_path))
        if not path.is_file():
            audits.append(
                {
                    "file_exists": False,
                    "is_corrupted": True,
                    "width": np.nan,
                    "height": np.nan,
                    "mode": None,
                    "file_size_bytes": 0,
                    "sha256": None,
                    "error": "file_not_found",
                }
            )
            continue

        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                w, h = img.size
                mode = img.mode
            audits.append(
                {
                    "file_exists": True,
                    "is_corrupted": False,
                    "width": int(w),
                    "height": int(h),
                    "mode": mode,
                    "file_size_bytes": path.stat().st_size,
                    "sha256": compute_sha256(path),
                    "error": None,
                }
            )
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            audits.append(
                {
                    "file_exists": True,
                    "is_corrupted": True,
                    "width": np.nan,
                    "height": np.nan,
                    "mode": None,
                    "file_size_bytes": path.stat().st_size,
                    "sha256": None,
                    "error": str(exc),
                }
            )

    audit_df = pd.DataFrame(audits, index=df.index)
    return pd.concat([df, audit_df], axis=1)


def create_patient_level_splits(
    df: pd.DataFrame,
    *,
    group_col: str = "patient_id",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> pd.DataFrame:
    """Assign leak-free train/val/test splits grouped by patient_id.

    Every image and view belonging to the same patient/study stays strictly
    inside a single split.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    result = df.copy()
    groups = result[group_col].astype(str)

    # First carve out test set
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=random_state)
    train_val_idx, test_idx = next(gss_test.split(result, groups=groups))

    # Next carve out val from train_val
    relative_val_ratio = val_ratio / (train_ratio + val_ratio)
    train_val_df = result.iloc[train_val_idx]
    gss_val = GroupShuffleSplit(
        n_splits=1, test_size=relative_val_ratio, random_state=random_state + 1
    )
    rel_train_idx, rel_val_idx = next(
        gss_val.split(train_val_df, groups=train_val_df[group_col].astype(str))
    )

    result["split"] = ""
    result.iloc[train_val_idx[rel_train_idx], result.columns.get_loc("split")] = "train"
    result.iloc[train_val_idx[rel_val_idx], result.columns.get_loc("split")] = "val"
    result.iloc[test_idx, result.columns.get_loc("split")] = "test"

    # Assert zero group leakage
    sets = {s: set(result.loc[result["split"] == s, group_col]) for s in ("train", "val", "test")}
    assert sets["train"].isdisjoint(sets["val"]), "Patient leakage between train and val!"
    assert sets["train"].isdisjoint(sets["test"]), "Patient leakage between train and test!"
    assert sets["val"].isdisjoint(sets["test"]), "Patient leakage between val and test!"
    return result
