"""Real model evaluation statistics, training logs & concept importance API routes."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from backend.services.auth_service import require_doctor

router = APIRouter(prefix="/api/metrics", tags=["metrics"])
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
METRICS_DIR = PROJECT_ROOT / "evaluation" / "metrics"
TRAINED_DIR = PROJECT_ROOT / "models" / "trained"
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
SPLITS_DIR = PROJECT_ROOT / "dataset" / "splits"


def _load_json(path: Path):
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Metric file not found: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/evaluation")
def get_evaluation_metrics(doctor=Depends(require_doctor)):
    stage4 = _load_json(METRICS_DIR / "stage4_training_summary.json")
    stage5 = _load_json(METRICS_DIR / "stage5_test_evaluation.json")
    exploration = _load_json(PROCESSED_DIR / "exploration_summary.json")
    split_meta = _load_json(SPLITS_DIR / "split_metadata.json")
    imp_clip = _load_json(TRAINED_DIR / "concept_importance_clip_768.json")
    imp_sfr = _load_json(TRAINED_DIR / "concept_importance_sfr_4096.json")

    return {
        "training_summary": stage4,
        "test_evaluation": stage5,
        "dataset_summary": exploration,
        "split_metadata": split_meta,
        "concept_importance_clip_768": {
            lbl: {
                "top_positive": val["top_positive"][:8],
                "top_negative": val["top_negative"][:5],
            }
            for lbl, val in imp_clip.items()
        },
        "concept_importance_sfr_4096": {
            lbl: {
                "top_positive": val["top_positive"][:8],
                "top_negative": val["top_negative"][:5],
            }
            for lbl, val in imp_sfr.items()
        },
    }
