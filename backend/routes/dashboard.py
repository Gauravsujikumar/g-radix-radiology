"""Hospital dashboard overview & real test-sample demo endpoints."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Depends

from backend.database.db import get_connection, resolve_study_image_path, row_to_exam_dict
from backend.services.auth_service import require_doctor

router = APIRouter(prefix="/api", tags=["dashboard"])
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


@router.get("/dashboard/summary")
def dashboard_summary(doctor=Depends(require_doctor)):
    with get_connection() as conn:
        total_patients = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
        total_exams = conn.execute("SELECT COUNT(*) FROM examinations").fetchone()[0]
        pending_exams = conn.execute(
            "SELECT COUNT(*) FROM examinations WHERE status = 'pending' OR review_status = 'pending_review'"
        ).fetchone()[0]
        completed_exams = conn.execute(
            "SELECT COUNT(*) FROM examinations WHERE status = 'completed'"
        ).fetchone()[0]
        conflict_exams = conn.execute(
            "SELECT COUNT(*) FROM examinations WHERE has_conflict = 1"
        ).fetchone()[0]
        approved_exams = conn.execute(
            "SELECT COUNT(*) FROM examinations WHERE review_status = 'approved'"
        ).fetchone()[0]

        recent_patients = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM patients ORDER BY id DESC LIMIT 6"
            ).fetchall()
        ]
        recent_exams = [
            row_to_exam_dict(r)
            for r in conn.execute(
                """
                SELECT e.*, p.full_name AS patient_name, p.age AS patient_age, p.gender AS patient_gender
                FROM examinations e
                JOIN patients p ON p.patient_id = e.patient_id
                ORDER BY e.id DESC LIMIT 8
                """
            ).fetchall()
        ]

    return {
        "counts": {
            "total_patients": total_patients,
            "total_examinations": total_exams,
            "pending_analyses": pending_exams,
            "completed_analyses": completed_exams,
            "conflict_flags": conflict_exams,
            "approved_reports": approved_exams,
        },
        "recent_patients": recent_patients,
        "recent_examinations": recent_exams,
    }


@router.get("/demo/samples")
def list_demo_samples(doctor=Depends(require_doctor)):
    """Expose 4 real held-out IU X-Ray test studies for one-click live demo testing."""
    meta_path = PROJECT_ROOT / "dataset" / "processed" / "features" / "study_metadata.csv"
    if not meta_path.is_file():
        return {"samples": []}

    df = pd.read_csv(meta_path)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    targets = [
        ("Cardiomegaly", "Cardiomegaly Case"),
        ("Pleural Effusion", "Pleural Effusion Case"),
        ("Support Devices", "Support Devices Case"),
        ("No Finding", "Normal Screening Case"),
    ]
    samples = []
    seen = set()
    for col, title in targets:
        matches = test_df[test_df[col] == 1]
        for _, row in matches.iterrows():
            sid = str(row["study_id"])
            if sid in seen:
                continue
            img_p = resolve_study_image_path(row["processed_image_path"])
            if img_p.is_file():
                seen.add(sid)
                samples.append(
                    {
                        "study_id": sid,
                        "label": title,
                        "target_condition": col,
                        "image_filename": img_p.name,
                        "preview_url": f"/api/demo/samples/{sid}/image",
                        "report_text": str(row.get("report_clean") or ""),
                    }
                )
                break
    return {"samples": samples}
