"""Patient registration and retrieval routes (synthetic academic data only)."""
from __future__ import annotations

import sqlite3
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from backend.database.db import get_connection, row_to_exam_dict, utc_now_iso
from backend.services.auth_service import require_doctor

router = APIRouter(prefix="/api/patients", tags=["patients"])


class PatientCreateRequest(BaseModel):
    patient_id: str = Field(..., min_length=3, max_length=40)
    full_name: str = Field(..., min_length=2, max_length=120)
    age: int = Field(..., ge=0, le=120)
    gender: str = Field(..., min_length=1, max_length=30)
    department: str = Field(default="Radiology", max_length=80)
    clinical_notes: str = Field(default="", max_length=1000)


@router.get("")
def list_patients(
    q: Optional[str] = Query(default=None),
    doctor=Depends(require_doctor),
):
    with get_connection() as conn:
        if q and q.strip():
            like = f"%{q.strip()}%"
            rows = conn.execute(
                """
                SELECT p.*,
                       COUNT(e.id) AS exam_count,
                       MAX(e.exam_date) AS last_exam_date,
                       SUM(CASE WHEN e.has_conflict = 1 THEN 1 ELSE 0 END) AS conflict_count
                FROM patients p
                LEFT JOIN examinations e ON e.patient_id = p.patient_id
                WHERE p.patient_id LIKE ? OR p.full_name LIKE ? OR p.department LIKE ?
                GROUP BY p.id
                ORDER BY p.id DESC
                """,
                (like, like, like),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT p.*,
                       COUNT(e.id) AS exam_count,
                       MAX(e.exam_date) AS last_exam_date,
                       SUM(CASE WHEN e.has_conflict = 1 THEN 1 ELSE 0 END) AS conflict_count
                FROM patients p
                LEFT JOIN examinations e ON e.patient_id = p.patient_id
                GROUP BY p.id
                ORDER BY p.id DESC
                """
            ).fetchall()
    return {"patients": [dict(r) for r in rows]}


@router.post("", status_code=status.HTTP_201_CREATED)
def register_patient(payload: PatientCreateRequest, doctor=Depends(require_doctor)):
    now = utc_now_iso()
    try:
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO patients (patient_id, full_name, age, gender, department, clinical_notes, is_synthetic, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    payload.patient_id.strip(),
                    payload.full_name.strip(),
                    payload.age,
                    payload.gender.strip(),
                    payload.department.strip() or "Radiology",
                    payload.clinical_notes.strip(),
                    now,
                ),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM patients WHERE patient_id = ?", (payload.patient_id.strip(),)
            ).fetchone()
    except sqlite3.IntegrityError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Patient ID '{payload.patient_id}' already exists.",
        )
    return {"patient": dict(row)}


@router.get("/{patient_id}")
def get_patient_detail(patient_id: str, doctor=Depends(require_doctor)):
    with get_connection() as conn:
        patient = conn.execute(
            "SELECT * FROM patients WHERE patient_id = ?", (patient_id,)
        ).fetchone()
        if not patient:
            raise HTTPException(status_code=404, detail="Patient not found")
        exams = [
            row_to_exam_dict(r)
            for r in conn.execute(
                "SELECT * FROM examinations WHERE patient_id = ? ORDER BY id DESC",
                (patient_id,),
            ).fetchall()
        ]
    return {"patient": dict(patient), "examinations": exams}
