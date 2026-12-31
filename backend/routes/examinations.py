"""Radiology examination upload, live CLEAR analysis, concept ablation, review & PDF routes."""
from __future__ import annotations

import json
import shutil
import uuid
from datetime import date
from pathlib import Path
from typing import List, Optional

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend.database.db import UPLOADS_DIR, get_connection, resolve_study_image_path, row_to_exam_dict, utc_now_iso
from backend.services.auth_service import require_doctor
from backend.services.pdf_generator import generate_analysis_pdf
from backend.services.report_parser import extract_text_from_report_bytes
from src.inference import (
    analyze_radiology_report,
    compare_image_and_report,
    get_inference_engine,
)

router = APIRouter(prefix="/api/examinations", tags=["examinations"])
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class AblationRequest(BaseModel):
    excluded_concept_indices: List[int]


class ConceptLocateRequest(BaseModel):
    concept_text: str
    preferred_condition: str = ""
    is_custom_disease: bool = False


class CustomDiseaseRequest(BaseModel):
    disease_name: str


class ReviewUpdateRequest(BaseModel):
    review_status: str  # approved | needs_followup | flagged_discrepancy | pending_review
    reviewer_notes: str = ""


@router.get("")
def list_examinations(doctor=Depends(require_doctor)):
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT e.*, p.full_name AS patient_name, p.age AS patient_age, p.gender AS patient_gender
            FROM examinations e
            JOIN patients p ON p.patient_id = e.patient_id
            ORDER BY e.id DESC
            """
        ).fetchall()
    return {"examinations": [row_to_exam_dict(r) for r in rows]}


@router.get("/{exam_uid}")
def get_examination(exam_uid: str, doctor=Depends(require_doctor)):
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT e.*, p.full_name AS patient_name, p.age AS patient_age, p.gender AS patient_gender,
                   p.department AS patient_department, p.clinical_notes AS patient_notes
            FROM examinations e
            JOIN patients p ON p.patient_id = e.patient_id
            WHERE e.exam_uid = ?
            """,
            (exam_uid,),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Examination not found")
    return {"examination": row_to_exam_dict(row)}


@router.post("/analyze")
async def create_and_analyze_examination(
    patient_id: str = Form(...),
    modality: str = Form("Chest X-Ray (PA/AP)"),
    exam_date: str = Form(""),
    clinical_indication: str = Form(""),
    report_text_input: str = Form(""),
    demo_study_id: str = Form(""),
    xray_file: Optional[UploadFile] = File(default=None),
    report_file: Optional[UploadFile] = File(default=None),
    doctor=Depends(require_doctor),
):
    """Upload X-ray + optional PDF/TXT report, run genuine CLEAR inference & separate NLP audit."""
    with get_connection() as conn:
        patient_row = conn.execute(
            "SELECT * FROM patients WHERE patient_id = ?", (patient_id.strip(),)
        ).fetchone()
    if not patient_row:
        raise HTTPException(status_code=404, detail=f"Patient '{patient_id}' not found. Register patient first.")

    exam_uid = f"EX-{date.today().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    chosen_date = exam_date.strip() or date.today().isoformat()

    # 1. Save uploaded X-ray OR copy a selected real held-out IU X-Ray test sample
    xray_saved_path: Path | None = None
    xray_orig_name = ""
    if xray_file is not None and xray_file.filename:
        ext = Path(xray_file.filename).suffix.lower() or ".png"
        if ext not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
            raise HTTPException(status_code=400, detail="Unsupported X-ray image format. Use PNG, JPG, or JPEG.")
        raw_bytes = await xray_file.read()
        if len(raw_bytes) == 0:
            raise HTTPException(status_code=400, detail="Uploaded X-ray file is empty.")
        # Cap huge phone/web images cleanly at max 1024 px longest edge for fast heatmap PNGs
        # and instant browser loading (models internally resize to 448x448 / 224x224 / 512x512).
        try:
            from io import BytesIO
            from PIL import Image as _PILImage

            with _PILImage.open(BytesIO(raw_bytes)) as _im:
                _im = _im.convert("RGB")
                if max(_im.size) > 1024:
                    _im.thumbnail((1024, 1024), _PILImage.Resampling.LANCZOS)
                xray_saved_path = UPLOADS_DIR / "xrays" / f"{exam_uid}.png"
                _im.save(xray_saved_path, format="PNG", compress_level=1)
        except Exception:
            xray_saved_path = UPLOADS_DIR / "xrays" / f"{exam_uid}{ext}"
            xray_saved_path.write_bytes(raw_bytes)
        xray_orig_name = xray_file.filename
    elif demo_study_id.strip():
        meta_path = PROJECT_ROOT / "dataset" / "processed" / "features" / "study_metadata.csv"
        df = pd.read_csv(meta_path)
        matches = df[df["study_id"].astype(str) == demo_study_id.strip()]
        if matches.empty:
            raise HTTPException(status_code=404, detail=f"Demo study '{demo_study_id}' not found.")
        src_img = resolve_study_image_path(matches.iloc[0]["processed_image_path"])
        if not src_img.is_file():
            raise HTTPException(status_code=404, detail="Demo X-ray image missing on disk.")
        xray_saved_path = UPLOADS_DIR / "xrays" / f"{exam_uid}.png"
        shutil.copy2(src_img, xray_saved_path)
        xray_orig_name = f"{demo_study_id.strip()}.png"
    else:
        raise HTTPException(status_code=400, detail="Please upload a chest X-ray image (or select a demo test case).")

    # 2. Extract uploaded radiology report text (PDF or TXT) — NEVER passed into image classifier!
    report_saved_path: Path | None = None
    report_orig_name = ""
    extracted_report_text = report_text_input.strip()
    if report_file is not None and report_file.filename:
        r_bytes = await report_file.read()
        if len(r_bytes) > 0:
            try:
                parsed_txt = extract_text_from_report_bytes(report_file.filename, r_bytes)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            ext = Path(report_file.filename).suffix.lower() or ".txt"
            report_saved_path = UPLOADS_DIR / "reports" / f"{exam_uid}{ext}"
            report_saved_path.write_bytes(r_bytes)
            report_orig_name = report_file.filename
            if parsed_txt:
                extracted_report_text = parsed_txt

    # 3. Run IMAGE-ONLY CLEAR inference (strict isolation!)
    engine = get_inference_engine()
    try:
        image_analysis = engine.analyze_xray_image(xray_saved_path, top_k_concepts=15)
        # Generate real DINOv2 spatial attribution heatmaps for all 14 findings + overall attention
        primary_pos = [
            f["condition"]
            for f in image_analysis.get("findings", [])
            if f.get("predicted_positive") and f.get("is_primary_supported")
        ]
        top_focus = primary_pos[0] if primary_pos else (
            image_analysis["positive_predictions"][0]
            if image_analysis.get("positive_predictions")
            else "Overall Attention"
        )
        heatmaps = engine.generate_spatial_heatmaps(
            xray_saved_path,
            UPLOADS_DIR / "heatmaps" / exam_uid,
            exam_uid,
            top_positive_condition=top_focus,
        )
        image_analysis["heatmaps"] = heatmaps
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"CLEAR inference failed: {exc}")

    # 4. Run REPORT-ONLY NLP parsing (strict isolation!)
    report_analysis = analyze_radiology_report(extracted_report_text) if extracted_report_text else {
        "cleaned_report": "",
        "positive_findings": [],
        "negative_findings": [],
        "uncertain_findings": [],
        "labels_raw": {},
        "evidence": {},
    }

    # 5. Compare independent image vs. report findings
    comparison = (
        compare_image_and_report(image_analysis, report_analysis)
        if extracted_report_text
        else {
            "in_both": [],
            "image_only": [],
            "report_only": [],
            "conflicting": [],
            "concordant_negative": [],
            "requires_radiologist_review": len(image_analysis.get("positive_predictions", [])) > 0,
            "summary_counts": {
                "in_both": 0,
                "image_only": 0,
                "report_only": 0,
                "conflicting": 0,
                "concordant_negative": 0,
            },
        }
    )

    has_conflict = 1 if len(comparison.get("conflicting", [])) > 0 else 0
    now = utc_now_iso()

    # 6. Persist to SQLite
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO examinations (
                exam_uid, patient_id, doctor_name, exam_date, modality, clinical_indication,
                xray_path, xray_filename, report_path, report_filename, report_text,
                status, review_status, image_analysis_json, report_analysis_json, comparison_json,
                has_conflict, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'completed', 'pending_review', ?, ?, ?, ?, ?, ?)
            """,
            (
                exam_uid,
                patient_id.strip(),
                doctor["full_name"],
                chosen_date,
                modality.strip() or "Chest X-Ray (PA/AP)",
                clinical_indication.strip(),
                str(xray_saved_path),
                xray_orig_name,
                str(report_saved_path) if report_saved_path else None,
                report_orig_name or None,
                extracted_report_text,
                json.dumps(image_analysis),
                json.dumps(report_analysis),
                json.dumps(comparison),
                has_conflict,
                now,
                now,
            ),
        )
        conn.commit()
        saved_row = conn.execute(
            """
            SELECT e.*, p.full_name AS patient_name, p.age AS patient_age, p.gender AS patient_gender,
                   p.department AS patient_department
            FROM examinations e
            JOIN patients p ON p.patient_id = e.patient_id
            WHERE e.exam_uid = ?
            """,
            (exam_uid,),
        ).fetchone()

    exam_dict = row_to_exam_dict(saved_row)
    # Pre-generate PDF draft
    pdf_out = UPLOADS_DIR / "pdfs" / f"{exam_uid}_CLEAR_Draft.pdf"
    generate_analysis_pdf(pdf_out, patient=dict(patient_row), exam=exam_dict)
    with get_connection() as conn:
        conn.execute("UPDATE examinations SET pdf_path = ? WHERE exam_uid = ?", (str(pdf_out), exam_uid))
        conn.commit()
    exam_dict["pdf_path"] = str(pdf_out)
    exam_dict["pdf_available"] = True

    return {"examination": exam_dict}


@router.get("/{exam_uid}/heatmaps")
def get_or_build_heatmaps(exam_uid: str, doctor=Depends(require_doctor)):
    """Return cached spatial attribution heatmaps, or generate them lazily for older exams."""
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM examinations WHERE exam_uid = ?", (exam_uid,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Examination not found")
    exam_dict = row_to_exam_dict(row)
    img_ai = exam_dict.get("image_analysis") or {}
    existing_hm = img_ai.get("heatmaps")
    hm_dir = UPLOADS_DIR / "heatmaps" / exam_uid
    if (
        existing_hm
        and existing_hm.get("method") == "dinov2_block11_gradient_norm_sensitivity_and_cls_attention"
        and existing_hm.get("hotspots")
        and (hm_dir / "overall_attention.png").is_file()
    ):
        return {"exam_uid": exam_uid, "heatmaps": existing_hm}

    xray_path = exam_dict.get("xray_path")
    if not xray_path or not Path(xray_path).is_file():
        raise HTTPException(status_code=404, detail="X-ray file not found on disk")

    primary_pos = [
        f["condition"]
        for f in img_ai.get("findings", [])
        if f.get("predicted_positive") and f.get("is_primary_supported")
    ]
    top_focus = primary_pos[0] if primary_pos else (
        img_ai["positive_predictions"][0]
        if img_ai.get("positive_predictions")
        else "Overall Attention"
    )
    engine = get_inference_engine()
    heatmaps = engine.generate_spatial_heatmaps(
        xray_path, hm_dir, exam_uid, top_positive_condition=top_focus
    )
    img_ai["heatmaps"] = heatmaps
    with get_connection() as conn:
        conn.execute(
            "UPDATE examinations SET image_analysis_json = ?, updated_at = ? WHERE exam_uid = ?",
            (json.dumps(img_ai), utc_now_iso(), exam_uid),
        )
        conn.commit()
    return {"exam_uid": exam_uid, "heatmaps": heatmaps}


@router.post("/{exam_uid}/ablate")
def ablate_concepts_what_if(
    exam_uid: str,
    payload: AblationRequest,
    doctor=Depends(require_doctor),
):
    """Run simplified inference-time concept ablation for interactive auditing (clearly labeled)."""
    with get_connection() as conn:
        row = conn.execute("SELECT xray_path FROM examinations WHERE exam_uid = ?", (exam_uid,)).fetchone()
    if not row or not row["xray_path"] or not Path(row["xray_path"]).is_file():
        raise HTTPException(status_code=404, detail="Examination X-ray not found.")
    engine = get_inference_engine()
    res = engine.analyze_xray_image(
        row["xray_path"],
        top_k_concepts=15,
        excluded_concept_indices=payload.excluded_concept_indices,
    )
    return {
        "exam_uid": exam_uid,
        "concept_ablation": res.get("concept_ablation"),
        "baseline_findings": res.get("findings"),
    }


@router.get("/{exam_uid}/open-vocab")
def get_open_vocab_screening(exam_uid: str, doctor=Depends(require_doctor)):
    """Zero-shot open-vocabulary disease screening (TB, COVID-19, Fibrosis, Mass,
    Emphysema, Hiatal Hernia, Scoliosis, etc.) directly from the X-ray pixels."""
    from src.open_vocab import screen_open_vocab_diseases

    with get_connection() as conn:
        row = conn.execute(
            "SELECT xray_path FROM examinations WHERE exam_uid = ?",
            (exam_uid,),
        ).fetchone()
    if not row or not row["xray_path"] or not Path(row["xray_path"]).is_file():
        raise HTTPException(status_code=404, detail="Examination X-ray not found.")

    healthy_p = UPLOADS_DIR / "reference" / "healthy_cxr.png"
    res = screen_open_vocab_diseases(
        Path(row["xray_path"]),
        get_inference_engine(),
        healthy_ref_path=healthy_p if healthy_p.is_file() else None,
    )
    return {"exam_uid": exam_uid, **res}


@router.post("/{exam_uid}/custom-disease")
def check_custom_disease(
    exam_uid: str,
    payload: CustomDiseaseRequest,
    doctor=Depends(require_doctor),
):
    """Score & localize ANY custom disease typed by the user via zero-shot 768-D
    vision-language similarity + per-concept anatomy-masked occlusion."""
    from src.open_vocab import locate_concept_occlusion

    q = payload.disease_name.strip()
    if not q or len(q) < 2:
        raise HTTPException(status_code=400, detail="Enter a disease name (at least 2 characters).")

    with get_connection() as conn:
        row = conn.execute(
            "SELECT xray_path FROM examinations WHERE exam_uid = ?",
            (exam_uid,),
        ).fetchone()
    if not row or not row["xray_path"] or not Path(row["xray_path"]).is_file():
        raise HTTPException(status_code=404, detail="Examination X-ray not found.")

    healthy_p = UPLOADS_DIR / "reference" / "healthy_cxr.png"
    res = locate_concept_occlusion(
        exam_uid=exam_uid,
        xray_path=Path(row["xray_path"]),
        hm_dir=UPLOADS_DIR / "heatmaps" / exam_uid,
        concept_text=q,
        engine=get_inference_engine(),
        is_custom_disease=True,
        healthy_ref_path=healthy_p if healthy_p.is_file() else None,
    )
    return {"exam_uid": exam_uid, **res}


@router.post("/{exam_uid}/concept-locate")
def locate_clinical_concept(
    exam_uid: str,
    payload: ConceptLocateRequest,
    doctor=Depends(require_doctor),
):
    """Compute a TRUE unique per-concept anatomy-masked 7×7 occlusion heatmap & pin
    in 768-D vision-language space (~5–15ms after exam cache warm-up), plus side-by-side
    comparison numbers against the verified healthy reference X-ray."""
    from src.open_vocab import locate_concept_occlusion

    with get_connection() as conn:
        row = conn.execute(
            "SELECT xray_path, image_analysis_json FROM examinations WHERE exam_uid = ?",
            (exam_uid,),
        ).fetchone()
    if not row or not row["xray_path"] or not Path(row["xray_path"]).is_file():
        raise HTTPException(status_code=404, detail="Examination not found.")

    ia = json.loads(row["image_analysis_json"] or "{}")
    hm = ia.get("heatmaps") or {}
    hm_probs = hm.get("probabilities") or {}
    patient_ctr = (hm.get("anatomy") or {}).get("cardiothoracic_ratio")

    healthy_meta = {}
    ref_meta_path = UPLOADS_DIR / "reference" / "healthy_meta.json"
    if ref_meta_path.is_file():
        healthy_meta = json.loads(ref_meta_path.read_text(encoding="utf-8"))
    healthy_probs = healthy_meta.get("probabilities") or {}
    healthy_ctr = healthy_meta.get("cardiothoracic_ratio")
    healthy_p = UPLOADS_DIR / "reference" / "healthy_cxr.png"

    occ = locate_concept_occlusion(
        exam_uid=exam_uid,
        xray_path=Path(row["xray_path"]),
        hm_dir=UPLOADS_DIR / "heatmaps" / exam_uid,
        concept_text=payload.concept_text,
        engine=get_inference_engine(),
        is_custom_disease=payload.is_custom_disease,
        healthy_ref_path=healthy_p if healthy_p.is_file() else None,
    )

    # Identify closest named finding strictly for displaying matching disease score context
    txt = payload.concept_text.lower()
    keyword_map = [
        (["cardiomegal", "cardiac silhouette", "enlarged heart", "heart size", "cardiothoracic", "heart"], "Cardiomegaly"),
        (["mediastin", "aorta", "aortic"], "Enlarged Cardiomediastinum"),
        (["effusion", "costophrenic", "blunt", "fluid in pleural", "pleural fluid"], "Pleural Effusion"),
        (["pleural thick", "pleural plaque", "pleural other", "pleura"], "Pleural Other"),
        (["pneumothorax", "collapsed lung", "air in pleural"], "Pneumothorax"),
        (["atelecta", "subsegmental", "volume loss", "collapse"], "Atelectasis"),
        (["consolidat", "airspace disease", "infiltrat"], "Consolidation"),
        (["pneumonia", "infect", "air bronchogram"], "Pneumonia"),
        (["edema", "congestion", "pulmonary vascular", "interstitial", "kerley", "hilar", "perihilar"], "Edema"),
        (["nodule", "mass", "lesion", "granuloma", "cavitat", "cavitary"], "Lung Lesion"),
        (["opacity", "opacities", "haziness", "shadow", "density", "bibasilar"], "Lung Opacity"),
        (["fracture", "rib", "clavicle", "deformity"], "Fracture"),
    ]
    matched_cond = None
    for terms, cond in keyword_map:
        if any(t in txt for t in terms):
            matched_cond = cond
            break
    if not matched_cond:
        matched_cond = payload.preferred_condition or hm.get("default_condition") or "Concept"

    p_score = hm_probs.get(matched_cond)
    if p_score is None:
        for f in ia.get("findings") or []:
            if f.get("condition") == matched_cond:
                p_score = f.get("probability")
                break
    h_score = healthy_probs.get(matched_cond)
    # Prefer direct concept cosine similarity comparison vs healthy when available!
    delta_sim = occ.get("delta_vs_healthy")
    diff_pct = round((p_score - h_score) * 100.0, 1) if (p_score is not None and h_score is not None) else None

    if matched_cond == "Cardiomegaly" and patient_ctr is not None and healthy_ctr is not None:
        ctr_delta = patient_ctr - healthy_ctr
        visual_diff = (
            f"Heart spans {patient_ctr:.3f} of chest width vs. {healthy_ctr:.3f} healthy "
            f"({'+' if ctr_delta >= 0 else ''}{ctr_delta:.3f}). Concept sim: {occ['similarity']:.3f} vs. {occ['healthy_similarity'] or 0:.3f} healthy."
        )
    elif delta_sim is not None:
        visual_diff = (
            f"Direct concept match on patient scan: {occ['similarity']:.3f} vs. {occ['healthy_similarity']:.3f} on healthy reference "
            f"({'+' if delta_sim >= 0 else ''}{delta_sim:.3f}). Peak drop located at {occ['region']}."
        )
    else:
        visual_diff = occ["note"]

    return {
        "concept_text": payload.concept_text,
        "matched_condition": matched_cond,
        "overlay_url": occ["overlay_url"],
        "pin": occ["pin"],
        "peak_strength": occ["max_drop"],
        "healthy_score": occ["healthy_similarity"] if occ["healthy_similarity"] is not None else h_score,
        "patient_score": occ["similarity"] if occ["similarity"] is not None else p_score,
        "diff_pct": round(delta_sim * 100.0, 1) if delta_sim is not None else diff_pct,
        "healthy_ctr": healthy_ctr,
        "patient_ctr": patient_ctr,
        "visual_difference": visual_diff,
        "note": occ["note"],
    }


@router.patch("/{exam_uid}/review")
def update_review_status(
    exam_uid: str,
    payload: ReviewUpdateRequest,
    doctor=Depends(require_doctor),
):
    allowed = {"approved", "needs_followup", "flagged_discrepancy", "pending_review"}
    if payload.review_status not in allowed:
        raise HTTPException(status_code=400, detail=f"review_status must be one of {sorted(allowed)}")

    now = utc_now_iso()
    with get_connection() as conn:
        existing = conn.execute("SELECT * FROM examinations WHERE exam_uid = ?", (exam_uid,)).fetchone()
        if not existing:
            raise HTTPException(status_code=404, detail="Examination not found")
        conn.execute(
            """
            UPDATE examinations
            SET review_status = ?, reviewer_notes = ?, reviewed_by = ?, reviewed_at = ?, updated_at = ?
            WHERE exam_uid = ?
            """,
            (
                payload.review_status,
                payload.reviewer_notes.strip(),
                doctor["full_name"],
                now,
                now,
                exam_uid,
            ),
        )
        conn.commit()
        updated = conn.execute("SELECT * FROM examinations WHERE exam_uid = ?", (exam_uid,)).fetchone()
        patient = conn.execute("SELECT * FROM patients WHERE patient_id = ?", (updated["patient_id"],)).fetchone()

    exam_dict = row_to_exam_dict(updated)
    pdf_out = UPLOADS_DIR / "pdfs" / f"{exam_uid}_CLEAR_Draft.pdf"
    generate_analysis_pdf(pdf_out, patient=dict(patient), exam=exam_dict)
    exam_dict["pdf_available"] = True
    return {"examination": exam_dict}


@router.get("/{exam_uid}/pdf")
def download_examination_pdf(exam_uid: str, doctor=Depends(require_doctor)):
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM examinations WHERE exam_uid = ?", (exam_uid,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Examination not found")
        patient = conn.execute("SELECT * FROM patients WHERE patient_id = ?", (row["patient_id"],)).fetchone()

    pdf_out = UPLOADS_DIR / "pdfs" / f"{exam_uid}_CLEAR_Draft.pdf"
    exam_dict = row_to_exam_dict(row)
    generate_analysis_pdf(pdf_out, patient=dict(patient), exam=exam_dict)
    return FileResponse(
        path=str(pdf_out),
        media_type="application/pdf",
        filename=f"{exam_uid}_CLEAR_Draft_Report.pdf",
    )
