"""Clinical-grade downloadable PDF draft report generator using ReportLab."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

NAVY = colors.HexColor("#0f172a")
TEAL = colors.HexColor("#0d9488")
BLUE = colors.HexColor("#1d4ed8")
SLATE = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#f8fafc")
BORDER = colors.HexColor("#cbd5e1")
AMBER_BG = colors.HexColor("#fffbeb")
AMBER_TXT = colors.HexColor("#92400e")
RED_BG = colors.HexColor("#fef2f2")
RED_TXT = colors.HexColor("#b91c1c")
GREEN_BG = colors.HexColor("#ecfdf5")
GREEN_TXT = colors.HexColor("#065f46")


def _safe_text(val: Any) -> str:
    txt = str(val or "")
    return (
        txt.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def generate_analysis_pdf(
    output_path: str | Path,
    *,
    patient: dict[str, Any],
    exam: dict[str, Any],
) -> Path:
    """Generate a structured, hospital-ready AI-assisted draft radiology PDF."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(out),
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title=f"CLEAR Radiology Draft — {exam.get('exam_uid', '')}",
        author="CLEAR Hospital AI (Academic Research Demo)",
    )

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle(
        "ClearTitle", parent=styles["Heading1"], fontSize=16, textColor=colors.white, spaceAfter=2
    )
    s_sub = ParagraphStyle(
        "ClearSub", parent=styles["Normal"], fontSize=8.5, textColor=colors.HexColor("#cbd5e1")
    )
    s_h2 = ParagraphStyle(
        "ClearH2", parent=styles["Heading2"], fontSize=11, textColor=NAVY, spaceBefore=10, spaceAfter=4
    )
    s_body = ParagraphStyle(
        "ClearBody", parent=styles["Normal"], fontSize=8.5, textColor=colors.HexColor("#1e293b"), leading=11.5
    )
    s_small = ParagraphStyle(
        "ClearSmall", parent=styles["Normal"], fontSize=7.5, textColor=SLATE, leading=10
    )
    s_banner = ParagraphStyle(
        "ClearBanner", parent=styles["Normal"], fontSize=8.5, textColor=AMBER_TXT, leading=11
    )

    story: list[Any] = []

    # 1. Hospital Letterhead Banner
    header_tbl = Table(
        [
            [
                Paragraph("CLEAR — Radiology AI Decision Support", s_title),
                Paragraph(
                    f"<b>DRAFT REPORT</b><br/>Exam ID: {_safe_text(exam.get('exam_uid'))}<br/>"
                    f"Date: {_safe_text(exam.get('exam_date'))}",
                    ParagraphStyle("HdrR", parent=s_sub, alignment=2, textColor=colors.white),
                ),
            ],
            [
                Paragraph(
                    "Clinical Concept-Grounded &amp; Auditable AI System  |  BTech CSE (AI &amp; ML) Academic Demo",
                    s_sub,
                ),
                Paragraph("Status: AI Draft — Review Required", ParagraphStyle("HdrR2", parent=s_sub, alignment=2)),
            ],
        ],
        colWidths=[122 * mm, 60 * mm],
    )
    header_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, 0), 9),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 8),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(header_tbl)
    story.append(Spacer(1, 5))

    # 2. Prominent Draft Warning Banner
    warn_tbl = Table(
        [
            [
                Paragraph(
                    "<b>CLINICAL SAFETY NOTICE:</b> This document is an <b>AI-generated draft</b> produced by an "
                    "academic research prototype based on CLEAR (<i>Nature Biomedical Engineering</i>, 2026). "
                    "It is <b>NOT a medical diagnosis</b> and <b>MUST be independently reviewed, verified, and "
                    "signed off by a qualified radiologist</b> before any clinical action.",
                    s_banner,
                )
            ]
        ],
        colWidths=[182 * mm],
    )
    warn_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), AMBER_BG),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#f59e0b")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(warn_tbl)
    story.append(Spacer(1, 6))

    # 3. Patient & Examination Metadata Grid + X-Ray Thumbnail
    meta_rows = [
        [Paragraph("<b>Patient ID</b>", s_small), Paragraph(_safe_text(patient.get("patient_id")), s_body),
         Paragraph("<b>Modality</b>", s_small), Paragraph(_safe_text(exam.get("modality")), s_body)],
        [Paragraph("<b>Patient Name</b>", s_small), Paragraph(_safe_text(patient.get("full_name")), s_body),
         Paragraph("<b>Ordering / Doctor</b>", s_small), Paragraph(_safe_text(exam.get("doctor_name")), s_body)],
        [Paragraph("<b>Age / Gender</b>", s_small), Paragraph(f"{_safe_text(patient.get('age'))} yrs / {_safe_text(patient.get('gender'))}", s_body),
         Paragraph("<b>Review Status</b>", s_small), Paragraph(_safe_text(exam.get("review_status", "pending_review")).replace("_", " ").title(), s_body)],
        [Paragraph("<b>Department</b>", s_small), Paragraph(_safe_text(patient.get("department", "Radiology")), s_body),
         Paragraph("<b>Indication</b>", s_small), Paragraph(_safe_text(exam.get("clinical_indication") or "Not specified"), s_body)],
    ]
    meta_tbl = Table(meta_rows, colWidths=[24 * mm, 44 * mm, 26 * mm, 44 * mm])
    meta_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )

    xray_cell: Any = Paragraph("No X-ray preview", s_small)
    xray_path = exam.get("xray_path")
    if xray_path and Path(xray_path).is_file():
        try:
            with PILImage.open(xray_path) as im:
                w, h = im.size
            max_side = 40 * mm
            scale = min(max_side / max(w, 1), max_side / max(h, 1))
            xray_cell = RLImage(str(xray_path), width=w * scale, height=h * scale)
        except Exception:
            pass

    top_grid = Table([[meta_tbl, xray_cell]], colWidths=[139 * mm, 43 * mm])
    top_grid.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (1, 0), (1, 0), "CENTER"),
                ("BOX", (1, 0), (1, 0), 0.5, BORDER),
                ("BACKGROUND", (1, 0), (1, 0), colors.black),
                ("LEFTPADDING", (0, 0), (0, 0), 0),
                ("RIGHTPADDING", (0, 0), (0, 0), 4),
                ("TOPPADDING", (1, 0), (1, 0), 2),
                ("BOTTOMPADDING", (1, 0), (1, 0), 2),
            ]
        )
    )
    story.append(top_grid)

    # 4. Image-Based AI Findings (Strictly Image-Only Model)
    img_ai = exam.get("image_analysis") or {}
    rpt_ai = exam.get("report_analysis") or {}
    cmp_ai = exam.get("comparison") or {}

    # Optional side-by-side spatial localization figure directly in PDF
    hm = img_ai.get("heatmaps") or {}
    comp_path = hm.get("pdf_composite_path")
    if comp_path and Path(comp_path).is_file() and xray_path and Path(xray_path).is_file():
        focus_lbl = hm.get("default_condition", "Overall Attention")
        region_txt = (hm.get("peak_regions") or {}).get(focus_lbl, "")
        story.append(
            Paragraph(
                f"Spatial Attribution Highlight — {_safe_text(focus_lbl)}"
                + (f" ({_safe_text(region_txt)})" if region_txt else ""),
                s_h2,
            )
        )
        try:
            orig_rl = RLImage(str(xray_path), width=56 * mm, height=56 * mm)
            heat_rl = RLImage(str(comp_path), width=56 * mm, height=56 * mm)
            vis_tbl = Table(
                [
                    [orig_rl, heat_rl],
                    [
                        Paragraph("Original Chest Radiograph", ParagraphStyle("Cap1", parent=s_small, alignment=1)),
                        Paragraph(
                            f"CLEAR Patch Attribution: <b>{_safe_text(focus_lbl)}</b><br/>"
                            "<i>32×32 DINOv2 projection — not a ground-truth segmentation mask</i>",
                            ParagraphStyle("Cap2", parent=s_small, alignment=1),
                        ),
                    ],
                ],
                colWidths=[91 * mm, 91 * mm],
            )
            vis_tbl.setStyle(
                TableStyle(
                    [
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("BACKGROUND", (0, 0), (-1, 0), colors.black),
                        ("BACKGROUND", (0, 1), (-1, 1), LIGHT_BG),
                        ("BOX", (0, 0), (-1, -1), 0.4, BORDER),
                        ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.append(vis_tbl)
            story.append(Spacer(1, 4))
        except Exception:
            pass

    story.append(Paragraph("1. Image-Based AI Findings (CLEAR Image Encoder — Strictly Isolated from Report)", s_h2))
    findings = img_ai.get("findings") or []
    if findings:
        f_data = [["Condition", "Support Tier", "Prob. Score", "Val. Thr", "AI Call", "Confidence"]]
        for f in findings[:14]:
            call = "POSITIVE" if f.get("predicted_positive") else "Negative"
            tier = "Primary (8)" if f.get("is_primary_supported") else "Rare (low-n)"
            f_data.append(
                [
                    f["condition"],
                    tier,
                    f"{f['probability'] * 100:.1f}%",
                    f"{f['threshold'] * 100:.0f}%",
                    call,
                    f.get("confidence_tier", "Low"),
                ]
            )
        ftbl = Table(f_data, colWidths=[56 * mm, 26 * mm, 24 * mm, 20 * mm, 26 * mm, 30 * mm], repeatRows=1)
        style_cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), TEAL),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.8),
            ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
            ("ALIGN", (2, 1), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3.2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
        ]
        for row_idx, f in enumerate(findings[:14], start=1):
            if f.get("predicted_positive"):
                style_cmds.append(("BACKGROUND", (4, row_idx), (4, row_idx), RED_BG))
                style_cmds.append(("TEXTCOLOR", (4, row_idx), (4, row_idx), RED_TXT))
                style_cmds.append(("FONTNAME", (4, row_idx), (4, row_idx), "Helvetica-Bold"))
        ftbl.setStyle(TableStyle(style_cmds))
        story.append(ftbl)

    # 5. Top Clinical Concepts (Explainability & Auditability)
    story.append(Paragraph("2. Auditable Clinical Concept Grounding (Top Matches from 368,294 Concepts)", s_h2))
    top_concepts = (img_ai.get("top_retrieved_concepts") or [])[:8]
    if top_concepts:
        c_data = [["Rank", "Radiological Concept Observation (Official CLEAR Concept Bank)", "Cosine Sim."]]
        for c in top_concepts:
            c_data.append([str(c["rank"]), Paragraph(_safe_text(c["concept"]), s_small), f"{c['similarity']:+.4f}"])
        ctbl = Table(c_data, colWidths=[14 * mm, 142 * mm, 26 * mm], repeatRows=1)
        ctbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                    ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                    ("ALIGN", (0, 0), (0, -1), "CENTER"),
                    ("ALIGN", (2, 0), (2, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(ctbl)

    # 6. Independent Image vs. Uploaded Report Comparison
    story.append(Paragraph("3. Independent Image–Report Comparison &amp; Discrepancy Audit", s_h2))
    if rpt_ai.get("cleaned_report"):
        story.append(
            Paragraph(
                f"<b>Report Positive:</b> {_safe_text(', '.join(rpt_ai.get('positive_findings') or []) or 'None')} &nbsp;|&nbsp; "
                f"<b>Report Negative:</b> {_safe_text(', '.join(rpt_ai.get('negative_findings') or []) or 'None')} &nbsp;|&nbsp; "
                f"<b>Uncertain:</b> {_safe_text(', '.join(rpt_ai.get('uncertain_findings') or []) or 'None')}",
                s_body,
            )
        )
        story.append(Spacer(1, 3))
        cmp_rows = [["Category", "Condition", "AI Image Score", "Report Status", "Audit Note"]]
        for item in cmp_ai.get("conflicting") or []:
            cmp_rows.append([
                "CONFLICT", item["condition"], f"{item['image_probability']*100:.1f}% ({item['image_predicted']})",
                item["report_status"], Paragraph(_safe_text(item.get("review_reason", "Review required")), s_small)
            ])
        for item in cmp_ai.get("in_both") or []:
            cmp_rows.append([
                "IN BOTH", item["condition"], f"{item['image_probability']*100:.1f}%",
                "positive", "Concordant positive finding"
            ])
        for item in cmp_ai.get("image_only") or []:
            cmp_rows.append([
                "IMAGE ONLY", item["condition"], f"{item['image_probability']*100:.1f}%",
                item["report_status"], "Detected on X-ray; verify in report"
            ])
        for item in cmp_ai.get("report_only") or []:
            cmp_rows.append([
                "REPORT ONLY", item["condition"], f"{item['image_probability']*100:.1f}%",
                item["report_status"], "Uncertain mention in report"
            ])
        if len(cmp_rows) == 1:
            cmp_rows.append(["CONCORDANT", "No discrepancies", "—", "—", "No conflicting or image-only findings"])

        cmp_tbl = Table(cmp_rows, colWidths=[26 * mm, 36 * mm, 32 * mm, 24 * mm, 64 * mm], repeatRows=1)
        cs = [
            ("BACKGROUND", (0, 0), (-1, 0), BLUE),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.6),
            ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]
        for r_i, row in enumerate(cmp_rows[1:], start=1):
            if row[0] == "CONFLICT":
                cs.append(("BACKGROUND", (0, r_i), (0, r_i), RED_BG))
                cs.append(("TEXTCOLOR", (0, r_i), (0, r_i), RED_TXT))
                cs.append(("FONTNAME", (0, r_i), (0, r_i), "Helvetica-Bold"))
            elif row[0] == "IN BOTH":
                cs.append(("BACKGROUND", (0, r_i), (0, r_i), GREEN_BG))
                cs.append(("TEXTCOLOR", (0, r_i), (0, r_i), GREEN_TXT))
            elif row[0] == "IMAGE ONLY":
                cs.append(("BACKGROUND", (0, r_i), (0, r_i), AMBER_BG))
                cs.append(("TEXTCOLOR", (0, r_i), (0, r_i), AMBER_TXT))
        cmp_tbl.setStyle(TableStyle(cs))
        story.append(cmp_tbl)
    else:
        story.append(Paragraph("No radiology report was attached for comparison during this examination.", s_small))

    # 7. Model Provenance & Limitations
    story.append(Paragraph("4. Model Provenance &amp; Known Limitations", s_h2))
    story.append(
        Paragraph(
            "• <b>Backbone (frozen pretrained):</b> Official CLEAR (<i>peterhan91/CLEAR</i>) DINOv2 ViT-B/14-reg + 12-layer CLIP text encoder (448×448 input).<br/>"
            "• <b>Downstream Classifier (trained in-project):</b> L2-regularized Logistic Regression (768-D, <i>C</i>=10.0) trained on IU X-Ray (2,067 studies, patient-level split, report-derived weak labels).<br/>"
            "• <b>Known Limitations:</b> Trained on outpatient IU X-Ray data (~3k studies); domain shift applies to portable ICU films. Six rare classes (&lt;30 total positives) have limited reliability and must be interpreted with extra caution. Decision thresholds were tuned on the validation set to balance F1 score.",
            s_small,
        )
    )
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER))

    # 8. Radiologist Review & Sign-Off Section
    story.append(Paragraph("5. Radiologist Review &amp; Approval Sign-Off", s_h2))
    sign_rows = [
        [
            Paragraph(f"<b>Review Decision:</b><br/>{_safe_text(exam.get('review_status', 'pending_review')).replace('_', ' ').title()}", s_body),
            Paragraph(f"<b>Reviewed By:</b><br/>{_safe_text(exam.get('reviewed_by') or '________________________')}", s_body),
            Paragraph(f"<b>Date / Time:</b><br/>{_safe_text(exam.get('reviewed_at') or '________________________')}", s_body),
        ],
        [
            Paragraph(f"<b>Radiologist Notes / Addendum:</b><br/>{_safe_text(exam.get('reviewer_notes') or 'Pending independent physician review and signature.')}", s_small),
            Paragraph("<b>Authorized Signature:</b><br/><br/>___________________________", s_small),
            Paragraph("<b>Document Class:</b><br/>AI-Assisted Research Draft<br/><i>Not Valid Without Sign-Off</i>", s_small),
        ],
    ]
    stbl = Table(sign_rows, colWidths=[72 * mm, 58 * mm, 52 * mm])
    stbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(stbl)

    doc.build(story)
    return out
