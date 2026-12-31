"""Main FastAPI entry point for CLEAR_HOSPITAL_AI backend."""
from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.database.db import UPLOADS_DIR, init_db, resolve_study_image_path
from backend.routes import auth, dashboard, examinations, metrics, patients

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


import threading


def _prewarm_models_background() -> None:
    """Warm DINOv2, the 368k GPU concept bank, DenseNet-121 & PSPNet after boot
    so even the very first X-ray upload responds in under ~1 second."""
    try:
        from src.cxr_localization import get_xrv_analyzer
        from src.feature_extraction import get_cached_concept_tensor
        from src.inference import get_inference_engine

        eng = get_inference_engine()
        eng.load()
        get_cached_concept_tensor(eng.clip_concept_path, device=eng.device)
        get_xrv_analyzer().load()
        print("[G-RADIX] Models & 368k concept bank pre-warmed and ready.")
    except Exception as exc:
        print(f"[G-RADIX] Startup pre-warm skipped: {exc}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    if os.environ.get("GRADIX_PREWARM", "1") != "0":
        threading.Thread(target=_prewarm_models_background, daemon=True).start()
    yield


app = FastAPI(
    title="CLEAR Hospital Radiology AI API",
    description="Clinical Concept-Grounded and Auditable AI System for Chest X-Ray Radiology (Academic Demo)",
    version="1.0.0",
    lifespan=lifespan,
)

_default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]
_extra_origins = [
    o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_default_origins + _extra_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(dashboard.router)
app.include_router(patients.router)
app.include_router(examinations.router)
app.include_router(metrics.router)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "CLEAR_HOSPITAL_AI",
        "model": "logreg_clear_768 on frozen peterhan91/CLEAR DINOv2 ViT-B/14-reg",
        "disclaimer": "Academic research prototype — NOT a medical device.",
    }


@app.get("/api/files/xrays/{filename}")
def serve_xray_file(filename: str):
    # Prevent path traversal
    safe_name = Path(filename).name
    target = (UPLOADS_DIR / "xrays" / safe_name).resolve()
    if not str(target).startswith(str((UPLOADS_DIR / "xrays").resolve())) or not target.is_file():
        raise HTTPException(status_code=404, detail="X-ray file not found")
    return FileResponse(str(target))


@app.get("/api/files/heatmaps/{exam_uid}/{filename}")
def serve_heatmap_file(exam_uid: str, filename: str):
    safe_uid = Path(exam_uid).name
    safe_name = Path(filename).name
    base_dir = (UPLOADS_DIR / "heatmaps").resolve()
    target = (base_dir / safe_uid / safe_name).resolve()
    if not str(target).startswith(str(base_dir)) or not target.is_file():
        raise HTTPException(status_code=404, detail="Heatmap overlay not found")
    return FileResponse(str(target), media_type="image/png")


@app.get("/api/demo/samples/{study_id}/image")
def serve_demo_sample_image(study_id: str):
    meta_path = PROJECT_ROOT / "dataset" / "processed" / "features" / "study_metadata.csv"
    if not meta_path.is_file():
        raise HTTPException(status_code=404, detail="Demo sample metadata not included in this deployment.")
    df = pd.read_csv(meta_path)
    matches = df[df["study_id"].astype(str) == study_id.strip()]
    if matches.empty:
        raise HTTPException(status_code=404, detail="Sample not found")
    img_path = resolve_study_image_path(matches.iloc[0]["processed_image_path"])
    if not img_path.is_file():
        raise HTTPException(status_code=404, detail="Sample image not found")
    return FileResponse(str(img_path))


@app.get("/api/demo/healthy-reference")
def get_healthy_reference():
    meta_file = UPLOADS_DIR / "reference" / "healthy_meta.json"
    if not meta_file.is_file():
        raise HTTPException(status_code=404, detail="Healthy reference X-ray not prepared yet.")
    import json
    return json.loads(meta_file.read_text(encoding="utf-8"))


@app.get("/api/files/reference/{filename}")
def serve_reference_file(filename: str):
    safe_name = Path(filename).name
    base_dir = (UPLOADS_DIR / "reference").resolve()
    target = (base_dir / safe_name).resolve()
    if not str(target).startswith(str(base_dir)) or not target.is_file():
        raise HTTPException(status_code=404, detail="Reference file not found")
    return FileResponse(str(target), media_type="image/png")


# ===== Production Single-Port SPA Serving (serves built React frontend/dist) =====
@app.get("/{full_path:path}")
def serve_spa(full_path: str):
    if full_path.startswith("api/") or full_path == "api":
        raise HTTPException(status_code=404, detail="API endpoint not found")
    dist_root = FRONTEND_DIST.resolve()
    if not dist_root.is_dir():
        return {
            "status": "ok",
            "message": "Backend is running. Build frontend (cd frontend && npm run build) to serve the web UI on this port.",
        }
    if full_path:
        candidate = (dist_root / full_path).resolve()
        if candidate.is_relative_to(dist_root) and candidate.is_file():
            return FileResponse(str(candidate))
    index_file = dist_root / "index.html"
    if index_file.is_file():
        return FileResponse(str(index_file))
    raise HTTPException(status_code=404, detail="Frontend build not found")
