---
title: G-RADIX Radiology AI
emoji: 🫁
colorFrom: green
colorTo: blue
sdk: docker
app_port: 8000
pinned: false
---

<div align="center">

<img src="frontend/public/branding/gradix-logo-transparent.png" alt="G-RADIX Radiology AI" width="380" />

### Clinical Concept-Grounded & Auditable AI Workstation for Chest Radiography

[![Python](https://img.shields.io/badge/Python-3.12%2B-065e2e?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%2F%20CPU-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Single--Port%20API-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18%20%2B%20TypeScript-61dafb?style=flat-square&logo=react&logoColor=black)](https://react.dev/)
[![Docker](https://img.shields.io/badge/Docker-Multi--Stage-2496ed?style=flat-square&logo=docker&logoColor=white)](https://www.docker.com/)
[![License: Academic Prototype](https://img.shields.io/badge/Status-Academic%20Research%20Prototype-amber?style=flat-square)](#clinical-safety-disclaimer)

**G-RADIX** is a full-stack radiology decision-support workstation inspired by *["CLEAR: An Auditable Foundation Model for Radiology Grounded in Clinical Concepts"](https://doi.org/10.1038/s41551-026-01741-4)* (*Nature Biomedical Engineering*, 2026). It pairs real multi-dataset deep learning inference with concept-level explanations, anatomically masked spatial localization, independent report auditing, and draft PDF reporting in a responsive hospital-style interface.

</div>

---

## Clinical Safety Disclaimer

> **Important:** G-RADIX is an **academic research prototype** — **not a certified medical device**. It is not cleared or validated for standalone diagnosis, triage, or treatment decisions. All AI findings, concept attributions, heatmaps, and generated PDFs are **draft decision-support outputs** requiring independent verification by a qualified radiologist. Only **synthetic or de-identified public test records** should be used.

---

## Key Capabilities

- **Concept-Grounded Multi-Disease Classification:** Projects chest X-rays through a frozen **DINOv2 ViT-B/14-reg** vision encoder (`448 × 448`) and aligns them against **368,294 clinical concepts** (`peterhan91/CLEAR`) with a downstream trained **L2 Logistic Regression** head (`768-D`).
- **Anatomy-Masked Localization & Cardiothoracic Ratio (CTR):** Combines a 7-hospital **DenseNet-121** (`torchxrayvision`) with **ChestX-Det PSPNet** lung/heart segmentation to generate signed Grad-CAM overlays strictly masked inside thoracic anatomy, plus automatic frontal-view checks and pixel-measured CTR.
- **Zero-Shot Open-Vocabulary Screening:** Automatically screens conditions beyond the 14 standard CheXpert classes (including pulmonary tuberculosis patterns) using vision-language cosine similarity relative to a verified healthy baseline study (`CXR3012_IM-1390`).
- **Per-Concept Occlusion Pinpointing:** Computes cached `7 × 7` occlusion sensitivity maps (`Δcos`) inside segmented anatomy when clinicians click any clinical concept, paired with a live **Healthy Reference vs. Patient** comparison card.
- **Strict Image–Report Isolation:** Uploaded `.pdf` or `.txt` radiology reports are **never** fed into the image classifier. Both streams run independently and are audited side-by-side (`In Both`, `Image Only`, `Report Only`, and `Conflicting`).
- **Hospital-Grade Responsive UI:** Clean **React + TypeScript + Tailwind CSS** workstation featuring a dark radiograph viewer (zoom, windowing, invert, layer toggles, cross-fade heatmaps, sliding target rings), slide-over mobile navigation drawer, patient records, review sign-off, and downloadable **ReportLab draft PDFs**.
- **Low-Latency GPU Inference:** Pre-warms models on startup, caches the `368,294 × 768` FP16 concept bank in GPU VRAM (with CPU RAM fallback), caps oversized uploads at `1024 px`, and writes fast PNG overlays.

---

## System Architecture

```mermaid
flowchart LR
    A["Chest X-Ray Upload (PNG/JPG)"] --> B["Pre-check & Resize (max 1024 px)"]
    B --> C["DINOv2 ViT-B/14-reg (Frozen 768-D)"]
    B --> D["DenseNet-121 + PSPNet (7-Hospital)"]
    C --> E["368,294 Clinical Concept Bank (FP16)"]
    C --> F["Trained Downstream Classifier (LogReg)"]
    C --> G["Zero-Shot Screening & 7x7 Occlusion"]
    D --> H["Anatomy-Masked Grad-CAM & CTR"]

    R["Radiology Report (PDF/TXT)"] --> I["Independent Negation-Aware NLP Parser"]

    F --> J["Audit & Comparison Engine"]
    I --> J
    E --> K["G-RADIX React UI & Draft PDF Report"]
    G --> K
    H --> K
    J --> K
```

---

## Verified Model Performance

Evaluated strictly on the **444 held-out IU X-Ray test studies** (patient-level zero-leakage split: `2,067 train / 444 val / 444 test`). Validation-tuned thresholds are selected strictly without test peeking.

**Best Downstream Head:** `logreg_clear_768`
- **Macro AUROC (8 primary classes):** `0.7863` (Accuracy: `0.8809`, Specificity: `0.8736`, Recall: `0.5044`, F1: `0.4468`)
- **Macro AUROC (all 13 evaluable classes):** `0.7665`

| Condition | Primary | Test Positives | AUROC | F1 | Accuracy | Val Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Cardiomegaly | Yes | 19 | **0.9518** | 0.4444 | 0.9324 | 0.79 |
| Pleural Effusion | Yes | 16 | **0.9201** | 0.5128 | 0.9572 | 0.90 |
| Lung Opacity | Yes | 69 | **0.8443** | 0.4628 | 0.8536 | 0.79 |
| Medical Tubes / Implants *(`Support Devices`)* | Yes | 37 | **0.8094** | 0.5479 | 0.9257 | 0.74 |
| No Finding | Yes | 275 | 0.7699 | **0.8165** | 0.7387 | 0.23 |
| Atelectasis | Yes | 22 | 0.7581 | 0.3200 | 0.9234 | 0.88 |
| Lung Lesion | Yes | 62 | 0.6441 | 0.3490 | 0.7815 | 0.57 |
| Fracture | Yes | 18 | 0.5930 | 0.1212 | 0.9347 | 0.77 |

> **Scope Transparency:** The pretrained foundation backbone (`best_model.pt`) and 368,294-concept bank are **frozen** official `peterhan91/CLEAR` assets. Downstream classification heads were trained on IU X-Ray with weak report-derived labels. Low-prevalence non-primary classes (e.g., `Enlarged Cardiomediastinum`, `Pneumonia`, `Pneumothorax`, `Pleural Other`) are cross-checked alongside the 7-hospital DenseNet-121 branch and should not be interpreted in isolation.

---

## Measured Inference Latency

Benchmarked on an **NVIDIA RTX 5060 Laptop GPU (8 GB VRAM)** with `368,294 × 768` FP16 concept caching and startup pre-warming:

| Pipeline Stage | Cold (No Pre-Warm) | Warm (Cached) |
| :--- | :---: | :---: |
| Vision encoding + 368,294-concept match + classifier | `1.81 s` | **`0.02 s`** |
| DenseNet-121 + PSPNet + 14 Grad-CAM overlays + PNGs | `3.31 s` | **`0.41 s`** |
| **Total end-to-end analysis** | `7.60 s` | **`0.43 s`** |

---

## Quick Start

### Option 1 — Docker (Recommended for Any OS / Cloud)

The repository stays lightweight (`~5.8 MB`) because `download_assets.py` fetches the official pretrained weights automatically from public `peterhan91/CLEAR` during the image build.

```bash
docker build -t g-radix-radiology .
docker run -p 8000:8000 \
  -e GRADIX_ATTENDING_PASSWORD="change-me" \
  -v gradix_data:/app/data \
  g-radix-radiology
```

Open **`http://localhost:8000`** in any desktop or mobile browser.

### Option 2 — Hugging Face Spaces (Docker SDK)

Configured with `sdk: docker` and `app_port: 8000` in this file's frontmatter. Recommended hardware: **CPU Basic (16 GB RAM)** or higher.

---

## Environment Variables & Secrets

| Variable | Purpose | Default |
| :--- | :--- | :--- |
| `PORT` | Server port | `8000` |
| `GRADIX_DB_PATH` | SQLite database path | `/app/data/clear_hospital.db` |
| `GRADIX_UPLOADS_DIR` | Uploaded scans, heatmaps & PDFs | `/app/data/uploads` |
| `GRADIX_PREWARM` | Background model pre-warming on boot (`1` / `0`) | `1` |
| `ALLOWED_ORIGINS` | Extra comma-separated CORS origins | *(same-origin + localhost)* |
| `GRADIX_ATTENDING_EMAIL` | Primary seeded login email | `dr.gaurav@clearhospital.edu` |
| `GRADIX_ATTENDING_PASSWORD` | Primary seeded password *(override in production!)* | `clear2026` |
| `GRADIX_ATTENDING_NAME` | Displayed attending doctor name | `Dr. Gaurav Sujikumar` |
| `GRADIX_RESIDENT_EMAIL` | Secondary seeded resident email | `dr.menon@clearhospital.edu` |
| `GRADIX_RESIDENT_PASSWORD` | Secondary seeded resident password | `resident2026` |

---

## Repository Structure

```text
g-radix-radiology/
├── backend/
│   ├── main.py                  # Single-port FastAPI + static React SPA server & pre-warm
│   ├── database/db.py           # SQLite schema, portable paths & env-configured accounts
│   ├── routes/                  # Auth, dashboard, patients, examinations & metrics APIs
│   ├── services/                # Auth sessions, PDF/TXT parser & ReportLab PDF export
│   └── uploads/reference/       # Verified healthy PA reference baseline (CXR3012_IM-1390)
├── src/
│   ├── feature_extraction.py    # Frozen CLEAR backbone loader & cached GPU concept bank
│   ├── inference.py             # Image-only prediction, report NLP & conflict auditing
│   ├── cxr_localization.py      # 7-hospital DenseNet-121 Grad-CAM + PSPNet anatomy & CTR
│   ├── open_vocab.py            # Zero-shot screening & 7x7 per-concept occlusion maps
│   ├── concept_classifier.py    # Downstream classifier definitions
│   ├── train.py / evaluate.py   # Training & held-out evaluation scripts
├── frontend/                    # React + TypeScript + Tailwind CSS + Recharts UI
├── models/trained/              # Trained downstream heads, thresholds & concept weights
├── evaluation/metrics/          # Stage 4/5 verified metrics & ROC outputs
├── download_assets.py           # Automated Docker-build fetcher for official pretrained weights
├── Dockerfile                   # Multi-stage production container (Node 22 + Python 3.12)
└── requirements-deploy.txt      # Lean runtime Python dependencies
```

---

## Known Limitations

- Spatial localization operates on **`7 × 7` feature/occlusion grids** upsampled inside segmented organ masks — highlights **anatomical zones**, not pixel-exact lesion boundaries.
- Trained downstream classifier uses **IU X-Ray (2,955 studies)** weak report-derived labels; multi-center external validation is required before any clinical use.
- On CPU-only cloud tiers, first-time inference takes longer than on CUDA GPUs (~6–12 s vs. `0.43 s` on RTX 5060).

---

## Acknowledgements & Citation

- **Original CLEAR Paper:** Han, P. et al. *"CLEAR: An Auditable Foundation Model for Radiology Grounded in Clinical Concepts."* *Nature Biomedical Engineering* (2026). DOI: [`10.1038/s41551-026-01741-4`](https://doi.org/10.1038/s41551-026-01741-4) · Official Weights & Repo: [`peterhan91/CLEAR`](https://github.com/peterhan91/CLEAR)
- **Multi-Dataset Localization:** Cohen, J. P. et al. [`TorchXRayVision`](https://github.com/mlmed/torchxrayvision)
- **Downstream Dataset:** Indiana University Chest X-Ray Collection (`IU X-Ray`)

---

<div align="center">
Developed by <b>Gaurav Sujikumar</b> · BTech CSE (AI &amp; ML) Mini-Project
</div>
