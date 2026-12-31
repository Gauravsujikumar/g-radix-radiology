---
title: G-RADIX Radiology AI
emoji: 🫁
colorFrom: green
colorTo: blue
sdk: docker
app_port: 8000
pinned: false
---

# G-RADIX — Radiology AI Workstation

Clinical concept-grounded and auditable chest X-ray analysis prototype built with:
- **React + TypeScript + Tailwind CSS** hospital workstation UI
- **FastAPI + PyTorch** single-port backend (`app_port: 8000`)
- Frozen **DINOv2 ViT-B/14-reg** vision encoder + **368,294 clinical concepts** (`peterhan91/CLEAR`)
- Multi-dataset **DenseNet-121 + ChestX-Det PSPNet** anatomy-masked Grad-CAM & Cardiothoracic Ratio (CTR)
- Zero-shot open-vocabulary screening & per-concept occlusion sensitivity
- Independent PDF/TXT report parsing, image–report conflict auditing, and draft PDF export

## Optional Secrets (Space Settings → Variables and secrets)
- `GRADIX_ATTENDING_EMAIL` (default: `dr.gaurav@clearhospital.edu`)
- `GRADIX_ATTENDING_PASSWORD` (default: `clear2026` — **recommended: override with your own password!**)
- `GRADIX_ATTENDING_NAME` (default: `Dr. Gaurav Sujikumar`)
- `GRADIX_RESIDENT_EMAIL` (default: `dr.menon@clearhospital.edu`)
- `GRADIX_RESIDENT_PASSWORD` (default: `resident2026`)

> **Clinical Safety Disclaimer:** Academic research prototype — **not a medical device**. Use synthetic or de-identified public test chest X-rays only. Never upload real patient PHI.
