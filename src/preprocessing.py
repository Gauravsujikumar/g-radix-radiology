"""Image preprocessing, radiology report cleaning, and negation-aware label extraction.

Image normalization constants match the official CLEAR loader (`src/clear/hub.py`):
- Image size : 448 x 448 (exact square bicubic resize with antialiasing, no center crop)
- Pixel mean : 101.48761 / 255.0  (~0.3979906)
- Pixel std  :  83.43944 / 255.0  (~0.3272135)
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import ftfy
import numpy as np
from PIL import Image

# Official CLEAR preprocessing parameters from peterhan91/CLEAR/src/clear/hub.py
CLEAR_IMAGE_SIZE: int = 448
CLEAR_PIXEL_MEAN_255: float = 101.48761
CLEAR_PIXEL_STD_255: float = 83.43944
CLEAR_NORM_MEAN: tuple[float, float, float] = (CLEAR_PIXEL_MEAN_255 / 255.0,) * 3
CLEAR_NORM_STD: tuple[float, float, float] = (CLEAR_PIXEL_STD_255 / 255.0,) * 3

# Standard 14 CheXpert / MIMIC-CXR thoracic conditions
CLINICAL_LABELS: list[str] = [
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
]

PATHOLOGY_LABELS: list[str] = [lbl for lbl in CLINICAL_LABELS if lbl != "No Finding"]

# Carefully curated regex synonym patterns for each thoracic observation.
# These are report-derived rule-based weak labels (documented transparently).
LABEL_PATTERNS: dict[str, list[str]] = {
    "Enlarged Cardiomediastinum": [
        r"\benlarged cardiomediastin\w*",
        r"\bwidened mediastin\w*",
        r"\bmediastinal widening\b",
        r"\bcardiomediastinal enlargement\b",
        r"\bprominent mediastin\w*",
    ],
    "Cardiomegaly": [
        r"\bcardiomegal\w*",
        r"\benlarged heart\b",
        r"\bheart size (?:is |appears |remains )?(?:mildly |moderately |markedly )?enlarged\b",
        r"\bheart is (?:mildly |moderately |markedly )?enlarged\b",
        r"\bcardiac enlargement\b",
        r"\bcardiac silhouette (?:is |appears |remains )?(?:mildly |moderately |markedly )?enlarged\b",
    ],
    "Lung Opacity": [
        r"\bopacit(?:y|ies)\b",
        r"\bairspace disease\b",
        r"\bairspace opacit\w*",
        r"\binfiltrat(?:e|es|ion)\b",
        r"\bground[- ]glass\b",
        r"\binterstitial (?:marking|prominence|disease|opacit)\w*",
        r"\breticular\b",
        r"\bhazin(?:ess|g)\b",
        r"\bhazy\b",
    ],
    "Lung Lesion": [
        r"\bnodul(?:e|es|ar)\b",
        r"\bmass(?:es)?\b",
        r"\blesion(?:s)?\b",
        r"\bgranulom(?:a|as|atous)\b",
        r"\bcavit(?:y|ary)\b",
    ],
    "Edema": [
        r"\bedema\b",
        r"\bvascular congestion\b",
        r"\bpulmonary congestion\b",
        r"\binterstitial edema\b",
        r"\bvascular prominence\b",
        r"\bcep?halization\b",
        r"\bvolume overload\b",
        r"\bchf\b",
        r"\bcongestive heart failure\b",
    ],
    "Consolidation": [
        r"\bconsolidat(?:ion|ed|ive)\b",
    ],
    "Pneumonia": [
        r"\bpneumoni(?:a|c)\b",
        r"\binfection\b",
        r"\binfectious process\b",
        r"\baspiration\b",
    ],
    "Atelectasis": [
        r"\batelecta(?:sis|tic)\b",
        r"\bsubsegmental atelectasis\b",
        r"\blinear opacity\b",
        r"\bvolume loss\b",
        r"\bdiscoid\b",
        r"\bplate[- ]like\b",
    ],
    "Pneumothorax": [
        r"\bpneumothor(?:ax|aces)\b",
    ],
    "Pleural Effusion": [
        r"\bpleural effusion(?:s)?\b",
        r"\beffusion(?:s)?\b",
        r"\bpleural fluid\b",
        r"\bcostophrenic angle blunting\b",
        r"\bblunting of the .*costophrenic\b",
        r"\bblunted .*costophrenic\b",
        r"\bhydropneumothorax\b",
    ],
    "Pleural Other": [
        r"\bpleural thickening\b",
        r"\bpleural plaque(?:s)?\b",
        r"\bpleural calcific\w*",
        r"\bpleural scar\w*",
        r"\bpleural disease\b",
        r"\bempyema\b",
        r"\bfibrothorax\b",
    ],
    "Fracture": [
        r"\bfractur(?:e|ed|es)\b",
        r"\bdeformity\b.*\brib\b",
        r"\brib\b.*\bdeformity\b",
    ],
    "Support Devices": [
        r"\bpacemaker\b",
        r"\bicd\b",
        r"\bdefibrillator\b",
        r"\bcatheter\b",
        r"\bpicc\b",
        r"\bcentral line\b",
        r"\bendotracheal tube\b",
        r"\bett\b",
        r"\bng tube\b",
        r"\bnasogastric\b",
        r"\bchest tube\b",
        r"\bsternotomy\b",
        r"\bstent\b",
        r"\bport[- ]a[- ]cath\b",
        r"\bsurgical clip(?:s)?\b",
        r"\bhardware\b",
        r"\bprosthe(?:tic|sis)\b",
        r"\blead(?:s)?\b",
        r"\bwires?\b",
        r"\bvalve replacement\b",
    ],
}

# Negation and uncertainty cues applied within clause / sentence window
PRE_NEGATION_RE = re.compile(
    r"\b(?:no|not|without|free of|negative for|absence of|absent|denies|"
    r"neither|nor|never|no evidence of|no signs? of|no acute|no focal|"
    r"no visible|no definite|no significant|no large|no appreciable|"
    r"no gross|no discrete|no new|no radiographic|rules? out|ruled out|"
    r"resolved|resolution of|unremarkable for|clear of|cleared)\b",
    re.IGNORECASE,
)

POST_NEGATION_RE = re.compile(
    r"\b(?:not seen|not present|not identified|not visualized|not demonstrated|"
    r"not detected|is absent|are absent|ruled out|has resolved|have resolved)\b",
    re.IGNORECASE,
)

PRE_UNCERTAINTY_RE = re.compile(
    r"\b(?:possible|possibly|probable|probably|may represent|could represent|"
    r"might represent|cannot exclude|cannot be excluded|cannot rule out|"
    r"suspicious for|suspected|questionable|equivocal|borderline|"
    r"indeterminate|likely|suggests?|suggestive of|compatible with|"
    r"consider|concern for|concerning for|versus|differential)\b",
    re.IGNORECASE,
)

POST_UNCERTAINTY_RE = re.compile(
    r"\b(?:cannot be excluded|is suspected|are suspected|is possible|are possible|"
    r"is questionable|may be present|could be present|versus)\b",
    re.IGNORECASE,
)

NORMAL_REPORT_RE = re.compile(
    r"\b(?:no acute (?:cardiopulmonary|cardiac|pulmonary|thoracic|bony)? ?(?:abnormality|abnormalities|disease|process|finding|findings)|"
    r"normal chest|unremarkable chest|clear lungs|lungs are clear|"
    r"within normal limits|heart size (?:is |and pulmonary vascularity appear )?(?:normal|within normal limits))\b",
    re.IGNORECASE,
)

DEID_PLACEHOLDER_RE = re.compile(r"\bX{2,}\b")


def get_image_preprocessing_config() -> dict[str, Any]:
    """Return serializable preprocessing configuration matching official CLEAR."""
    return {
        "image_size": CLEAR_IMAGE_SIZE,
        "resize_mode": "square_exact_no_crop",
        "interpolation": "BICUBIC_ANTIALIAS",
        "color_mode": "RGB",
        "pixel_mean_255": CLEAR_PIXEL_MEAN_255,
        "pixel_std_255": CLEAR_PIXEL_STD_255,
        "norm_mean_01": list(CLEAR_NORM_MEAN),
        "norm_std_01": list(CLEAR_NORM_STD),
        "source_reference": "peterhan91/CLEAR src/clear/hub.py",
    }


def preprocess_image_pil(
    image: Image.Image | str | Path,
    image_size: int = CLEAR_IMAGE_SIZE,
) -> Image.Image:
    """Convert to RGB and apply exact square bicubic resize matching CLEAR hub.py."""
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    rgb = image.convert("RGB")
    return rgb.resize((image_size, image_size), resample=Image.Resampling.BICUBIC)


def image_to_clear_normalized_array(
    image: Image.Image | str | Path,
    image_size: int = CLEAR_IMAGE_SIZE,
) -> np.ndarray:
    """Return float32 array of shape (3, H, W) normalized with CLEAR CXR mean/std."""
    resized = preprocess_image_pil(image, image_size=image_size)
    arr = np.asarray(resized, dtype=np.float32) / 255.0  # [H, W, 3] in [0, 1]
    mean = np.asarray(CLEAR_NORM_MEAN, dtype=np.float32)
    std = np.asarray(CLEAR_NORM_STD, dtype=np.float32)
    norm = (arr - mean) / std
    return np.transpose(norm, (2, 0, 1))  # [3, H, W]


def denormalize_clear_array(chw: np.ndarray) -> np.ndarray:
    """Inverse CLEAR normalization for matplotlib display -> uint8 [H, W, 3]."""
    hwc = np.transpose(chw, (1, 2, 0))
    mean = np.asarray(CLEAR_NORM_MEAN, dtype=np.float32)
    std = np.asarray(CLEAR_NORM_STD, dtype=np.float32)
    restored = np.clip((hwc * std + mean) * 255.0, 0, 255)
    return restored.astype(np.uint8)


def clean_radiology_report(text: str | None) -> str:
    """Clean free-text radiology report while preserving clinical negation and terms."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    cleaned = ftfy.fix_text(str(text))
    # Replace Open-i de-identification masks (e.g. XXXX) with explicit token
    cleaned = DEID_PLACEHOLDER_RE.sub("[REDACTED]", cleaned)
    # Remove literal <image> tags if present
    cleaned = re.sub(r"<image>", " ", cleaned, flags=re.IGNORECASE)
    # Normalize line breaks and whitespace
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{2,}", "\n", cleaned)
    # Normalize repeated punctuation
    cleaned = re.sub(r"\.{2,}", ".", cleaned)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    return cleaned.strip()


def split_report_clauses(cleaned_text: str) -> list[str]:
    """Split a cleaned report into sentences/clauses so negation does not leak across clauses."""
    if not cleaned_text:
        return []
    raw_sents = re.split(r"(?<=[.!?])\s+|\n+", cleaned_text)
    clauses: list[str] = []
    for sent in raw_sents:
        sent = sent.strip()
        if not sent:
            continue
        # Split on contrastive conjunctions ('but', 'however', 'except') to limit negation scope
        sub = re.split(r"\b(?:but|however|except|although|though)\b|;", sent, flags=re.IGNORECASE)
        for piece in sub:
            piece = piece.strip(" ,.")
            if piece:
                clauses.append(piece)
    return clauses


def extract_report_findings(text: str | None) -> dict[str, Any]:
    """Extract CheXpert-style 14 clinical observations from free-text report.

    Returns both encoded labels (1=positive, 0=negative, -1=uncertain, None=not mentioned)
    and supporting evidence clauses for explainable image-report comparison.
    """
    cleaned = clean_radiology_report(text)
    clauses = split_report_clauses(cleaned)

    labels: dict[str, int | None] = {lbl: None for lbl in CLINICAL_LABELS}
    evidence: dict[str, list[dict[str, str]]] = {lbl: [] for lbl in CLINICAL_LABELS}

    for clause in clauses:
        for label in PATHOLOGY_LABELS:
            matched_span = None
            for pat in LABEL_PATTERNS[label]:
                m = re.search(pat, clause, flags=re.IGNORECASE)
                if m:
                    matched_span = m
                    break
            if matched_span is None:
                continue

            # Use full clause before match (already split at sentence & contrastive conjunction boundaries)
            # so long negated lists like "No focal consolidation, pleural effusion, or pneumothorax" are caught!
            start, end = matched_span.span()
            pre_window = clause[:start]
            post_window = clause[end : min(len(clause), end + 50)]

            pre_neg = PRE_NEGATION_RE.search(pre_window)
            post_neg = POST_NEGATION_RE.search(post_window)
            pre_unc = PRE_UNCERTAINTY_RE.search(pre_window)
            post_unc = POST_UNCERTAINTY_RE.search(post_window)

            # Precedence:
            # 1. Negation phrases like "No focal X, suspicious Y, or Z" stay NEGATIVE
            #    when negation appears before an adjective like "suspicious".
            # 2. Otherwise uncertainty ("possible X", "cannot exclude X") -> UNCERTAIN.
            # 3. Otherwise negation ("no X", "negative for X", "X not seen") -> NEGATIVE.
            if pre_neg and (not pre_unc or pre_neg.start() < pre_unc.start()):
                status = 0
                polarity = "negative"
            elif pre_unc or post_unc:
                status = -1
                polarity = "uncertain"
            elif post_neg:
                status = 0
                polarity = "negative"
            else:
                status = 1
                polarity = "positive"

            # Special guard: "no X or Y" / "no X, Y, or Z" is handled by 55-char pre-window
            # Priority rule across multiple clauses in the same report:
            # positive (1) overrides uncertain (-1) and negative (0) unless only negations exist.
            current = labels[label]
            if current is None:
                labels[label] = status
            elif status == 1:
                labels[label] = 1
            elif status == -1 and current == 0:
                labels[label] = -1

            evidence[label].append(
                {
                    "clause": clause,
                    "match": matched_span.group(0),
                    "polarity": polarity,
                }
            )

    # Derive "No Finding": 1 if no non-Support-Device pathology is positive or uncertain
    active_pathologies = [
        lbl for lbl in PATHOLOGY_LABELS if lbl != "Support Devices" and labels[lbl] in (1, -1)
    ]
    if not active_pathologies and cleaned:
        if NORMAL_REPORT_RE.search(cleaned) or any(
            labels[lbl] == 0 for lbl in PATHOLOGY_LABELS if lbl != "Support Devices"
        ):
            labels["No Finding"] = 1
        else:
            labels["No Finding"] = 0
    else:
        labels["No Finding"] = 0

    positive_findings = [lbl for lbl in CLINICAL_LABELS if labels[lbl] == 1]
    negative_findings = [lbl for lbl in CLINICAL_LABELS if labels[lbl] == 0]
    uncertain_findings = [lbl for lbl in CLINICAL_LABELS if labels[lbl] == -1]

    return {
        "cleaned_report": cleaned,
        "labels_raw": labels,
        "positive_findings": positive_findings,
        "negative_findings": negative_findings,
        "uncertain_findings": uncertain_findings,
        "evidence": {k: v for k, v in evidence.items() if v},
    }


def encode_labels_binary(
    raw_labels: dict[str, int | None],
    uncertainty_policy: str = "zeros",
) -> dict[str, int]:
    """Convert raw CheXpert-style values {1, 0, -1, None} into binary targets {0, 1}.

    uncertainty_policy:
      - 'zeros': treat uncertain (-1) and not mentioned (None) as 0 (conservative)
      - 'ones' : treat uncertain (-1) as 1 (sensitive)
    """
    if uncertainty_policy not in {"zeros", "ones"}:
        raise ValueError("uncertainty_policy must be 'zeros' or 'ones'")
    out: dict[str, int] = {}
    for lbl in CLINICAL_LABELS:
        val = raw_labels.get(lbl)
        if val == 1:
            out[lbl] = 1
        elif val == -1:
            out[lbl] = 1 if uncertainty_policy == "ones" else 0
        else:
            out[lbl] = 0
    return out
