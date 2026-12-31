"""SQLite database layer for CLEAR_HOSPITAL_AI (synthetic demo records only)."""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = Path(os.environ.get("GRADIX_DB_PATH", str(Path(__file__).resolve().parent / "clear_hospital.db")))
UPLOADS_DIR = Path(os.environ.get("GRADIX_UPLOADS_DIR", str(PROJECT_ROOT / "backend" / "uploads")))


def resolve_study_image_path(raw_path: str | Path) -> Path:
    """Resolve a dataset image path portably across Windows, macOS, Linux, and Docker."""
    raw_str = str(raw_path or "").strip()
    candidate = Path(raw_str)
    if candidate.is_file():
        return candidate
    # Fallback to project-relative processed folder using basename (handles Windows paths in CSV)
    filename = raw_str.replace("\\", "/").rsplit("/", 1)[-1]
    return PROJECT_ROOT / "dataset" / "processed" / "images_448" / filename


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000).hex()
    return f"{salt}${digest}", salt


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt, expected_digest = stored_hash.split("$", 1)
    except ValueError:
        return False
    actual, _ = hash_password(password, salt=salt)
    return secrets.compare_digest(actual.split("$", 1)[1], expected_digest)


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    """Create tables and seed synthetic demo doctor + synthetic demo patients."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    (UPLOADS_DIR / "xrays").mkdir(parents=True, exist_ok=True)
    (UPLOADS_DIR / "reports").mkdir(parents=True, exist_ok=True)
    (UPLOADS_DIR / "pdfs").mkdir(parents=True, exist_ok=True)

    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS doctors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                department TEXT NOT NULL,
                role TEXT NOT NULL,
                license_id TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                doctor_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (doctor_id) REFERENCES doctors(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS patients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                age INTEGER NOT NULL,
                gender TEXT NOT NULL,
                department TEXT DEFAULT 'Radiology',
                clinical_notes TEXT DEFAULT '',
                is_synthetic INTEGER DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS examinations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                exam_uid TEXT UNIQUE NOT NULL,
                patient_id TEXT NOT NULL,
                doctor_name TEXT NOT NULL,
                exam_date TEXT NOT NULL,
                modality TEXT DEFAULT 'Chest X-Ray (PA/AP)',
                clinical_indication TEXT DEFAULT '',
                xray_path TEXT,
                xray_filename TEXT,
                report_path TEXT,
                report_filename TEXT,
                report_text TEXT DEFAULT '',
                status TEXT DEFAULT 'pending',
                review_status TEXT DEFAULT 'pending_review',
                reviewer_notes TEXT DEFAULT '',
                reviewed_by TEXT DEFAULT '',
                reviewed_at TEXT,
                image_analysis_json TEXT,
                report_analysis_json TEXT,
                comparison_json TEXT,
                has_conflict INTEGER DEFAULT 0,
                pdf_path TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
            );
            """
        )

        # Seed demo doctor account (override via env vars / HF Secrets for cloud deployment)
        now = utc_now_iso()
        cur = conn.execute("SELECT COUNT(*) FROM doctors")
        if cur.fetchone()[0] == 0:
            attending_email = os.environ.get("GRADIX_ATTENDING_EMAIL", "dr.gaurav@clearhospital.edu").strip()
            attending_password = os.environ.get("GRADIX_ATTENDING_PASSWORD", "clear2026")
            attending_name = os.environ.get("GRADIX_ATTENDING_NAME", "Dr. Gaurav Sujikumar").strip()
            resident_email = os.environ.get("GRADIX_RESIDENT_EMAIL", "dr.menon@clearhospital.edu").strip()
            resident_password = os.environ.get("GRADIX_RESIDENT_PASSWORD", "resident2026")
            pw_hash, _ = hash_password(attending_password)
            conn.execute(
                """
                INSERT INTO doctors (email, full_name, department, role, license_id, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    attending_email,
                    attending_name,
                    "Diagnostic Radiology",
                    "Attending Radiologist (Demo)",
                    "DEMO-RAD-4082",
                    pw_hash,
                    now,
                ),
            )
            pw_hash2, _ = hash_password(resident_password)
            conn.execute(
                """
                INSERT INTO doctors (email, full_name, department, role, license_id, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resident_email,
                    "Dr. Rohan Menon",
                    "Cardiothoracic Imaging",
                    "Radiology Resident (Demo)",
                    "DEMO-RAD-5129",
                    pw_hash2,
                    now,
                ),
            )

        # No hardcoded patient records are seeded; register patients manually in the app.
        conn.commit()


def row_to_exam_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    for json_col, target_col in (
        ("image_analysis_json", "image_analysis"),
        ("report_analysis_json", "report_analysis"),
        ("comparison_json", "comparison"),
    ):
        raw = d.pop(json_col, None)
        d[target_col] = json.loads(raw) if raw else None
    d["has_conflict"] = bool(d.get("has_conflict", 0))
    if d.get("xray_path"):
        fname = Path(d["xray_path"]).name
        d["xray_url"] = f"/api/files/xrays/{fname}"
    else:
        d["xray_url"] = None
    d["pdf_available"] = bool(d.get("pdf_path") and Path(d["pdf_path"]).is_file())
    return d
