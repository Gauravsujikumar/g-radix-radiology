"""Demo doctor session authentication service."""
from __future__ import annotations

import secrets
from typing import Any

from fastapi import Depends, Header, HTTPException, status

from backend.database.db import get_connection, utc_now_iso, verify_password


def authenticate_doctor(email: str, password: str) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM doctors WHERE lower(email) = lower(?)",
            (email.strip(),),
        ).fetchone()
        if not row or not verify_password(password, row["password_hash"]):
            return None
        token = secrets.token_urlsafe(32)
        conn.execute(
            "INSERT INTO sessions (token, doctor_id, created_at) VALUES (?, ?, ?)",
            (token, row["id"], utc_now_iso()),
        )
        conn.commit()
        return {
            "token": token,
            "doctor": {
                "id": row["id"],
                "email": row["email"],
                "full_name": row["full_name"],
                "department": row["department"],
                "role": row["role"],
                "license_id": row["license_id"],
            },
        }


def revoke_session(token: str) -> None:
    with get_connection() as conn:
        conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
        conn.commit()


def get_doctor_by_token(token: str) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT d.id, d.email, d.full_name, d.department, d.role, d.license_id
            FROM sessions s
            JOIN doctors d ON d.id = s.doctor_id
            WHERE s.token = ?
            """,
            (token,),
        ).fetchone()
        return dict(row) if row else None


def require_doctor(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Bearer token",
        )
    token = authorization.split(" ", 1)[1].strip()
    doctor = get_doctor_by_token(token)
    if not doctor:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session expired or invalid. Please sign in again.",
        )
    doctor["_token"] = token
    return doctor
