"""Doctor demo authentication routes."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from backend.services.auth_service import authenticate_doctor, require_doctor, revoke_session

router = APIRouter(prefix="/api/auth", tags=["auth"])


class LoginRequest(BaseModel):
    email: str
    password: str


@router.post("/login")
def login(payload: LoginRequest):
    result = authenticate_doctor(payload.email, payload.password)
    if not result:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password. Use demo credentials shown on the login screen.",
        )
    return result


@router.post("/logout")
def logout(doctor=Depends(require_doctor)):
    revoke_session(doctor["_token"])
    return {"ok": True}


@router.get("/me")
def me(doctor=Depends(require_doctor)):
    return {k: v for k, v in doctor.items() if not k.startswith("_")}
