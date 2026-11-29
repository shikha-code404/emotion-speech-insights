"""Professional support: directory, accounts, consent-based sharing, doctor portal and admin approval.

Access is checked here AND by Row Level Security (supabase/migrations). Every query below filters by the caller
explicitly, so a mistake in one layer is still stopped by the other.

Only DASS-21 scores, bands and the date are ever shared. Nothing from the speech module is imported, stored or
returned here. Answers, notes and tokens are never logged. Every shared result is a self-report screening
result, not a diagnosis (Rule 4, survey module).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Literal, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Header
from pydantic import BaseModel, Field

from backend.app import share_token
from backend.app import supabase_client as sb
from backend.app.config import settings
from backend.app.errors import (
    AccountsNotConfigured,
    AlreadyShared,
    ConfirmationRequired,
    ConsentRequired,
    DoctorNotApproved,
    InvalidShareToken,
    LoginRequired,
    NotAllowed,
    NotFound,
)
from backend.app.safety import SURVEY_NOTICE
from ml.src.survey.scoring import SUBSCALES

router = APIRouter(prefix="/api")

SHARED_LABEL = "Self-report screening result, not a diagnosis"
DOCTOR_COLUMNS = "id,name,profession,registration_body,registration_number,city"
RESPONSE_COLUMNS = "id,taken_on," + ",".join(f"{s.lower()}_score,{s.lower()}_band" for s in SUBSCALES)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class Professional(BaseModel):
    id: str
    name: str
    profession: str
    registration_body: str
    registration_number: str
    city: str
    languages: List[str]
    contact_url: str
    verified: bool


class ProfessionalsResponse(BaseModel):
    configured: bool
    professionals: List[Professional]


class Doctor(BaseModel):
    id: str
    name: str
    profession: str
    registration_body: str
    registration_number: str
    city: str


class DoctorApplication(Doctor):
    status: Literal["pending", "approved", "rejected"]
    created_at: str


class Me(BaseModel):
    id: str
    email: str
    role: Literal["user", "doctor", "admin"]
    doctor_status: Optional[Literal["pending", "approved", "rejected"]] = None
    name: Optional[str] = None


class Score(BaseModel):
    subscale: str
    score: int
    band: str


class Note(BaseModel):
    label: str
    body: str
    created_at: str


class MyShare(BaseModel):
    id: str
    doctor_id: str
    doctor_name: Optional[str]
    doctor_profession: Optional[str]
    created_at: str
    revoked_at: Optional[str]
    taken_on: str
    scores: List[Score]
    notes: List[Note]


class MySharesResponse(BaseModel):
    shares: List[MyShare]
    notice: str = SURVEY_NOTICE


class SharedResult(BaseModel):
    """Everything a professional sees about a result: scores, bands and date, plus their own notes."""
    share_id: str
    label: str = SHARED_LABEL
    taken_on: str
    scores: List[Score]
    notes: List[Note]


class SharedResultsResponse(BaseModel):
    results: List[SharedResult]
    notice: str = SURVEY_NOTICE


class ShareRequest(BaseModel):
    result_token: str = Field(..., max_length=4000)
    doctor_id: UUID
    consent: bool = False


class NoteRequest(BaseModel):
    body: str = Field(..., min_length=1, max_length=1000)


class DecisionRequest(BaseModel):
    decision: Literal["approved", "rejected"]


class DeleteAccountRequest(BaseModel):
    confirm: str = ""


class ApprovalLogEntry(BaseModel):
    doctor_id: str
    doctor_name: Optional[str]
    action: str
    created_at: str


class AdminDoctorsResponse(BaseModel):
    doctors: List[DoctorApplication]
    log: List[ApprovalLogEntry]


# ---------------------------------------------------------------------------
# Who is calling
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Caller:
    id: str
    email: str
    role: str
    token: str
    doctor: Optional[dict]

    def __repr__(self) -> str:  # never let the token reach a log or traceback
        return f"Caller(role={self.role!r})"


def current_caller(authorization: Optional[str] = Header(None)) -> Caller:
    if not settings.accounts_enabled:
        raise AccountsNotConfigured()
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not re.fullmatch(r"[A-Za-z0-9._~+/=-]+", token):
        raise LoginRequired()
    user = sb.get_user(token)
    profile = sb.select("profiles", token, "id,role", id=f"eq.{user['id']}")
    if not profile:
        raise LoginRequired()
    role = profile[0]["role"]
    doctor = None
    if role == "doctor":
        rows = sb.select("doctors", token, DOCTOR_COLUMNS + ",status", id=f"eq.{user['id']}")
        doctor = rows[0] if rows else None
    return Caller(id=user["id"], email=user.get("email", ""), role=role, token=token, doctor=doctor)


def require_user(caller: Caller = Depends(current_caller)) -> Caller:
    if caller.role != "user":
        raise NotAllowed()
    return caller


def require_approved_doctor(caller: Caller = Depends(current_caller)) -> Caller:
    if caller.role != "doctor":
        raise NotAllowed()
    if not caller.doctor or caller.doctor["status"] != "approved":
        raise DoctorNotApproved()
    return caller


def require_admin(caller: Caller = Depends(current_caller)) -> Caller:
    if caller.role != "admin":
        raise NotAllowed()
    return caller


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def note_label(doctor_name: Optional[str]) -> str:
    if not doctor_name:
        return "Note from a professional who is no longer listed"
    return "Note from Dr. " + re.sub(r"^\s*(dr\.?\s+)+", "", doctor_name, flags=re.IGNORECASE).strip()


def _scores(row: dict) -> List[Score]:
    return [Score(subscale=s, score=row[f"{s.lower()}_score"], band=row[f"{s.lower()}_band"]) for s in SUBSCALES]


def _responses_by_id(token: str, ids: set[str]) -> dict[str, dict]:
    if not ids:
        return {}
    return {r["id"]: r for r in sb.select("responses", token, RESPONSE_COLUMNS, id=sb.in_list(sorted(ids)))}


# ---------------------------------------------------------------------------
# Directory (no login)
# ---------------------------------------------------------------------------

@router.get("/professionals", response_model=ProfessionalsResponse)
def professionals() -> ProfessionalsResponse:
    if not (settings.SUPABASE_URL and settings.SUPABASE_ANON_KEY):
        return ProfessionalsResponse(configured=False, professionals=[])
    rows = sb.select("professionals", None, ",".join(Professional.model_fields), order="name.asc", verified="eq.true")
    return ProfessionalsResponse(configured=True, professionals=[Professional(**r) for r in rows if r["verified"] is True])


# ---------------------------------------------------------------------------
# Account
# ---------------------------------------------------------------------------

@router.get("/me", response_model=Me)
def me(caller: Caller = Depends(current_caller)) -> Me:
    doctor = caller.doctor or {}
    return Me(id=caller.id, email=caller.email, role=caller.role, doctor_status=doctor.get("status"),
              name=doctor.get("name"))


@router.delete("/me", status_code=204)
def delete_me(body: DeleteAccountRequest, caller: Caller = Depends(current_caller)) -> None:
    """Permanently delete the caller's account; the database cascades to their results, shares and notes."""
    if body.confirm != "DELETE":
        raise ConfirmationRequired()
    sb.delete_user(caller.id)


# ---------------------------------------------------------------------------
# Users: choose a professional, share, revoke
# ---------------------------------------------------------------------------

@router.get("/doctors", response_model=List[Doctor])
def approved_doctors(caller: Caller = Depends(current_caller)) -> List[Doctor]:
    rows = sb.select("doctors", caller.token, DOCTOR_COLUMNS, order="name.asc", status="eq.approved")
    return [Doctor(**r) for r in rows]


@router.post("/shares", status_code=201)
def create_share(body: ShareRequest, caller: Caller = Depends(require_user)) -> dict:
    if not body.consent:
        raise ConsentRequired()
    row = share_token.verify(body.result_token)
    doctor_id = str(body.doctor_id)
    if not sb.select("doctors", caller.token, "id", id=f"eq.{doctor_id}", status="eq.approved"):
        raise DoctorNotApproved()
    if sb.select("shares", caller.token, "id", user_id=f"eq.{caller.id}", response_id=f"eq.{row['id']}",
                 doctor_id=f"eq.{doctor_id}", revoked_at="is.null"):
        raise AlreadyShared()
    # Users cannot write results directly: only a server-signed result is saved, and only when they share it.
    sb.insert("responses", sb.SERVICE, {**row, "user_id": caller.id}, ignore_duplicates=True)
    if not sb.select("responses", sb.SERVICE, "id", id=f"eq.{row['id']}", user_id=f"eq.{caller.id}"):
        raise InvalidShareToken()  # this signed result was already saved by a different account
    created = sb.insert("shares", caller.token, {"response_id": row["id"], "doctor_id": doctor_id}, returning="id")
    return {"id": created[0]["id"]}


@router.get("/shares", response_model=MySharesResponse)
def my_shares(caller: Caller = Depends(current_caller)) -> MySharesResponse:
    shares = sb.select("shares", caller.token, "id,response_id,doctor_id,created_at,revoked_at",
                       order="created_at.desc", user_id=f"eq.{caller.id}")
    if not shares:
        return MySharesResponse(shares=[])
    responses = _responses_by_id(caller.token, {s["response_id"] for s in shares})
    doctors = {d["id"]: d for d in sb.select("doctors", caller.token, "id,name,profession",
                                             id=sb.in_list(sorted({s["doctor_id"] for s in shares})))}
    notes = sb.select("notes", caller.token, "share_id,doctor_id,body,created_at", order="created_at.asc",
                      share_id=sb.in_list([s["id"] for s in shares]))
    out = []
    for s in shares:
        r, d = responses.get(s["response_id"]), doctors.get(s["doctor_id"], {})
        if r is None:
            continue
        out.append(MyShare(
            id=s["id"], doctor_id=s["doctor_id"], doctor_name=d.get("name"), doctor_profession=d.get("profession"),
            created_at=s["created_at"], revoked_at=s["revoked_at"], taken_on=r["taken_on"], scores=_scores(r),
            notes=[Note(label=note_label(d.get("name")), body=n["body"], created_at=n["created_at"])
                   for n in notes if n["share_id"] == s["id"]],
        ))
    return MySharesResponse(shares=out)


@router.post("/shares/{share_id}/revoke", status_code=204)
def revoke_share(share_id: UUID, caller: Caller = Depends(current_caller)) -> None:
    changed = sb.update("shares", caller.token, {"revoked_at": datetime.now(timezone.utc).isoformat()}, "id",
                        id=f"eq.{share_id}", user_id=f"eq.{caller.id}", revoked_at="is.null")
    if not changed:
        raise NotFound()


# ---------------------------------------------------------------------------
# Doctor dashboard: only active shares addressed to the caller
# ---------------------------------------------------------------------------

def _active_shares_for(caller: Caller, **extra: str) -> list[dict]:
    return sb.select("shares", caller.token, "id,response_id", order="created_at.desc",
                     doctor_id=f"eq.{caller.id}", revoked_at="is.null", **extra)


def _shared_results(caller: Caller, shares: list[dict]) -> List[SharedResult]:
    if not shares:
        return []
    responses = _responses_by_id(caller.token, {s["response_id"] for s in shares})
    notes = sb.select("notes", caller.token, "share_id,body,created_at", order="created_at.asc",
                      doctor_id=f"eq.{caller.id}", share_id=sb.in_list([s["id"] for s in shares]))
    label = note_label(caller.doctor["name"])
    return [
        SharedResult(share_id=s["id"], taken_on=r["taken_on"], scores=_scores(r),
                     notes=[Note(label=label, body=n["body"], created_at=n["created_at"])
                            for n in notes if n["share_id"] == s["id"]])
        for s in shares if (r := responses.get(s["response_id"])) is not None
    ]


@router.get("/doctor/results", response_model=SharedResultsResponse)
def doctor_results(caller: Caller = Depends(require_approved_doctor)) -> SharedResultsResponse:
    return SharedResultsResponse(results=_shared_results(caller, _active_shares_for(caller)))


@router.get("/doctor/results/{share_id}", response_model=SharedResult)
def doctor_result(share_id: UUID, caller: Caller = Depends(require_approved_doctor)) -> SharedResult:
    found = _shared_results(caller, _active_shares_for(caller, id=f"eq.{share_id}"))
    if not found:
        raise NotFound()  # unknown, not addressed to this professional, or revoked: indistinguishable
    return found[0]


@router.post("/doctor/results/{share_id}/notes", status_code=201)
def add_note(share_id: UUID, body: NoteRequest, caller: Caller = Depends(require_approved_doctor)) -> dict:
    if not _active_shares_for(caller, id=f"eq.{share_id}"):
        raise NotFound()
    text = body.body.strip()
    if not text:
        raise NotFound()
    sb.insert("notes", caller.token, {"share_id": str(share_id), "body": text})
    return {"ok": True}


# ---------------------------------------------------------------------------
# Admin: approve or reject professionals (the database logs every decision)
# ---------------------------------------------------------------------------

@router.get("/admin/doctors", response_model=AdminDoctorsResponse)
def admin_doctors(status: Literal["pending", "approved", "rejected"] = "pending",
                  caller: Caller = Depends(require_admin)) -> AdminDoctorsResponse:
    doctors = sb.select("doctors", caller.token, DOCTOR_COLUMNS + ",status,created_at", order="created_at.asc",
                        status=f"eq.{status}")
    log = sb.select("approval_log", caller.token, "doctor_id,action,created_at", order="created_at.desc")[:20]
    names = {}
    if log:
        names = {d["id"]: d["name"] for d in sb.select(
            "doctors", caller.token, "id,name", id=sb.in_list(sorted({e["doctor_id"] for e in log})))}
    return AdminDoctorsResponse(
        doctors=[DoctorApplication(**d) for d in doctors],
        log=[ApprovalLogEntry(doctor_name=names.get(e["doctor_id"]), **e) for e in log],
    )


@router.post("/admin/doctors/{doctor_id}/decision", status_code=204)
def decide(doctor_id: UUID, body: DecisionRequest, caller: Caller = Depends(require_admin)) -> None:
    error = sb.rpc("admin_decide_doctor", caller.token, {"p_doctor": str(doctor_id), "p_decision": body.decision})
    if error:
        raise NotFound()
