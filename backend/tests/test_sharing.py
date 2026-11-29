"""Professional support: access control, sharing, revocation, approval, deletion and log hygiene.

Runs against the local stand-in in supabase/local: a REAL PostgreSQL server with the real migration, so Row
Level Security is enforced by the database. The HTTP layer is an imitation of Supabase's API (not PostgREST).
Skipped if the PostgreSQL binaries are missing (`npm install` in supabase/local).
"""

import json
import logging
import re
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "supabase" / "local"))

psycopg = pytest.importorskip("psycopg")
from local_supabase import LocalSupabase, pg_bin  # noqa: E402

from backend.app import share_token  # noqa: E402
from backend.app.config import settings  # noqa: E402
from backend.app.main import app  # noqa: E402

pytestmark = pytest.mark.skipif(pg_bin() is None, reason="PostgreSQL binaries not installed (npm install in supabase/local)")

TABLES = ("profiles", "doctors", "approval_log", "responses", "shares", "notes", "professionals")
SURVEY_BANNED = re.compile(r"diagnosed|disorder|patient|risk score", re.IGNORECASE)
NOTE_TEXT = "PRIVATE-NOTE-7d1f please book a time next week"


@pytest.fixture(scope="module")
def stack():
    with LocalSupabase() as sb:
        yield sb


@pytest.fixture
def sb(stack, monkeypatch):
    stack.sql("delete from auth.users")
    stack.sql("delete from public.approval_log")
    monkeypatch.setattr(settings, "SUPABASE_URL", stack.url)
    monkeypatch.setattr(settings, "SUPABASE_ANON_KEY", stack.anon_key)
    monkeypatch.setattr(settings, "SUPABASE_SERVICE_ROLE_KEY", stack.service_role_key)
    return stack


@pytest.fixture(scope="module")
def api():
    return TestClient(app)


class Person:
    def __init__(self, sb, email: str, meta: dict | None = None):
        r = httpx.post(f"{sb.url}/auth/v1/signup", headers={"apikey": sb.anon_key},
                       json={"email": email, "password": "test-password-1", "data": meta or {}})
        assert r.status_code == 200, r.text
        self.sb, self.token, self.id = sb, r.json()["access_token"], r.json()["user"]["id"]
        self.auth = {"Authorization": f"Bearer {self.token}"}

    # Direct database-API calls with this person's token, as an attacker holding the public key could make.
    def rest(self, method: str, path: str, **kw) -> httpx.Response:
        headers = {"apikey": self.sb.anon_key, **self.auth, "Prefer": "return=representation"}
        return httpx.request(method, f"{self.sb.url}/rest/v1/{path}", headers=headers, **kw)


def doctor_meta(name: str, **extra) -> dict:
    return {"role": "doctor", "name": name, "profession": "Psychiatrist", "registration_body": "NMC",
            "registration_number": "TEST-123", "city": "Test City", **extra}


@pytest.fixture
def world(sb, api):
    """An admin, two users, two approved professionals and one pending one."""
    class W:
        admin = Person(sb, "admin@test.local")
        alice = Person(sb, "alice@test.local")
        bob = Person(sb, "bob@test.local")
        doc = Person(sb, "doc@test.local", doctor_meta("Sample Doctor One"))
        other = Person(sb, "other@test.local", doctor_meta("Sample Doctor Two"))
        pending = Person(sb, "pending@test.local", doctor_meta("Sample Doctor Pending"))
    sb.sql("update public.profiles set role = 'admin' where id = %s", [W.admin.id])
    for d in (W.doc, W.other):
        r = api.post(f"/api/admin/doctors/{d.id}/decision", json={"decision": "approved"}, headers=W.admin.auth)
        assert r.status_code == 204, r.text
    return W


def score(api, value: int = 2) -> dict:
    r = api.post("/api/survey/score", json={"consent": True, "answers": {f"q{i}": value for i in range(1, 22)}})
    assert r.status_code == 200, r.text
    return r.json()


def share(api, user, doctor, token: str | None = None):
    return api.post("/api/shares", headers=user.auth,
                    json={"result_token": token or score(api)["share_token"], "doctor_id": doctor.id, "consent": True})


def response_id(sb, share_id: str) -> str:
    return sb.sql("select response_id from public.shares where id = %s", [share_id])[0]["response_id"]


READ = "responses?select=id,taken_on,depression_score,depression_band"


# ---------------------------------------------------------------------------
# Row Level Security: direct database access
# ---------------------------------------------------------------------------

def test_rls_is_enabled_on_every_table(sb):
    rows = sb.sql("select relname, relrowsecurity from pg_class where relnamespace = 'public'::regnamespace and relkind = 'r'")
    assert {r["relname"]: r["relrowsecurity"] for r in rows} == {t: True for t in TABLES}


def test_rls_doctor_cannot_read_unshared_result(sb, api, world):
    # Alice's result exists in the database because she shared it with the OTHER professional only.
    sid = share(api, world.alice, world.other).json()["id"]
    rid = response_id(sb, sid)
    assert world.doc.rest("GET", READ).json() == []
    assert world.doc.rest("GET", f"{READ}&id=eq.{rid}").json() == []
    assert world.doc.rest("GET", "shares?select=id").json() == []
    assert len(world.other.rest("GET", f"{READ}&id=eq.{rid}").json()) == 1  # the addressee can


def test_rls_doctor_cannot_read_revoked_result(sb, api, world):
    sid = share(api, world.alice, world.doc).json()["id"]
    rid = response_id(sb, sid)
    assert world.doc.rest("POST", "notes?select=id", json={"share_id": sid, "body": "hello"}).status_code == 201
    assert len(world.doc.rest("GET", f"{READ}&id=eq.{rid}").json()) == 1

    assert api.post(f"/api/shares/{sid}/revoke", headers=world.alice.auth).status_code == 204

    assert world.doc.rest("GET", f"{READ}&id=eq.{rid}").json() == []
    assert world.doc.rest("GET", f"shares?select=id&id=eq.{sid}").json() == []
    assert world.doc.rest("GET", "notes?select=body").json() == []
    assert world.doc.rest("POST", "notes?select=id", json={"share_id": sid, "body": "again"}).status_code == 403
    assert len(world.alice.rest("GET", "notes?select=body").json()) == 1  # the user keeps the note


def test_rls_revoked_share_cannot_be_switched_back_on(sb, api, world):
    sid = share(api, world.alice, world.doc).json()["id"]
    api.post(f"/api/shares/{sid}/revoke", headers=world.alice.auth)
    assert world.alice.rest("PATCH", f"shares?id=eq.{sid}&select=id", json={"revoked_at": None}).json() == []
    assert world.doc.rest("GET", "shares?select=id").json() == []


def test_rls_users_cannot_read_each_others_data(sb, api, world):
    sid = share(api, world.alice, world.doc).json()["id"]
    world.doc.rest("POST", "notes?select=id", json={"share_id": sid, "body": "for alice"})
    for path in ("shares?select=id", READ, "notes?select=body"):
        assert world.bob.rest("GET", path).json() == [], path
    assert world.bob.rest("PATCH", f"shares?id=eq.{sid}&select=id", json={"revoked_at": "2030-01-01"}).json() == []
    assert world.doc.rest("GET", "shares?select=id").json() == [{"id": sid}]  # still active
    assert {p["id"] for p in world.bob.rest("GET", "profiles?select=id").json()} == {world.bob.id}


def test_rls_user_cannot_share_someone_elses_result(sb, api, world):
    rid = response_id(sb, share(api, world.alice, world.doc).json()["id"])
    r = world.bob.rest("POST", "shares?select=id", json={"response_id": rid, "doctor_id": world.other.id})
    assert r.status_code in (403, 409), r.text
    assert world.other.rest("GET", READ).json() == []


def test_rls_pending_and_rejected_doctors_see_nothing(sb, api, world):
    rid = response_id(sb, share(api, world.alice, world.doc).json()["id"])
    # Cannot share to a pending professional, even directly.
    r = world.alice.rest("POST", "shares?select=id", json={"response_id": rid, "doctor_id": world.pending.id})
    assert r.status_code == 403
    # Even if such a row existed, a pending professional could not read it.
    sb.sql("insert into public.shares (response_id, user_id, doctor_id) values (%s, %s, %s)",
           [rid, world.alice.id, world.pending.id])
    assert world.pending.rest("GET", READ).json() == []
    assert world.pending.rest("GET", "shares?select=id").json() == []
    # Rejecting an approved professional cuts access immediately.
    assert len(world.doc.rest("GET", READ).json()) == 1
    api.post(f"/api/admin/doctors/{world.doc.id}/decision", json={"decision": "rejected"}, headers=world.admin.auth)
    assert world.doc.rest("GET", READ).json() == []
    assert world.doc.rest("GET", "shares?select=id").json() == []


def test_rls_admin_manages_approvals_but_cannot_read_results(sb, api, world):
    share(api, world.alice, world.doc)
    for path in ("shares?select=id", READ, "notes?select=body"):
        assert world.admin.rest("GET", path).json() == [], path
    assert len(world.admin.rest("GET", "doctors?select=id").json()) == 3


@pytest.mark.parametrize("who,method,path,body", [
    ("alice", "PATCH", "profiles?id=eq.{alice}", {"role": "admin"}),
    ("alice", "POST", "profiles", {"id": "{alice}", "role": "admin"}),
    ("pending", "PATCH", "doctors?id=eq.{pending}", {"status": "approved"}),
    ("pending", "POST", "rpc/admin_decide_doctor", {"p_doctor": "{pending}", "p_decision": "approved"}),
    ("alice", "POST", "responses", {"id": "{alice}", "user_id": "{alice}", "taken_on": "2026-01-01"}),
    ("doc", "GET", "responses?select=user_id", None),
    ("doc", "GET", "responses?select=created_at", None),
    ("alice", "DELETE", "shares?doctor_id=eq.{doc}", None),
    ("alice", "PATCH", "shares?doctor_id=eq.{doc}", {"doctor_id": "{other}"}),
    ("admin", "POST", "approval_log", {"admin_id": "{admin}", "doctor_id": "{doc}", "action": "approved"}),
    ("admin", "DELETE", "approval_log?action=eq.approved", None),
    ("alice", "POST", "professionals", {"name": "x"}),
])
def test_rls_forbidden_direct_writes_and_columns(sb, world, who, method, path, body):
    ids = {k: getattr(world, k).id for k in ("admin", "alice", "doc", "other", "pending")}
    if body:
        body = {k: v.format(**ids) for k, v in body.items()}
    r = getattr(world, who).rest(method, path.format(**ids), json=body)
    assert r.status_code == 403, f"{r.status_code} {r.text}"


def test_rls_anonymous_sees_only_verified_professionals(sb):
    anon = {"apikey": sb.anon_key}
    rows = httpx.get(f"{sb.url}/rest/v1/professionals?select=name,verified", headers=anon).json()
    assert rows and all(r["verified"] for r in rows) and not any("UNVERIFIED" in r["name"] for r in rows)
    for table in ("profiles", "doctors", "responses", "shares", "notes", "approval_log"):
        r = httpx.get(f"{sb.url}/rest/v1/{table}?select=*", headers=anon)
        assert r.status_code == 401, f"{table}: {r.text}"


def test_signup_cannot_choose_admin_role_or_approved_status(sb):
    Person(sb, "sneaky@test.local", {"role": "admin"})
    Person(sb, "eager@test.local", doctor_meta("Sample Eager", status="approved"))
    assert sorted(r["role"] for r in sb.sql("select role from public.profiles")) == ["doctor", "user"]
    assert [r["status"] for r in sb.sql("select status from public.doctors")] == ["pending"]


def test_seed_rows_are_clearly_labelled_samples():
    seed = (REPO / "supabase" / "seed.sql").read_text(encoding="utf-8")
    names = re.findall(r"'00000000-[0-9a-f-]+', '([^']+)'", seed)
    assert names and all(n.startswith("Sample profile, not a real doctor") for n in names)


# ---------------------------------------------------------------------------
# Backend API
# ---------------------------------------------------------------------------

def test_api_share_flow_shows_only_scores_bands_and_date(sb, api, world):
    result = score(api, value=3)
    assert share(api, world.alice, world.doc, result["share_token"]).status_code == 201

    body = api.get("/api/doctor/results", headers=world.doc.auth).json()
    item = body["results"][0]
    assert set(item) == {"share_id", "label", "taken_on", "scores", "notes"}
    assert item["label"] == "Self-report screening result, not a diagnosis"
    assert item["scores"] == [{"subscale": s["subscale"], "score": s["score"], "band": s["band"]}
                              for s in result["subscales"]]
    text = json.dumps(body)
    assert world.alice.id not in text and "alice" not in text and "q1" not in text
    assert not SURVEY_BANNED.search(text)

    r = api.post(f"/api/doctor/results/{item['share_id']}/notes", json={"body": NOTE_TEXT}, headers=world.doc.auth)
    assert r.status_code == 201, r.text
    mine = api.get("/api/shares", headers=world.alice.auth).json()["shares"][0]
    assert mine["notes"][0]["label"] == "Note from Dr. Sample Doctor One" and mine["notes"][0]["body"] == NOTE_TEXT
    assert mine["doctor_name"] == "Sample Doctor One" and mine["revoked_at"] is None


def test_api_doctor_cannot_read_unshared_or_revoked_result(sb, api, world):
    sid = share(api, world.alice, world.other).json()["id"]
    assert api.get("/api/doctor/results", headers=world.doc.auth).json()["results"] == []
    assert api.get(f"/api/doctor/results/{sid}", headers=world.doc.auth).status_code == 404
    assert api.post(f"/api/doctor/results/{sid}/notes", json={"body": "x"}, headers=world.doc.auth).status_code == 404
    assert api.get(f"/api/doctor/results/{sid}", headers=world.other.auth).status_code == 200

    api.post(f"/api/shares/{sid}/revoke", headers=world.alice.auth)

    assert api.get("/api/doctor/results", headers=world.other.auth).json()["results"] == []
    assert api.get(f"/api/doctor/results/{sid}", headers=world.other.auth).status_code == 404
    assert api.post(f"/api/doctor/results/{sid}/notes", json={"body": "x"}, headers=world.other.auth).status_code == 404
    assert api.get("/api/shares", headers=world.alice.auth).json()["shares"][0]["revoked_at"]
    assert api.post(f"/api/shares/{sid}/revoke", headers=world.alice.auth).status_code == 404


def test_api_enforces_access_even_if_rls_were_off(sb, api, world):
    """Defence in depth: with Row Level Security disabled, the backend's own checks must still hold."""
    revoked = share(api, world.alice, world.doc).json()["id"]
    api.post(f"/api/shares/{revoked}/revoke", headers=world.alice.auth)
    others = share(api, world.alice, world.other).json()["id"]
    try:
        for t in ("doctors", "responses", "shares", "notes"):
            sb.sql(f"alter table public.{t} disable row level security")
        assert api.get("/api/doctor/results", headers=world.doc.auth).json()["results"] == []
        for sid in (revoked, others):
            assert api.get(f"/api/doctor/results/{sid}", headers=world.doc.auth).status_code == 404
            r = api.post(f"/api/doctor/results/{sid}/notes", json={"body": "x"}, headers=world.doc.auth)
            assert r.status_code == 404
        assert api.get("/api/shares", headers=world.bob.auth).json()["shares"] == []
        assert api.post(f"/api/shares/{others}/revoke", headers=world.bob.auth).status_code == 404
        assert api.get("/api/doctor/results", headers=world.pending.auth).status_code == 403
    finally:
        for t in ("doctors", "responses", "shares", "notes"):
            sb.sql(f"alter table public.{t} enable row level security")


def test_api_pending_doctor_cannot_use_dashboard(sb, api, world):
    me = api.get("/api/me", headers=world.pending.auth).json()
    assert me["role"] == "doctor" and me["doctor_status"] == "pending"
    r = api.get("/api/doctor/results", headers=world.pending.auth)
    assert (r.status_code, r.json()["error_code"]) == (403, "doctor_not_approved")
    r = share(api, world.alice, world.pending)
    assert (r.status_code, r.json()["error_code"]) == (403, "doctor_not_approved")
    assert world.pending.id not in [d["id"] for d in api.get("/api/doctors", headers=world.alice.auth).json()]


@pytest.mark.parametrize("who,method,path", [
    ("alice", "get", "/api/doctor/results"),
    ("alice", "get", "/api/admin/doctors"),
    ("doc", "get", "/api/admin/doctors"),
    ("admin", "get", "/api/doctor/results"),
])
def test_api_roles_are_enforced(sb, api, world, who, method, path):
    r = getattr(api, method)(path, headers=getattr(world, who).auth)
    assert (r.status_code, r.json()["error_code"]) == (403, "not_allowed")


@pytest.mark.parametrize("path", ["/api/me", "/api/shares", "/api/doctors", "/api/doctor/results", "/api/admin/doctors"])
@pytest.mark.parametrize("header", [None, "Bearer not-a-token", "Basic abc"])
def test_api_requires_login(sb, api, path, header):
    r = api.get(path, headers={"Authorization": header} if header else {})
    assert (r.status_code, r.json()["error_code"]) == (401, "login_required")


def test_api_doctor_cannot_share_and_admin_decisions_are_logged(sb, api, world):
    r = share(api, world.doc, world.other)
    assert r.status_code == 403
    pending = api.get("/api/admin/doctors", headers=world.admin.auth).json()
    assert [d["id"] for d in pending["doctors"]] == [world.pending.id]
    api.post(f"/api/admin/doctors/{world.pending.id}/decision", json={"decision": "rejected"}, headers=world.admin.auth)
    log = sb.sql("select admin_id, doctor_id, action from public.approval_log order by id")
    assert [(e["doctor_id"], e["action"]) for e in log] == [
        (world.doc.id, "approved"), (world.other.id, "approved"), (world.pending.id, "rejected")]
    assert {e["admin_id"] for e in log} == {world.admin.id}
    shown = api.get("/api/admin/doctors", headers=world.admin.auth).json()["log"]
    assert shown[0]["action"] == "rejected" and shown[0]["doctor_name"] == "Sample Doctor Pending"
    again = api.post(f"/api/admin/doctors/{world.pending.id}/decision", json={"decision": "rejected"},
                     headers=world.admin.auth)
    assert again.status_code == 404 and len(sb.sql("select 1 from public.approval_log")) == 3


def test_api_share_needs_consent_and_a_genuine_result(sb, api, world):
    token = score(api)["share_token"]
    body = {"result_token": token, "doctor_id": world.doc.id}
    r = api.post("/api/shares", json=body, headers=world.alice.auth)
    assert r.json()["error_code"] == "consent_required"
    assert sb.sql("select 1 from public.responses") == []  # nothing saved without consent

    tampered = token[:-2] + ("aa" if token[-2:] != "aa" else "bb")
    expired = share_token.issue(_as_model(score(api)), now=time.time() - share_token.LIFETIME_S - 60)
    for bad in (tampered, expired, "x.y", "nonsense"):
        r = share(api, world.alice, world.doc, bad)
        assert r.json()["error_code"] == "invalid_share_token", bad

    assert share(api, world.alice, world.doc, token).status_code == 201
    assert share(api, world.alice, world.doc, token).json()["error_code"] == "already_shared"
    assert share(api, world.alice, world.other, token).status_code == 201     # same result, second professional
    assert len(sb.sql("select 1 from public.responses")) == 1
    assert share(api, world.bob, world.doc, token).json()["error_code"] == "invalid_share_token"


def _as_model(body: dict):
    from backend.app.schemas import SurveyScoreResponse
    return SurveyScoreResponse(**body)


def test_scoring_alone_saves_nothing(sb, api):
    score(api)
    for table in ("responses", "shares"):
        assert sb.sql(f"select 1 from public.{table}") == []


def test_api_delete_account_removes_everything(sb, api, world):
    sid = share(api, world.alice, world.doc).json()["id"]
    api.post(f"/api/doctor/results/{sid}/notes", json={"body": "bye"}, headers=world.doc.auth)
    r = api.request("DELETE", "/api/me", json={"confirm": "no"}, headers=world.alice.auth)
    assert r.json()["error_code"] == "confirmation_required"
    assert api.request("DELETE", "/api/me", json={"confirm": "DELETE"}, headers=world.alice.auth).status_code == 204
    for table, column in (("profiles", "id"), ("responses", "user_id"), ("shares", "user_id")):
        assert sb.sql(f"select 1 from public.{table} where {column} = %s", [world.alice.id]) == []
    assert sb.sql("select 1 from public.notes") == [] and sb.sql("select 1 from auth.users where id = %s", [world.alice.id]) == []
    assert api.get("/api/me", headers=world.alice.auth).status_code == 401
    assert api.get("/api/doctor/results", headers=world.doc.auth).json()["results"] == []
    # A professional deleting their account removes their record and shares; the approval log keeps ids only.
    assert api.request("DELETE", "/api/me", json={"confirm": "DELETE"}, headers=world.doc.auth).status_code == 204
    assert sb.sql("select 1 from public.doctors where id = %s", [world.doc.id]) == []
    assert len(sb.sql("select 1 from public.approval_log where doctor_id = %s", [world.doc.id])) == 1


def test_api_professionals_lists_verified_only(sb, api):
    body = api.get("/api/professionals").json()
    assert body["configured"] is True and len(body["professionals"]) == 3
    assert all(p["verified"] and p["name"].startswith("Sample profile, not a real doctor") for p in body["professionals"])


def test_nothing_secret_is_logged(sb, api, world, caplog, capfd):
    caplog.set_level(logging.DEBUG)
    result = score(api, value=3)
    sid = share(api, world.alice, world.doc, result["share_token"]).json()["id"]
    api.post(f"/api/doctor/results/{sid}/notes", json={"body": NOTE_TEXT}, headers=world.doc.auth)
    api.post(f"/api/doctor/results/{sid}/notes", json={"body": NOTE_TEXT * 100}, headers=world.doc.auth)  # too long
    api.get("/api/shares", headers=world.alice.auth)
    api.get("/api/me", headers={"Authorization": "Bearer SECRET.bad.token"})
    api.post(f"/api/shares/{sid}/revoke", headers=world.alice.auth)
    out = capfd.readouterr()
    logged = caplog.text + out.out + out.err
    for secret in (NOTE_TEXT, "PRIVATE-NOTE", world.alice.token, world.doc.token, result["share_token"],
                   sb.service_role_key, "SECRET.bad.token", '"q1"', "q21"):
        assert secret not in logged, secret[:30]


def test_validation_errors_do_not_echo_submitted_text(sb, api, world):
    sid = share(api, world.alice, world.doc).json()["id"]
    r = api.post(f"/api/doctor/results/{sid}/notes", json={"body": NOTE_TEXT * 100}, headers=world.doc.auth)
    assert r.status_code == 422 and "PRIVATE-NOTE" not in r.text


def test_features_answer_cleanly_when_accounts_are_not_set_up(api, monkeypatch):
    for name in ("SUPABASE_URL", "SUPABASE_ANON_KEY", "SUPABASE_SERVICE_ROLE_KEY"):
        monkeypatch.setattr(settings, name, "")
    assert api.get("/api/professionals").json() == {"configured": False, "professionals": []}
    for path in ("/api/me", "/api/doctor/results"):
        r = api.get(path, headers={"Authorization": "Bearer abc"})
        assert (r.status_code, r.json()["error_code"]) == (503, "accounts_not_configured")
    r = api.post("/api/survey/score", json={"consent": True, "answers": {f"q{i}": 0 for i in range(1, 22)}})
    assert r.status_code == 200 and r.json()["share_token"] is None


def test_speech_module_is_never_part_of_sharing():
    sources = [(REPO / "backend/app" / f).read_text(encoding="utf-8")
               for f in ("accounts.py", "share_token.py", "supabase_client.py")]
    for text in sources:
        assert not re.search(r"import .*(inference|audio)|PredictionResponse|predicted_emotion", text)
    migration = (REPO / "supabase/migrations/0001_professional_support.sql").read_text(encoding="utf-8")
    assert not re.search(r"emotion|audio_|voice_|answers", re.sub(r"--.*", "", migration), re.IGNORECASE)
