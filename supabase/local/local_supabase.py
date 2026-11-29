"""LOCAL TESTING ONLY: a stand-in for a Supabase project, for tests and screenshots without Docker.

* The database is a REAL PostgreSQL server (binaries from the npm package in this folder), with shim.sql and then
  the real migration applied, so Row Level Security and column privileges are enforced by PostgreSQL itself.
* The HTTP layer is a small imitation of the parts of Supabase Auth and the REST API that this project uses.
  Every REST request runs in a transaction under the caller's database role with their JWT claims.
  It is NOT PostgREST: verify against a real Supabase project before relying on the HTTP details.

Run on its own:  python supabase/local/local_supabase.py --port 54321 --seed
Never deploy this. It uses a fixed development secret and no rate limits.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import uuid
from datetime import date, datetime
from pathlib import Path

import psycopg
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from psycopg import sql
from psycopg.rows import dict_row

HERE = Path(__file__).resolve().parent
SUPABASE_DIR = HERE.parent
JWT_SECRET = "local-development-only-jwt-secret-not-for-production"
IDENT = re.compile(r"^[a-z_][a-z0-9_]*$")
STOP = threading.Event()  # set by /__local/shutdown when run on its own


# ---------------------------------------------------------------------------
# JWT (HS256), matching what the keys of a Supabase project look like
# ---------------------------------------------------------------------------

def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def make_jwt(claims: dict) -> str:
    head = _b64(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    body = _b64(json.dumps(claims, separators=(",", ":")).encode())
    sig = _b64(hmac.new(JWT_SECRET.encode(), f"{head}.{body}".encode(), hashlib.sha256).digest())
    return f"{head}.{body}.{sig}"


def read_jwt(token: str) -> dict | None:
    try:
        head, body, sig = token.split(".")
        good = _b64(hmac.new(JWT_SECRET.encode(), f"{head}.{body}".encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(sig, good):
            return None
        claims = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    except (ValueError, TypeError):
        return None
    return None if claims.get("exp", 2**62) < time.time() else claims


ANON_KEY = make_jwt({"role": "anon", "iss": "local"})
SERVICE_ROLE_KEY = make_jwt({"role": "service_role", "iss": "local"})


# ---------------------------------------------------------------------------
# PostgreSQL
# ---------------------------------------------------------------------------

def pg_bin() -> Path | None:
    """Folder holding initdb / pg_ctl: $PG_BIN, the npm package in this folder, or PATH."""
    exe = ".exe" if os.name == "nt" else ""
    candidates = [os.getenv("PG_BIN"), *(str(p) for p in HERE.glob("node_modules/@embedded-postgres/*/native/bin"))]
    found = shutil.which("initdb")
    if found:
        candidates.append(str(Path(found).parent))
    for c in candidates:
        if c and (Path(c) / f"initdb{exe}").exists():
            return Path(c)
    return None


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Postgres:
    """A throwaway database cluster in a temp folder, removed on stop()."""

    def __init__(self) -> None:
        bin_dir = pg_bin()
        if bin_dir is None:
            raise RuntimeError("PostgreSQL binaries not found: run `npm install` in supabase/local, or set PG_BIN")
        self.bin = bin_dir
        self.root = Path(tempfile.mkdtemp(prefix="local_supabase_"))
        self.data = self.root / "data"
        self.port = free_port()
        self.dsn = f"host=127.0.0.1 port={self.port} user=postgres dbname=postgres"

    def _run(self, *args: str) -> None:
        # No pipes: on Windows the server process would keep them open and the call would never return.
        r = subprocess.run([str(self.bin / args[0]), *args[1:]], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
        if r.returncode != 0:
            log = self.root / "postgres.log"
            raise RuntimeError(f"{args[0]} failed: {log.read_text(errors='replace')[-2000:] if log.exists() else ''}")

    def start(self, seed: bool = False) -> "Postgres":
        self._run("initdb", "-D", str(self.data), "-U", "postgres", "--auth=trust", "-E", "UTF8", "--no-locale")
        self._run("pg_ctl", "-D", str(self.data), "-l", str(self.root / "postgres.log"), "-w",
                  "-o", f"-p {self.port} -h 127.0.0.1", "start")
        files = [HERE / "shim.sql", *sorted((SUPABASE_DIR / "migrations").glob("*.sql"))]
        if seed:
            files.append(SUPABASE_DIR / "seed.sql")
        try:
            with psycopg.connect(self.dsn, autocommit=True) as con:
                for f in files:
                    con.execute(f.read_text(encoding="utf-8"))
        except BaseException:
            self.stop()  # never leave a server running after a failed set-up
            raise
        return self

    def stop(self) -> None:
        try:
            self._run("pg_ctl", "-D", str(self.data), "-m", "immediate", "-w", "stop")
        finally:
            shutil.rmtree(self.root, ignore_errors=True)


# ---------------------------------------------------------------------------
# HTTP gateway imitating the Supabase endpoints this project calls
# ---------------------------------------------------------------------------

def _plain(value):
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    return value


def _rows(cur) -> list[dict]:
    return [{k: _plain(v) for k, v in row.items()} for row in cur.fetchall()]


def _ident(name: str) -> sql.Identifier:
    if not IDENT.match(name):
        raise ValueError(f"bad identifier {name!r}")
    return sql.Identifier(name)


def _columns(select: str | None) -> sql.Composable:
    if not select or select == "*":
        return sql.SQL("*")
    return sql.SQL(", ").join(_ident(c.strip()) for c in select.split(","))


def _where(params) -> tuple[sql.Composable, list]:
    parts, values = [], []
    for key, raw in params.multi_items():
        if key in ("select", "order"):
            continue
        op, _, arg = raw.partition(".")
        if op == "eq":
            parts.append(sql.SQL("{} = %s").format(_ident(key)))
            values.append(arg)
        elif op == "is" and arg == "null":
            parts.append(sql.SQL("{} is null").format(_ident(key)))
        elif op == "in" and arg.startswith("(") and arg.endswith(")"):
            items = [i for i in arg[1:-1].split(",") if i]
            parts.append(sql.SQL("{}::text = any(%s)").format(_ident(key)))
            values.append(items)
        else:
            raise ValueError(f"unsupported filter {key}={op}")
    clause = sql.SQL(" where ") + sql.SQL(" and ").join(parts) if parts else sql.SQL("")
    return clause, values


def build_app(dsn: str) -> FastAPI:
    app = FastAPI()
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    def err(status: int, code: str, message: str) -> JSONResponse:
        return JSONResponse(status_code=status, content={"code": code, "error_code": code, "message": message, "msg": message})

    def claims_for(request: Request) -> dict | None:
        if read_jwt(request.headers.get("apikey", "")) is None:
            return None
        bearer = request.headers.get("authorization", "")
        token = bearer[7:] if bearer.lower().startswith("bearer ") else request.headers["apikey"]
        return read_jwt(token)

    # ---- auth -------------------------------------------------------------

    def hash_pw(password: str, salt: str | None = None) -> str:
        salt = salt or secrets.token_hex(8)
        return f"{salt}${hashlib.pbkdf2_hmac('sha256', password.encode(), salt.encode(), 50_000).hex()}"

    def session(user: dict) -> dict:
        now = int(time.time())
        access = make_jwt({"sub": str(user["id"]), "role": "authenticated", "email": user["email"], "exp": now + 3600})
        refresh = make_jwt({"sub": str(user["id"]), "use": "refresh", "exp": now + 86400})
        return {"access_token": access, "token_type": "bearer", "expires_in": 3600, "refresh_token": refresh,
                "user": {"id": str(user["id"]), "email": user["email"]}}

    def find_user(column: str, value) -> dict | None:
        with psycopg.connect(dsn, row_factory=dict_row) as con:
            return con.execute(sql.SQL("select id, email, password_hash from auth.users where {} = %s")
                               .format(_ident(column)), [value]).fetchone()

    @app.post("/auth/v1/signup")
    async def signup(request: Request):
        if claims_for(request) is None:
            return err(401, "bad_apikey", "Invalid API key")
        body = await request.json()
        email, password = str(body.get("email", "")).strip().lower(), str(body.get("password", ""))
        if "@" not in email or len(password) < 6:
            return err(422, "weak_password" if "@" in email else "validation_failed", "Invalid email or password")
        try:
            with psycopg.connect(dsn, row_factory=dict_row) as con:
                user = con.execute(
                    "insert into auth.users (email, password_hash, raw_user_meta_data) values (%s, %s, %s) "
                    "returning id, email", [email, hash_pw(password), json.dumps(body.get("data") or {})]).fetchone()
        except psycopg.errors.UniqueViolation:
            return err(422, "user_already_exists", "User already registered")
        except psycopg.Error:
            return err(500, "unexpected_failure", "Database error saving new user")
        return session(user)

    @app.post("/auth/v1/token")
    async def token(request: Request, grant_type: str):
        if claims_for(request) is None:
            return err(401, "bad_apikey", "Invalid API key")
        body = await request.json()
        if grant_type == "password":
            user = find_user("email", str(body.get("email", "")).strip().lower())
            if user and hmac.compare_digest(user["password_hash"], hash_pw(str(body.get("password", "")), user["password_hash"].split("$")[0])):
                return session(user)
        elif grant_type == "refresh_token":
            claims = read_jwt(str(body.get("refresh_token", "")))
            user = find_user("id", claims["sub"]) if claims and claims.get("use") == "refresh" else None
            if user:
                return session(user)
        return err(400, "invalid_credentials", "Invalid login credentials")

    @app.get("/auth/v1/user")
    async def get_user(request: Request):
        claims = claims_for(request)
        user = find_user("id", claims["sub"]) if claims and claims.get("sub") and claims.get("role") == "authenticated" else None
        if not user:
            return err(401, "bad_jwt", "Invalid token")
        return {"id": str(user["id"]), "email": user["email"]}

    @app.post("/auth/v1/logout")
    async def logout():
        return Response(status_code=204)

    @app.delete("/auth/v1/admin/users/{user_id}")
    async def delete_user(user_id: uuid.UUID, request: Request):
        claims = claims_for(request)
        if not claims or claims.get("role") != "service_role":
            return err(403, "not_admin", "Service role required")
        with psycopg.connect(dsn) as con:
            gone = con.execute("delete from auth.users where id = %s", [user_id]).rowcount
        return {} if gone else err(404, "user_not_found", "User not found")

    # ---- helpers for the browser tests (not part of Supabase) --------------

    @app.post("/__local/make-admin")
    async def make_admin(request: Request):
        email = str((await request.json()).get("email", "")).lower()
        with psycopg.connect(dsn) as con:
            n = con.execute("update public.profiles set role = 'admin' where id = "
                            "(select id from auth.users where email = %s)", [email]).rowcount
        return {"updated": n}

    @app.post("/__local/shutdown")
    async def shutdown():
        STOP.set()
        return {"stopping": True}

    # ---- rest -------------------------------------------------------------

    def as_caller(claims: dict, work):
        role = claims.get("role")
        if role not in ("anon", "authenticated", "service_role"):
            return err(401, "bad_jwt", "Invalid token")
        try:
            with psycopg.connect(dsn, row_factory=dict_row) as con, con.transaction():
                con.execute(sql.SQL("set local role {}").format(sql.Identifier(role)))
                con.execute("select set_config('request.jwt.claims', %s, true)", [json.dumps(claims)])
                return work(con)
        except ValueError as e:
            return err(400, "bad_request", str(e))
        except psycopg.Error as e:
            code = e.sqlstate or "XX000"
            status = {"42501": 401 if role == "anon" else 403, "23505": 409, "23503": 409}.get(code, 400)
            return err(status, code, e.diag.message_primary or "database error")

    @app.post("/rest/v1/rpc/{fn}")
    async def rpc(fn: str, request: Request):
        claims = claims_for(request)
        if claims is None:
            return err(401, "bad_jwt", "Invalid token")
        args = await request.json()

        def work(con):
            named = sql.SQL(", ").join(sql.SQL("{} => %s").format(_ident(k)) for k in args)
            con.execute(sql.SQL("select public.{}({})").format(_ident(fn), named), list(args.values()))
            return Response(status_code=204)
        return as_caller(claims, work)

    @app.api_route("/rest/v1/{table}", methods=["GET", "POST", "PATCH", "DELETE"])
    async def table_api(table: str, request: Request):
        claims = claims_for(request)
        if claims is None:
            return err(401, "bad_jwt", "Invalid token")
        method, params = request.method, request.query_params
        prefer = request.headers.get("prefer", "")
        body = await request.json() if method in ("POST", "PATCH") else None

        def work(con):
            target = sql.SQL("public.{}").format(_ident(table))
            returning = (sql.SQL(" returning ") + _columns(params.get("select"))
                         if "return=representation" in prefer else sql.SQL(""))
            if method == "GET":
                where, values = _where(params)
                order = sql.SQL("")
                if params.get("order"):
                    col, _, direction = params["order"].partition(".")
                    order = sql.SQL(" order by {} ").format(_ident(col)) + sql.SQL("desc" if direction == "desc" else "asc")
                q = sql.SQL("select {} from {}").format(_columns(params.get("select")), target) + where + order
                return JSONResponse(_rows(con.execute(q, values)))
            if method == "POST":
                q = sql.SQL("insert into {} ({}) values ({})").format(
                    target, sql.SQL(", ").join(_ident(k) for k in body), sql.SQL(", ").join(sql.Placeholder() * len(body)))
                if "resolution=ignore-duplicates" in prefer:
                    q += sql.SQL(" on conflict do nothing")
                cur = con.execute(q + returning, list(body.values()))
                return JSONResponse(_rows(cur), status_code=201) if returning.as_string(con) else Response(status_code=201)
            where, values = _where(params)
            if not values and not where.as_string(con):
                raise ValueError("a filter is required")
            if method == "PATCH":
                sets = sql.SQL(", ").join(sql.SQL("{} = %s").format(_ident(k)) for k in body)
                cur = con.execute(sql.SQL("update {} set {}").format(target, sets) + where + returning,
                                  [*body.values(), *values])
            else:
                cur = con.execute(sql.SQL("delete from {}").format(target) + where + returning, values)
            return JSONResponse(_rows(cur)) if returning.as_string(con) else Response(status_code=204)
        return as_caller(claims, work)

    return app


class LocalSupabase:
    """`with LocalSupabase() as sb:` gives sb.url, sb.anon_key, sb.service_role_key and sb.dsn."""

    anon_key = ANON_KEY
    service_role_key = SERVICE_ROLE_KEY

    def __init__(self, port: int | None = None, seed: bool = True) -> None:
        self.port, self.seed = port or free_port(), seed
        self.url = f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> "LocalSupabase":
        self.pg = Postgres().start(seed=self.seed)
        self.dsn = self.pg.dsn
        self.server = uvicorn.Server(uvicorn.Config(build_app(self.dsn), host="127.0.0.1", port=self.port,
                                                    log_level="warning", access_log=False))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        deadline = time.time() + 30
        while not self.server.started:
            if time.time() > deadline or not self.thread.is_alive():
                self.__exit__(None, None, None)
                raise RuntimeError("local gateway did not start")
            time.sleep(0.05)
        return self

    def __exit__(self, *_exc) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=10)
        self.pg.stop()

    def sql(self, query: str, params: list | None = None) -> list[dict]:
        """Run SQL as the database owner (test set-up only)."""
        with psycopg.connect(self.dsn, row_factory=dict_row, autocommit=True) as con:
            cur = con.execute(query, params)
            return _rows(cur) if cur.description else []


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=54321)
    ap.add_argument("--seed", action="store_true", help="add the sample professionals")
    args = ap.parse_args()
    with LocalSupabase(args.port, seed=args.seed) as sb:
        print(f"Local Supabase stand-in on {sb.url} (testing only)")
        print(f"SUPABASE_URL={sb.url}\nSUPABASE_ANON_KEY={sb.anon_key}\nSUPABASE_SERVICE_ROLE_KEY={sb.service_role_key}")
        print(f"Database: {sb.dsn}", flush=True)
        try:
            while not STOP.wait(1):
                pass
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
