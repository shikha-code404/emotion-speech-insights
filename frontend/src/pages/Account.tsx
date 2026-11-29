import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { useAuth } from "../state/auth";
import type { MyShare } from "../types/api";
import { AuthForm, Field, fieldClass } from "../components/AuthForm";
import { ErrorNotice, Spinner } from "../components/common";
import { ScoreTable, formatDate } from "../components/ScoreTable";

function MyShares() {
  const { authed } = useAuth();
  const [shares, setShares] = useState<MyShare[] | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [confirming, setConfirming] = useState<string | null>(null);

  const load = useCallback(() => {
    setError(null);
    authed<{ shares: MyShare[] }>("/api/shares").then((r) => setShares(r.shares)).catch(setError);
  }, [authed]);
  useEffect(load, [load]);

  const revoke = async (id: string) => {
    try {
      await authed(`/api/shares/${id}/revoke`, "POST");
      setConfirming(null);
      load();
    } catch (e) {
      setError(e);
    }
  };

  return (
    <section aria-labelledby="shares-title" className="space-y-4">
      <h2 id="shares-title" className="section-title">Results I have shared</h2>
      <p className="text-ink-soft">Each one is a self-report screening result, not a diagnosis.</p>
      {error != null && <ErrorNotice error={error} onRetry={load} />}
      {!shares && error == null && <Spinner label="Loading…" />}
      {shares?.length === 0 && <p className="card text-ink-soft">You have not shared any results.</p>}
      {shares?.map((s) => {
        const who = s.doctor_name ?? "A professional who is no longer listed";
        return (
          <article key={s.id} className="card" data-testid="my-share">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h3 className="text-lg font-semibold">{who}</h3>
                <p className="text-sm text-ink-soft">
                  Shared {formatDate(s.created_at)} · questionnaire taken {formatDate(s.taken_on)}
                </p>
              </div>
              <span className="pill">{s.revoked_at ? `Revoked ${formatDate(s.revoked_at)}` : "Active"}</span>
            </div>
            <div className="mt-3"><ScoreTable scores={s.scores} caption={`Result shared with ${who}`} /></div>
            {s.notes.map((n) => (
              <div key={n.created_at} className="mt-3 rounded-2xl border border-teal-200 bg-teal-50 px-4 py-3">
                <p className="text-sm font-semibold text-teal-800">{n.label} · {formatDate(n.created_at)}</p>
                <p className="mt-1 whitespace-pre-wrap break-words text-ink">{n.body}</p>
              </div>
            ))}
            {!s.revoked_at &&
              (confirming === s.id ? (
                <div className="mt-4 flex flex-col gap-3 sm:flex-row sm:items-center">
                  <span className="text-ink-soft">Stop sharing with {who}?</span>
                  <button type="button" className="btn-primary" onClick={() => void revoke(s.id)}>Yes, revoke access</button>
                  <button type="button" className="btn-ghost" onClick={() => setConfirming(null)}>Keep sharing</button>
                </div>
              ) : (
                <button type="button" className="btn-secondary mt-4" onClick={() => setConfirming(s.id)}>Revoke access</button>
              ))}
          </article>
        );
      })}
    </section>
  );
}

function DeleteAccount({ onDeleted }: { onDeleted: () => void }) {
  const { authed, logOut } = useAuth();
  const [open, setOpen] = useState(false);
  const [typed, setTyped] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const remove = async () => {
    setBusy(true);
    setError(null);
    try {
      await authed("/api/me", "DELETE", { confirm: typed });
      onDeleted();
      await logOut();
    } catch (e) {
      setError(e);
      setBusy(false);
    }
  };

  return (
    <section className="card" aria-labelledby="delete-title">
      <h2 id="delete-title" className="h2">Delete my account and data</h2>
      <p className="mt-2 text-ink-soft">
        Permanently removes your account, shared results, shares and notes. Professionals lose access immediately. This
        cannot be undone.
      </p>
      {!open ? (
        <button type="button" className="btn-secondary mt-4" onClick={() => setOpen(true)}>Delete my account and data</button>
      ) : (
        <div className="mt-4 max-w-sm space-y-3">
          <Field label="Type DELETE to confirm">
            <input value={typed} onChange={(e) => setTyped(e.target.value)} className={fieldClass} autoComplete="off" autoFocus />
          </Field>
          {error != null && <ErrorNotice error={error} />}
          <div className="flex flex-col gap-3 sm:flex-row">
            <button type="button" className="btn-primary" disabled={typed !== "DELETE" || busy} onClick={remove}>
              {busy ? "Deleting…" : "Permanently delete"}
            </button>
            <button type="button" className="btn-ghost" onClick={() => { setOpen(false); setTyped(""); }}>Cancel</button>
          </div>
        </div>
      )}
    </section>
  );
}

export default function Account() {
  const { enabled, me, logOut } = useAuth();
  const [deleted, setDeleted] = useState(false);

  return (
    <div className="space-y-8">
      <h1 className="h1">My account</h1>
      {!enabled ? (
        <p className="card text-ink-soft">
          Accounts aren't set up on this site yet. Both checks and the <Link to="/help" className="underline">help page</Link> work without one.
        </p>
      ) : !me ? (
        <>
          {deleted && (
            <p role="status" className="card text-ink">Your account and data have been deleted.</p>
          )}
          <section className="card" aria-label="Log in or sign up">
            <p className="mb-4 text-ink-soft">
              An account is only needed to share a questionnaire result with a professional, or to use the professional
              dashboard.
            </p>
            <AuthForm allowProfessional />
          </section>
        </>
      ) : (
        <>
          <section className="card flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between" aria-label="Signed in">
            <div>
              <p className="text-ink">Logged in as <span className="font-semibold">{me.email}</span></p>
              <p className="text-sm text-ink-muted">Account type: {me.role === "doctor" ? "professional" : me.role}</p>
            </div>
            <button type="button" className="btn-secondary" onClick={() => void logOut()}>Log out</button>
          </section>
          {me.role === "user" && <MyShares />}
          {me.role === "doctor" && (
            <p className="card text-ink-soft">
              Application status: <span className="font-semibold text-ink">{me.doctor_status}</span>.{" "}
              <Link to="/doctor" className="font-medium text-teal-700 underline">Open the professional dashboard</Link>
            </p>
          )}
          {me.role === "admin" && (
            <p className="card text-ink-soft">
              <Link to="/admin" className="font-medium text-teal-700 underline">Open professional approvals</Link>
            </p>
          )}
          <DeleteAccount onDeleted={() => setDeleted(true)} />
        </>
      )}
    </div>
  );
}
