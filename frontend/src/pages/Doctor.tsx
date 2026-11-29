// Professional dashboard: only results that users have shared with this account and not revoked.
import { useCallback, useEffect, useState, type FormEvent } from "react";
import { useAuth } from "../state/auth";
import type { SharedResult } from "../types/api";
import { AuthForm, fieldClass } from "../components/AuthForm";
import { ErrorNotice, Spinner } from "../components/common";
import { ScoreTable, formatDate } from "../components/ScoreTable";

function ResultCard({ r, onChanged }: { r: SharedResult; onChanged: () => void }) {
  const { authed } = useAuth();
  const [body, setBody] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const add = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await authed(`/api/doctor/results/${r.share_id}/notes`, "POST", { body: body.trim() });
      setBody("");
      onChanged();
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  };

  return (
    <article className="card" data-testid="shared-result">
      <p className="pill">{r.label}</p>
      <h2 className="h2 mt-3">Questionnaire taken {formatDate(r.taken_on)}</h2>
      <div className="mt-3"><ScoreTable scores={r.scores} caption={r.label} /></div>
      {r.notes.map((n) => (
        <div key={n.created_at} className="mt-3 rounded-2xl border border-teal-200 bg-teal-50 px-4 py-3">
          <p className="text-sm font-semibold text-teal-800">{n.label} · {formatDate(n.created_at)}</p>
          <p className="mt-1 whitespace-pre-wrap break-words text-ink">{n.body}</p>
        </div>
      ))}
      <form onSubmit={add} className="mt-4">
        <label className="block text-sm font-medium text-ink-soft">
          Add a short note (the person who shared this can read it)
          <textarea value={body} onChange={(e) => setBody(e.target.value)} maxLength={1000} rows={3} required className={fieldClass} />
        </label>
        <p className="mt-1 text-xs text-ink-muted">{body.length} / 1000</p>
        {error != null && <div className="mt-2"><ErrorNotice error={error} /></div>}
        <button type="submit" className="btn-secondary mt-2" disabled={busy || !body.trim()}>
          {busy ? "Saving…" : "Add note"}
        </button>
      </form>
    </article>
  );
}

function Dashboard() {
  const { authed } = useAuth();
  const [results, setResults] = useState<SharedResult[] | null>(null);
  const [error, setError] = useState<unknown>(null);
  const load = useCallback(() => {
    setError(null);
    authed<{ results: SharedResult[] }>("/api/doctor/results")
      .then((r) => setResults(r.results))
      .catch((e) => {
        setResults(null); // never keep showing a result after access may have been withdrawn
        setError(e);
      });
  }, [authed]);
  useEffect(load, [load]);

  return (
    <section className="space-y-5" aria-label="Shared results">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="max-w-2xl text-ink-soft">
          Every item is a self-report screening result, not a diagnosis. No names, answers or voice data are shared. A
          result disappears from this list when its owner revokes it.
        </p>
        <button type="button" className="btn-secondary" onClick={load}>Refresh</button>
      </div>
      {error != null && <ErrorNotice error={error} onRetry={load} />}
      {!results && error == null && <Spinner label="Loading shared results…" />}
      {results?.length === 0 && <p className="card text-ink-soft">No results are shared with you right now.</p>}
      {results?.map((r) => <ResultCard key={r.share_id} r={r} onChanged={load} />)}
    </section>
  );
}

export default function DoctorPage() {
  const { enabled, me, logOut } = useAuth();
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h1 className="h1">Professional dashboard</h1>
        {me && <button type="button" className="btn-ghost" onClick={() => void logOut()}>Log out</button>}
      </div>
      {!enabled ? (
        <p className="card text-ink-soft">Accounts aren't set up on this site yet.</p>
      ) : !me ? (
        <section className="card" aria-label="Professional log in">
          <AuthForm allowProfessional />
        </section>
      ) : me.role !== "doctor" ? (
        <p className="card text-ink-soft">This page is for professional accounts. You are logged in with a {me.role} account.</p>
      ) : me.doctor_status !== "approved" ? (
        <div className="card" role="status" data-testid="doctor-waiting">
          <h2 className="h2">{me.doctor_status === "rejected" ? "Application not approved" : "Waiting for approval"}</h2>
          <p className="mt-2 text-ink-soft">
            {me.doctor_status === "rejected"
              ? "An administrator did not approve this application, so the dashboard is not available."
              : "An administrator needs to check your registration. Log in again later to see whether it has been approved."}
          </p>
        </div>
      ) : (
        <Dashboard />
      )}
    </div>
  );
}
