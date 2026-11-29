// Admin approval of professional applications. Registration is checked by hand on the official sites.
import { useCallback, useEffect, useState } from "react";
import { useAuth } from "../state/auth";
import type { AdminDoctors, DoctorStatus } from "../types/api";
import { AuthForm } from "../components/AuthForm";
import { ErrorNotice, Spinner } from "../components/common";
import { formatDate } from "../components/ScoreTable";

const REGISTRY: Record<string, { url: string; label: string }> = {
  NMC: { url: "https://www.nmc.org.in/information-desk/indian-medical-register/", label: "Open the NMC Indian Medical Register" },
  RCI: { url: "https://rehabcouncil.nic.in/", label: "Open the RCI website (Central Rehabilitation Register)" },
};

function Application({ d, onDecide }: { d: AdminDoctors["doctors"][number]; onDecide: (id: string, decision: DoctorStatus) => void }) {
  const [checked, setChecked] = useState(false);
  const registry = REGISTRY[d.registration_body];
  return (
    <article className="card" data-testid="application">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="h2">{d.name}</h2>
          <p className="text-ink-soft">{d.profession} · {d.city}</p>
        </div>
        <span className="pill">Status: {d.status}</span>
      </div>
      <p className="mt-3 text-ink">
        {d.registration_body} registration number: <span className="font-semibold">{d.registration_number}</span>
      </p>
      <p className="text-sm text-ink-muted">Applied {formatDate(d.created_at)}</p>
      {registry && (
        <a href={registry.url} target="_blank" rel="noopener noreferrer" className="mt-3 inline-block font-medium text-teal-700 underline underline-offset-2">
          {registry.label} (new tab)
        </a>
      )}
      {d.status !== "approved" && (
        <label className="mt-4 flex cursor-pointer items-start gap-3 text-ink-soft">
          <input type="checkbox" className="mt-1 h-5 w-5 accent-teal-600" checked={checked} onChange={(e) => setChecked(e.target.checked)} />
          <span>I checked this name and number on the official register.</span>
        </label>
      )}
      <div className="mt-4 flex flex-col gap-3 sm:flex-row">
        {d.status !== "approved" && (
          <button type="button" className="btn-primary" disabled={!checked} onClick={() => onDecide(d.id, "approved")}>
            Approve<span className="sr-only"> {d.name}</span>
          </button>
        )}
        {d.status !== "rejected" && (
          <button type="button" className="btn-secondary" onClick={() => onDecide(d.id, "rejected")}>
            {d.status === "approved" ? "Withdraw approval" : "Reject"}<span className="sr-only"> {d.name}</span>
          </button>
        )}
      </div>
    </article>
  );
}

function Approvals() {
  const { authed } = useAuth();
  const [status, setStatus] = useState<DoctorStatus>("pending");
  const [data, setData] = useState<AdminDoctors | null>(null);
  const [error, setError] = useState<unknown>(null);
  const load = useCallback(() => {
    setError(null);
    authed<AdminDoctors>(`/api/admin/doctors?status=${status}`).then(setData).catch(setError);
  }, [authed, status]);
  useEffect(load, [load]);

  const decide = async (id: string, decision: DoctorStatus) => {
    try {
      await authed(`/api/admin/doctors/${id}/decision`, "POST", { decision });
      load();
    } catch (e) {
      setError(e);
    }
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap gap-2" role="group" aria-label="Filter by status">
        {(["pending", "approved", "rejected"] as const).map((s) => (
          <button key={s} type="button" aria-pressed={status === s}
            className={status === s ? "btn-primary px-3 py-1.5 text-sm" : "btn-secondary px-3 py-1.5 text-sm"}
            onClick={() => { setData(null); setStatus(s); }}>
            {s.charAt(0).toUpperCase() + s.slice(1)}
          </button>
        ))}
      </div>
      {error != null && <ErrorNotice error={error} onRetry={load} />}
      {!data && error == null && <Spinner label="Loading applications…" />}
      {data?.doctors.length === 0 && <p className="card text-ink-soft">No {status} applications.</p>}
      {data?.doctors.map((d) => <Application key={d.id} d={d} onDecide={decide} />)}
      {data && data.log.length > 0 && (
        <section className="card" aria-labelledby="log-title">
          <h2 id="log-title" className="h2">Recent decisions</h2>
          <ul className="mt-3 space-y-1 text-sm text-ink-soft" data-testid="approval-log">
            {data.log.map((e) => (
              <li key={`${e.doctor_id}-${e.created_at}`}>
                {new Date(e.created_at).toLocaleString()}: <span className="font-semibold text-ink">{e.action}</span>{" "}
                {e.doctor_name ?? "(deleted account)"}
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}

export default function Admin() {
  const { enabled, me, logOut } = useAuth();
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h1 className="h1">Professional approvals</h1>
        {me && <button type="button" className="btn-ghost" onClick={() => void logOut()}>Log out</button>}
      </div>
      {!enabled ? (
        <p className="card text-ink-soft">Accounts aren't set up on this site yet.</p>
      ) : !me ? (
        <section className="card" aria-label="Administrator log in"><AuthForm /></section>
      ) : me.role !== "admin" ? (
        <p className="card text-ink-soft">This page is for administrators.</p>
      ) : (
        <Approvals />
      )}
    </div>
  );
}
