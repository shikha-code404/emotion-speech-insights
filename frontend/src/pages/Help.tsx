// Find Professional Help. No login. The helplines are built into the page, so they show even if the API is down.
import { useCallback, useEffect, useState } from "react";
import { request } from "../services/api";
import type { ProfessionalsResponse } from "../types/api";
import { ErrorNotice, Spinner } from "../components/common";
import { CheckIcon, PhoneIcon, UserIcon } from "../components/icons";

const SAFE_LINK = /^(https:\/\/|mailto:|tel:)/i;

function Helplines() {
  return (
    <section className="card border-teal-300" aria-labelledby="helplines-title" data-testid="helplines">
      <div className="flex items-center gap-3">
        <span className="icon-tile"><PhoneIcon /></span>
        <h2 id="helplines-title" className="h2">Helplines</h2>
      </div>
      <div className="mt-4 grid gap-4 md:grid-cols-2">
        <div className="rounded-2xl border border-line bg-paper-2/60 p-5">
          <h3 className="font-semibold">Tele-MANAS</h3>
          <p className="mt-1 text-3xl font-bold">
            <a href="tel:14416" className="text-gradient underline decoration-teal-400 underline-offset-4">14416</a>
          </p>
          <p className="mt-2 text-ink-soft">
            or <a href="tel:18008914416" className="font-semibold text-teal-700 underline underline-offset-2">1-800-891-4416</a>.
            The Government of India's free mental health helpline, open 24 hours, in many Indian languages.
          </p>
        </div>
        <div className="rounded-2xl border border-line bg-paper-2/60 p-5">
          <h3 className="font-semibold">Emergency</h3>
          <p className="mt-1 text-3xl font-bold">
            <a href="tel:112" className="text-gradient underline decoration-teal-400 underline-offset-4">112</a>
          </p>
          <p className="mt-2 text-ink-soft">
            India's emergency number. Call it if you or someone near you is in immediate danger.
          </p>
        </div>
      </div>
    </section>
  );
}

export default function Help() {
  const [data, setData] = useState<ProfessionalsResponse | null>(null);
  const [error, setError] = useState<unknown>(null);
  const load = useCallback(() => {
    setError(null);
    request<ProfessionalsResponse>("/api/professionals").then(setData).catch(setError);
  }, []);
  useEffect(load, [load]);

  return (
    <div className="space-y-8">
      <div>
        <h1 className="h1">Find <span className="text-gradient">professional help</span></h1>
        <p className="mt-3 max-w-2xl text-lg text-ink-soft">
          Talking to someone can help. No account is needed to use this page.
        </p>
      </div>

      <Helplines />

      <section aria-labelledby="directory-title">
        <h2 id="directory-title" className="section-title">Professionals</h2>
        <p className="mt-2 max-w-2xl text-ink-soft">
          Only listings marked as verified are shown. Please also check a registration yourself on the National Medical
          Commission (NMC) or Rehabilitation Council of India (RCI) websites. Listing is not an endorsement.
        </p>
        <div className="mt-5">
          {error != null ? (
            <ErrorNotice error={error} onRetry={load} />
          ) : !data ? (
            <Spinner label="Loading the list…" />
          ) : data.professionals.length === 0 ? (
            <p className="card text-ink-soft">
              {data.configured ? "No verified professionals are listed yet." : "The directory is not set up yet."} The
              helplines above are available now.
            </p>
          ) : (
            <ul className="grid gap-5 md:grid-cols-2" data-testid="professional-list">
              {data.professionals.map((p) => (
                <li key={p.id} className="card flex flex-col">
                  <div className="flex items-start gap-3">
                    <span className="icon-tile"><UserIcon /></span>
                    <div>
                      <h3 className="text-lg font-semibold">{p.name}</h3>
                      <p className="text-ink-soft">{p.profession}</p>
                    </div>
                  </div>
                  <p className="pill mt-4 self-start"><CheckIcon width={14} height={14} strokeWidth={2.6} /> Verified listing</p>
                  <dl className="mt-3 flex-1 space-y-1 text-sm">
                    {[
                      ["Registration", `${p.registration_body} ${p.registration_number}`],
                      ["City", p.city],
                      ["Languages", p.languages.join(", ") || "Not listed"],
                    ].map(([k, v]) => (
                      <div key={k} className="flex gap-2">
                        <dt className="text-ink-muted">{k}:</dt>
                        <dd className="text-ink">{v}</dd>
                      </div>
                    ))}
                  </dl>
                  {SAFE_LINK.test(p.contact_url) && (
                    <a href={p.contact_url} target="_blank" rel="noopener noreferrer" className="btn-secondary mt-4 self-start">
                      Contact<span className="sr-only"> {p.name}</span>
                    </a>
                  )}
                </li>
              ))}
            </ul>
          )}
        </div>
      </section>
    </div>
  );
}
