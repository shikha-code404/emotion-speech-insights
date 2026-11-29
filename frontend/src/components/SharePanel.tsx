// Optional sharing of ONE questionnaire result with an approved professional, after an explicit consent screen.
// Only the DASS-21 scores, bands and date are sent. This component never receives anything from the voice check.
import { useEffect, useRef, useState } from "react";
import { useAuth } from "../state/auth";
import type { Doctor, SurveyScoreResponse } from "../types/api";
import { AuthForm } from "./AuthForm";
import { ErrorNotice, Spinner } from "./common";
import { ScoreTable } from "./ScoreTable";
import { ShieldIcon } from "./icons";

type Step = "closed" | "choose" | "consent" | "done";

export function SharePanel({ result }: { result: SurveyScoreResponse }) {
  const { enabled, me, authed, logOut } = useAuth();
  const [step, setStep] = useState<Step>("closed");
  const [doctors, setDoctors] = useState<Doctor[] | null>(null);
  const [doctorId, setDoctorId] = useState("");
  const [agreed, setAgreed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const headingRef = useRef<HTMLHeadingElement>(null);

  const chosen = doctors?.find((d) => d.id === doctorId) ?? null;
  const isUser = me?.role === "user";

  useEffect(() => {
    if (step !== "choose" || !isUser) return;
    setDoctors(null);
    setError(null);
    authed<Doctor[]>("/api/doctors").then(setDoctors).catch(setError);
  }, [step, isUser, authed]);

  useEffect(() => {
    if (step !== "closed") headingRef.current?.focus();
  }, [step]);

  // Logging out returns to the start, so one person's choice is never carried to another.
  useEffect(() => {
    if (!me) {
      setDoctorId("");
      setAgreed(false);
      setStep((s) => (s === "closed" ? s : "choose"));
    }
  }, [me]);

  if (!enabled || !result.share_token) return null;

  const share = async () => {
    setBusy(true);
    setError(null);
    try {
      await authed("/api/shares", "POST", { result_token: result.share_token, doctor_id: doctorId, consent: true });
      setStep("done");
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };

  const today = new Date().toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
  const heading = (text: string) => (
    <h2 ref={headingRef} tabIndex={-1} className="h2 outline-none">{text}</h2>
  );

  return (
    <section className="card" aria-label="Share this questionnaire result" data-testid="share-panel">
      {step === "closed" && (
        <>
          <div className="flex items-center gap-3">
            <span className="icon-tile"><ShieldIcon /></span>
            <h2 className="h2">Share with a professional (optional)</h2>
          </div>
          <p className="mt-3 text-ink-soft">
            You can let an approved professional see this questionnaire result. Nothing is saved or sent unless you agree.
          </p>
          <button type="button" className="btn-secondary mt-4" onClick={() => setStep("choose")}>
            Choose a professional
          </button>
        </>
      )}

      {step === "choose" && !me && (
        <>
          {heading("Log in to share")}
          <p className="mb-4 mt-2 text-ink-soft">Log in or create an account here, so your result stays on screen.</p>
          <AuthForm idPrefix="share-auth" />
        </>
      )}

      {step === "choose" && me && !isUser && (
        <>
          {heading("Sharing needs a personal account")}
          <p className="mt-2 text-ink-soft">You are logged in with a {me.role} account.</p>
          <button type="button" className="btn-secondary mt-4" onClick={() => void logOut()}>Log out</button>
        </>
      )}

      {step === "choose" && isUser && (
        <>
          {heading("Choose a professional")}
          {error != null ? (
            <div className="mt-4"><ErrorNotice error={error} /></div>
          ) : !doctors ? (
            <div className="mt-4"><Spinner label="Loading approved professionals…" /></div>
          ) : doctors.length === 0 ? (
            <p className="mt-3 text-ink-soft">No approved professionals are available yet.</p>
          ) : (
            <>
              <fieldset className="mt-3 space-y-2">
                <legend className="sr-only">Approved professionals</legend>
                {doctors.map((d) => (
                  <label key={d.id} className={`flex cursor-pointer items-start gap-3 rounded-2xl border px-4 py-3 ${doctorId === d.id ? "border-teal-600 bg-teal-50" : "border-line"}`}>
                    <input type="radio" name="doctor" className="mt-1 h-4 w-4 accent-teal-600" checked={doctorId === d.id} onChange={() => setDoctorId(d.id)} />
                    <span>
                      <span className="block font-semibold text-ink">{d.name}</span>
                      <span className="block text-sm text-ink-soft">
                        {d.profession} · {d.city} · {d.registration_body} {d.registration_number}
                      </span>
                    </span>
                  </label>
                ))}
              </fieldset>
              <div className="mt-4 flex flex-col gap-3 sm:flex-row">
                <button type="button" className="btn-primary" disabled={!chosen} onClick={() => { setAgreed(false); setStep("consent"); }}>
                  Continue
                </button>
                <button type="button" className="btn-ghost" onClick={() => setStep("closed")}>Cancel</button>
              </div>
            </>
          )}
        </>
      )}

      {step === "consent" && chosen && (
        <div data-testid="share-consent">
          {heading("Before you share")}
          <p className="mt-3 text-ink-soft">
            <span className="font-semibold text-ink">{chosen.name}</span> ({chosen.profession}, {chosen.city}) will see
            exactly this, labelled “Self-report screening result, not a diagnosis”:
          </p>
          <div className="mt-3 rounded-2xl border border-teal-200 bg-paper-2/60 p-4">
            <p className="mb-2 text-sm font-medium text-ink-soft">Date: {today}</p>
            <ScoreTable scores={result.subscales} caption="What will be shared" />
          </div>
          <h3 className="mt-4 font-semibold">They will not see</h3>
          <ul className="mt-1 list-disc space-y-1 pl-5 text-ink-soft">
            <li>your answers to the 21 statements</li>
            <li>your name or email address</li>
            <li>any voice check result or recording</li>
          </ul>
          <h3 className="mt-4 font-semibold">Good to know</h3>
          <ul className="mt-1 list-disc space-y-1 pl-5 text-ink-soft">
            <li>They can write you a short note, which you can read in your account.</li>
            <li>Results you share with the same professional can be recognised as coming from the same account.</li>
            <li>You can revoke access at any time in your account. Revoking cannot undo what they have already seen.</li>
            <li>The shared scores stay stored until you delete your account.</li>
            <li>This does not ask anyone to contact you. If you need help now, call Tele-MANAS on 14416.</li>
          </ul>
          <label className="mt-4 flex cursor-pointer items-start gap-3 text-ink-soft">
            <input type="checkbox" className="mt-1 h-5 w-5 shrink-0 accent-teal-600" checked={agreed} onChange={(e) => setAgreed(e.target.checked)} />
            <span>I agree to share these scores, bands and the date with {chosen.name}.</span>
          </label>
          {error != null && <div className="mt-4"><ErrorNotice error={error} /></div>}
          <div className="mt-4 flex flex-col gap-3 sm:flex-row">
            <button type="button" className="btn-primary" disabled={!agreed || busy} onClick={share}>
              {busy ? "Sharing…" : "Share this result"}
            </button>
            <button type="button" className="btn-secondary" disabled={busy} onClick={() => { setError(null); setStep("choose"); }}>
              Back
            </button>
          </div>
        </div>
      )}

      {step === "done" && (
        <div role="status">
          {heading("Result shared")}
          <p className="mt-2 text-ink-soft">
            {chosen?.name} can now see these scores, bands and the date. You can revoke access at any time under My
            account. Opening it from here will clear the results on this page.
          </p>
          <div className="mt-4 flex flex-col gap-3 sm:flex-row">
            <a className="btn-secondary" href={`${import.meta.env.BASE_URL}help`} target="_blank" rel="noopener">
              Find help (opens in a new tab)
            </a>
            <button type="button" className="btn-ghost" onClick={() => { setDoctorId(""); setStep("choose"); }}>
              Share with someone else
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
