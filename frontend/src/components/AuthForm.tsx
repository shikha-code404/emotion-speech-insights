import { useState, type FormEvent, type ReactNode } from "react";
import { useAuth } from "../state/auth";
import { ErrorNotice } from "./common";

export const fieldClass =
  "mt-1 w-full rounded-xl border border-line bg-paper-2/70 px-3 py-2.5 text-ink placeholder:text-ink-muted focus:border-teal-500";

export function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="block text-sm font-medium text-ink-soft">
      {label}
      {children}
    </label>
  );
}

const PROFESSIONS = ["Psychiatrist", "Clinical Psychologist", "Counsellor"];

/** Log in, or create a personal account; `allowProfessional` adds the professional application. */
export function AuthForm({ allowProfessional = false, idPrefix = "auth" }: { allowProfessional?: boolean; idPrefix?: string }) {
  const { logIn, signUp } = useAuth();
  const [mode, setMode] = useState<"login" | "user" | "doctor">("login");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [confirmEmail, setConfirmEmail] = useState(false);

  const submit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const f = new FormData(e.currentTarget);
    const get = (k: string) => String(f.get(k) ?? "").trim();
    setBusy(true);
    setError(null);
    try {
      if (mode === "login") {
        await logIn(get("email"), String(f.get("password")));
      } else {
        const data: Record<string, string> =
          mode === "doctor"
            ? {
                role: "doctor",
                name: get("name"),
                profession: get("profession"),
                registration_body: get("registration_body"),
                registration_number: get("registration_number"),
                city: get("city"),
              }
            : { role: "user" };
        if (!(await signUp(get("email"), String(f.get("password")), data))) {
          setConfirmEmail(true);
          setMode("login");
        }
      }
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  };

  const tabs = [
    ["login", "Log in"],
    ["user", "Create account"],
    ...(allowProfessional ? [["doctor", "Apply as a professional"]] : []),
  ] as [typeof mode, string][];

  return (
    <div>
      <div className="flex flex-wrap gap-2" role="group" aria-label="Account options">
        {tabs.map(([id, label]) => (
          <button
            key={id}
            type="button"
            aria-pressed={mode === id}
            className={mode === id ? "btn-primary px-3 py-1.5 text-sm" : "btn-secondary px-3 py-1.5 text-sm"}
            onClick={() => {
              setMode(id);
              setError(null);
            }}
          >
            {label}
          </button>
        ))}
      </div>
      {confirmEmail && (
        <p role="status" className="mt-4 rounded-2xl border border-teal-200 bg-teal-50 px-4 py-3 text-teal-800">
          Check your email and open the confirmation link, then log in here.
        </p>
      )}
      <form key={mode} onSubmit={submit} className="mt-4 grid gap-4 sm:grid-cols-2" data-testid={`${idPrefix}-form`}>
        {mode === "doctor" && (
          <>
            <Field label="Full name">
              <input name="name" required minLength={2} maxLength={120} autoComplete="name" className={fieldClass} />
            </Field>
            <Field label="Profession">
              <select name="profession" required className={fieldClass}>
                {PROFESSIONS.map((p) => (
                  <option key={p}>{p}</option>
                ))}
              </select>
            </Field>
            <Field label="Registration body">
              <select name="registration_body" required className={fieldClass}>
                <option>NMC</option>
                <option>RCI</option>
              </select>
            </Field>
            <Field label="Registration number">
              <input name="registration_number" required minLength={2} maxLength={60} className={fieldClass} />
            </Field>
            <Field label="City">
              <input name="city" required minLength={2} maxLength={80} autoComplete="address-level2" className={fieldClass} />
            </Field>
          </>
        )}
        <Field label="Email">
          <input name="email" type="email" required autoComplete="email" className={fieldClass} />
        </Field>
        <Field label="Password">
          <input
            name="password"
            type="password"
            required
            minLength={mode === "login" ? 1 : 8}
            autoComplete={mode === "login" ? "current-password" : "new-password"}
            className={fieldClass}
          />
        </Field>
        <div className="space-y-3 sm:col-span-2">
          {mode !== "login" && (
            <p className="text-sm text-ink-muted">
              {mode === "doctor" && "An administrator checks your registration before you can see anything. "}
              See the{" "}
              <a href={`${import.meta.env.BASE_URL}privacy`} target="_blank" rel="noopener" className="font-medium text-teal-700 underline underline-offset-2">
                Privacy page (opens in a new tab)
              </a>{" "}
              for what an account stores.
            </p>
          )}
          {error != null && <ErrorNotice error={error} />}
          <button type="submit" className="btn-primary" disabled={busy}>
            {busy ? "Please wait…" : mode === "login" ? "Log in" : mode === "doctor" ? "Send application" : "Create my account"}
          </button>
          {mode === "login" && <p className="text-sm text-ink-muted">You stay logged in until you reload or close this tab.</p>}
        </div>
      </form>
    </div>
  );
}
