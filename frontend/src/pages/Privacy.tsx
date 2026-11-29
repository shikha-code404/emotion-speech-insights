import type { ReactNode } from "react";
import { Link } from "react-router-dom";

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="card prose-body">
      <h2 className="h2 mb-3">{title}</h2>
      {children}
    </section>
  );
}

const List = ({ children }: { children: ReactNode }) => (
  <ul className="mb-3 list-disc space-y-1 pl-5 text-ink-soft">{children}</ul>
);

export default function Privacy() {
  return (
    <div className="space-y-6">
      <h1 className="h1">Privacy</h1>
      <p className="text-ink-soft">
        Both checks work without an account. An account is only needed if you choose to share a questionnaire result, or
        if you are a professional receiving one.
      </p>

      <Section title="What happens to your voice clip">
        <p>Nothing is recorded until you tick the consent box and press the record button. Your browser asks for microphone permission, and the microphone is switched off as soon as you stop or cancel.</p>
        <p>When you press "Analyse", the clip is sent to the server, converted, analysed, and then deleted straight away. The server keeps no copy, and the clip is not used for training.</p>
        <p>For playback on the results page, a copy stays in this browser tab's memory only. It is removed when you leave the results page or close the tab.</p>
        <p>Voice results and recordings can never be shared, with or without an account.</p>
      </Section>

      <Section title="What happens to your questionnaire answers">
        <p>Your answers are sent to the server only to be scored. They are not stored, logged or linked to you.</p>
        <p>The scores are saved only if you log in and agree to share that result.</p>
      </Section>

      <Section title="Accounts">
        <p>Accounts are provided by Supabase. We store:</p>
        <List>
          <li>your email address and password (the password is kept by Supabase only in scrambled form);</li>
          <li>your account type (personal, professional or administrator);</li>
          <li>for professionals: name, profession, registration body and number, city and approval status. Name, profession, registration and city of approved professionals are shown to logged-in users so they can choose one.</li>
        </List>
        <p>You are logged in only while this tab stays open. We do not use cookies or local storage to remember you or your results.</p>
      </Section>

      <Section title="Sharing a result">
        <p>Sharing happens only after a consent screen shows you what will be sent: the three DASS-21 scores, their bands and the date. Your answers, name, email and anything from the voice check are not shared.</p>
        <p>Only the professional you choose can see it, and only while they are approved. Results you share with the same professional can be recognised as coming from the same account. Administrators approve professionals and cannot see shared results through the website. The people who run the database have technical access to what is stored.</p>
        <p>A professional can write you a short note. Every shared result is a self-report screening result, not a diagnosis, and sharing does not ask anyone to contact you or respond quickly.</p>
      </Section>

      <Section title="Revoking">
        <p>
          You can see every share under <Link to="/account" className="underline">My account</Link> and revoke it at any
          time. The professional loses access immediately. Revoking cannot undo what they have already seen or noted
          down elsewhere. Your own record of the share, and any notes, remain visible to you.
        </p>
      </Section>

      <Section title="How long things are kept">
        <List>
          <li>Account details, shared results, shares (including revoked ones) and notes: until you delete your account.</li>
          <li>The record of approval decisions: kept, containing only internal identifiers, the decision and the time.</li>
          <li>Backups held by the database provider may keep deleted data for a limited period set by that provider.</li>
        </List>
      </Section>

      <Section title="Deleting your account">
        <p>
          Under <Link to="/account" className="underline">My account</Link>, choose "Delete my account and data". It
          permanently removes your account, shared results, shares and notes. If a professional deletes their account,
          their details, the shares sent to them and their notes are removed too. This cannot be undone.
        </p>
      </Section>

      <Section title="What this site does not do">
        <p>There is no history of voice checks, no advertising and no selling of data.</p>
        <p>The voice result and the questionnaire result are never combined, and neither is a diagnosis.</p>
      </Section>
    </div>
  );
}
