import type { SharedScore } from "../types/api";

/** Scores and bands in plain text: exactly what a shared result contains (plus its date). */
export function ScoreTable({ scores, caption }: { scores: SharedScore[]; caption: string }) {
  return (
    <table className="w-full text-left text-sm">
      <caption className="sr-only">{caption}</caption>
      <thead>
        <tr className="border-b border-line text-ink-soft">
          <th scope="col" className="py-2 font-medium">Scale</th>
          <th scope="col" className="py-2 font-medium">Score (0–42)</th>
          <th scope="col" className="py-2 font-medium">Band</th>
        </tr>
      </thead>
      <tbody>
        {scores.map((s) => (
          <tr key={s.subscale} className="border-b border-line/60">
            <th scope="row" className="py-2 font-medium text-ink">{s.subscale}</th>
            <td className="py-2 tabular-nums">{s.score}</td>
            <td className="py-2">{s.band}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function formatDate(iso: string): string {
  const d = new Date(iso.length === 10 ? `${iso}T00:00:00` : iso);
  return isNaN(d.getTime()) ? iso : d.toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
}
