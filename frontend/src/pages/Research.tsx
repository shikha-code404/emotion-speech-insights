// Research summary. Served-model numbers come from GET /api/model-info; the model comparison comes from
// src/data/research_summary.json, generated from ml/reports by `python -m ml.src.export_web_summary`.
import { useEffect, useState, type ReactNode } from "react";
import { useSession } from "../state/session";
import { capitalise } from "../lib/errors";
import { ErrorNotice, Spinner } from "../components/common";
import { Reveal } from "../components/motion";
import { ChartIcon, FileIcon, LayersIcon, ShieldIcon, WaveIcon } from "../components/icons";
import research from "../data/research_summary.json";

const PAPER_URL = `${import.meta.env.BASE_URL}paper.pdf`;

function pct(v: unknown): string {
  return typeof v === "number" ? `${(v * 100).toFixed(1)}%` : "–";
}
function dec(v: unknown, digits = 3): string {
  return typeof v === "number" ? v.toFixed(digits) : "–";
}

/** Shows a link only if a real PDF has been placed at frontend/public/paper.pdf. */
function usePaperAvailable(): boolean {
  const [ok, setOk] = useState(false);
  useEffect(() => {
    let live = true;
    fetch(PAPER_URL, { method: "HEAD" })
      .then((r) => live && setOk(r.ok && (r.headers.get("content-type") ?? "").includes("pdf")))
      .catch(() => undefined);
    return () => {
      live = false;
    };
  }, []);
  return ok;
}

function Section({ id, icon, title, children }: { id: string; icon: ReactNode; title: string; children: ReactNode }) {
  return (
    <Reveal>
      <section className="card" aria-labelledby={id}>
        <div className="mb-4 flex items-center gap-3">
          <span className="icon-tile">{icon}</span>
          <h2 id={id} className="text-2xl font-bold">{title}</h2>
        </div>
        {children}
      </section>
    </Reveal>
  );
}

const EXPERIMENT_ORDER = ["A", "B", "C", "D"] as const;
const DEPLOYED_MODEL = "w2v2_frozen_best_layer";

export default function Research() {
  const { modelInfo, modelInfoError, loadModelInfo } = useSession();
  const paper = usePaperAvailable();
  useEffect(() => {
    loadModelInfo().catch(() => undefined);
  }, [loadModelInfo]);

  const m = modelInfo?.metrics ?? {};
  const recall = (m["per_class_recall"] ?? {}) as Record<string, number>;
  const t = modelInfo?.training ?? {};
  const experiments = research.experiments as Record<string, string>;
  const names = research.model_names as Record<string, string>;
  const cell = (exp: string, model: string) => research.results.find((r) => r.experiment === exp && r.model === model);
  const exps = EXPERIMENT_ORDER.filter((e) => e in experiments);

  return (
    <div className="space-y-8">
      <div>
        <h1 className="h1">
          <span className="text-gradient">Research</span> summary
        </h1>
        <p className="mt-3 max-w-3xl text-lg text-ink-soft">
          How the speech emotion model was built and evaluated. All figures below come from the served model and the
          project's evaluation reports. They describe acted speech only, not real-world accuracy.
        </p>
        {paper && (
          <a href={PAPER_URL} className="btn-secondary mt-5" target="_blank" rel="noopener">
            <FileIcon width={18} height={18} /> Read the paper (PDF)
          </a>
        )}
      </div>

      <Section id="r-data" icon={<WaveIcon />} title="Datasets">
        <div className="grid gap-4 md:grid-cols-2">
          {research.corpora.map((c) => (
            <div key={c.name} className="rounded-2xl border border-line bg-paper-2/60 p-5">
              <h3 className="text-lg font-semibold">{c.name}</h3>
              <p className="mt-1 text-ink-soft">
                {c.language}, acted speech: {c.clips} clips from {c.speakers} speakers.
              </p>
              <p className="mt-2 text-sm text-ink-muted">Emotions: {c.emotions.map(capitalise).join(", ")}.</p>
            </div>
          ))}
        </div>
        <p className="mt-4 text-ink-soft">
          Actors performed each emotion in a studio. The served model uses the emotions both corpora share
          {modelInfo ? ` (${modelInfo.labels.map(capitalise).join(", ")})` : ""}
          {typeof t["clips"] === "number" ? `: ${t["clips"]} clips from ${t["speakers"]} speakers.` : "."}
        </p>
      </Section>

      <Section id="r-method" icon={<LayersIcon />} title="Method">
        <ul className="list-disc space-y-2 pl-5 text-ink-soft">
          <li>Every clip is converted to 16 kHz mono, silence at the start and end is trimmed, and the volume is normalised. The same code runs in training and on the server.</li>
          <li><span className="font-semibold text-ink">Classical models:</span> an SVM and a Random Forest on hand-crafted MFCC and spectral statistics.</li>
          <li><span className="font-semibold text-ink">Log-Mel CNN:</span> a small convolutional network trained on log-Mel spectrograms.</li>
          <li>
            <span className="font-semibold text-ink">Wav2Vec 2.0:</span> the pretrained facebook/wav2vec2-base model, kept frozen, with a
            small linear classifier on top
            {typeof t["layer"] === "number" ? `; the served model reads transformer layer ${t["layer"]}` : ""}.
          </li>
        </ul>
        {modelInfo && (
          <p className="mt-4 text-sm text-ink-muted">Served model: {modelInfo.model_family} ({modelInfo.version}).</p>
        )}
      </Section>

      <Section id="r-eval" icon={<ShieldIcon />} title="Evaluation protocol">
        <ul className="list-disc space-y-2 pl-5 text-ink-soft">
          <li><span className="font-semibold text-ink">Speaker-independent:</span> every model is tested only on actors it never heard during training (leave-one-speaker-out).</li>
          <li><span className="font-semibold text-ink">Cross-corpus:</span> models are also trained on one corpus and tested on the other, to see how they handle a new recording setup.</li>
          <li><span className="font-semibold text-ink">No leakage:</span> scaling, normalisation, layer choice and calibration are fitted on training speakers only.</li>
          <li><span className="font-semibold text-ink">Metrics:</span> macro-F1, unweighted accuracy (mean per-class recall), per-class recall, fold-to-fold variation and calibration error (ECE).</li>
        </ul>
      </Section>

      <Section id="r-results" icon={<ChartIcon />} title="Results">
        {modelInfoError != null && !modelInfo && (
          <ErrorNotice error={modelInfoError} onRetry={() => loadModelInfo().catch(() => undefined)} />
        )}
        {!modelInfo && modelInfoError == null && <Spinner label="Loading model figures…" />}
        {modelInfo && (
          <>
            <h3 className="text-lg font-semibold">Served model ({modelInfo.version})</h3>
            <p className="mt-1 text-sm text-ink-muted">{String(m["evaluation"] ?? "")}</p>
            <dl className="mt-4 grid grid-cols-2 gap-3 md:grid-cols-4">
              {[
                ["Macro-F1", dec(m["macro_f1"])],
                ["Unweighted accuracy", pct(m["unweighted_average_recall"])],
                [
                  "Macro-F1 per speaker",
                  typeof m["macro_f1_per_speaker_mean"] === "number"
                    ? `${dec(m["macro_f1_per_speaker_mean"])} ± ${dec(m["macro_f1_per_speaker_std"])}`
                    : "–",
                ],
                ["Calibration error (ECE)", dec(m["ece"])],
              ].map(([k, v]) => (
                <div key={k} className="rounded-2xl border border-line bg-paper-2/60 p-4">
                  <dt className="text-sm text-ink-soft">{k}</dt>
                  <dd className="mt-1 text-xl font-bold">{v}</dd>
                </div>
              ))}
            </dl>
            <p className="mt-3 text-ink-soft">
              Across corpora (trained on one, tested on the other) macro-F1 drops to{" "}
              <span className="font-semibold text-ink">{dec(m["cross_corpus_macro_f1"])}</span>, so expect much lower
              accuracy on everyday recordings.
            </p>
            {Object.keys(recall).length > 0 && (
              <div className="mt-5 overflow-x-auto">
                <table className="w-full min-w-[420px] text-left text-sm">
                  <caption className="mb-2 text-left font-semibold text-ink">Recall per emotion (served model)</caption>
                  <thead>
                    <tr className="border-b border-line text-ink-soft">
                      {Object.keys(recall).map((k) => <th key={k} scope="col" className="px-2 py-2 font-medium">{capitalise(k)}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      {Object.entries(recall).map(([k, v]) => <td key={k} className="px-2 py-2 font-semibold">{pct(v)}</td>)}
                    </tr>
                  </tbody>
                </table>
              </div>
            )}
          </>
        )}

        <h3 className="mt-8 text-lg font-semibold">Model comparison (macro-F1)</h3>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full min-w-[560px] text-left text-sm" data-testid="comparison-table">
            <thead>
              <tr className="border-b border-line text-ink-soft">
                <th scope="col" className="px-2 py-2 font-medium">Model</th>
                {exps.map((e) => <th key={e} scope="col" className="px-2 py-2 font-medium">Experiment {e}</th>)}
              </tr>
            </thead>
            <tbody>
              {Object.entries(names).map(([id, name]) => (
                <tr key={id} className={`border-b border-line/60 ${id === DEPLOYED_MODEL ? "bg-teal-50" : ""}`}>
                  <th scope="row" className="px-2 py-2 font-medium text-ink">
                    {name}
                    {id === DEPLOYED_MODEL && <span className="ml-2 text-xs font-semibold text-teal-800">(served)</span>}
                  </th>
                  {exps.map((e) => {
                    const r = cell(e, id);
                    return <td key={e} className="px-2 py-2 tabular-nums text-ink-soft">{r ? r.macro_f1.toFixed(3) : "not run"}</td>;
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <dl className="mt-4 space-y-1 text-sm text-ink-muted">
          {exps.map((e) => (
            <div key={e} className="flex gap-2">
              <dt className="font-semibold">{e}:</dt>
              <dd>{experiments[e]}</dd>
            </div>
          ))}
        </dl>
      </Section>

      {modelInfo && (
        <Section id="r-limits" icon={<FileIcon />} title="Limitations">
          <h3 className="mb-2 font-semibold">Voice check</h3>
          <ul className="mb-5 list-disc space-y-1 pl-5 text-ink-soft">
            {modelInfo.limitations.map((l) => <li key={l}>{l}</li>)}
          </ul>
          <h3 className="mb-2 font-semibold">Wellbeing questionnaire</h3>
          <ul className="list-disc space-y-1 pl-5 text-ink-soft">
            {modelInfo.survey.limitations.map((l) => <li key={l}>{l}</li>)}
          </ul>
        </Section>
      )}
    </div>
  );
}
