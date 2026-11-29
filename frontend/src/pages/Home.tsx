import { useEffect, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { m } from "framer-motion";
import { useSession } from "../state/session";
import { capitalise } from "../lib/errors";
import { NetworkBackground } from "../components/NetworkBackground";
import { HoverCard, Reveal } from "../components/motion";
import {
  ArrowRightIcon, ChartIcon, CheckIcon, ClipboardIcon, CompassIcon, LayersIcon, MicIcon, ShieldIcon, SmileIcon, WaveIcon,
} from "../components/icons";
import research from "../data/research_summary.json";

const NUMBER_WORDS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten"];

function listJoin(items: string[]): string {
  return items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

const BAR_HEIGHTS = [40, 65, 90, 55, 100, 70, 45, 85, 60, 95, 50, 75, 40, 80, 55];

function AudioBars() {
  return (
    <div className="flex h-16 items-center justify-center gap-1.5" aria-hidden>
      {BAR_HEIGHTS.map((h, i) => (
        <span
          key={i}
          className="w-1.5 origin-center rounded-full bg-gradient-to-t from-brand-violet to-brand-cyan motion-safe:animate-bar"
          style={{ height: `${h}%`, animationDelay: `${(i % 5) * 0.12 + i * 0.03}s` }}
        />
      ))}
    </div>
  );
}

function Stat({ value, label }: { value: ReactNode; label: string }) {
  return (
    <div className="rounded-2xl border border-line bg-paper-2/60 p-4">
      <p className="text-3xl font-bold"><span className="text-gradient">{value}</span></p>
      <p className="mt-1 text-sm text-ink-soft">{label}</p>
    </div>
  );
}

function Feature({ icon, title, children }: { icon: ReactNode; title: string; children: ReactNode }) {
  return (
    <HoverCard>
      <span className="icon-tile">{icon}</span>
      <h3 className="mt-4 text-lg font-semibold">{title}</h3>
      <div className="mt-2 text-ink-soft">{children}</div>
    </HoverCard>
  );
}

const FUTURE = [
  "Natural, non-acted speech data",
  "Multilingual and Indian-language support",
  "Noise-robust recognition",
  "Valence and arousal prediction",
  "Speech-to-text for multimodal analysis",
  "Clinical validation studies with ethical approval",
];

export default function Home() {
  const { modelInfo, modelInfoError, loadModelInfo } = useSession();
  useEffect(() => {
    loadModelInfo().catch(() => undefined);
  }, [loadModelInfo]);

  const labels = modelInfo?.labels ?? [];
  const clips = modelInfo?.training?.["clips"];
  const families = research.trained_model_families;

  return (
    <div className="space-y-20 sm:space-y-24">
      {/* Hero */}
      <section className="relative -mx-4 overflow-hidden px-4 pb-4 pt-2 sm:pt-6" aria-labelledby="hero-title">
        <NetworkBackground />
        <div className="relative grid items-center gap-10 lg:grid-cols-[1.15fr_1fr]">
          <m.div initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6 }}>
            <span className="pill">
              <span className="h-2 w-2 rounded-full bg-gradient-to-r from-brand-violet to-brand-cyan" aria-hidden />
              Academic research prototype
            </span>
            <h1 id="hero-title" className="mt-5 text-4xl font-extrabold leading-tight tracking-tight sm:text-5xl lg:text-6xl">
              Understanding <span className="text-gradient">Emotion</span> Through <span className="text-gradient">Speech</span>
            </h1>
            <p className="mt-5 max-w-xl text-lg leading-relaxed text-ink-soft">
              A speech emotion recognition system with a separate DASS-21 wellbeing questionnaire. Built for learning and
              self-reflection, not diagnosis.
            </p>
            <div className="mt-8 flex flex-col gap-3 sm:flex-row">
              <Link to="/voice" className="btn-primary px-6 py-3">
                <MicIcon width={18} height={18} />
                Analyse a voice clip
              </Link>
              <Link to="/questionnaire" className="btn-secondary px-6 py-3">
                Take the questionnaire
              </Link>
            </div>
            <ul className="mt-8 flex flex-col gap-3 text-sm text-ink-soft sm:flex-row sm:flex-wrap sm:gap-x-6">
              {["Speaker-independent evaluation", "Audio deleted after analysis", "No account needed for either check"].map((t) => (
                <li key={t} className="flex items-center gap-2">
                  <span className="flex h-5 w-5 items-center justify-center rounded-full bg-teal-50 text-teal-700">
                    <CheckIcon width={13} height={13} strokeWidth={2.6} />
                  </span>
                  {t}
                </li>
              ))}
            </ul>
          </m.div>

          <m.div
            initial={{ opacity: 0, y: 24 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.7, delay: 0.15 }}
            className="card relative"
          >
            <div className="flex flex-col items-center py-4">
              <div className="relative">
                <span className="absolute inset-0 rounded-full bg-gradient-to-br from-brand-violet to-brand-cyan opacity-40 blur-2xl" aria-hidden />
                <span className="relative flex h-28 w-28 items-center justify-center rounded-full bg-gradient-to-br from-brand-violet to-brand-cyan text-white shadow-2xl shadow-brand-violet/40">
                  <MicIcon width={46} height={46} strokeWidth={1.6} />
                </span>
              </div>
              <div className="mt-6 w-full max-w-xs">
                <AudioBars />
              </div>
            </div>
            <div className="mt-4 grid grid-cols-2 gap-3" data-testid="hero-stats">
              <Stat value={modelInfo ? labels.length : "–"} label="Emotion classes" />
              <Stat value={typeof clips === "number" ? clips.toLocaleString() : "–"} label="Training clips" />
            </div>
            <p className="mt-3 text-center text-xs text-ink-muted">
              {modelInfo
                ? `Live from the served model (${modelInfo.version}), trained on acted speech.`
                : modelInfoError != null
                  ? "Model figures are unavailable right now."
                  : "Loading model figures…"}
            </p>
          </m.div>
        </div>
      </section>

      <Reveal>
        <section aria-label="Privacy" className="card flex flex-col gap-4 sm:flex-row sm:items-center">
          <span className="icon-tile"><ShieldIcon /></span>
          <p className="text-ink-soft">
            <span className="font-semibold text-ink">Your privacy:</span> recordings are deleted on the server right after
            analysis, questionnaire answers are never stored, and your results disappear when you leave the results page. A
            questionnaire result is saved only if you choose to share it with a professional.{" "}
            <Link to="/privacy" className="font-medium text-teal-700 underline underline-offset-2">
              Read the privacy details
            </Link>
            .
          </p>
        </section>
      </Reveal>

      {/* Features */}
      <section aria-labelledby="features-title">
        <Reveal>
          <h2 id="features-title" className="section-title">
            What the <span className="text-gradient">prototype</span> does
          </h2>
          <p className="mt-3 max-w-2xl text-ink-soft">
            Two independent modules. Their results are always shown separately and never combined.
          </p>
        </Reveal>
        <div className="mt-8 grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
          <Reveal>
            <Feature icon={<WaveIcon />} title="Voice emotion analysis">
              Record or upload a 5–15 s clip. The model estimates which emotion the voice expresses in that clip.
            </Feature>
          </Reveal>
          <Reveal delay={0.05}>
            <Feature icon={<LayersIcon />} title="Classical and deep models">
              {listJoin(families)} compared on speaker-independent splits.{" "}
              <Link to="/research" className="font-medium text-teal-700 underline underline-offset-2">See the comparison</Link>.
            </Feature>
          </Reveal>
          <Reveal delay={0.1}>
            <Feature icon={<ChartIcon />} title="Probability breakdown">
              Scores for every emotion, with an uncertain state when the model is unsure.
            </Feature>
          </Reveal>
          <Reveal>
            <Feature icon={<ShieldIcon />} title="Privacy by design">
              Consent first, and audio is processed temporarily and deleted. Nothing is saved unless you choose to share a
              questionnaire result.
            </Feature>
          </Reveal>
          <Reveal delay={0.05}>
            <Feature
              icon={<SmileIcon />}
              title={modelInfo ? `${NUMBER_WORDS[labels.length] ?? labels.length} emotions` : "Emotion classes"}
            >
              {modelInfo ? (
                <ul className="flex flex-wrap gap-2" aria-label="Emotions the model recognises">
                  {labels.map((l) => (
                    <li key={l} className="rounded-full border border-line bg-paper-2/60 px-3 py-1 text-sm text-ink">
                      {capitalise(l)}
                    </li>
                  ))}
                </ul>
              ) : (
                "The emotion labels are loaded from the served model."
              )}
            </Feature>
          </Reveal>
          <Reveal delay={0.1}>
            <Feature icon={<ClipboardIcon />} title="DASS-21 questionnaire">
              Self-report screening scores for depression, anxiety and stress, clearly separate from the voice result.
            </Feature>
          </Reveal>
        </div>
      </section>

      {/* How it works teaser */}
      <Reveal>
        <section className="card flex flex-col items-start gap-5 sm:flex-row sm:items-center sm:justify-between" aria-labelledby="how-title">
          <div>
            <h2 id="how-title" className="h2">How it works</h2>
            <p className="mt-1 max-w-2xl text-ink-soft">
              What happens to a clip, how the questionnaire is scored, and the known limitations of both modules.
            </p>
          </div>
          <Link to="/about" className="btn-secondary shrink-0">
            Read more <ArrowRightIcon width={18} height={18} />
          </Link>
        </section>
      </Reveal>

      {/* Future scope */}
      <section aria-labelledby="future-title">
        <Reveal>
          <h2 id="future-title" className="section-title">
            Future <span className="text-gradient">research directions</span>
          </h2>
          <p className="mt-3 max-w-2xl text-ink-soft">
            Open questions this prototype does not answer yet. These are directions for further study, not features.
          </p>
        </Reveal>
        <ul className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {FUTURE.map((f, i) => (
            <m.li
              key={f}
              className="card card-hover flex h-full items-center gap-4 p-5 sm:p-5"
              initial={{ opacity: 0, y: 16 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, amount: 0.15 }}
              transition={{ duration: 0.5, delay: (i % 3) * 0.05 }}
            >
              <span className="icon-tile h-10 w-10"><CompassIcon width={18} height={18} /></span>
              <span className="font-medium">{f}</span>
            </m.li>
          ))}
        </ul>
      </section>

      <p className="text-center text-ink-muted">
        Doing both checks is optional. The two results are always shown separately and never combined. Neither one is a
        diagnosis.
      </p>
    </div>
  );
}
