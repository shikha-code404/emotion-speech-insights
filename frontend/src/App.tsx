import { useEffect, useRef, useState } from "react";
import { BrowserRouter, Link, NavLink, Route, Routes, useLocation } from "react-router-dom";
import { LazyMotion, MotionConfig, domAnimation } from "framer-motion";
import { SessionProvider, useSession } from "./state/session";
import { ThemeProvider, useTheme } from "./state/theme";
import Home from "./pages/Home";
import VoiceCheck from "./pages/VoiceCheck";
import Questionnaire from "./pages/Questionnaire";
import Results from "./pages/Results";
import About from "./pages/About";
import Privacy from "./pages/Privacy";
import Research from "./pages/Research";
import Team from "./pages/Team";
import Help from "./pages/Help";
import Account from "./pages/Account";
import DoctorPage from "./pages/Doctor";
import Admin from "./pages/Admin";
import { AuthProvider } from "./state/auth";
import { CloseIcon, MenuIcon, MoonIcon, SunIcon, UserIcon, WaveIcon } from "./components/icons";

const APP_NAME = "EmoSpeech AI";

const NAV = [
  { to: "/", label: "Home", end: true },
  { to: "/about", label: "How it works" },
  { to: "/voice", label: "Voice Check" },
  { to: "/questionnaire", label: "Questionnaire" },
  { to: "/help", label: "Get help" },
  { to: "/research", label: "Research" },
  { to: "/team", label: "Team" },
];

const TITLES: Record<string, string> = {
  "/voice": "Voice Check",
  "/questionnaire": "Questionnaire",
  "/results": "Results",
  "/about": "How it works",
  "/privacy": "Privacy",
  "/research": "Research",
  "/team": "Team",
  "/help": "Find professional help",
  "/account": "My account",
  "/doctor": "Professional dashboard",
  "/admin": "Professional approvals",
};

const WIDE = new Set(["/", "/research", "/team", "/help"]);

/** Clears all results the moment the user navigates away from /results; sets the page title. */
function RouteWatcher() {
  const { pathname } = useLocation();
  const { clearAll } = useSession();
  const prev = useRef(pathname);
  useEffect(() => {
    if (prev.current === "/results" && pathname !== "/results") clearAll();
    prev.current = pathname;
    window.scrollTo(0, 0);
    document.title = TITLES[pathname] ? `${TITLES[pathname]} | ${APP_NAME}` : `${APP_NAME}: Understanding Emotion Through Speech`;
  }, [pathname, clearAll]);
  return null;
}

function ThemeToggle() {
  const { theme, toggle } = useTheme();
  const next = theme === "dark" ? "light" : "dark";
  return (
    <button
      type="button"
      onClick={toggle}
      aria-label={`Switch to ${next} theme`}
      title={`Switch to ${next} theme`}
      className="flex h-10 w-10 items-center justify-center rounded-xl border border-line bg-card/50 text-ink-soft transition hover:border-teal-400 hover:text-ink"
    >
      {theme === "dark" ? <SunIcon /> : <MoonIcon />}
    </button>
  );
}

function Header() {
  const [open, setOpen] = useState(false);
  const { pathname } = useLocation();
  useEffect(() => setOpen(false), [pathname]);
  const link = ({ isActive }: { isActive: boolean }) =>
    `block rounded-lg px-3 py-2 text-sm font-medium transition ${
      isActive ? "bg-teal-50 text-teal-800" : "text-ink-soft hover:bg-sand-100 hover:text-ink"
    }`;
  return (
    <header className="sticky top-0 z-40 border-b border-line/70 bg-paper/75 backdrop-blur-xl">
      <div className="mx-auto flex max-w-6xl items-center justify-between gap-3 px-4 py-3">
        <Link to="/" className="flex items-center gap-2.5 text-lg font-bold text-ink">
          <span className="icon-tile h-9 w-9 rounded-xl">
            <WaveIcon width={18} height={18} />
          </span>
          {APP_NAME}
        </Link>
        <nav aria-label="Main" className="hidden xl:block">
          <ul className="flex items-center gap-1">
            {NAV.map((n) => (
              <li key={n.to}>
                <NavLink to={n.to} end={n.end} className={link}>
                  {n.label}
                </NavLink>
              </li>
            ))}
          </ul>
        </nav>
        <div className="flex items-center gap-2">
          <Link to="/voice" className="btn-primary hidden px-4 py-2 text-sm xl:inline-flex">
            Try it
          </Link>
          <Link
            to="/account"
            aria-label="My account"
            title="My account"
            className="flex h-10 w-10 items-center justify-center rounded-xl border border-line bg-card/50 text-ink-soft transition hover:border-teal-400 hover:text-ink"
          >
            <UserIcon />
          </Link>
          <ThemeToggle />
          <button
            type="button"
            className="flex h-10 w-10 items-center justify-center rounded-xl border border-line bg-card/50 text-ink xl:hidden"
            aria-expanded={open}
            aria-controls="mobile-nav"
            aria-label={open ? "Close menu" : "Open menu"}
            onClick={() => setOpen((o) => !o)}
          >
            {open ? <CloseIcon /> : <MenuIcon />}
          </button>
        </div>
      </div>
      {open && (
        <nav id="mobile-nav" aria-label="Main" className="border-t border-line/70 px-4 pb-4 pt-2 xl:hidden">
          <ul className="space-y-1">
            {NAV.map((n) => (
              <li key={n.to}>
                <NavLink to={n.to} end={n.end} className={link}>
                  {n.label}
                </NavLink>
              </li>
            ))}
          </ul>
          <Link to="/voice" className="btn-primary mt-3 w-full">
            Try it
          </Link>
        </nav>
      )}
    </header>
  );
}

function Footer() {
  return (
    <footer className="border-t border-line/70">
      <div className="mx-auto flex max-w-6xl flex-col gap-4 px-4 py-8 text-sm text-ink-muted sm:flex-row sm:items-center sm:justify-between">
        <p className="max-w-xl">
          {APP_NAME} is an academic research prototype. Not a medical device and not a diagnosis. Recordings and answers
          are not stored; questionnaire scores are saved only if you choose to share them.
        </p>
        <nav aria-label="Footer">
          <ul className="flex flex-wrap gap-x-5 gap-y-2">
            <li><Link className="hover:text-ink" to="/results">Results</Link></li>
            <li><Link className="hover:text-ink" to="/doctor">For professionals</Link></li>
            <li><Link className="hover:text-ink" to="/privacy">Privacy</Link></li>
            <li><Link className="hover:text-ink" to="/about">How it works</Link></li>
          </ul>
        </nav>
      </div>
    </footer>
  );
}

function Shell() {
  const { pathname } = useLocation();
  const wide = WIDE.has(pathname);
  return (
    <>
      <RouteWatcher />
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:left-2 focus:top-2 focus:z-50 focus:rounded-lg focus:bg-card focus:px-3 focus:py-2">
        Skip to content
      </a>
      <Header />
      <main id="main" className={`mx-auto px-4 py-8 sm:py-12 ${wide ? "max-w-6xl" : "max-w-4xl"}`}>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/voice" element={<VoiceCheck />} />
          <Route path="/questionnaire" element={<Questionnaire />} />
          <Route path="/results" element={<Results />} />
          <Route path="/about" element={<About />} />
          <Route path="/privacy" element={<Privacy />} />
          <Route path="/research" element={<Research />} />
          <Route path="/team" element={<Team />} />
          <Route path="/help" element={<Help />} />
          <Route path="/account" element={<Account />} />
          <Route path="/doctor" element={<DoctorPage />} />
          <Route path="/admin" element={<Admin />} />
          <Route path="*" element={<Home />} />
        </Routes>
      </main>
      <Footer />
    </>
  );
}

export default function App() {
  return (
    <ThemeProvider>
      <AuthProvider>
      <SessionProvider>
        <LazyMotion features={domAnimation} strict>
          <MotionConfig reducedMotion="user">
            <BrowserRouter>
              <Shell />
            </BrowserRouter>
          </MotionConfig>
        </LazyMotion>
      </SessionProvider>
      </AuthProvider>
    </ThemeProvider>
  );
}
