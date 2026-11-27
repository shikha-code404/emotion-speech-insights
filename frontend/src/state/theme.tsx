// Light/dark theme. Kept in React memory only (no localStorage): it resets to dark on reload.
import { createContext, useCallback, useContext, useLayoutEffect, useMemo, useState, type ReactNode } from "react";

export type Theme = "dark" | "light";

/** Colours for SVG/canvas drawing, which cannot use Tailwind classes. Same contrast rules as index.css. */
export interface Palette {
  ink: string;
  inkSoft: string;
  line: string;
  surface: string;
  accent: string;
  accentSoft: string;
  bandFill: string[];
  bandText: string[];
  particle: string;
}

const PALETTES: Record<Theme, Palette> = {
  dark: {
    ink: "#eceffa",
    inkSoft: "#bec5dc",
    line: "#272f52",
    surface: "#0f152e",
    accent: "#a78bfa",
    accentSoft: "#4c3d99",
    // Calm violet/indigo ramp. No red for any band; each band is always labelled in text.
    bandFill: ["#1c2747", "#22356a", "#2c4690", "#5b3fb8", "#6d28d9"],
    bandText: ["#dfe6ff", "#dfe6ff", "#eef2ff", "#ffffff", "#ffffff"],
    particle: "167, 139, 250",
  },
  light: {
    ink: "#11142d",
    inkSoft: "#3d4262",
    line: "#dee1ee",
    surface: "#ffffff",
    accent: "#6d28d9",
    accentSoft: "#c4b5fd",
    bandFill: ["#e0f2fe", "#c7d2fe", "#a5b4fc", "#6d5ce0", "#5b21b6"],
    bandText: ["#1e1b4b", "#1e1b4b", "#1e1b4b", "#ffffff", "#ffffff"],
    particle: "109, 40, 217",
  },
};

interface ThemeValue {
  theme: Theme;
  palette: Palette;
  toggle: () => void;
}

const ThemeContext = createContext<ThemeValue | null>(null);

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [theme, setTheme] = useState<Theme>("dark");
  useLayoutEffect(() => {
    const root = document.documentElement;
    root.classList.remove("dark", "light");
    root.classList.add(theme);
    document.querySelector('meta[name="theme-color"]')?.setAttribute("content", theme === "dark" ? "#050816" : "#f6f7fc");
  }, [theme]);
  const toggle = useCallback(() => setTheme((t) => (t === "dark" ? "light" : "dark")), []);
  const value = useMemo(() => ({ theme, palette: PALETTES[theme], toggle }), [theme, toggle]);
  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>;
}

export function useTheme(): ThemeValue {
  const ctx = useContext(ThemeContext);
  if (!ctx) throw new Error("useTheme must be used inside ThemeProvider");
  return ctx;
}
