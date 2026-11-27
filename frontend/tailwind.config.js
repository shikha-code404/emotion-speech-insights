/** @type {import('tailwindcss').Config} */
// Colours are CSS variables (see src/index.css) so the same class names work in the dark and light themes.
// "teal" is kept as the token name for the accent ramp (now violet) so existing components need no renaming.
const v = (name) => `rgb(var(--${name}) / <alpha-value>)`;

export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        paper: { DEFAULT: v("paper"), 2: v("paper-2") },
        card: v("card"),
        line: v("line"),
        ink: { DEFAULT: v("ink"), soft: v("ink-soft"), muted: v("ink-muted") },
        teal: {
          50: v("a-50"), 100: v("a-100"), 200: v("a-200"), 300: v("a-300"),
          400: v("a-400"), 500: v("a-500"), 600: v("a-600"), 700: v("a-700"), 800: v("a-800"),
        },
        sand: { 100: v("sand-100"), 200: v("sand-200") },
        brand: { violet: "#8b5cf6", cyan: "#06b6d4" },
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "Segoe UI", "Roboto", "Helvetica Neue", "Arial", "sans-serif"],
      },
      keyframes: {
        bar: { "0%, 100%": { transform: "scaleY(0.35)" }, "50%": { transform: "scaleY(1)" } },
        "pulse-ring": { "0%": { transform: "scale(1)", opacity: "0.55" }, "100%": { transform: "scale(1.6)", opacity: "0" } },
      },
      animation: {
        bar: "bar 1.1s ease-in-out infinite",
        "pulse-ring": "pulse-ring 1.6s ease-out infinite",
      },
    },
  },
  plugins: [],
};
