/** Ragline inspector theme: shared portfolio design system (slate neutrals, Inter, semantic colours)
 *  with a sky accent. Colours are CSS variables (HSL triplets) defined in src/input.css, so light
 *  and dark mode only swap variables. */
const v = (name) => `hsl(var(--${name}) / <alpha-value>)`;

/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["../src/ragline/web/static/index.html", "../src/ragline/web/static/app.js"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter Variable", "Inter", "ui-sans-serif", "system-ui", "Segoe UI", "sans-serif"],
        mono: ["ui-monospace", "SFMono-Regular", "Cascadia Code", "Consolas", "monospace"],
      },
      colors: {
        background: v("background"),
        foreground: v("foreground"),
        surface: v("surface"),
        card: { DEFAULT: v("card"), foreground: v("card-foreground") },
        muted: { DEFAULT: v("muted"), foreground: v("muted-foreground") },
        border: v("border"),
        input: v("input"),
        ring: v("ring"),
        primary: { DEFAULT: v("primary"), foreground: v("primary-foreground"), soft: v("primary-soft") },
        success: { DEFAULT: v("success"), soft: v("success-soft") },
        warning: { DEFAULT: v("warning"), soft: v("warning-soft") },
        danger: { DEFAULT: v("danger"), soft: v("danger-soft") },
        info: { DEFAULT: v("info"), soft: v("info-soft") },
        chart: { 1: v("chart-1"), 2: v("chart-2"), 3: v("chart-3"), 4: v("chart-4") },
      },
      borderRadius: { lg: "0.75rem", md: "0.5rem", sm: "0.375rem" },
      keyframes: {
        flash: {
          "0%": { boxShadow: "0 0 0 4px hsl(var(--ring) / 0.6)" },
          "100%": { boxShadow: "0 0 0 0 hsl(var(--ring) / 0)" },
        },
      },
      animation: { flash: "flash 1.2s ease-out" },
    },
  },
  plugins: [],
};
