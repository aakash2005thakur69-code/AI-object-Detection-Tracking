/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      fontFamily: { sans: ['"Schibsted Grotesk Variable"', "system-ui", "sans-serif"] },
      colors: {
        ink: "#0d0f12",        // page
        panel: "#14171c",      // cards
        raised: "#1a1e25",     // inputs, hovered rows
        line: "#252a32",       // borders
        fg: "#e7eaee",
        dim: "#8b94a1",
        signal: "#7cc4ff",     // primary accent: cool signal blue
        amber: "#f2a93b",      // zones / warnings
        alert: "#ff6b6b",      // errors / intrusions
        ok: "#5fd39a",
      },
      boxShadow: { inset1: "inset 0 0 0 1px #252a32" },
    },
  },
  plugins: [],
};
