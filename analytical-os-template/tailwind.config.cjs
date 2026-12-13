/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  darkMode: "class",
  theme: {
    extend: {
      fontFamily: {
        sans: ["var(--adam-font-sans)"],
        mono: ["var(--adam-font-mono)"],
        serif: ["var(--adam-font-serif)"],
      },
    },
  },
  plugins: [],
};
